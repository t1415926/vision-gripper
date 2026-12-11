"""Simulation and independent evaluation; never handed to a policy adapter."""
from abc import ABC, abstractmethod
from dataclasses import asdict
from types import SimpleNamespace
import numpy as np
from .adapters import Observation, MotionObservation, ACTION

WRIST_INPUTS = ['wrist_rgb','target_mask','joint_pos','gripper_qpos','instruction']

class MaskProvider(ABC):
    @abstractmethod
    def extract(self, frame, target): pass

class InstanceMaskProvider(MaskProvider):
    def extract(self, frame, target):
        w = frame.wrist
        if w is None or w.target_identity != target: raise ValueError('Wrist target identity mismatch')
        if not w.mask_valid: raise ValueError('mask_status=unavailable: segmentation unavailable')
        mask = np.asarray(w.mask)
        if mask.dtype != np.uint8 or mask.shape != w.rgb.shape[:2] or not np.isin(mask,[0,1]).all():
            raise ValueError('mask_status=invalid: segmentation shape/type/alignment inconsistent')
        return mask.copy()

class GraspBackend:
    supported_inputs = WRIST_INPUTS
    def __init__(self, config, folder):
        from vision_arm.data_generation.config import GraspConfig
        from vision_arm.data_generation.scene import GraspScene
        from vision_arm.data_generation.evaluator import GraspEvaluator
        self.raw_config = config
        c = dict(config['scene']); c['output_dir'] = str(folder.resolve())
        self.config = GraspConfig(**c)
        self.scene = GraspScene(self.config)
        if self.config.suspension.enabled:
            from vision_arm.data_generation.suspension_evaluator import SuspensionEvaluator
            self.evaluator=SuspensionEvaluator(self.config,self.scene)
        else:self.evaluator = GraspEvaluator(self.config)
        self.mask_provider = InstanceMaskProvider()
    def reset(self, folder):
        self.frame = self.scene.reset()
        controller = self.scene.sim.validate_openpi_controller()
        live = self.scene.sim._env.env.robots[0].part_controllers['right']
        if controller['reference_frame'] != 'base' or live._goal_update_mode != 'achieved':
            raise ValueError('Controller mismatch')
        np.save(folder/'initial-state.npy', self.scene.sim._env.sim.get_state().flatten())
        (folder/'model.xml').write_text(self.scene.sim._env.env.model.get_xml())
        self.evaluator.reset(self.scene.target)
        self.motion_log = None
        driver = getattr(self.scene.sim, 'motion_driver', None)
        if driver is not None:
            import json
            self.motion_log = (folder/'motion.jsonl').open('w')
            driver.record = lambda state: self.motion_log.write(json.dumps(state,allow_nan=False)+'\n')
            # Establish the original evaluator's baseline with a stationary carrier.
            # No policy or expert actions during this explicitly logged warmup.
            settled_positions=[]
            warmup_steps=0 if self.config.suspension.enabled else self.config.settle_steps
            for _ in range(warmup_steps):
                self.evaluate()
                self.step(np.array([0,0,0,0,0,0,-1.]))
                settled_positions.append(driver.get_state()['target_position'])
            velocity=driver.get_state()['target_velocity']
            if not self.config.suspension.enabled and (abs(velocity[2])>.005 or np.max(np.ptp(np.array(settled_positions[-5:]),axis=0))>.001):
                raise ValueError('Target did not settle on carrier before baseline')
            self.motion_log.flush()
            np.save(folder/'initial-state.npy', self.scene.sim._env.sim.get_state().flatten())
            (folder/'model.xml').write_text(self.scene.sim._env.sim.model.get_xml())
        from .runner import save_json
        if driver is not None: save_json(folder/'motion-path.json',driver.path_info)
        layout=getattr(self.scene.sim,'layout',None)
        if layout is not None:
            save_json(folder/'scene-layout.json',layout)
            (folder/'scene.bddl').write_text(self.scene.sim.bddl.read_text())
        return dict(motion_path=driver.path_info if driver is not None else None,target_identity=asdict(self.scene.target), controller=controller,
                    objects=sorted(self.scene.sim._env.env.objects_dict), evaluator=asdict(self.config))
    def _gripper_mask(self):
        env=self.scene.sim._env.env
        model=env.sim.model
        names=[]
        gripper=env.robots[0].gripper['right']
        for raw in ('hand_visual','finger1_visual','finger2_visual'):
            names.append(gripper.correct_naming(raw))
        ids=[model.geom_name2id(n) for n in names if n in model.names and n]
        if not ids:
            raise ValueError('Panda gripper visual geom IDs unavailable for gripper mask')
        raw=env.sim.render(camera_name='robot0_eye_in_hand',width=self.config.image_size,height=self.config.image_size,depth=False,segmentation=True)
        return np.isin(raw[::-1,:,1],ids).astype(np.uint8), ids, names

    def observe(self):
        f = self.frame
        mask = self.mask_provider.extract(f, self.config.target)
        observation_type = MotionObservation if self.raw_config['model']['adapter'] == 'direct_action_motion' else Observation
        env=self.scene.sim._env.env;controller=env.robots[0].part_controllers['right']
        cid=env.sim.model.camera_name2id('robot0_eye_in_hand')
        R_world_cam=np.asarray(env.sim.data.cam_xmat[cid]).reshape(3,3)
        R_world_base=np.asarray(controller.origin_ori).reshape(3,3)
        R_base_cam=R_world_base.T@R_world_cam
        gripper_mask, gripper_geom_ids, gripper_geom_names = self._gripper_mask()
        self.last_gripper_geometry=dict(geom_ids=gripper_geom_ids, names=gripper_geom_names, semantic='visible Panda hand and finger visual geoms; background=0; occluded pixels excluded')
        extra=({"eef_pos":f.proprioception["eef_pos"].copy(),"eef_quat":f.proprioception["eef_quat"].copy()} if self.raw_config["model"]["adapter"] == "direct_action_motion" else {})
        return observation_type(f.wrist.rgb.copy(), mask, np.concatenate([f.proprioception["joint_pos"],f.proprioception["gripper_qpos"]]).astype(np.float32), f.instruction, f.step_index, f.sim_time, gripper_mask, **extra), f.rgb
    def execution_context(self):
        env=self.scene.sim._env.env;controller=env.robots[0].part_controllers['right']
        cid=env.sim.model.camera_name2id('robot0_eye_in_hand')
        R_world_cam=np.asarray(env.sim.data.cam_xmat[cid]).reshape(3,3)
        R_world_base=np.asarray(controller.origin_ori).reshape(3,3)
        p_world_cam=np.asarray(env.sim.data.cam_xpos[cid])
        p_world_base=np.asarray(controller.origin_pos)
        return {'R_base_cam':(R_world_base.T@R_world_cam).copy(),
                't_base_cam':(R_world_base.T@(p_world_cam-p_world_base)).copy()}
    def independent_mask_audit(self):
        env=self.scene.sim._env.env
        body=env.sim.model.body_name2id(env.objects_dict[self.config.target].root_body)
        descendants=[]
        for b in range(env.sim.model.nbody):
            ancestor=b
            while ancestor>0 and ancestor!=body: ancestor=int(env.sim.model.body_parentid[ancestor])
            if ancestor==body: descendants.append(b)
        geoms=np.where(np.isin(env.sim.model.geom_bodyid,descendants))[0]
        raw=env.sim.render(camera_name='robot0_eye_in_hand',width=self.config.image_size,height=self.config.image_size,depth=False,segmentation=True)
        mask=np.isin(raw[::-1,:,1],geoms).astype(np.uint8)
        return dict(step=self.frame.step_index,body_id=body,geom_ids=geoms.tolist(),
                    equal=bool(np.array_equal(mask,self.frame.wrist.mask)),pixels=int(mask.sum()))
    def evaluate(self):
        from vision_arm.data_generation.experts.base import read_truth
        truth=read_truth(self.scene)
        result=self.evaluator.update(self.frame, truth)
        self.object_metrics={name:dict(lift_m=None if name not in self.evaluator.references else float(v['position'][2]-self.evaluator.references[name]),
            contact=bool(v['grasped']),hold_count=self.evaluator.hold_count if name==self.config.target else self.evaluator.wrong_counts.get(name,0)) for name,v in truth.objects.items()}
        return result
    def step(self, action):
        r = self.scene.step(action); self.frame = r.observation
        return r.done
    def motion_state(self):
        driver=getattr(self.scene.sim,'motion_driver',None)
        return None if driver is None else driver.get_state()
    def close(self):
        if getattr(self,'motion_log',None) is not None: self.motion_log.close()
        self.scene.close()

class MockBackend:
    supported_inputs = WRIST_INPUTS
    def __init__(self, config, folder): self.config=config; self.step_index=0
    def reset(self, folder):
        np.save(folder/'initial-state.npy', np.zeros(1))
        return dict(target_identity={'name':self.config['scene']['target']}, objects=['mock_a','mock_b'], controller=ACTION)
    def observe(self):
        s=self.step_index
        if s == self.config.get('mock_error_at', -1): raise RuntimeError('Injected observation error')
        rgb=np.zeros((64,64,3),np.uint8); rgb[16:40,20:44]=[80,190,50]
        mask=np.zeros((64,64),np.uint8)
        if s < self.config.get('mock_empty_at', 10000): mask[16:40,20:44]=1
        return Observation(rgb, mask, np.zeros(9,np.float32), 'Grasp the masked object and lift it above the table.',s,s/20), rgb
    def evaluate(self):
        return dict(custom_success=False,wrong_targets=[],target_dz=0.,target_contact=False,hold_count=0,slipped=False)
    def step(self, action): self.step_index+=1; return False
    def close(self): pass
