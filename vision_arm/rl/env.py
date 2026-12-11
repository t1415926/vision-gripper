"""Privileged physical environment. Only Observation goes to the policy."""
from dataclasses import asdict
from pathlib import Path
import json
import numpy as np
from .reward import Reward, RewardConfig

class PhysicalEnv:
    def __init__(self, scene, folder, reward_config=None, *, timeout_bootstrap=True, single_grasp=None):
        from vision_arm.validation.backends import GraspBackend
        if not scene['suspension']['enabled'] or scene['suspension']['gravity_assistance']:
            raise ValueError('Fully unassisted SuspensionEvaluator is required; tabletop lift proxy is insufficient')
        if scene['suspension']['start_at_approach'] or scene.get('spatial') is None:
            raise ValueError('Independent spatial robot/object reset required')
        from .single_grasp import SingleGrasp
        self.single_grasp=SingleGrasp(single_grasp)
        self.timeout_bootstrap=timeout_bootstrap
        self.folder=Path(folder);self.folder.mkdir(parents=True,exist_ok=False)
        self.backend=GraspBackend(dict(scene=scene,model=dict(adapter='vision_mask_flow')),self.folder)
        self.reward=Reward(reward_config or RewardConfig());self.episode=0;self.active=False
    def reset(self):
        if self.active: raise RuntimeError('Finish or explicitly cut the previous episode first')
        folder=self.folder/f'episode-{self.episode:05d}';folder.mkdir();self.episode+=1
        b=self.backend;identity=b.reset(folder);self.ev=b.evaluate();self.active=True
        self.single_grasp.reset()
        self.reward.reset(self.distance());self.steps=0;self.start=b.frame.sim_time
        self.log=(folder/'transitions.jsonl').open('x');self.sums={};self.masks=[];self.errors=[];self.collisions=0
        (folder/'single-grasp-contract.json').write_text(json.dumps(asdict(self.single_grasp.config),indent=2))
        (folder/'identity.json').write_text(json.dumps(identity,indent=2))
        o,_=b.observe();self.masks.append(bool(o.mask.any()))
        self.initial=dict(rgb=o.rgb.copy(),mask=o.mask.copy(),state=o.state.copy())
        return o
    def distance(self):
        """Current physical pose, audited geometry offset, finger-pad grasp point.

        Distance to the permitted central grasp segment along the object's long
        axis, excluding end caps by one jaw-pad half width. No distractor enters.
        Spatial grasp_frame selects the geometry-compatible closing/approach axes.
        """
        from vision_arm.data_generation.experts.base import read_truth
        from vision_arm.data_generation.experts.geometry import select_geometry
        from vision_arm.data_generation.spatial_geometry import grasp_frame
        b=self.backend;t=read_truth(b.scene);e=b.scene.sim._env.env;g=e.robots[0].gripper['right']
        ids=[e.sim.model.geom_name2id(g.important_geoms[k][-1]) for k in ('left_fingerpad','right_fingerpad')]
        center=e.sim.data.geom_xpos[ids].mean(axis=0)
        c=b.config.suspension;geom=select_geometry(dict(asset=c.target_asset,size=c.target_size))
        frame=grasp_frame(b.config.spatial,geom,t.rotation)
        point=t.position+t.rotation@np.array(geom.offset_m)
        # Region lies on the longitudinal material axis; side approach remains valid.
        axis=int(np.argmax(geom.dimensions_m));direction=t.rotation[:,axis]
        pad_half=max(float(e.sim.model.geom_size[i,0]) for i in ids)
        half=max(0.,geom.dimensions_m[axis]/2-pad_half)
        point+=direction*np.clip(np.dot(center-point,direction),-half,half)
        self.grasp_pose=dict(position=point.tolist(),rotation=frame.tolist())
        return float(np.linalg.norm(center-point))
    def step(self, action):
        if not self.active: raise RuntimeError('Step after terminal/truncated episode')
        b=self.backend;a=np.asarray(action,np.float32).copy()
        if getattr(b.scene.sim,'native_absolute_control',False):
            from vision_arm.sim import validate_absolute_action
            a=validate_absolute_action(a).astype(np.float32)
        elif a.shape!=(7,) or not np.isfinite(a).all() or (np.abs(a)>1).any(): raise ValueError('Action contract')
        # Exactly the existing closed-loop runner's execution convention.
        requested_action=a.copy()
        a[6]=self.single_grasp.execute(float(a[6]));previous=b.frame.sim_time;native_done=b.step(a);self.ev=b.evaluate();self.steps+=1
        ev=self.ev;evidence=ev['physical_contact'];reason=ev.get('failure_reason')
        if evidence['unsafe_collision']: reason='unsafe_collision'
        if ev['wrong_targets']: reason='wrong_target_grasp'
        grasp_failure=self.single_grasp.step(a[6],b.frame.sim_time-previous,
            bilateral=bool(ev['target_contact']),closed=bool(evidence['closed']))
        if reason is None and grasp_failure:reason=grasp_failure
        if reason is None and ev['custom_success']: reason='success'
        if reason is None and self.steps>=b.config.max_steps: reason='timeout'
        if reason is None and native_done: reason='environment_done'
        truncated=reason=='timeout' and self.timeout_bootstrap;terminated=reason is not None and not truncated
        distance=self.distance();motion=b.motion_state()
        self.errors.append(float(np.linalg.norm(np.array(motion['target_position'])-motion['reference_position'])))
        local=b.scene.sim.motion_driver.base_rotation.T@(np.array(motion['target_position'])-b.scene.sim.motion_driver.base_position)
        cfg=b.config.suspension;radius=b.scene.sim.motion_driver.path_info['target_collision_radius_m']
        clearance=float(np.min(np.r_[local-np.array(cfg.workspace_lower)-radius,np.array(cfg.workspace_upper)-local-radius]))
        boundary=max(0.,1-clearance/cfg.safety_margin_m)
        # Normal pad contact is not a collision cost/failure. Only evaluator unsafe flag.
        collision=float(evidence['unsafe_collision']);self.collisions+=int(collision)
        r,parts=self.reward.step(distance,b.frame.sim_time-previous,a,
            contact=bool(ev['target_contact']),stable=bool(ev['assistance_removed'] and ev['unassisted_hold_s']>=cfg.evaluation_hold_s),
            reason=reason,terminated=terminated,collision=collision,boundary=boundary,
            absolute_pose=getattr(b.scene.sim,'native_absolute_control',False))
        for k,v in parts.items(): self.sums[k]=self.sums.get(k,0.)+v
        o,_=b.observe();self.masks.append(bool(o.mask.any()))
        audit=bool(not ev['custom_success'] or (ev['acceptance_mode']=='fully_unassisted' and ev['assistance_removed']
             and evidence['bilateral'] and evidence['closed'] and not ev['wrong_targets']
             and ev['unassisted_hold_s']>=cfg.evaluation_hold_s and ev['transport_distance_m']>=cfg.transport_distance_m
             and np.linalg.norm(np.array(ev['actual_external_wrench'])[:3])<=cfg.assistance_force_tolerance_n
             and np.linalg.norm(np.array(ev['actual_external_wrench'])[3:])<=cfg.assistance_torque_tolerance_nm))
        record=dict(step=self.steps,sim_time=o.sim_time,action=a.tolist(),requested_action=requested_action.tolist(),gripper_lock_override=bool(a[6]!=np.sign(requested_action[6])),reward=r,parts=parts,distance_m=distance,
             single_grasp=self.single_grasp.snapshot(),grasp_pose=self.grasp_pose,evaluation=ev,mask_visible=self.masks[-1],tracking_error_m=self.errors[-1],
             terminated=terminated,truncated=truncated,reason=reason,physical_audit=audit)
        if getattr(b.scene.sim,'native_absolute_control',False):
            from scipy.spatial.transform import Rotation
            live=b.scene.sim._env.env.robots[0].part_controllers['right']
            pos_error=float(np.max(np.abs(live.goal_pos-a[:3])))
            rot_error=float(Rotation.from_matrix(live.goal_ori@Rotation.from_rotvec(a[3:6]).as_matrix().T).magnitude())
            if pos_error>1e-6 or rot_error>1e-6:raise RuntimeError('Native controller modified absolute pose goal')
            record.update(control_mode='native_absolute_world_osc',reward_action_units='absolute pose, smoothness not comparable to delta reward',policy_target_eef_body=getattr(self,'absolute_policy_target',None),
                native_goal_position_error_m=pos_error,native_goal_rotation_error_rad=rot_error)
        self.log.write(json.dumps(record,allow_nan=False)+'\n');self.log.flush()
        info=dict(record)
        if reason:
            self.active=False;self.log.close()
            summary=dict(reason=reason,success=reason=='success' and audit,physical_audit=audit,steps=self.steps,
                sim_seconds=o.sim_time-self.start,reward_parts=self.sums,full_mask_visible=all(self.masks),
                mask_visible_fraction=float(np.mean(self.masks)),tracking_error_m=float(np.mean(self.errors)),
                single_grasp=self.single_grasp.snapshot(),single_grasp_contract=asdict(self.single_grasp.config),
                collisions=self.collisions,family=b.config.spatial.family)
            (self.log_path/'result.json').write_text(json.dumps(summary,indent=2));info['episode']=summary
        return o,r,terminated,truncated,info
    @property
    def log_path(self): return self.folder/f'episode-{self.episode-1:05d}'
    def cut(self):
        """Administrative rollout cut, never an MDP terminal; caller must bootstrap."""
        if self.active:
            self.log.close();self.active=False
            (self.log_path/'administrative-cut.json').write_text(json.dumps(dict(steps=self.steps,reward_parts=self.sums,
                terminated=False,truncated=True,bootstrap_required=True,success=False)))
    def close(self):
        self.cut();self.backend.close()
