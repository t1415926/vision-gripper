"""Minimal custom LIBERO task using an existing robosuite primitive.

Initial states: deterministic reset sampler, seed=1000+index (20 indices).
No physics intervention after reset. This is NOT an original benchmark task.
"""
from pathlib import Path
import numpy as np
from vision_arm.sim import LiberoSim, ROOT

class CubeSim(LiberoSim):
    def __init__(self, config, object_count=None):
        import os
        os.environ['LIBERO_CONFIG_PATH'] = str(ROOT / '.local/libero')
        from libero.libero.envs import OffScreenRenderEnv
        from libero.libero.envs.base_object import OBJECTS_DICT
        from robosuite.models.objects import BoxObject
        class GraspCube(BoxObject):
            def __init__(self, name):
                super().__init__(name=name, size=[.02]*3, density=500,
                    friction=[.8, .005, .0001], solref=[.02, 1],
                    solimp=[.9, .95, .001], rgba={'cube_1':[.85,.15,.1,1],'cube_2':[.1,.3,.85,1],'cube_3':[.9,.65,.1,1]}[name])
                self.category_name='grasp_cube'
                self.rotation=(0,0)
                self.rotation_axis='z'
                self.object_properties={'vis_site_names': {}}
        OBJECTS_DICT.setdefault('grasp_cube', GraspCube)
        self.layout = None
        if config.task_name != 'cube_tabletop':
            from .layouts import get_layout
            self.layout = get_layout(config.task_name)
            if object_count is not None and object_count != len(self.layout.get('spec', {}).get('objects', self.layout['targets'])):
                raise ValueError('object_count conflicts with registered layout')
            self.bddl = ROOT / self.layout['bddl']
            self.initial_seeds = self.layout['initial_seeds']
        else:
            object_count = 2 if object_count is None else object_count
            if object_count not in (1,2):raise ValueError('object_count must be 1 or 2')
            self.bddl = ROOT / f'configs/scenes/cube_{object_count}.bddl'
            self.initial_seeds = list(range(1000,1020))
        scene_options = {}
        if self.layout and 'spec' in self.layout:
            from robosuite.models.objects import CylinderObject
            spec = self.layout['spec']
            profiles = {o['name']: o for o in spec['objects']}
            def configured_primitive(name):
                profile = profiles[name]
                cls = BoxObject if profile['asset'] == 'box' else CylinderObject
                obj = cls(name=name, size=profile['size'], rgba=profile['rgba'], density=500,
                    friction=[.8,.005,.0001], solref=[.02,1], solimp=[.9,.95,.001])
                obj.category_name = 'configured_primitive'
                obj.rotation = tuple(profile.get('yaw_range_rad',(profile.get('yaw_rad',0),)*2))
                obj.rotation_axis = 'z'
                obj.object_properties = {'vis_site_names': {}}
                return obj
            OBJECTS_DICT['configured_primitive'] = configured_primitive
            # Wrap installed constructors only for this scene; native physics untouched.
            for asset in {o['asset'] for o in spec['objects']} - {'box','cylinder'}:
                original = OBJECTS_DICT[asset]
                original = getattr(original, '_native_constructor', original)
                def native(name, constructor=original):
                    obj=constructor(name=name)
                    profile=profiles[name]
                    if profile['role']=='target':
                        import json, hashlib
                        catalog=json.loads((ROOT/'configs/grasp-asset-catalog.json').read_text())
                        record=next(a for a in catalog['assets'] if a['asset']==profile['asset'])
                        for filename,digest in record['files_sha256'].items():
                            if hashlib.sha256(Path(filename).read_bytes()).hexdigest()!=digest:
                                raise ValueError('Native asset changed since geometry audit: '+filename)
                    if {'yaw_rad','yaw_range_rad'} & set(profile):
                        obj.rotation=tuple(profile.get('yaw_range_rad',(profile.get('yaw_rad',0),)*2))
                        obj.rotation_axis='z'
                    return obj
                native._native_constructor=original
                OBJECTS_DICT[asset]=native
            scene_options = {
                'hard_reset': False,
                'scene_xml': 'scenes/libero_tabletop_'+spec['table_style']+'_style.xml',
                'scene_properties': {'floor_style': spec['floor_style'], 'wall_style': spec['wall_style']}}
        self._env=OffScreenRenderEnv(bddl_file_name=str(self.bddl),
            camera_names=list(config.camera_names),camera_segmentations='instance',
            camera_heights=config.image_size,camera_widths=config.image_size,
            control_freq=config.control_hz,horizon=config.max_steps, **scene_options)
        if self.layout and 'spec' in self.layout:
            # Regions declare CENTER ranges. LIBERO defaults to subtracting object
            # radius, reversing narrow intervals for large native distractors.
            # Configure placement before reset; never reposition objects afterwards.
            for sampler in self._env.env.placement_initializer.samplers.values():
                sampler.ensure_object_boundary_in_range = False
                from .placement import configure_yaw_sampler
                configure_yaw_sampler(sampler, profiles)
        if config.suspension.enabled:
            if object_count != (2 if config.spatial is not None else 1): raise ValueError('Suspension object count mismatch')
            import xml.etree.ElementTree as ET
            # Remove actual table collision AND visuals before compiling the scene.
            for parent in env_parents(self._env.env.model.worldbody):
                for child in list(parent):
                    if child.tag == 'geom' and child.get('name', '').startswith('table_'):
                        parent.remove(child)
            from .suspended_assets import configure_model
            configure_model(self._env.env,config)
            self._env.env.hard_reset=False
            self._env.env.reset_from_xml_string(self._env.env.model.get_xml())
            # Soft XML reset updates geom IDs but does not rebuild sensor closures.
            # Rebind segmentation to the recompiled model before any observation.
            self._env.env._observables = self._env.env._setup_observables()
        self.spatial_config=config
        self.other_drivers=[]
        self.motion_driver = None
        if config.motion.enabled:
            from .motion_driver import install_carrier, RailMotionDriver
            install_carrier(self._env.env, config.target)
            self.motion_driver = RailMotionDriver(self._env.env, config)
        if config.suspension.enabled:
            from .suspension_driver import SuspensionDriver
            self.motion_driver=SuspensionDriver(self._env.env,config)
            if config.spatial is not None:
                from dataclasses import replace
                from types import SimpleNamespace
                from .suspended_assets import TARGETS
                c=replace(config.suspension,**TARGETS[config.spatial.distractor_variant],
                    origin_position=config.spatial.distractor_position,motion_type=config.spatial.distractor_motion,
                    half_range_m=.015,ellipse_radii_m=(.015,.012),speed_mps=.01)
                self.other_drivers=[SuspensionDriver(self._env.env,SimpleNamespace(
                    target='cube_2',suspension=c,spatial=config.spatial))]
        self.camera_segmentations='instance'
        self.camera_names=config.camera_names
        self.control_hz=config.control_hz
        self.generation=0
        self.step_index=0
        self._closed=False
        self._ready=False
        self._done=False
        self.instruction='Custom cube tabletop region predicate; not LIBERO benchmark'

    def reset(self, *, seed=0, initial_state=0):
        self._ensure_open()
        if type(initial_state) is not int or not 0 <= initial_state < len(self.initial_seeds):
            raise ValueError(f'Initial state must be in [0, {len(self.initial_seeds)})')
        self._ready=False
        if self.motion_driver is not None and hasattr(self.motion_driver,'active'):self.motion_driver.active=False
        for driver in self.other_drivers:driver.active=False
        self.generation+=1
        # State index fixes placement; config seed retained as episode provenance.
        rng_state=np.random.get_state()
        try:
            np.random.seed(self.initial_seeds[initial_state])
            self._env.seed(self.initial_seeds[initial_state])
            self._env.reset()
            if self.spatial_config.spatial is not None:
                from .spatial_geometry import initialize_robot
                self._env.env.spatial_initialization=initialize_robot(self._env.env,self.spatial_config)
        finally:
            np.random.set_state(rng_state)
        obs=self._synchronized_observation()
        if self.layout:
            positions=[]
            specs = self.layout.get('spec', {}).get('objects')
            names = [o['name'] for o in specs] if specs else self.layout['targets']
            if set(self._env.env.objects_dict)!=set(names):raise ValueError('Scene object set mismatch')
            for name in names:
                obj=self._env.env.objects_dict[name]
                bid=self._env.sim.model.body_name2id(obj.root_body)
                pos=self._env.sim.data.body_xpos[bid].copy()
                if not np.isfinite(pos).all() or not .90 < pos[2] < 1.20:raise ValueError('Invalid initial placement')
                if specs:
                    profile = next(o for o in specs if o['name']==name)
                    if np.max(np.abs(pos[:2]-profile['xy'])) > self.layout['spec']['jitter_xy_m']+.001:
                        raise ValueError('Object outside declared region')
                    if 'yaw_rad' in profile:
                        from scipy.spatial.transform import Rotation
                        expected=Rotation.from_euler('z',profile['yaw_rad']).as_matrix()
                        if not np.allclose(self._env.sim.data.body_xmat[bid].reshape(3,3),expected,atol=1e-6):
                            raise ValueError('Reset yaw differs from specification')
                    if 'yaw_range_rad' in profile:
                        rotation=self._env.sim.data.body_xmat[bid].reshape(3,3)
                        yaw=np.arctan2(rotation[1,0],rotation[0,0])
                        low,high=profile['yaw_range_rad']
                        if rotation[2,2]<1-1e-6 or not low-1e-6<=yaw<=high+1e-6:
                            raise ValueError('Reset yaw outside specification range')
                    if profile['asset'] in ('box','cylinder') and abs(pos[2]-(.91+profile['size'][-1]))>.003:
                        raise ValueError('Primitive height mismatch')
                elif abs(pos[2]-.93)>.003:raise ValueError('Invalid initial placement')
                positions.append(pos)
            for i,p in enumerate(positions):
                for q in positions[i+1:]:
                    if np.linalg.norm(p[:2]-q[:2])<self.layout['minimum_separation_m']:raise ValueError('Insufficient grasp clearance')
        if self.motion_driver is not None:
            for driver in self.other_drivers:driver.reset()
            self.motion_driver.reset()
            if self.spatial_config.spatial is not None:
                # All free bodies and robot have reached their independent reset
                # poses before checking contacts; target placement is never changed.
                m=self._env.sim.model;d=self._env.sim.data
                for i in range(d.ncon):
                    co=d.contact[i]
                    names=[m.geom_id2name(co.geom1) or '',m.geom_id2name(co.geom2) or '']
                    # Native Panda opposing pads have an existing small overlap;
                    # it is unrelated to robot/object reset clearance.
                    native_gripper_pair=all(n.startswith('gripper0_') for n in names)
                    if co.dist<-.0005 and not native_gripper_pair:
                        raise ValueError('Independent reset contains penetrating collision: '+str(names))
            obs=self._synchronized_observation()
        self.initial_state_vector=self._env.sim.get_state().flatten().copy()
        self.step_index=0
        self._done=False
        self._ready=True
        return obs


def env_parents(root):
    return list(root.iter())
