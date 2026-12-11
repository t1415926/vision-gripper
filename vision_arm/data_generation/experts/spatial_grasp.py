"""Four privileged grasp experts with common live-motion correction."""
import numpy as np
from scipy.spatial.transform import Rotation
from vision_arm.sim import validate_action
from .grasp_fsm import GraspFSM,ExpertFailure
from .geometry import select_geometry
from .base import check_identity
from ..spatial_geometry import grasp_frame

class SpatialGraspFSM(GraspFSM):
    version='spatial-multi-expert-v2'
    def __init__(self,config):
        if config.spatial is None: raise ValueError('Spatial config required')
        self.config=config;self.options=config.spatial
        self.profile=dict(name=config.target,asset=config.suspension.target_asset,size=config.suspension.target_size)
        self.geometry=select_geometry(self.profile);self.reset()
    def reset(self,target=None):
        super().reset(target);self.stage='approach';self.velocity=np.zeros(3)
        self.transport_start=None;self.capture_center=None;self.tracking_diagnostics={}
    def act(self,obs,truth):
        check_identity(self.target,obs,truth)
        if not obs.masks_valid:raise ExpertFailure('invalid_mask')
        if self.last_step is not None and obs.step_index!=self.last_step+1:raise ExpertFailure('nonconsecutive_observation')
        self.last_step=obs.step_index
        if obs.step_index>=self.config.max_steps:raise ExpertFailure('time_limit')
        if obs.step_index-self.entered>160:raise ExpertFailure(self.stage+'_timeout')
        p=obs.proprioception
        current=Rotation.from_quat(p['eef_quat']).as_matrix()@truth.control_rotation_offset
        center=p['eef_pos']+current@truth.center_offset
        self.velocity=.4*self.velocity+.6*np.asarray(truth.objects[self.target.name]['linear_velocity'])
        body=grasp_frame(self.options,self.geometry,truth.rotation)
        desired=body@truth.control_rotation_offset
        if self.stage in ('close','lift','hold') and self.desired_body is not None:
            desired=self.desired_body
        rot=Rotation.from_matrix(desired@current.T).as_rotvec()
        lookahead=.18 if self.options.family=='intercept' else .08
        predicted=truth.position+np.clip(self.velocity*lookahead,-.02,.02)
        goal=predicted.copy()
        if self.stage=='approach':goal-=body[:,2]*.10
        if self.stage in ('lift','hold'):
            elapsed=obs.sim_time-self.transport_start
            u=np.clip((elapsed-1.)/2.,0.,1.);smooth=u*u*(3-2*u)
            goal=self.capture_center+np.array([0.,0.,.06*smooth])
        err=goal-center
        aligned=np.linalg.norm(err)<.006 and np.linalg.norm(rot)<.07
        self.stable=self.stable+1 if aligned else 0
        if self.stage=='approach' and np.linalg.norm(err)<.025 and np.linalg.norm(rot)<.10:
            self._transition('descend',obs.step_index)
        elif self.stage=='descend' and self.stable>=2:
            self.desired_body=desired.copy();self._transition('close',obs.step_index)
        elif self.stage=='close':
            self.contact_streak=self.contact_streak+1 if truth.grasped else 0
            if self.contact_streak>=5:
                self.capture_center=center.copy();self.transport_start=obs.sim_time
                self._transition('lift',obs.step_index)
        elif self.stage=='lift' and obs.sim_time-self.transport_start>3.2:self._transition('hold',obs.step_index)
        if self.stage in ('lift','hold') and not truth.grasped and obs.sim_time-self.transport_start>.4:
            raise ExpertFailure('physical_grasp_lost')
        ff=self.velocity/self.config.control_hz if self.stage in ('approach','descend','close') else np.zeros(3)
        delta=truth.base_rotation.T@(.55*err+ff)/.05
        angular=truth.base_rotation.T@rot*.6/.5
        self.tracking_diagnostics=dict(family=self.options.family,actual_velocity=self.velocity.tolist(),
            intercept=goal.tolist(),approach_vector=body[:,2].tolist(),closing_axis=body[:,1].tolist(),
            position_error_m=float(np.linalg.norm(err)),rotation_error_rad=float(np.linalg.norm(rot)))
        return validate_action(np.r_[np.clip(delta,-.4,.4),np.clip(angular,-.3,.3),
                                   1. if self.stage in ('close','lift','hold') else -1.])
