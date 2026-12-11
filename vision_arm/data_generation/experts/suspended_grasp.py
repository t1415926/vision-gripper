"""Privileged 3D closed-loop intercept expert, no driver or evaluator access."""
from dataclasses import replace
import numpy as np
from scipy.spatial.transform import Rotation
from vision_arm.sim import validate_action
from .grasp_fsm import GraspFSM, ExpertFailure
from .geometry import select_geometry, grasp_pose, UnsupportedTarget
from .base import check_identity

class SuspendedGraspFSM(GraspFSM):
    version='suspended-geometry-fsm-v1'
    def __init__(self,config):
        if not config.suspension.enabled:raise ValueError('Spatial expert requires suspension')
        self.config=config
        asset=config.suspension.target_asset
        self.profile={'name':config.target,'asset':asset,'size':config.suspension.target_size}
        self.geometry=replace(select_geometry(self.profile),approach_m=.09,lift_m=.06)
        self.reset()
    def reset(self,target=None):
        super().reset(target);self.velocity=np.zeros(3);self.transport_start=None;self.capture_center=None
        self.tracking_diagnostics={};self.previous=None
    def act(self,obs,truth):
        check_identity(self.target,obs,truth)
        if not obs.masks_valid:raise ExpertFailure('invalid_mask')
        if self.last_step is not None and obs.step_index!=self.last_step+1:raise ExpertFailure('nonconsecutive_observation')
        self.last_step=obs.step_index
        if obs.step_index>=self.config.max_steps:raise ExpertFailure('time_limit')
        p=obs.proprioception
        self.velocity=.5*self.velocity+.5*np.asarray(truth.objects[self.target.name]['linear_velocity'])
        current=Rotation.from_quat(p['eef_quat']).as_matrix()@truth.control_rotation_offset
        center=p['eef_pos']+current@truth.center_offset
        try:point,body=grasp_pose(self.geometry,truth.position,truth.rotation)
        except UnsupportedTarget as exc:raise ExpertFailure('expert_unsupported:'+str(exc)) from exc
        desired=body@truth.control_rotation_offset
        if self.desired_body is not None and self.stage in ('lift','hold'):desired=self.desired_body
        rot=Rotation.from_matrix(desired@current.T).as_rotvec()
        if self.stage=='settle':
            if obs.step_index<self.config.settle_steps:return validate_action([0,0,0,0,0,0,-1])
            self._transition('approach',obs.step_index)
        prediction=.12 if self.stage in ('approach','align','descend') else .04
        goal=point+np.clip(self.velocity*prediction,-.012,.012)
        if self.stage in ('approach','align'):goal[2]+=self.geometry.approach_m
        if self.stage in ('lift','hold'):
            elapsed=max(0.,obs.sim_time-self.transport_start)
            # Wait for physical assistance fade and independent unassisted baseline.
            u=np.clip((elapsed-1.)/2.,0.,1.);smooth=u*u*(3-2*u)
            goal=self.capture_center+np.array([0.,0.,.06*smooth])
        err=goal-center
        aligned=np.linalg.norm(err)<.006 and np.linalg.norm(rot)<.06
        self.stable=self.stable+1 if aligned else 0
        if self.stage=='approach' and np.linalg.norm(err)<.014:self._transition('align',obs.step_index)
        elif self.stage=='align' and self.stable>=3:self._transition('descend',obs.step_index)
        elif self.stage=='descend' and self.stable>=2:self._transition('close',obs.step_index)
        elif self.stage=='close':
            self.contact_streak=self.contact_streak+1 if truth.grasped else 0
            if self.contact_streak>=5:
                self.transport_start=obs.sim_time;self.capture_center=center.copy();self.desired_body=desired.copy()
                self._transition('lift',obs.step_index)
        elif self.stage=='lift' and obs.sim_time-self.transport_start>3.2:self._transition('hold',obs.step_index)
        if self.stage in ('lift','hold') and not truth.grasped and obs.sim_time-self.transport_start>.4:raise ExpertFailure('physical_grasp_lost')
        feedforward=self.velocity/self.config.control_hz if self.stage in ('approach','align','descend','close') else np.zeros(3)
        delta=truth.base_rotation.T@(.55*err+feedforward)/.05
        angular=truth.base_rotation.T@rot*.6/.5
        self.tracking_diagnostics=dict(actual_velocity=self.velocity.tolist(),intercept=goal.tolist(),stage=self.stage,
            position_error_m=float(np.linalg.norm(err)),transport_elapsed_s=None if self.transport_start is None else obs.sim_time-self.transport_start)
        return validate_action(np.r_[np.clip(delta,-.4,.4),np.clip(angular,-.25,.25),1. if self.stage in ('close','lift','hold') else -1.])
