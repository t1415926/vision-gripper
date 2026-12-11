"""Privileged moving-object demonstrations; no motion/reference access or policy changes."""
import numpy as np
from scipy.spatial.transform import Rotation
from vision_arm.sim import validate_action
from .grasp_fsm import GraspFSM, ExpertFailure, PHASES
from .geometry import grasp_pose, UnsupportedTarget
from .base import check_identity

class DynamicGraspFSM(GraspFSM):
    version='dynamic-geometry-fsm-v1'
    def __init__(self,config):
        if not config.motion.enabled or config.motion.type=='static' or config.motion.speed_mps<=0:
            raise ValueError('Dynamic expert requires enabled nonzero moving target')
        super().__init__(config)
        from dataclasses import replace
        self.geometry=replace(self.geometry,approach_m=.09)
    def reset(self,target=None):
        super().reset(target)
        self.previous_position=None;self.previous_time=None;self.velocity=np.zeros(3)
        self.initial_position=None;self.moved=False;self.retries=0
        self.tracking_diagnostics={}
    def act(self,obs,truth):
        check_identity(self.target,obs,truth)
        if not obs.masks_valid:raise ExpertFailure('invalid_mask')
        if self.last_step is not None and obs.step_index!=self.last_step+1:raise ExpertFailure('nonconsecutive_observation')
        self.last_step=obs.step_index
        if obs.step_index>=self.config.max_steps:raise ExpertFailure('time_limit')
        p=obs.proprioception
        if not all(np.isfinite(v).all() for v in p.values()):raise ExpertFailure('nonfinite_state')
        pos=np.asarray(truth.position,float)
        if not np.isfinite(pos).all():raise ExpertFailure('nonfinite_target')
        if self.initial_position is None:self.initial_position=pos.copy()
        if self.previous_time is not None:
            dt=obs.sim_time-self.previous_time
            if not np.isfinite(dt) or dt<=0:raise ExpertFailure('nonincreasing_sim_time')
            measured=(pos-self.previous_position)/dt
            # Suppress contact jitter, bound privileged estimate; no trajectory oracle.
            self.velocity=.5*self.velocity+.5*np.clip(measured,-.10,.10)
        self.previous_position=pos.copy();self.previous_time=obs.sim_time
        displacement=float(np.linalg.norm(pos[:2]-self.initial_position[:2]))
        earliest=self.config.settle_steps/self.config.control_hz+self.config.motion.start_delay_s+.6
        self.moved|=displacement>=.003 and obs.sim_time>=earliest
        if self.stage=='settle':
            if not self.moved:return validate_action([0,0,0,0,0,0,-1])
            if np.linalg.norm(p['joint_vel'])>.15:raise ExpertFailure('unstable_after_settle')
            self._transition('approach',obs.step_index)
        limits={'approach':180,'align':100,'descend':140,'close':60,'lift':100,'hold':80}
        if obs.step_index-self.entered>=limits[self.stage]:raise ExpertFailure(self.stage+'_timeout')
        current=Rotation.from_quat(p['eef_quat']).as_matrix()@truth.control_rotation_offset
        center=p['eef_pos']+current@truth.center_offset
        try:point,body=grasp_pose(self.geometry,pos,truth.rotation if self.stage not in ('lift','hold') else np.eye(3))
        except UnsupportedTarget as exc:raise ExpertFailure('expert_unsupported:'+str(exc)) from exc
        if self.stage in ('lift','hold') and self.desired_body is not None:body=self.desired_body
        desired=body@truth.control_rotation_offset
        rot=Rotation.from_matrix(desired@current.T).as_rotvec()
        def destination():
            goal=point.copy()
            if self.stage in ('approach','align'):goal[2]+=self.geometry.approach_m
            if self.stage in ('lift','hold'):goal=self.lift_goal.copy()
            return goal
        err=destination()-center
        aligned=np.linalg.norm(err[:2])<.008 and abs(err[2])<.006 and np.linalg.norm(rot)<.05
        self.stable=self.stable+1 if aligned else 0
        if self.stage=='approach' and np.linalg.norm(err)<.015:self._transition('align',obs.step_index)
        elif self.stage=='align' and self.stable>=3:self._transition('descend',obs.step_index)
        elif self.stage=='descend' and self.stable>=2:
            self.contact_streak=0;self._transition('close',obs.step_index)
        elif self.stage=='close':
            self.contact_streak=self.contact_streak+1 if truth.grasped else 0
            if self.contact_streak>=3 and obs.step_index-self.entered>=10:
                self.desired_body=body.copy();self.lift_goal=center.copy();self.lift_goal[2]+=self.geometry.lift_m
                self._transition('lift',obs.step_index)
        elif self.stage=='lift' and np.linalg.norm(err)<.012 and truth.grasped:self._transition('hold',obs.step_index)
        if self.stage in ('lift','hold') and not truth.grasped and obs.step_index-self.entered>5:
            if self.retries>=2:raise ExpertFailure('dynamic_grasp_slipped')
            self.retries+=1;self.lift_goal=None;self.desired_body=None;self._transition('approach',obs.step_index)
        goal=destination();err=goal-center
        feedforward=np.zeros(3)
        if self.stage in ('approach','align','descend','close'):
            feedforward[:2]=self.velocity[:2]*.15
        delta=truth.base_rotation.T@(.65*err+feedforward)/.05
        angular=truth.base_rotation.T@rot*.65/.5
        self.last_error={'position_m':float(np.linalg.norm(err)),'rotation_rad':float(np.linalg.norm(rot))}
        self.tracking_diagnostics=dict(velocity_estimate=self.velocity.tolist(),goal=goal.tolist(),target_displacement_m=displacement,
            motion_observed=self.moved,retries=self.retries,feedforward_m=feedforward.tolist())
        # Catch up above the object before it leaves the reachable grasp region.
        cap=.6 if self.stage=='approach' else .35
        return validate_action(np.r_[np.clip(delta,-cap,cap),np.clip(angular,-.25,.25),1. if self.stage in ('close','lift','hold') else -1.])
