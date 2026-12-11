"""Closed-loop vertical grasp for declared axis-aligned small boxes and upright cylinders."""
import numpy as np
from scipy.spatial.transform import Rotation
from vision_arm.sim import validate_action
from vision_arm.datasets.schema import ExpertPhase
from .base import check_identity
from .geometry import select_geometry, profile_for_config, grasp_pose, UnsupportedTarget

PHASES={'settle':ExpertPhase.SETTLE,'approach':ExpertPhase.APPROACH,
    'align':ExpertPhase.APPROACH,'descend':ExpertPhase.DESCEND,
    'close':ExpertPhase.CLOSE,'lift':ExpertPhase.LIFT,'hold':ExpertPhase.HOLD}
LIMITS={'settle':40,'approach':100,'align':60,'descend':100,'close':50,'lift':100,'hold':60}

class ExpertFailure(RuntimeError):pass

class GraspFSM:
    version='geometry-fsm-v4'
    def __init__(self, config):
        if config.suite != "custom_cube":
            raise ValueError("This expert supports only the declared cube scene")
        self.config=config
        self.profile=profile_for_config(config)
        self.geometry=select_geometry(self.profile)
        self.reset()

    def reset(self, target=None):
        if target is not None and target.name != self.profile['name']:
            raise UnsupportedTarget('target_identity_mismatch')
        self.target=target
        self.desired_body=None
        self.stage='settle'
        self.entered=0
        self.stable=0
        self.last_step=None
        self.lift_goal=None
        self.close_goal=None
        self.last_error=None
        self.contact_streak=0

    @property
    def phase(self):return PHASES[self.stage]

    def _transition(self, stage, step):
        self.stage=stage
        self.entered=step
        self.stable=0

    def act(self, obs, truth):
        check_identity(self.target,obs,truth)
        if not obs.mask_valid:raise ExpertFailure('invalid_mask')
        if self.last_step is not None and obs.step_index != self.last_step+1:
            raise ExpertFailure('nonconsecutive_observation')
        self.last_step=obs.step_index
        if obs.step_index>=self.config.max_steps:raise ExpertFailure('time_limit')
        if obs.step_index-self.entered >= LIMITS[self.stage]:raise ExpertFailure(self.stage+'_timeout')
        p=obs.proprioception
        if not all(np.isfinite(v).all() for v in p.values()):raise ExpertFailure('nonfinite_state')
        current=Rotation.from_quat(p['eef_quat']).as_matrix() @ truth.control_rotation_offset
        try:
            grasp_point, desired_body=grasp_pose(self.geometry,truth.position,
                truth.rotation if self.stage not in ('close','lift','hold') else np.eye(3))
        except UnsupportedTarget as exc:
            raise ExpertFailure('expert_unsupported:'+str(exc)) from exc
        if self.stage in ('close','lift','hold') and self.desired_body is not None:
            desired_body=self.desired_body
        desired=desired_body @ truth.control_rotation_offset
        rot=Rotation.from_matrix(desired @ current.T).as_rotvec()
        center=p['eef_pos']+current @ truth.center_offset
        if self.stage=='settle':
            if obs.step_index < self.config.settle_steps:
                return validate_action([0,0,0,0,0,0,-1])
            # Baseline is captured at the exact configured settle sample.
            if np.linalg.norm(p['joint_vel'])>.15:raise ExpertFailure('unstable_after_settle')
            self._transition('approach',obs.step_index)
        goal=grasp_point.copy()
        if self.stage in ('approach','align'):goal[2]+=self.geometry.approach_m
        if self.stage=='close':goal=self.close_goal
        if self.stage in ('lift','hold'):goal=self.lift_goal
        err=goal-center
        aligned=np.linalg.norm(err)<.005 and np.linalg.norm(rot)<.035
        self.stable=self.stable+1 if aligned else 0
        if self.stage=='approach' and np.linalg.norm(err)<.012:
            self._transition('align',obs.step_index)
        elif self.stage=='align' and self.stable>=3:
            self._transition('descend',obs.step_index)
        elif self.stage=='descend' and self.stable>=3:
            self.close_goal=grasp_point.copy()
            self._transition('close',obs.step_index)
        elif self.stage=='close':
            self.contact_streak=self.contact_streak+1 if truth.grasped else 0
            if self.contact_streak>=3 and obs.step_index-self.entered>=10:
                self.lift_goal=center.copy();self.lift_goal[2]+=self.geometry.lift_m
                self._transition('lift',obs.step_index)
        elif self.stage=='lift' and np.linalg.norm(err)<.012 and truth.grasped:
            self._transition('hold',obs.step_index)
        # Recompute destination on the transition frame (phase labels action_t).
        goal=grasp_point.copy()
        if self.stage in ('approach','align'):goal[2]+=self.geometry.approach_m
        elif self.stage=='close':goal=self.close_goal
        elif self.stage in ('lift','hold'):goal=self.lift_goal
        err=goal-center
        self.last_error={'position_m':float(np.linalg.norm(err)), 'rotation_rad':float(np.linalg.norm(rot))}
        # Achieved-goal delta: proportional gain .65 with per-axis normalized caps.
        delta=truth.base_rotation.T @ err*.65/.05
        angular=truth.base_rotation.T @ rot*.65/.5
        action=np.r_[np.clip(delta,-.35,.35),np.clip(angular,-.25,.25),
            1. if self.stage in ('close','lift','hold') else -1.]
        return validate_action(action)
