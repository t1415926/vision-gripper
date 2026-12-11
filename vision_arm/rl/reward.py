"""Versioned SI-scale rewards; one call per applied control step."""
from dataclasses import dataclass, asdict
import numpy as np

@dataclass(frozen=True)
class RewardConfig:
    version: str = 'physical-residual-ppo-v1'
    gamma: float = .99
    d_max: float = .5
    d_scale: float = .1
    w_progress: float = 1.
    reference_control_period: float = .05
    c_time: float = .02
    contact: float = .5
    stable: float = 2.
    success: float = 20.
    wrong_target: float = -10.
    out_of_bounds: float = -10.
    unsafe: float = -20.
    timeout: float = -2.
    grasp_failure: float = -10.
    other_failure: float = -5.
    c_collision: float = .01
    c_boundary: float = .01
    c_smoothness: float = .005
    action_scale: float = 2.

    def __post_init__(self):
        for k, v in asdict(self).items():
            if k != 'version' and not np.isfinite(v): raise ValueError(k)
        if not 0 < self.gamma <= 1: raise ValueError('gamma')
        if min(self.d_max,self.d_scale,self.reference_control_period,self.action_scale)<=0: raise ValueError('scales')
        if min(self.w_progress,self.c_time,self.contact,self.stable,self.success,self.c_collision,self.c_boundary,self.c_smoothness)<0: raise ValueError('cost/reward signs')
        if max(self.wrong_target,self.out_of_bounds,self.unsafe,self.timeout,self.grasp_failure,self.other_failure)>0: raise ValueError('failure signs')

class Reward:
    def __init__(self, config): self.c=config
    def potential(self,distance):
        if not np.isfinite(distance) or distance<0: raise ValueError('distance')
        return -float(np.clip(distance,0,self.c.d_max))/self.c.d_scale
    def reset(self,distance):
        self.phi=self.potential(distance);self.seen=set();self.previous=None;self.ended=False
    def step(self, distance, dt, action, *, contact=False, stable=False, reason=None,
             terminated=False, collision=0., boundary=0., absolute_pose=False):
        if self.ended: raise RuntimeError('Reward after episode end; reset required')
        a=np.asarray(action,float)
        if absolute_pose:
            from vision_arm.sim import validate_absolute_action
            a=validate_absolute_action(a)
        elif a.shape!=(7,) or not np.isfinite(a).all() or np.max(np.abs(a))>1: raise ValueError('action')
        if not np.isfinite(dt) or dt<=0: raise ValueError('dt')
        c=self.c
        # Absorbing terminal state has Phi=0. A time-limit truncation retains Phi.
        next_phi=0. if terminated else self.potential(distance)
        parts=dict(progress=c.w_progress*(c.gamma*next_phi-self.phi),time=-c.c_time*dt/c.reference_control_period,
                   contact=0.,stable=0.,success=0.,failure=0.,
                   collision=-c.c_collision*float(np.clip(collision,0,1)),
                   boundary=-c.c_boundary*float(np.clip(boundary,0,1)),
                   smoothness=0. if self.previous is None else -c.c_smoothness*float(np.mean(((a-self.previous)/c.action_scale)**2)))
        for event,active in [('contact',contact),('stable',stable),('success',reason=='success')]:
            if active and event not in self.seen:
                parts[event]=getattr(c,event);self.seen.add(event)
        if reason and reason!='success':
            if reason in ('wrong_target','wrong_target_grasp'): cost=c.wrong_target
            elif 'out_of_bounds' in reason: cost=c.out_of_bounds
            elif 'unsafe' in reason or 'collision' in reason: cost=c.unsafe
            elif reason=='timeout': cost=c.timeout
            elif reason.startswith('single_grasp_'): cost=c.grasp_failure
            else: cost=c.other_failure
            parts['failure']=cost
        if not np.isfinite(list(parts.values())).all(): raise FloatingPointError(parts)
        self.phi=next_phi;self.previous=a.copy();self.ended=reason is not None
        return float(sum(parts.values())),parts
