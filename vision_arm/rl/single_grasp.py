"""Episode-local one-shot grasp contract, using physical evidence internally only."""
from dataclasses import dataclass,asdict
import math

@dataclass(frozen=True)
class SingleGraspConfig:
    version: str = 'single-grasp-v1'
    enabled: bool = True
    lock_after_close: bool = False
    close_timeout_s: float = 1.0
    contact_confirm_s: float = 0.1
    loss_tolerance_s: float = 0.15
    def __post_init__(self):
        if self.version not in ('single-grasp-v1','single-grasp-lock-v2'):raise ValueError('Unknown single grasp version')
        if self.lock_after_close != (self.version=='single-grasp-lock-v2'):raise ValueError('Grasp version/lock mismatch')
        for v in (self.close_timeout_s,self.contact_confirm_s,self.loss_tolerance_s):
            if not math.isfinite(v) or v<=0:raise ValueError('Positive finite grasp durations required')
        if self.contact_confirm_s>self.close_timeout_s:raise ValueError('Contact confirmation exceeds closure window')

def contract(cfg=None):return asdict(SingleGraspConfig(**(cfg or {})))

class SingleGrasp:
    def __init__(self,config=None):self.config=SingleGraspConfig(**(config or {}));self.reset()
    def reset(self):
        self.attempted=False;self.acquired=False;self.elapsed=0.;self.contact_s=0.;self.loss_s=0.;self.failure=None;self.closure_locked=False
    def execute(self,command):
        """Filter before physics; locked close cannot be cancelled this episode."""
        if not math.isfinite(command):raise ValueError("Invalid gripper command")
        if self.config.enabled and self.config.lock_after_close:
            if command>0:self.closure_locked=True
            if self.closure_locked:return 1.
        return float((command>0)-(command<0))
    def step(self,command,dt,*,bilateral,closed):
        if not math.isfinite(dt) or dt<=0:raise ValueError('Invalid control duration')
        if self.failure or not self.config.enabled:return self.failure
        if not self.attempted:
            if command<=0:return None
            self.attempted=True
        self.elapsed+=dt
        if command<0:self.failure='single_grasp_reopened'
        elif not self.acquired:
            self.contact_s=self.contact_s+dt if bilateral and closed else 0.
            if self.contact_s+1e-9>=self.config.contact_confirm_s:self.acquired=True
            elif self.elapsed+1e-9>=self.config.close_timeout_s:self.failure='single_grasp_missed'
        else:
            self.loss_s=0. if bilateral and closed else self.loss_s+dt
            if self.loss_s+1e-9>=self.config.loss_tolerance_s:self.failure='single_grasp_lost'
        return self.failure
    def snapshot(self):return dict(version=self.config.version,attempted=self.attempted,acquired=self.acquired,
        elapsed_s=self.elapsed,contact_s=self.contact_s,loss_s=self.loss_s,failure=self.failure,closure_locked=self.closure_locked)
