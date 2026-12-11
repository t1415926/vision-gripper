"""Independent designated-object lift/contact proxy, not a force-closure test."""
from .experts.base import check_identity
import numpy as np

class GraspEvaluator:
    def __init__(self, config):
        self.config=config
        self.reset()

    def reset(self, target=None):
        self.target=target
        self.z_ref=None
        self.references={}
        self.reference_positions={}
        self.hold_count=0
        self.wrong_counts={}
        self.last_step=None
        self.ever_qualified=False

    def update(self, obs, truth):
        check_identity(self.target,obs,truth)
        if self.last_step is not None and obs.step_index != self.last_step+1:
            raise ValueError('Evaluator needs consecutive observations exactly once')
        self.last_step=obs.step_index
        if obs.step_index == self.config.settle_steps:
            self.z_ref=float(truth.position[2])
            self.references={n:float(v['position'][2]) for n,v in truth.objects.items()}
            self.reference_positions={n:np.asarray(v['position']).copy() for n,v in truth.objects.items()}
        dz=0. if self.z_ref is None else float(truth.position[2]-self.z_ref)
        qualified=self.z_ref is not None and dz >= self.config.lift_height_m and truth.grasped
        slipped=self.hold_count>0 and not qualified
        self.hold_count=self.hold_count+1 if qualified else 0
        self.ever_qualified |= qualified
        wrong=[]
        if self.z_ref is not None:
            for name,v in truth.objects.items():
                if name == self.target.name: continue
                lifted=v['position'][2]-self.references[name] >= self.config.lift_height_m
                self.wrong_counts[name]=self.wrong_counts.get(name,0)+1 if lifted and v['grasped'] else 0
                if self.wrong_counts[name]>=self.config.hold_steps:wrong.append(name)
        return dict(custom_success=self.hold_count>=self.config.hold_steps,
            benchmark_success=obs.benchmark_success, z_ref=self.z_ref, target_dz=dz,
            target_contact=truth.grasped, hold_count=self.hold_count,
            slipped=slipped, wrong_targets=wrong,
            distractor_displacement_m={n:float(np.linalg.norm(np.asarray(v['position'])-self.reference_positions[n])) for n,v in truth.objects.items() if n!=self.target.name and n in self.reference_positions},
            failure_reason='wrong_target' if wrong and self.hold_count<self.config.hold_steps else None)
