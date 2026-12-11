"""Per-frame wrist visibility policy independent from physical grasp success."""
from dataclasses import dataclass, asdict
import numpy as np

@dataclass(frozen=True)
class VisibilityPolicy:
    minimum_pixels: int = 32
    edge_margin_pixels: int = 2
    scope: str = 'entire_episode'
    def __post_init__(self):
        if type(self.minimum_pixels) is not int or self.minimum_pixels<1:raise ValueError('minimum_pixels must be positive')
        if type(self.edge_margin_pixels) is not int or self.edge_margin_pixels<0:raise ValueError('Invalid edge margin')
        if self.scope not in ('entire_episode','before_grasp'):raise ValueError('Unknown visibility scope')
    def to_dict(self):return asdict(self)

def measure(mask,valid,policy):
    mask=np.asarray(mask)
    well_formed=(mask.ndim==2 and mask.dtype==np.uint8 and np.isin(mask,[0,1]).all())
    if not well_formed:return dict(passed=False,pixels=0,edge_clearance_pixels=None,reason='invalid_mask')
    y,x=np.nonzero(mask)
    pixels=len(x);clearance=None
    if pixels:clearance=int(min(x.min(),y.min(),mask.shape[1]-1-x.max(),mask.shape[0]-1-y.max()))
    reason=('invalid_mask' if not valid else 'small_or_empty_mask' if pixels<policy.minimum_pixels else
            'mask_at_image_edge' if clearance<policy.edge_margin_pixels else None)
    return dict(passed=reason is None,pixels=pixels,edge_clearance_pixels=clearance,reason=reason)

class VisibilityAudit:
    def __init__(self,policy):
        self.policy=policy;self.rows=[];self.first_grasp=None
    def update(self,obs,grasped):
        if self.first_grasp is None and grasped:self.first_grasp=obs.step_index
        required=self.policy.scope=='entire_episode' or self.first_grasp is None
        wrist=obs.wrist
        m=measure(wrist.mask,wrist.mask_valid,self.policy) if wrist is not None else dict(passed=False,pixels=0,edge_clearance_pixels=None,reason='missing_wrist')
        row=dict(step=obs.step_index,sim_time=obs.sim_time,required=required,**m)
        self.rows.append(row);return row
    def report(self):
        required=[r for r in self.rows if r['required']]
        failed=[r for r in required if not r['passed']]
        return dict(policy=self.policy.to_dict(),passed=bool(required) and not failed,
            observation_count=len(self.rows),required_count=len(required),failed_count=len(failed),
            first_failure=failed[0] if failed else None,
            min_required_pixels=min((r['pixels'] for r in required),default=0),
            first_grasp_step=self.first_grasp,frames=self.rows)
