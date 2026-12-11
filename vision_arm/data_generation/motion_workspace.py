"""Conservative swept-volume planning, independent of MuJoCo and inference."""
from dataclasses import dataclass
import numpy as np
from .motion import make_profile

@dataclass
class MotionWorkspace:
    lower: np.ndarray
    upper: np.ndarray
    obstacles: list  # (label, lower XYZ, upper XYZ)
    extent_below: np.ndarray
    extent_above: np.ndarray

    def validate(self, profile):
        lo,hi=profile.bounds()
        if np.any(lo[:2]-self.extent_below[:2]<self.lower[:2]) or np.any(hi[:2]+self.extent_above[:2]>self.upper[:2]):
            raise ValueError('Motion path exceeds tabletop operating area')
        boxes=profile.sweep_boxes()
        for label,ob_lo,ob_hi in self.obstacles:
            for lo,hi in boxes:
                if np.all(hi+self.extent_above>=ob_lo) and np.all(lo-self.extent_below<=ob_hi):
                    raise ValueError('Motion path intersects '+label)

    def plan(self, config, origin):
        failures={}
        for candidate in make_profile(config).candidate_configs():
            profile=make_profile(candidate);profile.reset(origin,config.seed)
            try:self.validate(profile)
            except ValueError as e:
                failures[str(e)]=failures.get(str(e),0)+1
                continue
            return profile
        detail='; '.join(f'{reason} ({count} candidates)' for reason,count in failures.items())
        raise ValueError('No safe path for requested motion; no local/static fallback. '+detail)
