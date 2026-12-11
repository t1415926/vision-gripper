"""Collection v2 options. Robot and object poses are sampled from separate RNG streams."""
from dataclasses import dataclass, asdict
import numpy as np

FAMILIES=('tilted','side','geometry','intercept')

@dataclass(frozen=True)
class SpatialConfig:
    family: str
    robot_position: tuple
    robot_euler_deg: tuple
    robot_seed: int
    object_seed: int
    approach_angle_deg: float = 40.
    approach_azimuth_deg: float = 0.
    closing_axis: int = 1
    distractor_variant: str = 'cylinder_green'
    distractor_position: tuple = (.53,.12,.47)
    distractor_motion: str = 'hover'

    def __post_init__(self):
        if self.family not in FAMILIES: raise ValueError('Unknown spatial expert')
        for name in ('robot_position','robot_euler_deg','distractor_position'):
            v=np.asarray(getattr(self,name),float)
            if v.shape!=(3,) or not np.isfinite(v).all(): raise ValueError('Invalid '+name)
            object.__setattr__(self,name,tuple(v.tolist()))
        for name in ('robot_seed','object_seed'):
            v=getattr(self,name)
            if type(v) is not int or not 0<=v<2**32: raise ValueError('Invalid seed')
        if self.robot_seed==self.object_seed: raise ValueError('Independent RNG streams required')
        if self.closing_axis not in (0,1,2): raise ValueError('Invalid closing axis')
        if not np.isfinite(self.approach_angle_deg) or not 0<=self.approach_angle_deg<=95: raise ValueError('Invalid approach angle')
        if not np.isfinite(self.approach_azimuth_deg): raise ValueError('Invalid azimuth')
        from .suspended_assets import TARGETS
        if self.distractor_variant not in TARGETS: raise ValueError('Unknown distractor')
        if self.distractor_motion not in ('hover','linear_pingpong_3d','ellipse_3d'): raise ValueError('Invalid distractor motion')

    @classmethod
    def parse(cls,value):
        if value is None or isinstance(value,cls): return value
        if not isinstance(value,dict): raise ValueError('spatial must be an object')
        try:return cls(**value)
        except TypeError as exc:raise ValueError('Invalid spatial fields') from exc

    def to_dict(self):return asdict(self)
