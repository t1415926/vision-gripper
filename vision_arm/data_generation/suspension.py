"""Serializable spatial suspension configuration and registered time profiles."""
from dataclasses import dataclass, asdict
import math
import numpy as np
from .motion import MotionProfile, MotionReference, LinearPingPongProfile, register_profile

SYNC_NOTICE = '同步三维悬浮目标测试，未模拟推理延迟期间的目标运动'

@dataclass(frozen=True)
class SuspensionConfig:
    enabled: bool = False
    target_asset: str = 'box'
    target_size: tuple | None = None
    target_rgba: tuple = (.85, .15, .1, 1.)
    background_style: str = 'original'
    start_at_approach: bool = False
    environment_type: str = 'suspended_target_grasp'
    motion_type: str = 'hover'
    reference_frame: str = 'robot_base'
    origin_position: tuple = (.55, -.08, .32)
    origin_orientation: tuple = (1., 0., 0., 0.)  # wxyz, base frame
    direction_xyz: tuple = (1., 0., 1.)
    half_range_m: float = .03
    ellipse_radii_m: tuple = (.03, .02)
    plane_normal: tuple = (0., 1., 0.)
    speed_mps: float = .01
    acceleration_mps2: float = .05
    start_delay_s: float = 1.
    seed: int = 42
    position_kp: float = 8.
    position_kd: float = 1.2
    orientation_kp: float = .04
    orientation_kd: float = .006
    max_tracking_force_n: float = 1.5
    max_gravity_force_n: float = 3.
    max_torque_nm: float = .06
    force_rate_nps: float = 10.
    torque_rate_nmps: float = .4
    contact_weight: float = .08
    contact_recovery_s: float = .05
    capture_confirm_s: float = .15
    release_hysteresis_s: float = .04
    fade_s: float = .05
    gravity_assistance: bool = False
    release_behavior: str = 'fall'
    workspace_lower: tuple = (.30, -.18, .22)
    workspace_upper: tuple = (.65, .18, .65)
    safety_margin_m: float = .015
    max_tracking_error_m: float = .18
    relative_speed_mps: float = .08
    relative_position_m: float = .012
    relative_angle_rad: float = .20
    evaluation_hold_s: float = .4
    transport_distance_m: float = .035
    assistance_force_tolerance_n: float = .002
    assistance_torque_tolerance_nm: float = .0002

    def __post_init__(self):
        for key in ('enabled', 'gravity_assistance', 'start_at_approach'):
            if type(getattr(self,key)) is not bool: raise ValueError(key+' must be boolean')
        if self.target_asset not in ('box','cylinder'): raise ValueError('Only audited suspension box/cylinder assets supported; native butter/cream_cheese not yet qualified')
        if self.environment_type != 'suspended_target_grasp' or self.reference_frame != 'robot_base':
            raise ValueError('Unsupported suspension environment or frame')
        if self.motion_type not in ('hover','linear_pingpong_3d','ellipse_3d'):
            raise ValueError('Unsupported suspension motion')
        if self.release_behavior not in ('fall','resume_hover'): raise ValueError('Unsupported release behavior')
        if type(self.seed) is not int or not 0 <= self.seed < 2**32: raise ValueError('Invalid seed')
        count=3 if self.target_asset=='box' else 2
        size=(.02,)*count if self.target_size is None else self.target_size
        if (not isinstance(size,(list,tuple)) or len(size)!=count
                or any(type(v) not in (int,float) or not math.isfinite(v) or not .015<=v<=.025 for v in size)):
            raise ValueError('Unsupported target_size; audited primitive half-extents only')
        object.__setattr__(self,'target_size',tuple(size))
        from .suspended_assets import BACKGROUNDS
        if self.background_style not in BACKGROUNDS:raise ValueError('Unknown suspended background_style')
        rgba=self.target_rgba
        if (not isinstance(rgba,(list,tuple)) or len(rgba)!=4
                or any(type(v) not in (int,float) or not math.isfinite(v) or not 0<=v<=1 for v in rgba)
                or rgba[3]!=1):raise ValueError('Require opaque finite target_rgba')
        object.__setattr__(self,'target_rgba',tuple(rgba))
        vectors={'origin_position':3,'origin_orientation':4,'direction_xyz':3,'ellipse_radii_m':2,
                 'plane_normal':3,'workspace_lower':3,'workspace_upper':3}
        for key,n in vectors.items():
            x=getattr(self,key)
            if not isinstance(x,(list,tuple)) or len(x)!=n or any(type(v) not in (int,float) or not math.isfinite(v) for v in x):
                raise ValueError('Invalid '+key)
            object.__setattr__(self,key,tuple(x))
        if not np.isclose(np.linalg.norm(self.origin_orientation),1.,atol=1e-6): raise ValueError('Quaternion must be unit wxyz')
        for key in ('direction_xyz','plane_normal'):
            if not 1e-8 < np.linalg.norm(getattr(self,key)) < 1e6: raise ValueError('Invalid '+key)
        if min(self.ellipse_radii_m)<=0 or max(self.ellipse_radii_m)>.10: raise ValueError('Invalid ellipse radii')
        for key,lo,hi in [('half_range_m',.001,.10),('speed_mps',0,.05),('acceleration_mps2',.001,.2),
            ('start_delay_s',0,60),('position_kp',.01,100),('position_kd',.01,10),
            ('orientation_kp',.001,1),('orientation_kd',.0001,.2),('max_tracking_force_n',.01,10),
            ('max_gravity_force_n',.01,10),('max_torque_nm',.001,.5),('force_rate_nps',.01,100),
            ('torque_rate_nmps',.001,10),('contact_weight',0,.3),('contact_recovery_s',.05,2),
            ('capture_confirm_s',.05,2),('release_hysteresis_s',.04,2),('fade_s',.05,2),
            ('safety_margin_m',.005,.05),('max_tracking_error_m',.03,.3),('relative_speed_mps',.005,.2),
            ('relative_position_m',.001,.03),('relative_angle_rad',.01,.5),('evaluation_hold_s',.1,3),
            ('transport_distance_m',.02,.08),('assistance_force_tolerance_n',.00001,.005),
            ('assistance_torque_tolerance_nm',.000001,.001)]:
            v=getattr(self,key)
            if type(v) not in (int,float) or not math.isfinite(v) or not lo<=v<=hi: raise ValueError('Invalid '+key)
        low=np.asarray(self.workspace_lower);high=np.asarray(self.workspace_upper)
        if np.any(low>=high) or np.any(low<(.25,-.3,.15)) or np.any(high>(.7,.3,.75)):
            raise ValueError('Workspace exceeds supported Panda region')
        if np.any(np.asarray(self.origin_position)<low) or np.any(np.asarray(self.origin_position)>high): raise ValueError('Origin outside workspace')

    @property
    def type(self): return self.motion_type
    @classmethod
    def parse(cls,value=None):
        if isinstance(value,cls): return value
        if value is None:return cls()
        if not isinstance(value,dict):raise ValueError('suspension must be object')
        try:return cls(**value)
        except TypeError as exc:raise ValueError('Invalid suspension fields') from exc
    def to_dict(self):return asdict(self)

class SpatialProfile(MotionProfile):
    @classmethod
    def validate(cls,config):return SuspensionConfig.parse(config)

class HoverProfile(SpatialProfile):
    def sample(self,sim_time):
        if not math.isfinite(sim_time) or sim_time<0:raise ValueError('Invalid simulation time')
        return MotionReference(self.origin.copy(),np.zeros(3),np.zeros(3),'hover',0.)
    def bounds(self):return self.origin.copy(),self.origin.copy()
    def preview_duration(self):return self.config.start_delay_s+5.

class Linear3DProfile(LinearPingPongProfile,SpatialProfile):
    @classmethod
    def validate(cls,config):return SuspensionConfig.parse(config)
    def reset(self,origin_pose,seed=None):
        MotionProfile.reset(self,origin_pose,seed)
        d=np.asarray(self.config.direction_xyz);self.axis=d/np.linalg.norm(d)

class Ellipse3DProfile(SpatialProfile):
    """Bounded angular parameterization: |v|<=rmax*w, |a|<=rmax*(w²+alpha).

    Half the acceleration budget is reserved for curvature. Starts at origin
    at rest; the ellipse center is offset by -r1*u, not the initial point.
    """
    def reset(self,origin_pose,seed=None):
        super().reset(origin_pose,seed)
        n=np.asarray(self.config.plane_normal);n=n/np.linalg.norm(n)
        basis=np.eye(3)[int(np.argmin(np.abs(n)))]
        self.u=basis-n*np.dot(basis,n);self.u/=np.linalg.norm(self.u)
        self.v=np.cross(n,self.u)
        self.r1,self.r2=self.config.ellipse_radii_m
        self.center=self.origin-self.r1*self.u
        self.radius=max(self.r1,self.r2)
        self.omega=min(self.config.speed_mps/self.radius,math.sqrt(self.config.acceleration_mps2/(2*self.radius)))
        self.alpha=self.config.acceleration_mps2/(2*self.radius)
    def sample(self,sim_time):
        if not math.isfinite(sim_time) or sim_time<0:raise ValueError('Invalid simulation time')
        t=max(0.,sim_time-self.config.start_delay_s);ramp=self.omega/self.alpha
        if t<ramp:theta=.5*self.alpha*t*t;w=self.alpha*t;alpha=self.alpha
        else:theta=self.omega*(t-.5*ramp);w=self.omega;alpha=0.
        if t==0 or self.omega==0:return MotionReference(self.origin.copy(),np.zeros(3),np.zeros(3),'delay',self.radius*self.omega)
        s=math.sin(theta);c=math.cos(theta)
        radial=self.r1*c*self.u+self.r2*s*self.v
        tangent=-self.r1*s*self.u+self.r2*c*self.v
        return MotionReference(self.center+radial,w*tangent,alpha*tangent-w*w*radial,'ellipse',self.radius*self.omega)
    def bounds(self):
        extent=np.sqrt((self.r1*self.u)**2+(self.r2*self.v)**2)
        return self.center-extent,self.center+extent
    def preview_duration(self):return self.config.start_delay_s+(2*math.pi/self.omega+self.omega/self.alpha if self.omega else 5.)

for _name,_cls in [('hover',HoverProfile),('linear_pingpong_3d',Linear3DProfile),('ellipse_3d',Ellipse3DProfile)]:
    register_profile(_name,_cls)

def make_suspension_profile(config):
    from .motion import PROFILES
    c=SuspensionConfig.parse(config)
    return PROFILES[c.motion_type](c)
