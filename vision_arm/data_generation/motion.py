"""Simulation-time profiles. No simulator, camera or policy dependencies."""
from dataclasses import dataclass, asdict
import math
import numpy as np

SYNC_NOTICE = '同步动态目标测试，未模拟推理延迟期间的目标运动'

@dataclass(frozen=True)
class MotionConfig:
    enabled: bool = False
    type: str = 'static'
    direction_xy: tuple = (1., 0.)
    half_range_m: float = .03
    speed_mps: float = .01
    start_delay_s: float = 1.
    acceleration_mps2: float = .05
    seed: int = 42
    loop_radius_m: float = .15

    def __post_init__(self):
        if type(self.enabled) is not bool: raise ValueError('motion.enabled must be boolean')
        if not isinstance(self.type,str) or self.type not in ('static','linear_pingpong','global_loop'): raise ValueError('Unsupported motion type: '+str(self.type))
        for key,lo,hi in [('half_range_m',0,.06),('speed_mps',0,.05),('start_delay_s',0,60),('acceleration_mps2',0,.2),('loop_radius_m',.10,.22)]:
            v=getattr(self,key)
            if type(v) not in (int,float) or not math.isfinite(v) or not lo<=v<=hi:
                raise ValueError(f'motion.{key} must be finite in [{lo}, {hi}]')
        if self.half_range_m<=0 or self.acceleration_mps2<=0: raise ValueError('motion range and acceleration must be positive')
        d=self.direction_xy
        if not isinstance(d,(list,tuple)) or len(d)!=2 or any(type(v) not in (int,float) or not math.isfinite(v) for v in d) or not math.isfinite(math.hypot(*d)) or math.hypot(*d)<1e-12:
            raise ValueError('motion.direction_xy must be a finite nonzero XY vector')
        object.__setattr__(self,'direction_xy',tuple(d))
        if type(self.seed) is not int or not 0<=self.seed<2**32: raise ValueError('Invalid motion.seed')

    @classmethod
    def parse(cls, value=None):
        if isinstance(value,cls): return value
        if value is None: return cls()
        if not isinstance(value,dict): raise ValueError('motion must be an object')
        try: return cls(**value)
        except TypeError as e: raise ValueError('Invalid motion fields') from e

    def to_dict(self): return asdict(self)

@dataclass(frozen=True)
class MotionReference:
    position: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray
    phase: str
    peak_speed_mps: float

class MotionProfile:
    @classmethod
    def validate(cls, config): return MotionConfig.parse(config)
    def __init__(self, config): self.config=self.validate(config)
    def reset(self, origin_pose, seed=None):
        self.origin=np.asarray(origin_pose,dtype=float).copy()
        if self.origin.shape!=(3,) or not np.isfinite(self.origin).all(): raise ValueError('Invalid motion origin')
        self.seed=self.config.seed if seed is None else seed
    def sample(self, sim_time): raise NotImplementedError
    def bounds(self): raise NotImplementedError
    def sweep_boxes(self):
        lo,hi=self.bounds()
        return [(lo,hi)]
    def candidate_configs(self):
        return [self.config]


class StaticProfile(MotionProfile):
    def sample(self, sim_time):
        if not math.isfinite(sim_time) or sim_time<0: raise ValueError('Invalid simulation time')
        return MotionReference(self.origin.copy(),np.zeros(3),np.zeros(3),'static',0.)
    def bounds(self): return self.origin.copy(),self.origin.copy()

class LinearPingPongProfile(MotionProfile):
    """Rest-to-rest trapezoids: origin -> +R, then +R <-> -R; C1 continuous."""
    def reset(self, origin_pose, seed=None):
        super().reset(origin_pose,seed)
        d=np.asarray(self.config.direction_xy,float);self.axis=np.r_[d/math.hypot(*d),0.]
    def _segment(self, length, t):
        c=self.config; a=c.acceleration_mps2
        peak=min(c.speed_mps,math.sqrt(length*a)); ramp=peak/a
        cruise=max(0.,length/peak-ramp); duration=2*ramp+cruise
        if t<ramp: x=.5*a*t*t;v=a*t;acc=a;phase='accelerating'
        elif t<ramp+cruise: x=.5*a*ramp*ramp+peak*(t-ramp);v=peak;acc=0.;phase='cruising'
        elif t<duration:
            remain=duration-t;x=length-.5*a*remain*remain;v=a*remain;acc=-a;phase='decelerating'
        else:x=length;v=acc=0.;phase='turnaround'
        return x,v,acc,phase,peak,duration
    def sample(self, sim_time):
        if not math.isfinite(sim_time) or sim_time<0: raise ValueError('Invalid simulation time')
        c=self.config;t=sim_time-c.start_delay_s
        if c.speed_mps==0 or t<=0:
            return MotionReference(self.origin.copy(),np.zeros(3),np.zeros(3),'zero_speed' if c.speed_mps==0 else 'delay',0.)
        first=self._segment(c.half_range_m,0)[-1]
        if t<first: start=0.;sign=1.;length=c.half_range_m
        else:
            t-=first;length=2*c.half_range_m;duration=self._segment(length,0)[-1]
            leg=int(t/duration);t=t%duration;sign=-1. if leg%2==0 else 1.;start=-sign*c.half_range_m
        x,v,a,phase,peak,_=self._segment(length,t)
        return MotionReference(self.origin+self.axis*(start+sign*x),self.axis*sign*v,self.axis*sign*a,phase,peak)
    def bounds(self):
        delta=np.abs(self.axis)*self.config.half_range_m
        return self.origin-delta,self.origin+delta
    def preview_duration(self):
        if not self.config.speed_mps:return self.config.start_delay_s+3.
        return self.config.start_delay_s+self._segment(self.config.half_range_m,0)[-1]+2*self._segment(2*self.config.half_range_m,0)[-1]+1.

class GlobalLoopProfile(MotionProfile):
    """Continuous circular tour of the tabletop, starting exactly at reset XY.

    Center heading is selected by a deterministic collision planner, not policy.
    Tangential startup and centripetal acceleration share the acceleration budget.
    """
    def reset(self, origin_pose, seed=None):
        super().reset(origin_pose,seed)
        d=np.asarray(self.config.direction_xy,float)
        self.axis=np.r_[d/math.hypot(*d),0.]
        self.tangent=np.array([-self.axis[1],self.axis[0],0.])
        self.radius=self.config.loop_radius_m
        self.center=self.origin+self.radius*self.axis
    @property
    def peak_speed(self):
        return min(self.config.speed_mps,math.sqrt(self.config.acceleration_mps2*self.config.loop_radius_m/2))
    def sample(self, sim_time):
        if not math.isfinite(sim_time) or sim_time<0: raise ValueError('Invalid simulation time')
        t=max(0.,sim_time-self.config.start_delay_s);speed=self.peak_speed
        a=self.config.acceleration_mps2/2
        ramp=speed/a
        if t<ramp:
            distance=.5*a*t*t;v=a*t;acc=a;phase='loop_accelerating'
        else:
            distance=speed*(t-.5*ramp);v=speed;acc=0.;phase='loop_cruising'
        if t==0 or speed==0:
            return MotionReference(self.origin.copy(),np.zeros(3),np.zeros(3),'zero_speed' if speed==0 else 'delay',speed)
        angle=(distance/self.radius)%(2*math.pi)
        radial=-self.axis*math.cos(angle)+self.tangent*math.sin(angle)
        tangent=self.axis*math.sin(angle)+self.tangent*math.cos(angle)
        return MotionReference(self.center+self.radius*radial,v*tangent,acc*tangent-v*v/self.radius*radial,phase,speed)
    def bounds(self):
        delta=np.array([self.radius,self.radius,0.])
        return self.center-delta,self.center+delta
    def sweep_boxes(self):
        # Each arc lies within the chord AABB expanded by its exact sagitta.
        theta=np.linspace(0,2*math.pi,129)
        points=self.center+ self.radius*(-np.cos(theta)[:,None]*self.axis+np.sin(theta)[:,None]*self.tangent)
        margin=np.array([self.radius*(1-math.cos(math.pi/128))]*2+[0.])
        return [(np.minimum(a,b)-margin,np.maximum(a,b)+margin) for a,b in zip(points[:-1],points[1:])]
    def candidate_configs(self):
        from dataclasses import replace
        heading=math.atan2(self.config.direction_xy[1],self.config.direction_xy[0])
        # Requested heading first, then reproducibly search full circle without shrinking.
        order=np.random.default_rng(self.config.seed).permutation(np.arange(1,64))
        return [replace(self.config,direction_xy=(math.cos(heading+i*math.pi/32),math.sin(heading+i*math.pi/32))) for i in [0,*order]]
    def preview_duration(self):
        if self.peak_speed==0:return self.config.start_delay_s+5.
        return self.config.start_delay_s+2*math.pi*self.config.loop_radius_m/self.peak_speed+self.peak_speed/self.config.acceleration_mps2+1.

PROFILES = {'static':StaticProfile,'linear_pingpong':LinearPingPongProfile,'global_loop':GlobalLoopProfile}

def register_profile(name, implementation):
    if name in PROFILES or not issubclass(implementation,MotionProfile): raise ValueError('Invalid or duplicate profile registration')
    PROFILES[name]=implementation

def make_profile(config):
    c=MotionConfig.parse(config)
    return PROFILES[c.type](c)
