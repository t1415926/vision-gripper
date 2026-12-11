"""Explicit new-scene yaw adapter. Legacy samplers remain byte-for-byte behaviorally unchanged."""
import math
import numpy as np

def configure_yaw_sampler(sampler, profiles):
    objects=sampler.mujoco_objects
    requested=[o for o in objects if {'yaw_rad','yaw_range_rad'} & set(profiles.get(o.name,{}))]
    if not requested:return
    if len(objects)!=1 or hasattr(requested[0],'init_quat'):
        raise ValueError('Explicit yaw requires a single object without initial quaternion composition')
    profile=profiles[requested[0].name]
    yaw=profile.get('yaw_rad',0.)
    old=sampler._sample_quat
    def sample():
        old() # Preserve sampler RNG consumption; only quaternion convention is corrected.
        angle=np.random.uniform(*profile['yaw_range_rad']) if 'yaw_range_rad' in profile else yaw
        return np.array([math.cos(angle/2),0.,0.,math.sin(angle/2)]) # MuJoCo wxyz
    sampler._sample_quat=sample
