"""Geometry selection, independent of execution and policy observations. SI units."""
from dataclasses import dataclass, asdict
import math
import numpy as np
from scipy.spatial.transform import Rotation

class UnsupportedTarget(ValueError): pass

# Audited native collision box extents in ROOT BODY coordinates, not XML size order.
# Thin packages need a 4mm upward pad-center offset to clear the tabletop.
NATIVE = {
    'butter': dict(dimensions_m=(.07618,.03954,.01742), offset_m=(0,0,.004)),
    'cream_cheese': dict(dimensions_m=(.081216,.042672,.017872), offset_m=(0,0,.004)),
}
@dataclass(frozen=True)
class GraspGeometry:
    asset: str
    kind: str
    dimensions_m: tuple
    offset_m: tuple = (0.,0.,0.)
    closing_axis: int = 1
    symmetry_rad: float = math.pi
    approach_m: float = .13
    lift_m: float = .10
    max_tilt_rad: float = .15
    approach_direction: str = 'world_minus_z'
    def to_dict(self): return asdict(self)
    @property
    def width_m(self):return self.dimensions_m[self.closing_axis]

def select_geometry(profile):
    asset=profile['asset'];size=profile.get('size')
    if asset in ('box','cylinder'):
        count=3 if asset=='box' else 2
        if not isinstance(size,(list,tuple)) or len(size)!=count or any(type(x) not in (int,float) or not math.isfinite(x) or not .015<=x<=.025 for x in size):
            raise UnsupportedTarget('illegal_primitive_dimensions')
        dims=tuple(2*x for x in size) if asset=='box' else (2*size[0],2*size[0],2*size[1])
        axis=(0 if dims[0]<dims[1] else 1) if ({'yaw_rad','yaw_range_rad'} & set(profile)) and asset=='box' else 1
        period=math.pi/2 if asset=='box' and abs(dims[0]-dims[1])<1e-8 else math.pi
        g=GraspGeometry(asset,asset,dims,closing_axis=axis,symmetry_rad=period)
    elif asset in NATIVE:
        if size is not None:raise UnsupportedTarget('native_scaling_not_supported')
        g=GraspGeometry(asset,'box',**NATIVE[asset])
    else:raise UnsupportedTarget('unknown_or_unaudited_asset:'+str(asset))
    if not .01<=g.width_m<=.065:raise UnsupportedTarget('ungraspable_width')
    return g

def profile_for_config(config):
    if config.task_name=='cube_tabletop':
        return {'name':config.target,'asset':'box','size':[.02]*3}
    from ..layouts import get_layout
    layout=get_layout(config.task_name)
    if config.target not in layout['targets']:raise UnsupportedTarget('target_identity_mismatch')
    if 'spec' not in layout:return {'name':config.target,'asset':'box','size':[.02]*3}
    return next(o for o in layout['spec']['objects'] if o['name']==config.target and o['role']=='target')

def local_to_world(position, rotation, offset):
    p=np.asarray(position);r=np.asarray(rotation);v=np.asarray(offset)
    if p.shape!=(3,) or r.shape!=(3,3) or v.shape!=(3,) or not all(np.isfinite(x).all() for x in (p,r,v)):
        raise UnsupportedTarget('invalid_pose')
    if not np.allclose(r.T@r,np.eye(3),atol=1e-6) or not np.isclose(np.linalg.det(r),1):raise UnsupportedTarget('invalid_rotation')
    return p+r@v

def grasp_pose(geometry, position, rotation):
    point=local_to_world(position,rotation,geometry.offset_m)
    if rotation[2,2]<math.cos(geometry.max_tilt_rad):raise UnsupportedTarget('unsupported_tilt')
    if geometry.kind=='cylinder':yaw=0. # continuous rotational symmetry
    else:
        axis=rotation[:,geometry.closing_axis]
        # Panda body-frame closure is local Y; choose equivalent shortest yaw.
        yaw=math.atan2(axis[1],axis[0])-math.pi/2
        period=geometry.symmetry_rad
        yaw=(yaw+period/2)%period-period/2
    body=Rotation.from_euler('z',yaw).as_matrix()@np.diag([1.,-1.,-1.])
    return point,body
