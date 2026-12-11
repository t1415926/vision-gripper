"""Privileged expert boundary. Never pass Truth to a policy."""
from dataclasses import dataclass
import numpy as np
from vision_arm.data_generation.target_mask import TargetMappingError

@dataclass(frozen=True)
class Truth:
    target: object
    position: np.ndarray
    rotation: np.ndarray
    grasped: bool
    objects: dict
    base_rotation: np.ndarray
    center_offset: np.ndarray
    control_rotation_offset: np.ndarray

def read_truth(scene):
    identity=scene.target
    e=scene.sim._env.env
    r=e.robots[0]
    g=r.gripper['right']
    d=e.sim.data
    objects={}
    for name,obj in e.objects_dict.items():
        bid=e.sim.model.body_name2id(obj.root_body)
        objects[name]={'position': d.body_xpos[bid].copy(),
            'grasped': bool(e._check_grasp(g,obj.contact_geoms)),
            'rotation':d.body_xmat[bid].reshape(3,3).copy(),
            'mass_kg':float(e.sim.model.body_mass[bid]),
            'body_velocity':d.cvel[bid].copy(),
            'linear_velocity':d.get_body_xvelp(obj.root_body).copy()}
    c=r.part_controllers['right']
    # grip_site is the OSC reference; center is mean of the two finger pads.
    site=e.sim.model.site_name2id(g.important_sites['grip_site'])
    pads=[e.sim.model.geom_name2id(g.important_geoms[k][-1]) for k in ('left_fingerpad','right_fingerpad')]
    offset=d.site_xmat[site].reshape(3,3).T @ (d.geom_xpos[pads].mean(axis=0)-d.site_xpos[site])
    from scipy.spatial.transform import Rotation
    body_rotation=Rotation.from_quat(scene._current.proprioception["eef_quat"]).as_matrix()
    control_offset=body_rotation.T @ d.site_xmat[site].reshape(3,3)
    return Truth(identity, d.body_xpos[identity.body_id].copy(),
        d.body_xmat[identity.body_id].reshape(3,3).copy(),objects[identity.name]['grasped'],objects,
        c.origin_ori.copy(),offset,control_offset)

def check_identity(bound, obs, truth):
    if (bound != truth.target or obs.generation != bound.generation or obs.target_identity != bound.name):
        raise TargetMappingError('Stale expert/evaluator target; reset all components')
