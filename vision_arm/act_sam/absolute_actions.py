"""Absolute world-frame OSC target poses, not next achieved poses.

Original base-frame delta contract has identity base rotation (checked live).
Labels use current achieved EEF pose plus scaled controller command.
"""
import numpy as np
from scipy.spatial.transform import Rotation


def delta_to_absolute(position, quaternion_xyzw, action):
    position=np.asarray(position,dtype=np.float64)
    action=np.asarray(action,dtype=np.float64)
    if action.shape[-1]!=7 or not np.isfinite(action).all():
        raise ValueError('Expected finite action7')
    out=action.copy()
    out[...,:3]=position+.05*action[...,:3]
    out[...,3:6]=(Rotation.from_rotvec(.5*action[...,3:6])*Rotation.from_quat(quaternion_xyzw)).as_rotvec()
    return out.astype(np.float32)


def absolute_to_delta(position, quaternion_xyzw, target):
    target=np.asarray(target,dtype=np.float64)
    if target.shape!=(7,) or not np.isfinite(target).all():
        raise ValueError('Expected finite absolute pose7')
    out=target.copy()
    out[:3]=(target[:3]-np.asarray(position))/.05
    out[3:6]=(Rotation.from_rotvec(target[3:6])*Rotation.from_quat(quaternion_xyzw).inv()).as_rotvec()/.5
    return np.clip(out,-1,1).astype(np.float32)


def verify_controller(env):
    live=env.backend.scene.sim._env.env.robots[0].part_controllers['right']
    if live.input_type!='delta' or live.input_ref_frame!='base' or live._goal_update_mode!='achieved':
        raise ValueError('Absolute conversion requires base achieved delta controller')
    if not np.allclose(live.origin_ori,np.eye(3),atol=1e-6):
        raise ValueError('Rotated base not supported by world-pose conversion')
    if live.position_limits is not None or live.orientation_limits is not None:
        raise ValueError('Absolute conversion requires unrestricted controller goals')
    if not np.allclose(live.output_max,[.05]*3+[.5]*3):
        raise ValueError('Controller scale mismatch')


def enable_native_absolute(env):
    """Explicit opt-in after reset; no changes to the delta/bridge default."""
    verify_controller(env)
    from scipy.spatial.transform import Rotation
    sim=env.backend.scene.sim
    live=sim._env.env.robots[0].part_controllers['right']
    if live.interpolator_pos is not None or live.interpolator_ori is not None:
        raise ValueError('Native absolute path requires existing noninterpolated OSC')
    live.update(force=True)
    pose=env.backend.frame.proprioception
    if not np.allclose(pose['eef_pos'],live.ref_pos,atol=1e-6):
        raise ValueError('EEF and control-site positions differ')
    offset=Rotation.from_quat(pose['eef_quat']).as_matrix().T@live.ref_ori_mat
    live.input_type='absolute'
    live.input_ref_frame='world'
    live.goal_pos=live.ref_pos.copy();live.goal_ori=live.ref_ori_mat.copy()
    sim.native_absolute_control=True
    from pathlib import Path
    import json
    (env.log_path/'native-absolute-contract.json').write_text(json.dumps(dict(
        input_type='absolute',reference_frame='world',pose_units='meters/radians',
        eef_body_to_control_site_rotation=offset.tolist(),pose_delta_conversion=False,
        pose_increment_clipping=False,gripper='existing single-grasp interface',
        limits='no additional pose clamp; existing OSC torque limits and physical evaluator unchanged'),indent=2))
    return offset


def native_absolute_action(target, body_to_site):
    from vision_arm.sim import validate_absolute_action
    out=np.asarray(target,dtype=np.float64).copy()
    if out.shape!=(7,) or not np.isfinite(out).all():raise ValueError('Expected finite absolute EEF pose7')
    out[3:6]=Rotation.from_matrix(Rotation.from_rotvec(out[3:6]).as_matrix()@body_to_site).as_rotvec()
    out[6]=np.clip(out[6],-1,1)
    return validate_absolute_action(out).astype(np.float32)
