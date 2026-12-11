"""Initial visibility is measured from rendered target masks, never true poses."""
import json
from pathlib import Path
import numpy as np

POLICY = Path(__file__).resolve().parents[2] / 'configs/initial_visibility.json'
CAMERAS = ('agentview', 'robot0_eye_in_hand')


def load_policy():
    policy = json.loads(POLICY.read_text())
    if (set(policy) != {'version', 'required_cameras', 'minimum_visible_pixels'}
            or policy['version'] != 1 or policy['required_cameras'] != list(CAMERAS)
            or type(policy['minimum_visible_pixels']) is not int
            or policy['minimum_visible_pixels'] < 1):
        raise ValueError('Invalid initial visibility policy: both cameras are required')
    return policy


def check_masks(views, policy=None):
    policy = load_policy() if policy is None else policy
    measurements = {}
    for camera in policy['required_cameras']:
        mask, valid = views.get(camera, (None, False))
        pixels = int(np.count_nonzero(mask)) if mask is not None else 0
        measurements[camera] = {'mask_valid': bool(valid), 'visible_pixels': pixels,
            'pass': bool(valid and pixels >= policy['minimum_visible_pixels'])}
    return {'policy': policy, 'cameras': measurements,
            'pass': all(v['pass'] for v in measurements.values())}


def check_observation(obs):
    views = {obs.camera: (obs.mask, obs.mask_valid)}
    if obs.wrist is not None:
        views['robot0_eye_in_hand'] = (obs.wrist.mask, obs.wrist.mask_valid)
    return check_masks(views)


def check_file(path):
    import h5py
    with h5py.File(path, 'r') as f:
        views = {}
        for camera, prefix in zip(CAMERAS, ('', 'wrist_')):
            mask = 'observations/' + prefix + 'mask'
            valid = 'observations/' + prefix + 'mask_valid'
            if mask in f and valid in f and len(f[mask]) and len(f[valid]):
                views[camera] = (f[mask][0], bool(f[valid][0]))
        return check_masks(views)


def require_visible(report):
    if not report['pass']:
        raise ValueError('initial_target_not_visible: ' + json.dumps(report, sort_keys=True))
