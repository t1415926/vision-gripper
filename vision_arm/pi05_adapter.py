"""Official openpi pi05_libero boundary. Never load base/RLinf checkpoints."""
import dataclasses
import datetime
import hashlib
import json
import math
import logging
import os
import platform
from pathlib import Path
import subprocess

import numpy as np

from .remote_protocol import validate_actions

OPENPI_COMMIT = '215abfb217dbac7d5f1273282331b9b1866c0479'
SOURCE = 'gs://openpi-assets/checkpoints/pi05_libero'


def policy_observation(metadata, images, resize_with_pad):
    # Same xyzw -> axis angle algorithm as official examples/libero/main.py.
    s = metadata['state']
    q = np.array(s['eef_quat_xyzw'], dtype=np.float64, copy=True)
    q[3] = np.clip(q[3], -1., 1.)  # official quaternion roundoff handling only
    den = np.sqrt(1. - q[3] ** 2)
    rotation = np.zeros(3) if math.isclose(den, 0.) else q[:3] * 2. * math.acos(q[3]) / den
    return {
        'observation/image': resize_with_pad(np.ascontiguousarray(images['agentview'][::-1, ::-1]), 224, 224),
        'observation/wrist_image': resize_with_pad(np.ascontiguousarray(images['wrist'][::-1, ::-1]), 224, 224),
        'observation/state': np.concatenate([s['eef_pos'], rotation, s['gripper_qpos']]),
        'prompt': metadata['instruction'],
    }


def environment_actions(raw):
    """Mirror PandaGripper.format_action sign semantics, never clip pose deltas.

    The official evaluator passes continuous gripper outputs to PandaGripper,
    which uses np.sign before integrating its target. Canonicalizing that sign
    gives exactly the same physical command while meeting our [-1,1] API.
    """
    raw = np.asarray(raw)
    if raw.shape != (10,7) or raw.dtype.kind not in 'fi' or not np.isfinite(raw).all():
        raise ValueError('Invalid official output')
    if np.any(np.abs(raw[:,:6]) > 1) or np.any(np.abs(raw[:,6]) > 1.1):
        raise ValueError('Pose out of range or excessive gripper extrapolation')
    actions = raw.copy()
    actions[:,6] = np.sign(raw[:,6])
    return validate_actions(actions)


class Pi05LiberoAdapter:
    def __init__(self, checkpoint, openpi_root):
        self.checkpoint = Path(checkpoint)
        self.openpi_root = Path(openpi_root)
        self.policy = None
        self.model_info = {'id': SOURCE, 'config': 'pi05_libero', 'openpi_commit': OPENPI_COMMIT,
                           'format': 'safetensors', 'precision': 'bfloat16-mixed', 'device': 'cuda'}

    def load(self):
        if self.policy is not None:
            return
        log = logging.getLogger('vision_arm.policy')
        log.warning('Loading pinned pi05_libero: verifying provenance')
        if subprocess.check_output(['git', '-C', str(self.openpi_root), 'rev-parse', 'HEAD'], text=True).strip() != OPENPI_COMMIT:
            raise RuntimeError('Wrong openpi revision')
        manifest = json.loads((self.checkpoint / 'provenance.json').read_text())
        if manifest['source'] != SOURCE or manifest['openpi_commit'] != OPENPI_COMMIT or manifest['config'] != 'pi05_libero':
            raise RuntimeError('Checkpoint provenance mismatch')
        stats = self.checkpoint / 'assets/physical-intelligence/libero/norm_stats.json'
        if hashlib.sha256(stats.read_bytes()).hexdigest() != manifest['norm_stats_sha256']:
            raise RuntimeError('Normalization statistics mismatch')
        weights = self.checkpoint / 'model.safetensors'
        if not weights.is_file():
            raise RuntimeError('Official converted PyTorch checkpoint required')
        checksum = hashlib.sha256()
        with weights.open('rb') as f:
            for block in iter(lambda: f.read(4 * 1024**2), b''):
                checksum.update(block)
        if checksum.hexdigest() != manifest['weights_sha256']:
            raise RuntimeError('Weight integrity mismatch')
        # Python 3.10 Jetson torch ABI: datetime.UTC was introduced in 3.11.
        # Same singleton/semantics; keep the pinned upstream sources unchanged.
        if not hasattr(datetime, 'UTC'):
            datetime.UTC = datetime.timezone.utc
        import torch
        import openpi
        if Path(openpi.__file__).resolve().parent != (self.openpi_root / 'src/openpi').resolve():
            raise RuntimeError('Imported openpi does not match pinned checkout')
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable; CPU fallback forbidden')
        log.warning('Provenance verified; importing official policy')
        from openpi.policies import policy_config
        from openpi.training import config
        cfg = config.get_config('pi05_libero')
        # Eager inference avoids compilation memory spikes on shared-memory Orin.
        cfg = dataclasses.replace(cfg, model=dataclasses.replace(cfg.model, pytorch_compile_mode=None))
        log.warning('Constructing official CUDA policy')
        self.policy = policy_config.create_trained_policy(cfg, self.checkpoint,
                            pytorch_device='cuda', sample_kwargs={'num_steps': 10})
        log.warning('Official CUDA policy loaded')
        self.model_info.update(norm_stats_sha256=manifest['norm_stats_sha256'],
                               weights_sha256=manifest['weights_sha256'],
                               source_manifest_sha256=manifest['source_manifest_sha256'],
                               torch_version=torch.__version__, python_version=platform.python_version(),
                               gpu_name=torch.cuda.get_device_name(), denoising_steps=10,
                               action_horizon=10, compile=False,
                               gripper_adapter='PandaGripper-sign-v1', gripper_raw_guard=1.1)

    def infer(self, metadata, images):
        if metadata['num_steps'] != 10:
            raise ValueError('This deployment fixes denoising steps at 10')
        self.load()
        from openpi_client.image_tools import resize_with_pad
        import torch
        inputs = policy_observation(metadata, images, resize_with_pad)
        with torch.inference_mode():
            result = self.policy.infer(inputs)
        torch.cuda.synchronize()
        # Official Policy already unnormalizes and runs LiberoOutputs (32 -> 7).
        # Pose identity; explicit PandaGripper sign semantics below.
        directory = Path(os.environ.get('VISION_DIAGNOSTICS', '/home/nvidia/ssd/vision-arm/reports'))
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / (metadata['request_id'] + '-raw-actions.npy'),
                np.asarray(result['actions']), allow_pickle=False)
        try:
            return environment_actions(result['actions'])
        except ValueError:
            # Retain diagnostic output, never silently repair invalid policy actions.
            directory = Path(os.environ.get('VISION_DIAGNOSTICS', '/home/nvidia/ssd/vision-arm/reports'))
            directory.mkdir(parents=True, exist_ok=True)
            np.save(directory / (metadata['request_id'] + '-rejected-actions.npy'),
                    np.asarray(result['actions']), allow_pickle=False)
            raise
