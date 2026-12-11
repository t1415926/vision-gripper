"""Explicit policy allowlist, grouped splits, train-only statistics and bounded HDF5 IO."""
import bisect
from collections import OrderedDict, defaultdict
import hashlib
import json
import os
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

CAMERA = 'observation.images.wrist'
STATE_FIELDS = ('joint_pos', 'gripper_qpos')
CONTROLLER = dict(type='OSC_POSE', input_type='delta', reference_frame='base',
                  rotation_representation='axis_angle_vector', translation_scale_m=.05,
                  rotation_scale_rad=.5, gripper_open=-1, gripper_close=1)


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def state_array(f, selection):
    return np.concatenate([f['observations/' + k][selection] for k in STATE_FIELDS], axis=-1)


def camera_extrinsic_array(f, selection):
    """Encode T_base_cam as translation plus the first two rotation columns."""
    transform = f['observations/T_base_cam'][selection]
    rotation = transform[..., :3, :3]
    rotation_6d = np.concatenate((rotation[..., :, 0], rotation[..., :, 1]), axis=-1)
    return np.concatenate((transform[..., :3, 3], rotation_6d), axis=-1)


class Moments:
    def __init__(self):
        self.n = 0
        self.mean = None
        self.m2 = None

    def add(self, array):
        x = np.asarray(array, dtype=np.float64)
        if not len(x) or not np.isfinite(x).all():
            raise ValueError('Empty or nonfinite statistics input')
        n, mean = len(x), x.mean(0)
        m2 = ((x - mean) ** 2).sum(0)
        if not self.n:
            self.n, self.mean, self.m2 = n, mean, m2
        else:
            delta = mean - self.mean
            total = self.n + n
            self.m2 += m2 + delta ** 2 * self.n * n / total
            self.mean += delta * n / total
            self.n = total

    def result(self):
        std = np.sqrt(self.m2 / self.n)
        # Constant dimensions use unit scale; do not amplify roundoff by 1/epsilon.
        std[std < 1e-6] = 1.0
        return dict(mean=self.mean.tolist(), std=std.tolist(), count=self.n)


def prepare_manifest(index_path, output, val_fraction=.1, seed=42):
    """Read headers/small arrays once; do NOT decompress or rehash all RGB frames.

    Existing collection audit records remain the full-file integrity evidence.
    A changed file size/mtime is rejected at training time rather than silently used.
    """
    if not 0 < val_fraction < 1:
        raise ValueError('val_fraction must be between zero and one')
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    index_path = Path(index_path).resolve()
    records = json.loads(index_path.read_text())
    episodes, seen = [], set()
    for number, record in enumerate(records):
        if record.get('status') != 'success' or record['result'].get('trajectory_status') != 'success':
            raise ValueError('Expected the success-only collection index')
        path = Path(record['result']['path'])
        if not path.is_absolute():
            path = index_path.parent / path
        path = path.resolve()
        if str(path) in seen:
            raise ValueError(f'Duplicate trajectory: {path}')
        seen.add(str(path))
        with h5py.File(path, 'r') as f:
            meta = json.loads(f.attrs['metadata_json'])
            cfg = meta['config']
            if not f.attrs.get('storage_complete') or meta['trajectory_status'] != 'success' or meta.get('quality_errors'):
                raise ValueError(f'Incomplete or failed episode: {path}')
            if meta['format_version'] != '1.2.0' or cfg['control_hz'] != 20:
                raise ValueError('Expected v1.2.0 at 20 Hz')
            if meta['image_transform'] != 'vertical_flip_only' or meta['provenance']['controller'] != CONTROLLER:
                raise ValueError('Image orientation or action convention mismatch')
            if (record['config']['task_name'], record['config']['initial_state']) != (cfg['task_name'], cfg['initial_state']):
                raise ValueError('Index and HDF5 grouping disagree')
            actions = f['actions/control'][:]
            t = len(actions)
            if not t or actions.shape != (t, 7) or not np.isfinite(actions).all() or (np.abs(actions) > 1).any():
                raise ValueError('Expected finite normalized OSC actions [T,7]')
            if t != record['result']['transitions'] or meta['episode_id'] != record['result']['episode_id']:
                raise ValueError('Index and HDF5 episode identity/length disagree')
            rgb, mask = f['observations/wrist_rgb'], f['observations/wrist_mask']
            if rgb.shape != (t+1, 256, 256, 3) or mask.shape != (t+1, 256, 256):
                raise ValueError('Expected T+1 aligned 256x256 wrist observations')
            if rgb.dtype != np.uint8 or mask.dtype != np.uint8:
                raise ValueError('Expected uint8 RGB and binary mask')
            for key, width in (('joint_pos', 7), ('gripper_qpos', 2)):
                if f['observations/' + key].shape != (t+1, width):
                    raise ValueError(f'Invalid state field: {key}')
            if not np.isfinite(state_array(f, slice(None))).all():
                raise ValueError('Nonfinite robot state')
            valid = f['observations/wrist_mask_valid'][:]
            status = f['observations/wrist_mask_status'][:]
            if valid.shape != (t+1,) or valid.dtype != np.bool_ or status.shape != (t+1,):
                raise ValueError('Invalid wrist mask availability fields')
            if not valid[:t].all() or not np.isin(status, [0, 1, 2]).all() or not np.array_equal(valid, status != 2):
                raise ValueError('Unavailable or inconsistent wrist mask')
            st = path.stat()
            episodes.append(dict(path=str(path), transitions=t, episode_id=meta['episode_id'],
                                 scene=cfg['task_name'], initial_state=cfg['initial_state'],
                                 instruction=meta['instruction'], size=st.st_size, mtime_ns=st.st_mtime_ns,
                                 invisible_frames=int((status[:t] == 1).sum())))
        if (number+1) % 500 == 0:
            print(f'Indexed {number+1}/{len(records)} episodes', flush=True)
    # Stratify by scene while keeping every target/repeat of an initial state together.
    scenes = defaultdict(set)
    for e in episodes:
        scenes[e['scene']].add(e['initial_state'])
    validation = set()
    for scene, states in sorted(scenes.items()):
        if len(states) < 2:
            raise ValueError(f'Need at least two initial-state groups in scene {scene}')
        ordered = sorted(states, key=lambda state: hashlib.sha256(f'{seed}:{scene}:{state}'.encode()).digest())
        count = min(len(states)-1, max(1, round(len(states)*val_fraction)))
        validation.update((scene, state) for state in ordered[:count])
    moments = {'observation.state': Moments(), 'action': Moments()}
    for e in episodes:
        e['split'] = 'val' if (e['scene'], e['initial_state']) in validation else 'train'
        if e['split'] == 'train':
            with h5py.File(e['path'], 'r') as f:
                moments['observation.state'].add(state_array(f, slice(0, e['transitions'])))
                moments['action'].add(f['actions/control'][:])
    summary = {split: dict(episodes=sum(e['split'] == split for e in episodes),
                          frames=sum(e['transitions'] for e in episodes if e['split'] == split),
                          invisible_frames=sum(e['invisible_frames'] for e in episodes if e['split'] == split))
               for split in ('train', 'val')}
    result = dict(version=1, source_index=str(index_path), source_sha256=digest(index_path),
                  seed=seed, val_fraction=val_fraction, camera=CAMERA, state_fields=list(STATE_FIELDS),
                  state_dim=9, action_dim=7, image_hw=[256, 256], controller=CONTROLLER,
                  image_transform='vertical_flip_only', control_hz=20,
                  normalization={k: m.result() for k, m in moments.items()}, summary=summary, episodes=episodes)
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(output.suffix + '.tmp')
    temp.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    temp.replace(output)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return result


class WristDataset(Dataset):
    """Only wrist RGB/mask, robot state, instruction and action labels enter a sample."""
    def __init__(self, manifest, split, horizon, max_open_files=8, require_gripper_mask=False):
        if horizon < 1 or max_open_files < 1:
            raise ValueError('horizon and max_open_files must be positive')
        self.camera_anchor_actions = manifest.get('action_target') == 'chunk_anchor_camera_v1'
        self.include_camera_extrinsics = manifest.get('state_dim') == 18
        expected_fields = list(STATE_FIELDS) + (['camera_translation', 'camera_rotation_6d'] if self.include_camera_extrinsics else [])
        if manifest['state_fields'] != expected_fields or manifest['camera'] != CAMERA:
            raise ValueError('Unsupported policy input contract')
        self.episodes = [e for e in manifest['episodes'] if e['split'] == split]
        self.require_gripper_mask = bool(require_gripper_mask)
        if self.require_gripper_mask:
            for e in self.episodes:
                sidecar=e.get('gripper_mask_sidecar')
                if not isinstance(sidecar,dict) or not sidecar.get('path'):
                    raise ValueError(f"Missing gripper-mask sidecar for {e['episode_id']}")
        if not self.episodes:
            raise ValueError(f'Empty {split} split')
        self.ends = np.cumsum([e['transitions'] for e in self.episodes]).tolist()
        self.horizon, self.max_open_files = horizon, max_open_files
        if self.camera_anchor_actions != self.include_camera_extrinsics:
            raise ValueError('Camera-anchor action and extrinsic state contracts must be enabled together')
        if self.camera_anchor_actions and manifest.get('state_fields') != [
                'joint_pos', 'gripper_qpos', 'camera_translation', 'camera_rotation_6d']:
            raise ValueError('Unexpected camera-extrinsic state contract')
        self._pid, self._files = os.getpid(), OrderedDict()

    def __len__(self):
        return self.ends[-1]

    def close(self):
        for f in self._files.values():
            f.close()
        self._files.clear()

    def __getstate__(self):
        result = dict(self.__dict__)
        result['_files'] = OrderedDict()
        return result

    def _file(self, e):
        if self._pid != os.getpid():
            self.close()
            self._pid = os.getpid()
        path = e['path']
        if path in self._files:
            self._files.move_to_end(path)
        else:
            st = Path(path).stat()
            if st.st_size != e['size'] or st.st_mtime_ns != e['mtime_ns']:
                raise ValueError(f'Episode changed since manifest preparation: {path}')
            self._files[path] = h5py.File(path, 'r', rdcc_nbytes=1024*1024)
            if len(self._files) > self.max_open_files:
                self._files.popitem(last=False)[1].close()
        return self._files[path]

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        ep = bisect.bisect_right(self.ends, index)
        e = self.episodes[ep]
        t = index - (self.ends[ep-1] if ep else 0)
        f = self._file(e)
        rgb = f['observations/wrist_rgb'][t]
        mask = f['observations/wrist_mask'][t]
        valid = bool(f['observations/wrist_mask_valid'][t])
        status = int(f['observations/wrist_mask_status'][t])
        if not valid or status not in (0, 1) or np.any(mask > 1) or bool(mask.any()) != (status == 0):
            raise ValueError(f'Invalid wrist mask at {e["episode_id"]}:{t}')
        end = min(t+self.horizon, e['transitions'])
        if self.camera_anchor_actions:
            actions = f['actions/control_base'][t:end].copy()
            rotation = f['observations/R_cam_base'][t]
            actions[:, :3] = actions[:, :3] @ rotation.T
            actions[:, 3:6] = actions[:, 3:6] @ rotation.T
        else:
            actions = f['actions/control'][t:end]
        length = len(actions)
        padded = np.zeros((self.horizon, 7), dtype=np.float32)
        padded[:length] = actions
        state = state_array(f, t)
        if self.include_camera_extrinsics:
            state = np.concatenate((state, camera_extrinsic_array(f, t)))
        sample={CAMERA: torch.from_numpy(rgb.copy()).permute(2, 0, 1),
                'observation.target_mask': torch.from_numpy(mask.copy()).unsqueeze(0).float(),
                'observation.target_mask_valid': torch.tensor(valid),
                'observation.state': torch.from_numpy(state.astype(np.float32)),
                'task': e['instruction'], 'view_id': e.get('view_id','unknown'), 'action': torch.from_numpy(padded),
                'action_is_pad': torch.arange(self.horizon) >= length}
        if self.require_gripper_mask:
            spec=e['gripper_mask_sidecar']
            sidepath=Path(spec['path'])
            if not sidepath.is_absolute(): sidepath=Path(e['path']).parent/sidepath
            st=sidepath.stat()
            if ('size' in spec and st.st_size!=spec['size']) or ('mtime_ns' in spec and st.st_mtime_ns!=spec['mtime_ns']):
                raise ValueError(f'Gripper-mask sidecar changed since manifest preparation: {sidepath}')
            with h5py.File(sidepath,'r') as sf:
                key='observations/wrist_gripper_mask'
                vk='observations/wrist_gripper_mask_valid'
                if key not in sf or vk not in sf:
                    raise ValueError(f'Invalid gripper-mask sidecar schema: {sidepath}')
                gm=sf[key][t]
                gv=bool(sf[vk][t])
            if gm.shape!=(256,256) or gm.dtype!=np.uint8 or np.any(gm>1) or not gv:
                raise ValueError(f'Invalid or unavailable gripper mask at {e["episode_id"]}:{t}')
            sample['observation.gripper_mask']=torch.from_numpy(gm.copy()).unsqueeze(0).float()
            sample['observation.gripper_mask_valid']=torch.tensor(gv,dtype=torch.bool)
        return sample
