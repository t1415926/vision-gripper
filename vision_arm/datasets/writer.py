"""Append-only HDF5 transaction: pending action -> paired result -> publication.

One writer per unique episode UUID. No replacement of existing results. A .partial
or an unindexed file is never an automatically discoverable demonstration.
"""
from pathlib import Path
import hashlib
import json
import os
import uuid
import h5py
import numpy as np
from .schema import fields_for_version
from .reader import validate_file


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try: os.fsync(fd)
    finally: os.close(fd)


def atomic_json(path, data):
    """Publish one index/manifest entry without overwrite (same-filesystem link)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.partial')
    with temporary.open('x') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.flush(); os.fsync(stream.fileno())
    os.link(temporary, path)  # Atomic and fails if destination already exists.
    temporary.unlink()
    sync_dir(path.parent)


class EpisodeWriter:
    def __init__(self, root, config, episode_id=None):
        self.root = Path(root).resolve()
        self.episode_id = episode_id or uuid.uuid4().hex
        if not self.episode_id or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_' for c in self.episode_id):
            raise ValueError('Unsafe episode id')
        for folder in ('episodes', 'index', 'attempts'):
            (self.root/folder).mkdir(parents=True, exist_ok=True)
        self.final = self.root/'episodes'/f'{self.episode_id}.h5'
        self.temporary = self.final.with_suffix('.h5.partial')
        if self.final.exists() or (self.root/'index'/f'{self.episode_id}.json').exists():
            raise FileExistsError(self.final)
        self.file = h5py.File(self.temporary, 'x')
        self.file.attrs['storage_complete'] = False
        self.file.attrs['format_version'] = config.format_version
        self.specs = fields_for_version(config.format_version)
        for name, spec in self.specs.items():
            dims = {'H': config.image_size, 'W': config.image_size}
            tail = tuple(dims.get(dim, dim) for dim in spec.shape[1:])
            self.file.create_dataset(name, shape=(0, *tail), maxshape=(None, *tail),
                chunks=(1, *tail), dtype=spec.dtype, compression='gzip', compression_opts=1,
                shuffle=True, fletcher32=True)
        self.digests = {name: hashlib.sha256() for name in self.specs}
        self.committed = 0
        self.pending = False
        self.initialized = False
        self.closed = False
        self.published = False
        self.durable_flush()

    def durable_flush(self):
        self.file.flush()
        os.fsync(self.file.id.get_vfd_handle())

    def _append(self, values):
        for name, value in values.items():
            dataset = self.file[name]
            array = np.asarray(value)
            if array.shape != dataset.shape[1:] or array.dtype != dataset.dtype:
                raise ValueError(f'{name}: wrong frame shape/dtype')
            if not np.isfinite(array).all():
                raise ValueError(f'{name}: nonfinite frame')
        for name, value in values.items():
            dataset = self.file[name]
            dataset.resize(len(dataset)+1, axis=0)
            dataset[-1] = value
            self.digests[name].update(np.ascontiguousarray(value).tobytes())

    def start(self, observation_values):
        if self.initialized: raise RuntimeError('Already initialized')
        self._check_keys(observation_values, 'observation')
        self._append(observation_values)
        self.initialized = True
        self.durable_flush()

    def _check_keys(self, values, kind):
        prefixes = ('observations/', 'evaluation/') if kind == 'observation' else ('actions/',)
        expected = {n for n in self.specs if n.startswith(prefixes)}
        if set(values) != expected: raise ValueError('Wrong '+kind+' fields')

    def prepare(self, action, phase, sim_time):
        if not self.initialized or self.pending or self.closed:
            raise RuntimeError('Cannot prepare action')
        if action.dtype != np.float32 or action.shape != (7,) or not np.isfinite(action).all() or (abs(action)>1).any():
            raise ValueError('Expected exact executed float32 normalized action')
        if sim_time != self.file['observations/sim_time'][-1]:
            raise ValueError('Action/observation timestamp mismatch')
        self._append({'actions/control': action, 'actions/expert_phase': np.asarray(phase, dtype=np.uint8),
                      'actions/sim_time': np.asarray(sim_time, dtype=np.float64)})
        self.pending = True
        self.durable_flush()  # Intent and current inputs reach disk before scene.step.

    def commit(self, observation_values, done):
        if not self.pending: raise RuntimeError('No pending action')
        self._check_keys(observation_values, 'observation')
        self._append(observation_values)
        self._append({'transitions/env_done': np.asarray(done, dtype=bool)})
        self.committed += 1
        self.pending = False
        self.file.attrs['committed_transitions'] = self.committed
        self.durable_flush()

    def finalize(self, metadata):
        if self.pending or not self.initialized or self.committed < 1:
            raise ValueError('No complete trajectory to publish')
        if metadata['episode_id'] != self.episode_id:
            raise ValueError('Episode id mismatch')
        self.file.attrs['metadata_json'] = json.dumps(metadata, allow_nan=False)
        self.file.attrs['dataset_sha256_json'] = json.dumps({n: h.hexdigest() for n,h in self.digests.items()})
        self.file.attrs['storage_complete'] = True
        self.durable_flush()
        self.file.close(); self.closed = True
        report = validate_file(self.temporary, allow_temporary=True)
        os.link(self.temporary, self.final)  # No overwrite; fully closed + validated first.
        sync_dir(self.final.parent)
        record = {'episode_id': self.episode_id, 'path': str(self.final.relative_to(self.root)),
                  'trajectory_status': metadata['trajectory_status'], 'custom_success': metadata['custom_success'],
                  'termination_reason': metadata['termination_reason'], 'transitions': report['transitions']}
        atomic_json(self.root/'index'/f'{self.episode_id}.json', record)
        self.published = True
        self.temporary.unlink()
        sync_dir(self.final.parent)
        return self.final, report

    def abort(self, reason, detail):
        """Keep only confirmed paired prefix in partial; never index it as valid."""
        if not self.closed:
            for name, spec in self.specs.items():
                length = self.committed+1 if spec.shape[0] == 'O' and self.initialized else self.committed
                self.file[name].resize(length, axis=0)
            self.file.attrs['storage_complete'] = False
            self.file.attrs['abort_reason'] = reason
            self.file.attrs['abort_detail'] = detail
            self.durable_flush()
            self.file.close(); self.closed = True
        atomic_json(self.root/'attempts'/f'{self.episode_id}.json',
                    {'episode_id': self.episode_id, 'status': 'aborted', 'termination_reason': reason,
                     'detail': detail, 'committed_transitions': self.committed,
                     'unconfirmed_action': self.pending, 'partial_path': str(self.temporary),
                     'published': self.published})
