"""Bounded-memory HDF5 validation and explicit policy-only frame reads."""
from pathlib import Path
import hashlib
import json
import h5py
import numpy as np
from .schema import fields_for_version, validate_episode, policy_fields_for_version, image_fields_for_version


def dataset_hash(dataset):
    digest = hashlib.sha256()
    for start in range(0, len(dataset), 8):
        digest.update(np.ascontiguousarray(dataset[start:start+8]).tobytes())
    return digest.hexdigest()


def validate_file(path, *, allow_temporary=False):
    path = Path(path)
    if not allow_temporary and path.suffix != '.h5':
        raise ValueError('Only published .h5 trajectories are readable')
    with h5py.File(path, 'r') as f:
        if not bool(f.attrs.get('storage_complete', False)):
            raise ValueError('Incomplete trajectory')
        metadata = json.loads(f.attrs['metadata_json'])
        if f.attrs['format_version'] != metadata['format_version']:
            raise ValueError('Root format version mismatch')
        specs = fields_for_version(metadata['format_version'])
        names = []
        f.visititems(lambda name, obj: names.append(name) if isinstance(obj, h5py.Dataset) else None)
        if set(names) != set(specs):
            raise ValueError('Missing or unexpected datasets')
        # Only small proprioception/control/evaluation arrays are materialized.
        data = {name: f[name] if name in image_fields_for_version(metadata['format_version'])
                else f[name][:] for name in names}
        count = validate_episode(data, metadata, stream_images=True)
        expected = json.loads(f.attrs['dataset_sha256_json'])
        if set(expected) != set(specs):
            raise ValueError('Missing dataset integrity digests')
        for name in specs:
            if dataset_hash(f[name]) != expected[name]:
                raise ValueError('Dataset digest mismatch: ' + name)
        for name in image_fields_for_version(metadata['format_version']):
            if f[name].compression != 'gzip' or f[name].scaleoffset is not None:
                raise ValueError('Images must use lossless gzip')
        return {'transitions': count, 'observations': count+1, 'metadata': metadata,
                'dataset_sha256': expected,
                'shapes': {n: list(f[n].shape) for n in specs},
                'dtypes': {n: str(f[n].dtype) for n in specs}}


class EpisodeReader:
    def __init__(self, path):
        self.report = validate_file(path)
        self.metadata = self.report['metadata']
        self.file = h5py.File(path, 'r')

    def policy_inputs(self, index):
        if type(index) is not int or not 0 <= index < self.report['observations']:
            raise IndexError(index)
        return {**{key.split('/', 1)[1]: np.array(self.file[key][index], copy=True)
                   for key in policy_fields_for_version(self.metadata['format_version'])}, 'instruction': self.metadata['instruction']}

    def transition(self, index):
        if type(index) is not int or not 0 <= index < self.report['transitions']:
            raise IndexError(index)
        return (self.policy_inputs(index), self.file['actions/control'][index].copy(),
                self.policy_inputs(index+1), bool(self.file['transitions/env_done'][index]))

    def close(self):
        self.file.close()

    def __enter__(self): return self
    def __exit__(self, *args): self.close()


def indexed_episodes(root, *, include_failures=False):
    """Per-episode atomic index records; failures excluded by default."""
    root = Path(root).resolve()
    for entry in sorted((root/'index').glob('*.json')):
        record = json.loads(entry.read_text())
        if not include_failures and record['trajectory_status'] != 'success':
            continue
        path = (root/record['path']).resolve()
        if root not in path.parents:
            raise ValueError('Index path escapes root')
        report = validate_file(path)
        if (record['episode_id'] != report['metadata']['episode_id'] or
                record['trajectory_status'] != report['metadata']['trajectory_status'] or
                record['transitions'] != report['transitions']):
            raise ValueError('Index metadata mismatch')
        yield path
