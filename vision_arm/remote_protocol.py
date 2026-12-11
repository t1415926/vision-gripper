"""Versioned, bounded PNG/JSON -> NPZ protocol; no pickle or filesystem paths."""
import io
import json
import re
import zipfile

import numpy as np
from PIL import Image

VERSION = 1
ACTION_SPACE = 'libero-panda-osc-pose-normalized-v1'
MAX_UPLOAD = 2 * 1024**2
MAX_RESPONSE = 128 * 1024
IDS = ('protocol_version', 'request_id', 'episode_id', 'observation_index', 'condition_version')
STATE_SHAPES = {'eef_pos': (3,), 'eef_quat_xyzw': (4,), 'gripper_qpos': (2,)}


def json_bytes(value):
    return json.dumps(value, allow_nan=False, separators=(',', ':')).encode()


def validate_metadata(m):
    expected = set(IDS) | {'instruction', 'state', 'image_convention', 'num_steps'}
    if not isinstance(m, dict) or set(m) != expected:
        raise ValueError('Invalid request fields')
    if type(m['protocol_version']) is not int or m['protocol_version'] != VERSION:
        raise ValueError('Unsupported protocol')
    for key in ('request_id', 'episode_id'):
        if not isinstance(m[key], str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', m[key]):
            raise ValueError('Invalid identity')
    for key in ('observation_index', 'condition_version'):
        if type(m[key]) is not int or not 0 <= m[key] < 2**31:
            raise ValueError('Invalid sequence')
    if not isinstance(m['instruction'], str) or not 0 < len(m['instruction'].strip()) <= 2048:
        raise ValueError('Invalid instruction')
    if m['image_convention'] != 'mujoco-raw-rgb-256':
        raise ValueError('Expected raw MuJoCo RGB, not display images')
    if type(m['num_steps']) is not int or not 1 <= m['num_steps'] <= 20:
        raise ValueError('Invalid denoising steps')
    if not isinstance(m['state'], dict) or set(m['state']) != set(STATE_SHAPES):
        raise ValueError('Invalid state fields')
    for key, shape in STATE_SHAPES.items():
        a = np.asarray(m['state'][key])
        if a.dtype.kind not in 'fi' or a.shape != shape or not np.isfinite(a).all():
            raise ValueError('Invalid state: ' + key)
    q = np.asarray(m['state']['eef_quat_xyzw'])
    if not np.isclose(np.linalg.norm(q), 1., atol=1e-4):
        raise ValueError('Quaternion must be unit xyzw')


def bounded_zip(payload, names, limit):
    if len(payload) > limit:
        raise ValueError('Payload too large')
    try:
        z = zipfile.ZipFile(io.BytesIO(payload))
        infos = z.infolist()
        if len(infos) != len(names) or set(z.namelist()) != set(names):
            raise ValueError('Invalid archive members')
        if sum(i.file_size for i in infos) > limit or any(i.flag_bits & 1 for i in infos):
            raise ValueError('Invalid archive expansion')
        return z
    except zipfile.BadZipFile as e:
        raise ValueError('Invalid ZIP') from e


def encode_request(metadata, images):
    validate_metadata(metadata)
    if set(images) != {'agentview', 'wrist'}:
        raise ValueError('Two cameras required')
    output = io.BytesIO()
    with zipfile.ZipFile(output, 'w', compression=zipfile.ZIP_STORED) as z:
        z.writestr('request.json', json_bytes(metadata))
        for name, image in images.items():
            image = np.asarray(image)
            if image.dtype != np.uint8 or image.shape != (256, 256, 3):
                raise ValueError('Expected 256x256 uint8 RGB')
            b = io.BytesIO()
            Image.fromarray(image).save(b, format='PNG')
            z.writestr(name + '.png', b.getvalue())
    return output.getvalue()


def decode_request(payload):
    with bounded_zip(payload, ['request.json', 'agentview.png', 'wrist.png'], MAX_UPLOAD) as z:
        if z.getinfo('request.json').file_size > 16384:
            raise ValueError('Metadata too large')
        metadata = json.loads(z.read('request.json'))
        validate_metadata(metadata)
        images = {}
        for name in ('agentview', 'wrist'):
            with Image.open(io.BytesIO(z.read(name + '.png'))) as im:
                if im.format != 'PNG' or im.size != (256, 256) or im.mode != 'RGB':
                    raise ValueError('Expected lossless 256x256 RGB PNG')
                images[name] = np.array(im)
    return metadata, images


def validate_actions(actions):
    a = np.asarray(actions)
    if a.dtype.kind not in 'fi' or a.shape != (10, 7):
        raise ValueError('pi05_libero must return (10, 7) numeric actions')
    if not np.isfinite(a).all() or np.any(np.abs(a) > 1):
        raise ValueError('Actions must be finite in [-1, 1]; refusing to clip')
    return a.astype(np.float64, copy=True)


def encode_response(request, actions, model, timings):
    actions = validate_actions(actions)
    meta = {k: request[k] for k in IDS}
    meta.update(action_space=ACTION_SPACE, model=model, timings=timings)
    b = io.BytesIO()
    np.savez(b, actions=actions, metadata=np.frombuffer(json_bytes(meta), dtype=np.uint8))
    return b.getvalue()


def decode_response(payload, request):
    with bounded_zip(payload, ['actions.npy', 'metadata.npy'], MAX_RESPONSE) as archive:
        for name in archive.namelist():
            with archive.open(name) as f:
                if np.lib.format.read_magic(f) != (1, 0):
                    raise ValueError('Unsupported NPY version')
                shape, _, dtype = np.lib.format.read_array_header_1_0(f, max_header_size=1024)
                if name == 'actions.npy':
                    if shape != (10, 7) or dtype.kind not in 'fi' or dtype.itemsize > 8:
                        raise ValueError('Invalid action header')
                elif len(shape) != 1 or not 0 < shape[0] <= 16384 or dtype != np.dtype('uint8'):
                    raise ValueError('Invalid metadata header')
    with np.load(io.BytesIO(payload), allow_pickle=False) as z:
        a = validate_actions(z['actions'])
        raw = z['metadata']
        if raw.dtype != np.uint8 or raw.ndim != 1 or raw.size > 16384:
            raise ValueError('Invalid response metadata')
        meta = json.loads(raw.tobytes())
    if set(meta) != set(IDS) | {'action_space', 'model', 'timings'}:
        raise ValueError('Invalid response fields')
    if any(type(meta[k]) is not type(request[k]) or meta[k] != request[k] for k in IDS):
        raise ValueError('Stale or mismatched response; episode paused')
    if meta['action_space'] != ACTION_SPACE or not isinstance(meta['model'], dict):
        raise ValueError('Invalid action space/model')
    if meta['model'].get('config') != 'pi05_libero' or not isinstance(meta['model'].get('id'), str) or not meta['model']['id']:
        raise ValueError('Unexpected model')
    if set(meta['timings']) != {'queue_s', 'inference_s'}:
        raise ValueError('Invalid timings')
    if any(type(v) not in (float, int) or not np.isfinite(v) or v < 0 for v in meta['timings'].values()):
        raise ValueError('Invalid timings')
    return a, meta
