"""Protocol tests use fake policies; never evidence of real model inference."""
import io
import json
import socket
import threading
import time
import zipfile

import numpy as np
import pytest
import requests
import uvicorn

from vision_arm.pi05_adapter import policy_observation
from vision_arm.policy_server import PolicyService, create_app
from vision_arm.remote_client import RemotePolicyClient
from vision_arm.remote_protocol import (MAX_UPLOAD, decode_request, decode_response, encode_request,
                                        encode_response, validate_actions)


@pytest.fixture
def observation():
    return {'agentview_image': np.zeros((256, 256, 3), dtype=np.uint8),
            'robot0_eye_in_hand_image': np.zeros((256, 256, 3), dtype=np.uint8),
            'robot0_eef_pos': np.array([.1, .2, .3]), 'robot0_eef_quat': np.array([0., 0., 0., 1.]),
            'robot0_gripper_qpos': np.array([.03, -.03])}


def metadata():
    return dict(protocol_version=1, request_id='req', episode_id='episode', observation_index=0,
                condition_version=0, instruction='pick up the bowl', image_convention='mujoco-raw-rgb-256',
                num_steps=10, state=dict(eef_pos=[.1, .2, .3], eef_quat_xyzw=[0., 0., 0., 1.],
                                        gripper_qpos=[.03, -.03]))


class FakePolicy:
    model_info = {'id': 'TEST-ONLY', 'config': 'pi05_libero', 'device': 'fake'}
    delay = 0
    def infer(self, meta, images):
        time.sleep(self.delay)
        return np.tile([0, 0, .02, 0, 0, 0, -1.], (10, 1))


@pytest.fixture
def server():
    policy = FakePolicy()
    service = PolicyService(policy, queue_timeout=.02)
    sock = socket.socket()
    sock.bind(('127.0.0.1', 0))
    url = f'http://127.0.0.1:{sock.getsockname()[1]}'
    server = uvicorn.Server(uvicorn.Config(create_app(service, 'test-only'), log_level='error'))
    thread = threading.Thread(target=server.run, kwargs={'sockets': [sock]}, daemon=True)
    thread.start()
    deadline = time.monotonic() + 5
    while not server.started and time.monotonic() < deadline:
        time.sleep(.01)
    assert server.started
    yield RemotePolicyClient(url, 'test-only'), service, policy
    server.should_exit = True
    thread.join(5)
    assert not thread.is_alive()


def test_real_http_auth_and_roundtrip(server, observation):
    client, service, _ = server
    assert requests.get(client.url + '/v1/health', timeout=2).status_code == 401
    assert not client.health()['model_ready']
    a, meta, payload = client.infer(observation, 'pick up bowl', 'episode', 3, 4)
    assert a.shape == (10, 7) and meta['condition_version'] == 4
    assert client.health()['model_ready']
    m, images = decode_request(payload)
    np.testing.assert_array_equal(images['agentview'], observation['agentview_image'])
    assert m['observation_index'] == 3


def test_invalid_upload(server):
    client, _, _ = server
    headers = {'Authorization': 'Bearer test-only', 'Content-Type': 'application/zip'}
    for data, code in [(b'not zip', 422), (b'x' * (MAX_UPLOAD + 1), 413)]:
        assert requests.post(client.url + '/v1/infer', data=data, headers=headers, timeout=3).status_code == code


def test_timeout_and_queue(server, observation):
    client, service, policy = server
    release = threading.Event()
    original = policy.infer
    def blocked(*args):
        release.wait(5)
        return original(*args)
    policy.infer = blocked
    try:
        client.timeout = (1, .02)
        with pytest.raises(RuntimeError, match='timeout'):
            client.infer(observation, 'pick up bowl', 'episode', 0)
        client.timeout = (1, 2)
        with pytest.raises(RuntimeError, match='503'):
            client.infer(observation, 'pick up bowl', 'episode', 1)
    finally:
        release.set()


@pytest.mark.parametrize('key,value', [('episode_id','wrong'), ('request_id','wrong'),
    ('condition_version',2), ('observation_index',4), ('protocol_version',2)])
def test_response_mismatch(key, value):
    m = metadata()
    wrong = dict(m, **{key:value})
    payload = encode_response(wrong, np.zeros((10, 7)), FakePolicy.model_info, {'queue_s':0.,'inference_s':.1})
    with pytest.raises(ValueError, match='mismatch'):
        decode_response(payload, m)


@pytest.mark.parametrize('bad', [np.zeros(7), np.zeros((9,7)), np.zeros((10,32)),
    np.full((10,7), np.nan), np.full((10,7), np.inf), np.full((10,7), 1.001),
    np.full((10,7), '0')])
def test_bad_actions(bad):
    with pytest.raises(ValueError):
        validate_actions(bad)


def test_archive_traversal_duplicates_and_expansion():
    for names in [['../request.json','agentview.png','wrist.png'],
                  ['request.json','request.json','agentview.png','wrist.png']]:
        b = io.BytesIO()
        with zipfile.ZipFile(b, 'w') as z:
            for name in names:
                z.writestr(name, '{}')
        with pytest.raises(ValueError):
            decode_request(b.getvalue())
    b = io.BytesIO()
    with zipfile.ZipFile(b, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr('request.json', b'x' * (MAX_UPLOAD + 1))
        z.writestr('agentview.png', b'')
        z.writestr('wrist.png', b'')
    with pytest.raises(ValueError):
        decode_request(b.getvalue())


def test_official_orientation_state_and_gripper():
    raw = np.arange(256*256*3, dtype=np.uint8).reshape(256,256,3)
    m = metadata()
    m['state']['eef_quat_xyzw'] = [0., 0., np.sqrt(.5), np.sqrt(.5)]
    seen = []
    def resize(im, h, w):
        seen.append(im.copy())
        assert (h,w) == (224,224)
        return im
    out = policy_observation(m, {'agentview': raw, 'wrist': raw}, resize)
    np.testing.assert_array_equal(seen[0], raw[::-1,::-1])
    np.testing.assert_allclose(out['observation/state'], [.1,.2,.3,0,0,np.pi/2,.03,-.03])


def test_npz_rejects_pickle_and_huge_header():
    b = io.BytesIO()
    np.savez(b, actions=np.zeros((10,7)), metadata=np.array({'x':1}, dtype=object))
    with pytest.raises(ValueError):
        decode_response(b.getvalue(), metadata())
    b = io.BytesIO()
    with zipfile.ZipFile(b, 'w') as z:
        header = io.BytesIO()
        np.lib.format.write_array_header_1_0(header, dict(descr='<f8', fortran_order=False, shape=(2**40,7)))
        z.writestr('actions.npy', header.getvalue())
        z.writestr('metadata.npy', b'')
    with pytest.raises(ValueError):
        decode_response(b.getvalue(), metadata())


def test_model_failure_not_ready(server, observation):
    client, service, policy = server
    def unavailable(*args):
        raise RuntimeError('missing model')
    policy.infer = unavailable
    with pytest.raises(RuntimeError, match='503'):
        client.infer(observation, 'pick up bowl', 'episode', 0)
    assert not client.health()['model_ready']


def test_gpu_lease_is_cross_process(tmp_path):
    import subprocess
    import sys
    from vision_arm.policy_server import acquire_gpu_lease
    path = tmp_path / 'gpu.lock'
    with acquire_gpu_lease(path):
        proc = subprocess.run([sys.executable, '-c',
            'from vision_arm.policy_server import acquire_gpu_lease; import sys; acquire_gpu_lease(sys.argv[1])',
            str(path)], capture_output=True)
        assert proc.returncode != 0 and b'Another process holds' in proc.stderr
    with acquire_gpu_lease(path):
        pass


@pytest.mark.parametrize('change', [
    {'state':{'eef_pos':[1,2,3], 'eef_quat_xyzw':[0,0,0,2], 'gripper_qpos':[0,0]}},
    {'image_convention':'upright-rgb'}, {'observation_index':True}, {'num_steps':0}, {'instruction':''},
    {'extra_path':'/local/image.png'}])
def test_invalid_metadata(change):
    from vision_arm.remote_protocol import validate_metadata
    with pytest.raises(ValueError):
        validate_metadata(metadata() | change)


def test_checkpoint_provenance_rejected_before_loading(tmp_path, monkeypatch):
    import vision_arm.pi05_adapter as adapter
    monkeypatch.setattr(adapter.subprocess, 'check_output', lambda *a, **kw: adapter.OPENPI_COMMIT)
    (tmp_path/'provenance.json').write_text(json.dumps(dict(source='base-model',
        openpi_commit=adapter.OPENPI_COMMIT,config='pi05_libero')))
    with pytest.raises(RuntimeError, match='provenance'):
        adapter.Pi05LiberoAdapter(tmp_path,tmp_path).load()


def test_png_dimensions_and_zip_crc_rejected(server):
    from PIL import Image
    client, _, _ = server
    headers = {'Authorization':'Bearer test-only','Content-Type':'application/zip'}
    for size, corrupt in [((1024,1024),False),((256,256),True)]:
        b=io.BytesIO()
        with zipfile.ZipFile(b,'w') as z:
            z.writestr('request.json',json.dumps(metadata()))
            for name in ['agentview.png','wrist.png']:
                png=io.BytesIO()
                Image.new('RGB',size).save(png,format='PNG')
                z.writestr(name,png.getvalue())
        raw=b.getvalue()
        if corrupt:
            raw=raw.replace(b'pick up the bowl',b'kick up the bowl',1)
        assert requests.post(client.url+'/v1/infer',data=raw,headers=headers,timeout=3).status_code == 422


def test_gripper_adapter_matches_actual_panda_sign():
    from vision_arm.pi05_adapter import environment_actions
    raw=np.zeros((10,7));raw[:,6]=[-1.00263,-.99,-.01,0,.01,.99,1.002,1,-1,0]
    out=environment_actions(raw)
    np.testing.assert_array_equal(out[:,6],np.sign(raw[:,6]))
    raw[0,0]=1.001
    with pytest.raises(ValueError): environment_actions(raw)
    raw[0,0]=0;raw[0,6]=2
    with pytest.raises(ValueError): environment_actions(raw)
