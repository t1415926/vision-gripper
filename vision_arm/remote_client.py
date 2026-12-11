"""Synchronous client: one request, bounded response, no retries or stale queue."""
import os
from pathlib import Path
import time
import uuid
from urllib.parse import urlsplit

import requests

from .remote_protocol import MAX_RESPONSE, decode_response, encode_request


def default_token():
    token = os.environ.get('AUTOLABEL_API_TOKEN', '')
    path = Path(os.environ.get('AUTOLABEL_TOKEN_FILE', '/home/dtc/auto_label/deployment/compute.token'))
    return token or (path.read_text().strip() if path.is_file() else '')


class RemotePolicyClient:
    def __init__(self, url='http://192.168.1.100:8001', token=None, timeout=(5, 180)):
        if not url.startswith(('http://', 'https://')):
            raise ValueError('HTTP(S) URL required')
        parsed = urlsplit(url)
        if parsed.username or parsed.password or not parsed.hostname or parsed.query or parsed.fragment:
            raise ValueError('URL must be a credential-free HTTP origin')
        self.url = url.rstrip('/')
        self.token = default_token() if token is None else token
        if not self.token:
            raise ValueError('Existing auto_label authentication configuration required')
        if len(timeout) != 2 or any(type(v) not in (int,float) or not 0 < v <= 600 for v in timeout):
            raise ValueError('Timeouts must be positive and bounded')
        self.timeout = timeout

    def _request(self, method, route, data=None):
        try:
            with requests.request(method, self.url + route, data=data,
                                  headers={'Authorization': 'Bearer ' + self.token,
                                           'Content-Type': 'application/zip'},
                                  timeout=self.timeout, stream=True, allow_redirects=False) as r:
                if r.status_code != 200:
                    raise RuntimeError(f'Policy HTTP {r.status_code}; episode paused')
                chunks, size = [], 0
                for chunk in r.iter_content(16384):
                    size += len(chunk)
                    if size > MAX_RESPONSE:
                        raise ValueError('Response exceeds size limit')
                    chunks.append(chunk)
                return b''.join(chunks)
        except requests.RequestException as e:
            # Do not propagate exception text that may include URL credentials/headers.
            raise RuntimeError('Policy connection/inference timeout or transport failure; episode paused') from None

    def health(self):
        import json
        return json.loads(self._request('GET', '/v1/health'))

    def infer(self, observation, instruction, episode_id, observation_index, condition_version=0, num_steps=10, request_path=None):
        start = time.perf_counter()
        meta = dict(protocol_version=1, request_id=uuid.uuid4().hex, episode_id=episode_id,
                    observation_index=observation_index, condition_version=condition_version,
                    instruction=instruction, image_convention='mujoco-raw-rgb-256', num_steps=num_steps,
                    state={k: observation['robot0_' + source].tolist() for k, source in
                           [('eef_pos', 'eef_pos'), ('eef_quat_xyzw', 'eef_quat'), ('gripper_qpos', 'gripper_qpos')]})
        images = {'agentview': observation['agentview_image'], 'wrist': observation['robot0_eye_in_hand_image']}
        payload = encode_request(meta, images)
        if request_path is not None:
            Path(request_path).write_bytes(payload)
        response = self._request('POST', '/v1/infer', payload)
        actions, result = decode_response(response, meta)
        result['client_end_to_end_s'] = time.perf_counter() - start
        return actions, result, payload
