"""Opt-in real LIBERO + local fake-policy HTTP test; NOT a real GPU test."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time

import numpy as np
import pytest
import uvicorn

from vision_arm.policy_server import PolicyService, create_app


@pytest.mark.skipif(os.environ.get('VISION_RUN_SIM') != '1', reason='Opt-in physics/rendering integration')
def test_libero_http_closed_loop():
    class FakePolicy:
        model_info = {'id': 'TEST-ONLY-NOT-A-LEARNED-POLICY', 'config': 'pi05_libero', 'device': 'fake'}
        def infer(self, meta, images):
            assert images['agentview'].shape == (256,256,3)
            return np.tile([0, 0, .05, 0, 0, 0, -1.], (10,1))
    sock = socket.socket()
    sock.bind(('127.0.0.1', 0))
    port = sock.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(create_app(PolicyService(FakePolicy()), 'test-only'), log_level='error'))
    thread = threading.Thread(target=server.run, kwargs={'sockets':[sock]}, daemon=True)
    thread.start()
    deadline = time.monotonic()+5
    while not server.started and time.monotonic()<deadline:
        time.sleep(.01)
    assert server.started
    output = Path('outputs') / ('fake-policy-libero-' + str(time.time_ns()))
    try:
        result = subprocess.run([sys.executable, 'scripts/remote_episode.py', '--url',f'http://127.0.0.1:{port}',
            '--max-steps','10','--output',str(output)], env=dict(os.environ, AUTOLABEL_API_TOKEN='test-only'),
            capture_output=True, text=True, timeout=120)
        (output/'console.log').write_text(result.stdout+result.stderr)
        assert result.returncode == 0, result.stdout+result.stderr
        report = json.loads((output/'report.json').read_text())
        assert report['policy_steps'] == 10
        assert not report['real_gpu_end_to_end_passed']
        assert (output/'after-first-chunk.png').exists()
        print('FAKE-POLICY artifact directory:', output.resolve())
    finally:
        server.should_exit = True
        thread.join(5)
