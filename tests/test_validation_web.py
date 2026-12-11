"""HTTP lifecycle integration: real subprocess worker, busy rejection and cancellation."""
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from urllib.request import urlopen, Request
from urllib.error import HTTPError, URLError

ROOT=Path(__file__).resolve().parents[1]

class WebTests(unittest.TestCase):
    def test_worker_lifecycle(self):
        with tempfile.TemporaryDirectory() as temp:
            with socket.socket() as sock:
                sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
            process=subprocess.Popen([sys.executable,str(ROOT/'scripts/validate_model.py'),'serve','--root',temp,'--catalog',str(ROOT/'configs/validation/mock-catalog.json'),'--port',str(port)],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            base=f'http://127.0.0.1:{port}'
            def api(path,data=None):
                req=Request(base+path,data=None if data is None else json.dumps(data).encode(),headers={'Content-Type':'application/json'})
                with urlopen(req,timeout=5) as response:return json.load(response)
            try:
                for _ in range(50):
                    try:api('/api/catalog');break
                    except URLError:time.sleep(.05)
                else:self.fail('Server did not start')
                c=json.loads((ROOT/'configs/validation/mock.json').read_text());c['max_steps']=20000;c['scene']['max_steps']=20000
                job=api('/api/start',dict(mode='run',config=c));folder=Path(temp)/job['run_id']
                with self.assertRaises(HTTPError) as caught:api('/api/start',dict(mode='run',config=c))
                self.assertEqual(caught.exception.code,409)
                api('/api/stop',{})
                for _ in range(100):
                    if (folder/'result.json').exists():break
                    time.sleep(.05)
                result=json.loads((folder/'result.json').read_text())
                self.assertEqual(result['status'],'cancelled');self.assertFalse(result['success'])
                self.assertEqual(api('/api/history')[0]['run_id'],job['run_id'])
                self.assertEqual(api('/runs/'+job['run_id']+'/result.json')['reason'],'cancelled')
                self.assertGreater((folder/'rollout.mp4').stat().st_size,0)
            finally:
                process.terminate();process.wait(timeout=5)

if __name__=='__main__':unittest.main()
