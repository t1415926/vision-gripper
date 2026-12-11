"""Dedicated HTTP process, with a lifetime cross-process GPU lease."""
import os
import logging
import fcntl
import socket
from pathlib import Path
import secrets
import threading
import time
import zipfile

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from .remote_client import default_token
from .remote_protocol import MAX_UPLOAD, decode_request, encode_response


class PolicyService:
    def __init__(self, adapter, queue_timeout=2.):
        self.adapter = adapter
        self.lock = threading.Lock()
        self.queue_timeout = queue_timeout
        self.error = None
        self.ready = False

    def infer(self, payload):
        meta, images = decode_request(payload)
        start = time.perf_counter()
        if not self.lock.acquire(timeout=self.queue_timeout):
            raise BlockingIOError('GPU queue timeout')
        queue_s = time.perf_counter() - start
        try:
            start = time.perf_counter()
            try:
                actions = self.adapter.infer(meta, images)
                self.ready = True
                self.error = None
            except ValueError:
                raise
            except Exception as e:
                self.ready = False
                self.error = type(e).__name__  # paths/secrets never returned
                logging.getLogger('vision_arm.policy').error('Model failure: %s', self.error)
                raise RuntimeError('Model unavailable') from None
            return encode_response(meta, actions, self.adapter.model_info,
                                   {'queue_s': queue_s, 'inference_s': time.perf_counter() - start})
        finally:
            self.lock.release()


def acquire_gpu_lease(path='/home/nvidia/ssd/vision-arm-gpu.lock'):
    lease = open(path, 'a')
    try:
        fcntl.flock(lease.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lease.close()
        raise RuntimeError('Another process holds the GPU lease') from None
    return lease


def create_app(service=None, token=None):
    if service is None:
        if not os.path.ismount('/home/nvidia/ssd'):
            raise RuntimeError('Orin SSD is not mounted')
        for variable in ('VISION_CHECKPOINT', 'OPENPI_ROOT'):
            if Path('/home/nvidia/ssd') not in Path(os.environ[variable]).resolve().parents:
                raise RuntimeError('Model and code paths must resolve under Orin SSD')
        lease = acquire_gpu_lease()
        with socket.socket() as sock:
            sock.settimeout(.5)
            if sock.connect_ex(('127.0.0.1', 8000)) == 0:
                lease.close()
                raise RuntimeError('Uncoordinated auto_label service is active')
        from .pi05_adapter import Pi05LiberoAdapter
        service = PolicyService(Pi05LiberoAdapter(os.environ['VISION_CHECKPOINT'], os.environ['OPENPI_ROOT']))
        service.gpu_lease = lease  # lifetime lease includes resident model memory
    token = default_token() if token is None else token
    if not token:
        raise RuntimeError('Authentication must be configured')

    async def endpoint(request):
        if not secrets.compare_digest(request.headers.get('authorization', ''), 'Bearer ' + token):
            return JSONResponse({'error': 'Unauthorized'}, status_code=401)
        if request.url.path == '/v1/health':
            return JSONResponse({'alive': True, 'model_ready': service.ready, 'model_error': service.error,
                                 'protocol_version': 1, 'gpu_busy': service.lock.locked(),
                                 'model': service.adapter.model_info})
        try:
            if request.headers.get('content-type') != 'application/zip':
                raise ValueError('Expected application/zip')
            payload = bytearray()
            async for chunk in request.stream():
                if len(payload) + len(chunk) > MAX_UPLOAD:
                    return JSONResponse({'error': 'Upload too large'}, status_code=413)
                payload.extend(chunk)
            result = await run_in_threadpool(service.infer, bytes(payload))
            return Response(result, media_type='application/x-npz')
        except BlockingIOError:
            return JSONResponse({'error': 'GPU queue timeout'}, status_code=503)
        except (ValueError, KeyError, TypeError, OSError, zipfile.BadZipFile, EOFError):
            return JSONResponse({'error': 'Invalid inference payload or action'}, status_code=422)
        except RuntimeError:
            return JSONResponse({'error': 'Model unavailable; inspect deployment readiness'}, status_code=503)

    return Starlette(routes=[Route('/v1/health', endpoint), Route('/v1/infer', endpoint, methods=['POST'])])
