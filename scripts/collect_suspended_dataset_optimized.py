"""Reuse a fresh worker's verified audit; fully re-audit interrupted recovery.

The original scene, expert, worker, validator and immutable plan are unchanged.
The optimization is pinned separately while holding the original scheduler lock.
"""
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import time

from scripts import collect_suspended_dataset as original
from vision_arm.data_generation.suspended_dataset import ROOT, read, save, sha

ORIGINAL_VERIFY = original.verify
RUNTIME = Path(__file__).resolve()


def verify_with_runtime(root):
    plan = ORIGINAL_VERIFY(root)
    pin = Path(root)/'optimized-runtime.json'
    runtime = dict(version=1, path=str(RUNTIME), sha256=sha(RUNTIME),
                   plan_sha256=sha(Path(root)/'plan.json'),
                   mode='fresh_worker_receipt; full_reaudit_on_recovery')
    if pin.exists() and read(pin) != runtime:
        raise ValueError('Optimized scheduler changed; explicit migration required')
    if not pin.exists():
        save(pin, runtime)
    return plan


def fresh_receipt(folder):
    """Only call after this invocation's new worker exited successfully.

    Worker already performed the complete independent physical/frame audit.
    Confirm the exact published bytes still match that audit, without decoding
    and re-auditing every HDF5 dataset a second time.
    """
    folder = Path(folder).resolve()
    result = read(folder/'result.json')
    audit = read(folder/'suspended-audit.json')
    if type(audit.get('passed')) is not bool:
        raise ValueError('Missing worker audit outcome')
    if result.get('path'):
        path = Path(result['path']).resolve()
        if folder not in path.parents or path.suffix != '.h5':
            raise ValueError('Published episode escapes attempt')
        if sha(path) != audit.get('episode_sha256'):
            raise ValueError('Published episode changed after worker audit')
        if audit.get('observations') != result.get('observations'):
            raise ValueError('Audit/result observation count mismatch')
    elif audit['passed']:
        raise ValueError('Successful audit without published episode')
    if audit['passed']:
        if (result.get('custom_success') is not True
                or result.get('trajectory_status') != 'success'
                or audit.get('errors') or audit.get('visibility_failures')
                or audit.get('exact_frame_action_pairs') is not True
                or audit.get('independent_geom_checks', 0) < 1):
            raise ValueError('Inconsistent successful worker receipt')
    return audit, result


def execute(root, slot, row, options):
    gpu, lane = slot
    attempts = []
    for retry in range(options.max_attempts):
        name = row['id'] + f'-r{retry:02d}'
        folder = root/'attempts'/name
        started = time.time()
        error = None
        fresh = not folder.exists()
        worker_elapsed = None
        receipt_elapsed = None
        try:
            if fresh:
                with (root/'logs'/(name+'.log')).open('x') as log:
                    command = [sys.executable, str(ROOT/'scripts/collect_suspended_dataset.py'),
                               'worker', '--output', str(root), '--id', row['id'],
                               '--attempt', str(retry)]
                    if options.qualify:
                        command.append('--qualify')
                    subprocess.run(command, cwd=ROOT, env=original.worker_env(gpu, options.cpu_threads),
                                   stdout=log, stderr=subprocess.STDOUT,
                                   timeout=options.timeout, check=True)
                worker_elapsed = time.time()-started
            receipt_start = time.time()
            if fresh and not options.qualify:
                audit, result = fresh_receipt(folder)
            else:
                # Never trust a receipt left by a previous interrupted scheduler.
                audit, result = original.recover(folder, options.policy, options.qualify)
            receipt_elapsed = time.time()-receipt_start
            passed = bool(audit['passed'])
        except Exception as exc:
            audit, result, passed = {}, {}, False
            error = f'{type(exc).__name__}: {exc}'
        attempt = dict(directory=str(folder), audit=audit, result=result,
                       passed=passed, error=error, gpu=gpu, lane=lane,
                       started_at=started, finished_at=time.time(),
                       scheduler_mode='optimized-v1',
                       admission='fresh_worker_hash_receipt' if fresh and not options.qualify
                                 else 'full_reaudit_on_recovery',
                       worker_seconds=worker_elapsed, receipt_seconds=receipt_elapsed)
        attempts.append(attempt)
        if passed or (root/'STOP').exists():
            break
    final = attempts[-1]
    return {**row, **final, 'attempt_history': attempts,
            'status': ('qualified' if options.qualify else 'success') if final['passed']
                      else 'error' if final['error'] else 'failure'}


def main():
    original.verify = verify_with_runtime
    original.execute = execute
    original.main()


if __name__ == '__main__':
    main()
