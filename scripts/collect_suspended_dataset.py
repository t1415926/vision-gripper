"""Immutable suspended-grasp plans; threaded scheduling of isolated GPU processes."""
import argparse
from collections import Counter
from dataclasses import replace
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from vision_arm.data_generation.suspended_dataset import (
    ROOT, EXPERT, read, save, make_plan, verify, audit_episode, qualify, publish,
)
from scripts.collect_dynamic_dataset_parallel import dispatch, gpu_memory


def worker_env(gpu, threads):
    env = os.environ.copy()
    env.pop('LIBGL_ALWAYS_SOFTWARE', None)
    env.update(CUDA_VISIBLE_DEVICES=str(gpu), MUJOCO_GL='egl',
               PYOPENGL_PLATFORM='egl', MUJOCO_EGL_DEVICE_ID=str(gpu),
               __EGL_VENDOR_LIBRARY_FILENAMES='/usr/share/glvnd/egl_vendor.d/10_nvidia.json',
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        env[key] = str(threads)
    return env


def recover(folder, policy, qualification):
    if qualification:
        report = read(folder/'qualification.json')
        return {'passed': report['passed'], 'report': report}, {}
    result = read(folder/'result.json')
    audit = audit_episode(folder, policy)
    save(folder/'suspended-audit.json', audit)
    return audit, result


def execute(root, slot, row, options):
    """No shared simulator or EGL context across scheduling threads."""
    gpu, lane = slot
    attempts = []
    for retry in range(options.max_attempts):
        name = row['id'] + f'-r{retry:02d}'
        folder = root/'attempts'/name
        started = time.time()
        error = None
        try:
            if not folder.exists():
                with (root/'logs'/(name+'.log')).open('x') as log:
                    command = [sys.executable, str(ROOT/'scripts/collect_suspended_dataset.py'),
                               'worker', '--output', str(root), '--id', row['id'],
                               '--attempt', str(retry)]
                    if options.qualify:
                        command.append('--qualify')
                    subprocess.run(command, cwd=ROOT, env=worker_env(gpu, options.cpu_threads),
                                   stdout=log, stderr=subprocess.STDOUT,
                                   timeout=options.timeout, check=True)
            audit, result = recover(folder, options.policy, options.qualify)
            passed = bool(audit['passed'])
        except Exception as exc:
            audit, result, passed = {}, {}, False
            error = f'{type(exc).__name__}: {exc}'
        attempt = dict(directory=str(folder), audit=audit, result=result,
                       passed=passed, error=error, gpu=gpu, lane=lane,
                       started_at=started, finished_at=time.time())
        attempts.append(attempt)
        if passed:
            break
        # Preserve each failed/incomplete attempt. STOP also prevents retries.
        if (root/'STOP').exists():
            break
    final = attempts[-1]
    return {**row, **final, 'attempt_history': attempts,
            'status': ('qualified' if options.qualify else 'success') if final['passed']
                      else 'error' if final['error'] else 'failure'}


def status(root):
    root = Path(root)
    plan = read(root/'plan.json')
    states = [read(p) for p in sorted((root/'states').glob('*.json'))]
    return dict(planned=len(plan['attempts']), completed=len(states),
                pending=len(plan['attempts'])-len(states),
                counts=dict(Counter(s['status'] for s in states)),
                active=read(root/'active.json') if (root/'active.json').exists() else None)


def run(options):
    if not options.gpus or len(set(options.gpus)) != len(options.gpus):
        raise ValueError('Unique GPUs required')
    if not 1 <= options.workers_per_gpu <= 2 or not 1 <= options.cpu_threads <= 8:
        raise ValueError('Require 1..2 workers/GPU and 1..8 CPU threads/worker')
    if options.min_free_mib < 4096 or options.disk_reserve_gib < 1:
        raise ValueError('Require >=4096 MiB/GPU and positive disk reserve')
    if not 1 <= options.max_attempts <= 3 or options.timeout < 30:
        raise ValueError('Require 1..3 bounded attempts and >=30s timeout')
    if options.limit is not None and options.limit < 1:
        raise ValueError('Positive limit required')
    root = Path(options.output).resolve()
    with (root/'scheduler.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = verify(root)
        options.policy = plan['visibility']
        mode = {'mode': 'qualification' if options.qualify else 'collection'}
        marker = root/'mode.json'
        if marker.exists() and read(marker) != mode:
            raise ValueError('Use a separate immutable plan/output for qualification and collection')
        save(marker, mode)
        free = gpu_memory()
        if any(g not in free for g in options.gpus):
            raise ValueError('Unknown GPU')
        rows = [r for r in plan['attempts'] if not (root/'states'/(r['id']+'.json')).exists()]
        if options.ids:
            ids=set(options.ids)
            if ids-set(r['id'] for r in plan['attempts']):raise ValueError('Unknown candidate ID')
            rows=[r for r in rows if r['id'] in ids]
        if options.limit is not None:
            rows = rows[:options.limit]
        for name in ('states', 'logs', 'attempts'):
            (root/name).mkdir(exist_ok=True)
        slots = [(gpu, lane) for gpu in options.gpus for lane in range(options.workers_per_gpu)]
        active_rows = {}
        save(root/'parallel-config.json', dict(**vars(options), pid=os.getpid(), started_at=time.time(),
                                              slots=slots, plan_sha256=(root/'plan.sha256').read_text().strip()))
        def active_file():
            save(root/'active.json', dict(pid=os.getpid(), workers=list(active_rows.values()),
                                         updated_at=time.time()))
        def active(slot, row):
            active_rows[slot] = dict(id=row['id'], gpu=slot[0], lane=slot[1], started_at=time.time())
            active_file()
        def complete(slot, state):
            save(root/'states'/(state['id']+'.json'), state)
            active_rows.pop(slot, None)
            active_file()
            print(state['id'], state['status'], 'GPU', slot, flush=True)
        def available(slot):
            return gpu_memory().get(slot[0], 0) >= options.min_free_mib
        def stopped():
            if shutil.disk_usage(root).free < options.disk_reserve_gib*1024**3:
                save(root/'resource-wait.json', dict(reason='disk reserve', time=time.time()))
                return True
            return (root/'STOP').exists()
        active_file()
        try:
            dispatch(rows, slots, lambda slot, row: execute(root, slot, row, options),
                     complete, stopped, available, active)
        finally:
            active_file()
            # Statistics are built after render subprocesses exit.
            result = status(root) if options.qualify else publish(root, plan)
            save(root/'last-run.json', result)
        return result


def worker(options):
    from vision_arm.data_generation.config import GraspConfig
    from vision_arm.data_generation.collector import collect_episode
    root = Path(options.output).resolve()
    plan = verify(root)
    row = next(r for r in plan['attempts'] if r['id'] == options.id)
    folder = root/'attempts'/(row['id']+f'-r{options.attempt:02d}')
    if options.qualify:
        config = replace(GraspConfig(**row['config']), max_steps=2420).to_dict()
        report = qualify(config, plan['visibility'], folder)
    else:
        collect_episode(GraspConfig(**row['config']), folder, expert_name=EXPERT,
                        visibility_policy=plan['visibility'])
        report = audit_episode(folder, plan['visibility'])
        save(folder/'suspended-audit.json', report)
    print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('plan')
    p.add_argument('--spec', required=True)
    p.add_argument('--output', required=True)
    p = sub.add_parser('run')
    p.add_argument('--output', required=True)
    p.add_argument('--gpus', type=int, nargs='+', required=True)
    p.add_argument('--workers-per-gpu', type=int, default=1)
    p.add_argument('--cpu-threads', type=int, default=2)
    p.add_argument('--min-free-mib', type=int, default=8192)
    p.add_argument('--disk-reserve-gib', type=int, default=200)
    p.add_argument('--max-attempts', type=int, default=1)
    p.add_argument('--timeout', type=int, default=1800)
    p.add_argument('--limit', type=int)
    p.add_argument('--ids', nargs='+', help='Explicit immutable candidate IDs to sample')
    p.add_argument('--qualify', action='store_true')
    p = sub.add_parser('worker')
    p.add_argument('--output', required=True)
    p.add_argument('--id', required=True)
    p.add_argument('--attempt', type=int, default=0)
    p.add_argument('--qualify', action='store_true')
    p = sub.add_parser('status')
    p.add_argument('--output', required=True)
    args = parser.parse_args()
    if args.command == 'plan':
        result = make_plan(args.spec, args.output)
    elif args.command == 'run':
        result = run(args)
    elif args.command == 'worker':
        worker(args)
        return
    else:
        result = status(args.output)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
