"""Frozen multi-model comparisons: exclusive claims, reset policies, one reporter.
Source trajectories and simulator truth are used only by initial-state audits.
"""
import argparse
import collections
import csv
import fcntl
import hashlib
import itertools
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import numpy as np
from . import runner
from .adapters import REGISTRY

INVALID = {'error', 'cancelled'}
GROUPS = ['all', 'static', 'dynamic', 'dynamic_1', 'dynamic_3', 'dynamic_5']
REASONS = ['success', 'timeout', 'wrong_target', 'target_lost', 'environment_done', 'error', 'cancelled']


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def in_group(case, group):
    return group == 'all' or case['group'] == group or group == 'dynamic' and case['group'].startswith('dynamic_')


def config_for(manifest, index, label):
    case = manifest['cases'][index]
    return dict(backend='grasp', scene=case['scene'], model=manifest['models'][label],
                execute_steps=5, max_steps=case['scene']['max_steps'], control_hz=20,
                empty_mask_policy='continue', noise_seed=manifest['noise_seed'], warmup_queries=1,
                inputs=manifest['model_inputs'][label])


def collect_row(folder, index, label, case, *, reused=False):
    result = read(folder / 'result.json')
    latency, actions = [], []
    stages = collections.defaultdict(list)
    for line in (folder / 'events.jsonl').read_text().splitlines():
        event = json.loads(line)
        if event['event'] == 'query':
            latency.append(event['timing']['end_to_end'])
            for key, value in event['timing'].items():
                stages[key].append(value)
        elif event['event'] == 'action':
            actions.append(event['executed'])
    warmup = result.get('warmup_queries_excluded', 1)
    jitter = np.sqrt(np.mean(np.diff(np.array(actions), axis=0) ** 2, axis=0)).tolist() if len(actions) > 1 else None
    return dict(case_index=index, model=label, group=case['group'], scene=case['scene']['task_name'],
                target=case['scene']['target'], reason=result['reason'], success=result['success'],
                valid=result['reason'] not in INVALID and result['status'] == 'completed',
                run_path=str(folder.resolve()), reused=reused, steps=result['steps'],
                latencies=latency[warmup:], stage_latencies={k: v[warmup:] for k, v in stages.items()},
                jitter_rms=jitter, result_sha256=digest(folder / 'result.json'))


def tables(manifest, rows, indices):
    cases = [manifest['cases'][i] for i in indices]
    groups = GROUPS + sorted({'scene/' + c['scene']['task_name'] for c in cases}) + sorted({'target/' + c['scene']['target'] for c in cases})
    def matches(x, group):
        if group.startswith('scene/'):
            return (x['scene']['task_name'] if isinstance(x['scene'], dict) else x['scene']) == group[6:]
        if group.startswith('target/'):
            return (x['scene']['target'] if isinstance(x['scene'], dict) else x['target']) == group[7:]
        return in_group(x, group)
    summary = []
    for model in manifest['models']:
        for group in groups:
            items = [r for r in rows if r['model'] == model and matches(r, group)]
            valid = [r for r in items if r['valid']]
            counts = collections.Counter(r['reason'] for r in items)
            latencies = [v for r in valid for v in r['latencies']]
            jitter = [r['jitter_rms'] for r in valid if r['jitter_rms'] is not None]
            summary.append(dict(model=model + ' / ' + group, model_id=model, group=group,
                planned=sum(matches(c, group) for c in cases), finished=len(items),
                denominator=len(valid), success_rate=sum(r['success'] for r in valid) / len(valid) if valid else None,
                **{k: counts[k] for k in REASONS}, reused=sum(r['reused'] for r in items),
                empty_mask_policy='continue', latency_n=len(latencies),
                latency_p50=float(np.percentile(latencies, 50)) if latencies else None,
                latency_p95=float(np.percentile(latencies, 95)) if latencies else None,
                jitter_rms=np.mean(jitter, axis=0).tolist() if jitter else None))
    paired, by = [], collections.defaultdict(dict)
    for row in rows:
        by[row['case_index']][row['model']] = row
    for a, b in itertools.combinations(manifest['models'], 2):
        for group in groups:
            pairs = [v for v in by.values() if a in v and b in v and v[a]['valid'] and v[b]['valid'] and matches(v[a], group)]
            counts = collections.Counter((v[a]['success'], v[b]['success']) for v in pairs)
            paired.append(dict(model_a=a, model_b=b, group=group, completed_pairs=len(pairs),
                both_success=counts[True, True], only_a=counts[True, False], only_b=counts[False, True], both_failed=counts[False, False],
                success_rate_delta_b_minus_a=(counts[False, True] - counts[True, False]) / len(pairs) if pairs else None))
    return summary, paired, sum(all(k in v and v[k]['valid'] for k in manifest['models']) for v in by.values())


def report(experiment, phase, cache=None):
    base = experiment / phase
    manifest = read(experiment / 'manifest.json')
    plan = read(base / 'plan.json')
    cache = {} if cache is None else cache
    with (base / 'reporter.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for path in (base / 'records').glob('*.json'):
            if str(path) not in cache:
                cache[str(path)] = read(path)
        rows = list(cache.values())
        summary, paired, triplets = tables(manifest, rows, plan['indices'])
        runner.save_json(base / 'summary.json', summary)
        runner.save_json(base / 'paired.json', paired)
        compact = [{k: v for k, v in row.items() if k not in ('latencies', 'stage_latencies')} for row in rows]
        runner.save_json(base / 'results.json', compact)
        for name, data, keys in [('summary', summary, list(summary[0])), ('results', compact, sorted({key for row in compact for key in row}) if compact else ['case_index', 'model'])]:
            with (base / (name + '.csv.tmp')).open('w') as f:
                writer = csv.DictWriter(f, fieldnames=keys)
                writer.writeheader(); writer.writerows(data)
            (base / (name + '.csv.tmp')).replace(base / (name + '.csv'))
        pool = read(base / 'pool.json') if (base / 'pool.json').exists() else {'status': 'prepared'}
        start = pool.get('start_time', time.time())
        new = sum(not r['reused'] for r in rows)
        runner.save_json(base / 'progress.json', dict(planned=len(plan['indices']) * len(manifest['models']),
            finished=len(rows), valid=sum(r['valid'] for r in rows), reused=len(rows)-new, newly_finished=new,
            completed_triplets=triplets, planned_cases=len(plan['indices']), status=pool['status'],
            new_rollouts_per_hour=new / max(time.time()-start, 1) * 3600 if 'start_time' in pool else None, updated_at=time.time(),
            latency_notice='Shared GPU concurrency; historical baseline latency comes from its original pool, not isolated speed.', notice=manifest['notice']))
        if phase == 'full':
            runner.save_json(experiment / 'summary.json', summary)
            shutil.copyfile(base / 'summary.csv', experiment / 'summary.csv')
    return len(rows)


class CachedAdapter:
    """Retain a strictly loaded policy; runner still resets every episode."""
    def __init__(self, factory):
        self.factory, self.adapter = factory, None
    def load(self, config):
        if self.adapter is None:
            self.adapter = self.factory()
            self.adapter.load(config)
            self.loaded_config = dict(config)
        elif self.loaded_config != config:
            raise ValueError('Cached adapter config changed')
    def __getattr__(self, key):
        return getattr(self.adapter, key)
    def close(self):
        self.adapter.reset()


def checked_backend(manifest, index, base):
    original = runner.GraspBackend
    class CheckedBackend(original):
        def reset(self, folder):
            import h5py
            identity = super().reset(folder)
            observation, _ = self.observe()
            case = manifest['cases'][index]
            with h5py.File(case['episode']['path'], 'r') as f:
                times = f['observations/sim_time'][:]
                frame = int(np.argmin(abs(times-observation.sim_time)))
                state = np.r_[f['observations/joint_pos'][frame], f['observations/gripper_qpos'][frame]]
                checks = dict(source_frame=frame, source_time=float(times[frame]), actual_time=float(observation.sim_time),
                    rgb_equal=bool(np.array_equal(f['observations/wrist_rgb'][frame], observation.rgb)),
                    mask_equal=bool(np.array_equal(f['observations/wrist_mask'][frame], observation.mask)),
                    state_max_abs=float(np.max(abs(state-observation.state))))
                if getattr(observation, 'eef_pos', None) is not None:
                    checks['eef_position_max_abs'] = float(np.max(abs(f['observations/eef_pos'][frame]-observation.eef_pos)))
                    checks['eef_quaternion_max_abs'] = float(np.max(abs(f['observations/eef_quat'][frame]-observation.eef_quat)))
            checks['passed'] = checks['rgb_equal'] and checks['mask_equal'] and checks['state_max_abs'] < 1e-5 and abs(checks['source_time']-observation.sim_time) < 1e-6 and checks.get('eef_position_max_abs', 0) < 1e-5 and checks.get('eef_quaternion_max_abs', 0) < 1e-5
            runner.save_json(folder / 'source-initial-check.json', checks)
            if not checks['passed']:
                raise ValueError('Frozen source initial observation mismatch: ' + str(checks))
            state = np.load(folder / 'initial-state.npy')
            comparisons = []
            for label in manifest['models']:
                other = base / 'runs' / f'case-{index:04d}-{label}'
                if base.name == 'full' and f'{index}:{label}' in manifest.get('reuse_runs', {}):
                    other = Path(manifest['reuse_runs'][f'{index}:{label}'])
                if other != folder and (other / 'initial-state.npy').exists():
                    equal = bool(np.array_equal(state, np.load(other / 'initial-state.npy')))
                    comparisons.append(dict(other=str(other), equal=equal))
                    if not equal:
                        raise ValueError('Complete simulator initial state mismatch: ' + str(other))
            runner.save_json(folder / 'pair-initial-check.json', dict(passed=True, comparisons=comparisons, initial_state_sha256=digest(folder / 'initial-state.npy')))
            return identity
    return CheckedBackend


def claim(base, worker):
    with (base / 'dispatch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        queue = read(base / 'queue.json')
        if queue['cursor'] >= len(queue['indices']):
            return None
        index = queue['indices'][queue['cursor']]
        queue['cursor'] += 1
        queue['claims'].append(dict(index=index, worker=worker, time=time.time()))
        runner.save_json(base / 'queue.json', queue)
        return index


def worker(experiment, phase, worker_id):
    import torch
    torch.set_num_threads(2)
    base, manifest = experiment / phase, read(experiment / 'manifest.json')
    cached = {label: CachedAdapter(REGISTRY[c['adapter']]) for label, c in manifest['models'].items()}
    original = runner.GraspBackend
    def status(**kwargs):
        runner.save_json(base / f'worker-{worker_id}-status.json', dict(pid=os.getpid(), worker=worker_id, updated_at=time.time(), **kwargs))
    try:
        status(status='starting')
        while not (base / 'STOP').exists():
            index = claim(base, worker_id)
            if index is None:
                break
            labels = list(manifest['models'])
            labels = labels[index % len(labels):] + labels[:index % len(labels)]
            for label in labels:
                if phase == 'full' and f'{index}:{label}' in manifest.get('reuse_runs', {}):
                    continue
                if (base / 'STOP').exists():
                    status(status='stopped'); return
                if shutil.disk_usage(base).free < 150 * 1024**3:
                    raise RuntimeError('Disk reserve under 150GiB')
                folder = base / 'runs' / f'case-{index:04d}-{label}'
                folder.mkdir(exist_ok=False)
                runner.save_json(folder / 'case.json', dict(case_index=index, model=label, group=manifest['cases'][index]['group'], worker=worker_id, gpu=os.environ['CUDA_VISIBLE_DEVICES']))
                status(status='running', case_index=index, model=label, run_id=folder.name)
                runner.GraspBackend = checked_backend(manifest, index, base)
                start = time.time()
                result = runner.run(config_for(manifest, index, label), folder, adapter_factory=lambda: cached[label])
                runner.GraspBackend = original
                row = collect_row(folder, index, label, manifest['cases'][index])
                row.update(seconds=time.time()-start, worker=worker_id, gpu=os.environ['CUDA_VISIBLE_DEVICES'])
                runner.save_json(base / 'records' / (folder.name + '.json'), row)
                print(json.dumps(dict(case=index, model=label, reason=result['reason'], seconds=row['seconds'])), flush=True)
                if result['reason'] in INVALID:
                    raise RuntimeError('Episode error/cancellation requires review: ' + str(folder))
        status(status='completed' if not (base / 'STOP').exists() else 'stopped')
    except BaseException as exc:
        runner.save_json(base / f'worker-{worker_id}-error.json', dict(error=str(exc), traceback=traceback.format_exc()))
        (base / 'STOP').touch(); status(status='error', error=str(exc)); raise
    finally:
        runner.GraspBackend = original


def supervise(experiment, phase, workers):
    base, manifest = experiment / phase, read(experiment / 'manifest.json')
    if not 1 <= workers <= 8:
        raise ValueError('Use one to eight explicitly allocated workers')
    if phase == 'full':
        smoke = read(experiment / 'smoke' / 'verification.json')
        if not smoke['passed'] or smoke['manifest_sha256'] != digest(experiment / 'manifest.json'):
            raise ValueError('Exact manifest requires a passing smoke verification')
    for label, contract in manifest['model_contracts'].items():
        cp = Path(manifest['models'][label]['checkpoint'])
        for name, sha in contract['checkpoint_files'].items():
            if digest(cp / name) != sha:
                raise RuntimeError('Checkpoint changed: ' + str(cp / name))
    for path, sha in manifest['frozen_code'].items():
        if digest(runner.ROOT / path) != sha:
            raise RuntimeError('Code changed since preparation: ' + path)
    if (base / 'queue.json').exists():
        raise FileExistsError('Existing queue requires manual review; no implicit resume')
    locks = []
    for path in (base / 'orchestrator.lock', Path('/tmp/vision-arm-validation.lock')):
        lock = path.open('a'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB); locks.append(lock)
    indices = read(base / 'plan.json')['indices']
    runner.save_json(base / 'queue.json', dict(indices=indices, cursor=0, claims=[]))
    start = time.time(); procs, logs, cache = [], [], {}
    for w in range(workers):
        gpu = [0, 2][w % 2]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), MUJOCO_EGL_DEVICE_ID=str(gpu), VISION_ARM_VALIDATION_LOCK=str(base / f'simulation-{w}.lock'))
        log = (base / f'worker-{w}.log').open('x'); logs.append(log)
        procs.append(subprocess.Popen([sys.executable, '-u', '-m', 'vision_arm.validation.comparison', 'worker', '--experiment', str(experiment), '--phase', phase, '--worker', str(w)], env=env, stdout=log, stderr=subprocess.STDOUT))
    last_report = 0
    while True:
        statuses = []
        for w, proc in enumerate(procs):
            path = base / f'worker-{w}-status.json'
            status = read(path) if path.exists() else {'status': 'starting'}
            statuses.append({**status, 'worker': w, 'gpu': [0, 2][w % 2], 'pid': proc.pid, 'exit_code': proc.poll()})
            if proc.poll() not in (None, 0) or (base / f'worker-{w}-error.json').exists():
                (base / 'STOP').touch()
        done = all(p.poll() is not None for p in procs)
        state = 'running' if not done else ('stopped_for_review' if (base / 'STOP').exists() else 'completed')
        runner.save_json(base / 'pool.json', dict(status=state, workers=statuses, start_time=start, updated_at=time.time(), global_platform_lock_held=True, independent_simulation_locks=True))
        if time.time()-last_report > 20 or done:
            count = report(experiment, phase, cache); last_report = time.time()
        if done:
            if state != 'completed' or count != len(indices) * len(manifest['models']):
                raise RuntimeError('Pool stopped with incomplete results; inspect preserved worker logs')
            break
        time.sleep(5)


def verify_smoke(experiment):
    base, manifest = experiment / 'smoke', read(experiment / 'manifest.json')
    evidence = []
    ffmpeg = shutil.which('ffmpeg')
    if not ffmpeg:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    for index in read(base / 'plan.json')['indices']:
        initial = None
        for label, model in manifest['models'].items():
            folder = base / 'runs' / f'case-{index:04d}-{label}'
            result = read(folder / 'result.json')
            if result['reason'] in INVALID or not read(folder / 'source-initial-check.json')['passed']:
                raise ValueError('Smoke episode invalid: ' + str(folder))
            state = np.load(folder / 'initial-state.npy')
            if initial is not None and not np.array_equal(initial, state):
                raise ValueError('Three-model full simulator initial state mismatch')
            initial = state
            chunks = sorted((folder / 'queries').glob('*.npz'))
            if not chunks:
                raise ValueError('Smoke must contain predictions')
            for query in chunks:
                with np.load(query) as data:
                    expected = manifest['model_contracts'][label]['chunk_size']
                    if data['raw_chunk'].shape != (expected, 7) or not np.isfinite(data['raw_chunk']).all():
                        raise ValueError('Invalid chunk')
            if model['adapter'] == 'direct_action_motion':
                with np.load(chunks[0]) as data:
                    if not np.array_equal(data['motion_increments'], np.zeros((5, 6))):
                        raise ValueError('Episode reset did not produce initial zero motion')
            video = subprocess.run([ffmpeg, '-v', 'error', '-i', str(folder / 'rollout.mp4'), '-f', 'null', '-'], capture_output=True, text=True)
            if video.returncode or video.stderr.strip():
                raise ValueError('Video decode failed: ' + video.stderr)
            evidence.append(dict(case_index=index, model=label, reason=result['reason'], queries=len(chunks), source_initial_passed=True, full_initial_state_equal=True, video_decode_passed=True, checkpoint_files=read(folder / 'checkpoint-files.json'), capabilities=read(folder / 'capabilities.json')))
    runner.save_json(base / 'verification.json', dict(passed=True, manifest_sha256=digest(experiment / 'manifest.json'), episodes=len(evidence), evidence=evidence, verified_at=time.time()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['supervise', 'worker', 'report', 'verify-smoke'])
    parser.add_argument('--experiment', required=True, type=Path)
    parser.add_argument('--phase', choices=['smoke', 'full'], default='smoke')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--worker', type=int, default=0)
    args = parser.parse_args()
    if args.command == 'supervise':
        supervise(args.experiment.resolve(), args.phase, args.workers)
    elif args.command == 'worker':
        worker(args.experiment.resolve(), args.phase, args.worker)
    elif args.command == 'report':
        report(args.experiment.resolve(), args.phase)
    else:
        verify_smoke(args.experiment.resolve())


if __name__ == '__main__':
    main()
