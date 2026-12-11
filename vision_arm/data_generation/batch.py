"""Immutable plans, serial isolated workers, durable journal and resumable postprocessing."""
from pathlib import Path
from dataclasses import replace
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
import subprocess
import signal
import sys
import time
import uuid
import yaml
from .config import load_config, config_from_dict
from .layouts import get_layout, split_for
from .experts.registry import create, UnsupportedExpert
from .experts.geometry import UnsupportedTarget

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = Path('/aidata/Dts')
TERMINAL = {'success', 'failure', 'skipped', 'interrupted', 'collection_error', 'quality_failed'}

def now(): return datetime.now(timezone.utc).isoformat()
def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path): return json.loads(Path(path).read_text())

def save(path, value):
    """Replace derived state atomically; append-only events retain every prior state."""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    with temp.open('x') as f:
        json.dump(value, f, indent=2, allow_nan=False); f.flush(); os.fsync(f.fileno())
    os.replace(temp, path)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try: os.fsync(fd)
    finally: os.close(fd)

def plan(config_path, output):
    spec = yaml.safe_load(Path(config_path).read_text())
    if set(spec) != {'name', 'jobs'} or not isinstance(spec['jobs'], list) or not spec['jobs']:
        raise ValueError('Batch requires name and nonempty jobs')
    batch_id = uuid.uuid4().hex
    rows = []
    for job in spec['jobs']:
        if set(job)-{'config','targets','initial_states','expert','repeat','plugins'}:
            raise ValueError('Unknown job fields')
        count = job.get('repeat',1)
        if type(count) is not int or count < 1: raise ValueError('repeat must be positive integer')
        cfg = load_config(ROOT/job['config'])
        layout = get_layout(cfg.task_name) if cfg.task_name != 'cube_tabletop' else None
        for state in job.get('initial_states',[cfg.initial_state]):
            split = split_for(layout,state) if layout else ('debug' if state in (0,1) else 'unspecified')
            if split == 'test' or split == 'unspecified': raise ValueError('Frozen test / unspecified legacy state prohibited')
            for target in job.get('targets',[cfg.target]):
                for repeat in range(count):
                    raw = cfg.to_dict(); raw.update(initial_state=state,target=target)
                    rows.append({'attempt_id':f'{len(rows)+1:04d}-{uuid.uuid4().hex[:12]}',
                        'config':raw, 'expert':job.get('expert','geometry-fsm-v4'),
                        'plugins':job.get('plugins',[]), 'repeat_index':repeat,'split':split})
    out = Path(output).resolve()
    if OUTPUT_ROOT not in out.parents: raise ValueError('Batch output must be under /aidata/Dts')
    out.mkdir(parents=True, exist_ok=False)
    # Runtime sources/configs are pinned; resuming with changed code requires a new batch.
    files = [p for folder in ('vision_arm','configs','scripts') for p in (ROOT/folder).rglob('*')
             if p.is_file() and p.suffix in ('.py','.json','.yaml','.bddl','.sh')]
    sources = {str(p.relative_to(ROOT)):digest(p) for p in files}
    payload={'version':1,'batch_id':batch_id,'name':spec['name'],'created_at':now(),
             'source_spec':spec,'source_sha256':sources,'attempts':rows}
    save(out/'plan.json',payload)
    (out/'plan.sha256').write_text(digest(out/'plan.json')+'\n')
    return payload

def event(root, state, status, **fields):
    state.update(status=status, updated_at=now(), **fields)
    folder=root/'records'/state['attempt_id']; folder.mkdir(parents=True,exist_ok=True)
    save(folder/(str(time.time_ns())+'-'+uuid.uuid4().hex[:8]+'.json'),state)
    save(root/'states'/(state['attempt_id']+'.json'),state)

def indices(root, payload):
    states = []
    for row in payload['attempts']:
        path=root/'states'/(row['attempt_id']+'.json')
        states.append(read(path) if path.exists() else {**row,'status':'pending'})
    save(root/'all-attempts.json',states)
    save(root/'successful-trajectories.json',[s for s in states if s['status']=='success'])
    counts={status:sum(s['status']==status for s in states) for status in sorted({s['status'] for s in states})}
    save(root/'summary.json',{'batch_id':payload['batch_id'],'updated_at':now(),'counts':counts,
        'planned':len(states),'collection_seconds':sum(s.get('collection_seconds',0) for s in states),
        'processing_seconds':sum(s.get('processing_seconds',0) for s in states)})
    return counts

def recover_result(run):
    """Recover a closed published file, never promote partial/unconfirmed data."""
    if (run/'result.json').exists(): return read(run/'result.json')
    files=list((run/'episodes').glob('*.h5'))
    if not files: return None
    if len(files)!=1: raise ValueError('Ambiguous published files')
    from vision_arm.datasets.reader import validate_file
    from vision_arm.datasets.writer import atomic_json
    report=validate_file(files[0]); m=report['metadata']
    result={'episode_id':m['episode_id'],'path':str(files[0]),'status':'published',
        'custom_success':m['custom_success'],'trajectory_status':m['trajectory_status'],
        'termination_reason':m['termination_reason'],'recovered_publication':True}
    atomic_json(run/'result.json',result)
    return result

def process(run):
    from scripts.validate_collected_episode import audit
    from scripts.inspect_episode import inspect
    result=recover_result(run)
    if not result or not result.get('path'): raise ValueError('No published trajectory')
    from .visibility import check_file, require_visible
    visibility = check_file(result['path'])
    save(run/'initial-visibility-audit.json', visibility)
    require_visible(visibility)  # Recheck even when other audits/previews are cached.
    source_hash=digest(result['path'])
    audits=run/'batch-audit.json'
    if audits.exists():
        a=read(audits)
        if a['source_sha256']!=source_hash: raise ValueError('Trajectory changed after audit')
    else:
        a={'source_sha256':source_hash,'report':audit(run)}; save(audits,a)
    # Keep interrupted/failed derived outputs; next export gets a new directory.
    previews=sorted(run.glob('preview-*/quality.json'))
    quality=None
    for p in previews:
        q=read(p)
        if q.get('source_sha256')==source_hash and q.get('source_unchanged') and q['visualization']['status']=='pass' and all(Path(v['path']).is_file() for v in q['visualization'].get('videos',[])):
            quality=q; preview=p.parent; break
    if quality is None:
        preview=run/('preview-'+uuid.uuid4().hex)
        quality=inspect(result['path'],preview)
    valid=quality['data_status']=='valid' and quality['source_unchanged']
    outcome={'result':result,'audit':str(audits),'preview':str(preview),'source_sha256':source_hash,
        'data_valid':bool(valid),'video_status':quality['visualization']['status'],
        'quality':str(preview/'quality.json')}
    save(run/'postprocess.json',outcome)
    if not valid: raise ValueError('Data quality failed: '+str(preview))
    if quality['visualization']['status']!='pass': raise RuntimeError('Video export failed: '+str(preview))
    return outcome

def worker(command, *, log, lock_fd, timeout=None):
    """Bound a worker and its encoder descendants; keep the batch lock inherited."""
    if timeout is None:
        return subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                              pass_fds=(lock_fd,)).returncode
    with subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                          pass_fds=(lock_fd,), start_new_session=True) as child:
        try:
            return child.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            log.write(f'\nWORKER_TIMEOUT after {timeout} seconds; terminating process group\n'); log.flush()
            try: os.killpg(child.pid, signal.SIGTERM)
            except ProcessLookupError: pass
            try: child.wait(timeout=5)
            except subprocess.TimeoutExpired: pass
            try: os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError: pass
            child.wait()
            return 124


def run_batch(output, *, limit=None, pause_after_saved=0, worker_timeout=None, stop_file=None):
    root=Path(output).resolve()
    with (root/'batch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        payload=read(root/'plan.json')
        if digest(root/'plan.json')!=(root/'plan.sha256').read_text().strip(): raise ValueError('Plan hash mismatch')
        for name, expected in payload['source_sha256'].items():
            if digest(ROOT/name)!=expected: raise ValueError('Source/config changed since planning: '+name)
        if worker_timeout is not None and worker_timeout <= 0: raise ValueError('worker_timeout must be positive')
        processed=0
        indices(root,payload)
        for row in payload['attempts']:
            if stop_file and Path(stop_file).exists(): break
            state_path=root/'states'/(row['attempt_id']+'.json')
            state=read(state_path) if state_path.exists() else dict(row)
            if state.get('status') in TERMINAL: continue
            if limit is not None and processed>=limit: break
            run=root/'attempts'/row['attempt_id']; state['directory']=str(run)
            try:
                result=recover_result(run)
                if result is None and run.exists():
                    event(root,state,'interrupted',reason='Existing incomplete collection preserved; no automatic recollection')
                    continue
                if result is None:
                    try:
                        cfg=config_from_dict(row['config'])
                        create(row['expert'],cfg,row['plugins'])
                    except (ValueError, UnsupportedExpert, UnsupportedTarget) as exc:
                        event(root,state,'skipped',reason=str(exc)); continue
                    event(root,state,'collecting',started_at=now())
                    start=time.monotonic()
                    logfile=root/(row['attempt_id']+'-collection.log')
                    with logfile.open('a') as log:
                        code=worker([sys.executable,'scripts/batch_dataset.py','worker-collect',str(root),row['attempt_id']],
                            log=log, lock_fd=lock.fileno(), timeout=worker_timeout)
                    state['collection_seconds']=time.monotonic()-start
                    state['collection_returncode']=code
                    result=recover_result(run)
                    if result is None:
                        event(root,state,'collection_error',reason=read(run/'error.json') if (run/'error.json').exists() else f'worker exit {code}')
                        continue
                    event(root,state,'saved',result=result)
                    if pause_after_saved:
                        save(root/'diagnostic-pause.json', {'pid':os.getpid(),'attempt_id':row['attempt_id'],'at':now()})
                        print('PAUSED_AFTER_SAVED '+row['attempt_id'],flush=True)
                        time.sleep(pause_after_saved)
                if not result.get('path'):
                    event(root,state,'skipped',result=result,reason=result.get('detail','No trajectory')); continue
                event(root,state,'processing',result=result)
                start=time.monotonic()
                with (root/(row['attempt_id']+'-processing.log')).open('a') as log:
                    code=worker([sys.executable,'scripts/batch_dataset.py','worker-process',str(run)],
                        log=log, lock_fd=lock.fileno(), timeout=worker_timeout)
                state['processing_seconds']=state.get('processing_seconds',0)+time.monotonic()-start
                post=read(run/'postprocess.json') if (run/'postprocess.json').exists() else None
                if code:
                    event(root,state,'quality_failed' if post and not post['data_valid'] else 'processing_error',
                        reason=f'Postprocessing exit {code}; see processing log',postprocess=post)
                else:
                    event(root,state,'success' if result['custom_success'] else 'failure',postprocess=post,
                        reason=result.get('detail') or result['termination_reason'])
            except Exception as exc:
                event(root,state,'processing_error',reason=f'{type(exc).__name__}: {exc}')
            finally:
                processed+=1
                counts=indices(root,payload)
                print(row['attempt_id'],state.get('status'),counts,flush=True)
        return indices(root,payload)

def collect_worker(root, attempt_id):
    row=next(r for r in read(Path(root)/'plan.json')['attempts'] if r['attempt_id']==attempt_id)
    from .collector import collect_episode
    return collect_episode(config_from_dict(row['config']),Path(root)/'attempts'/attempt_id,
        expert_name=row['expert'],plugins=row['plugins'])
