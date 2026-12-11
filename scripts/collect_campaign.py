"""Bounded parallel scene-sharded collection. Individual failures are retained and skipped."""
import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from collections import deque
import math
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from vision_arm.data_generation.batch import ROOT, now, read, save, plan
from vision_arm.data_generation.layouts import _registry
from scripts.register_scene import register


def prepare(expanded, output):
    source=read(Path(expanded)/'manifest.json')
    root=Path(output).resolve();root.mkdir(parents=True,exist_ok=False)
    save(root/'environment-manifest.json',source)
    entries=[]
    # All registration precedes ALL plan snapshots; no registry changes during collection.
    for scene in source['scenes']:
        spec=scene['spec'];name=spec['scene_id'];bindings=scene['expert_bindings']
        entry={'scene_id':name,'objects':len(spec['objects']),'planned':len(bindings)*len(spec['splits']['train']),
               'batch_dir':str(root/'batches'/name),'status':'pending'}
        try:
            existing=read(ROOT/'configs/scenes/layouts.json')
            if name in existing:
                if existing[name].get('spec')!=spec: raise ValueError('Existing scene differs; use a new scene_id')
            else: register(spec,True)
            entry['registered']=True
        except Exception as exc:
            entry.update(status='scene_setup_error',reason=f'{type(exc).__name__}: {exc}')
        entries.append(entry)
    _registry.cache_clear()
    for scene,entry in zip(source['scenes'],entries):
        if entry['status']!='pending':continue
        try:
            grouped={}
            for target,binding in scene['expert_bindings'].items():
                grouped.setdefault((binding['expert'],tuple(binding['plugins'])),[]).append(target)
            jobs=[{'config':'configs/data_generation/'+entry['scene_id']+'.yaml',
                'initial_states':scene['spec']['splits']['train'],'targets':targets,'expert':expert,
                'plugins':list(plugins),'repeat':1} for (expert,plugins),targets in grouped.items()]
            config=root/'configs'/(entry['scene_id']+'.json');save(config,{'name':entry['scene_id']+'_train','jobs':jobs})
            payload=plan(config,entry['batch_dir']);entry['batch_id']=payload['batch_id']
        except Exception as exc:entry.update(status='scene_setup_error',reason=f'{type(exc).__name__}: {exc}')
    manifest={'version':1,'created_at':now(),'root':str(root),'split':'train','recipe_sha256':source['recipe_sha256'],
              'planned':sum(e['planned'] for e in entries),'scenes':entries}
    save(root/'campaign.json',manifest)
    save(root/'campaign.sha256.json',{'sha256':hashlib.sha256((root/'campaign.json').read_bytes()).hexdigest()})
    return status(root)


def status(output):
    root=Path(output).resolve();manifest=read(root/'campaign.json');counts={};catalog=[];active=[]
    for entry in manifest['scenes']:
        summary=Path(entry['batch_dir'])/'summary.json'
        statefile=root/'scene-status'/(entry['scene_id']+'.json')
        state=read(statefile) if statefile.exists() else entry
        if state.get('status')=='running': active.append({'scene_id':entry['scene_id'], 'worker_id':state.get('worker_id'), 'gpu_id':state.get('gpu_id')})
        if entry['status']=='scene_setup_error':parts={'scene_setup_error':entry['planned']}
        elif summary.exists():parts=read(summary)['counts']
        else:parts={'pending':entry['planned']}
        if state.get('status')=='batch_error':
            # Fatal batch setup failure is skipped by the campaign, with its log retained.
            parts['batch_error']=parts.pop('pending',0)+parts.pop('collecting',0)+parts.pop('processing',0)+parts.pop('saved',0)
        for key,value in parts.items():counts[key]=counts.get(key,0)+value
        catalog.append({**entry,'execution':state,'counts':parts,
            'all_attempts_index':str(Path(entry['batch_dir'])/'all-attempts.json'),
            'success_index':str(Path(entry['batch_dir'])/'successful-trajectories.json')})
    report={'updated_at':now(),'planned':manifest['planned'],'counts':counts,
        'remaining':sum(counts.get(s,0) for s in ('pending','collecting','saved','processing')),
        'free_bytes':shutil.disk_usage(root).free,'active_scenes':active}
    save(root/'status.json',report);save(root/'index-catalog.json',catalog)
    return report


def check(output):
    """Read-only check before any worker or tmux session is started."""
    root=Path(output).resolve();manifest=read(root/'campaign.json')
    if hashlib.sha256((root/'campaign.json').read_bytes()).hexdigest()!=read(root/'campaign.sha256.json')['sha256']:
        raise ValueError('Campaign manifest changed')
    names=[e['scene_id'] for e in manifest['scenes']]
    directories=[str(Path(e['batch_dir']).resolve()) for e in manifest['scenes']]
    if len(set(names))!=len(names) or len(set(directories))!=len(directories):
        raise ValueError('Duplicate scene or batch directory')
    sources={}
    for entry in manifest['scenes']:
        if entry['status']=='scene_setup_error':continue
        path=Path(entry['batch_dir'])/'plan.json'
        if hashlib.sha256(path.read_bytes()).hexdigest()!=path.with_suffix('.sha256').read_text().strip():
            raise ValueError('Batch plan changed: '+entry['scene_id'])
        for name,expected in read(path)['source_sha256'].items():
            if name in sources and sources[name]!=expected:raise ValueError('Inconsistent source snapshots: '+name)
            sources[name]=expected
    for name,expected in sources.items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=expected:
            raise ValueError('Source/config changed; prepare a new campaign: '+name)
    return manifest


def gpu_ids(value):
    ids=value.split(',') if isinstance(value,str) else list(value)
    if not ids or any(not str(g).isdigit() for g in ids):raise ValueError('GPU ids must be comma-separated nonnegative integers')
    return [str(int(g)) for g in ids]


def _scene_worker(entry, root, timeout, gpu, lock_fd):
    logpath=root/'logs'/(entry['scene_id']+'.log')
    environment=os.environ.copy();environment['MUJOCO_EGL_DEVICE_ID']=gpu
    # Do not change CUDA_VISIBLE_DEVICES: EGL ids refer to the host device enumeration.
    with logpath.open('a') as log:
        return subprocess.run([sys.executable,'scripts/batch_dataset.py','run','--output',entry['batch_dir'],
            '--worker-timeout',str(timeout),'--stop-file',str(root/'STOP')],cwd=ROOT,env=environment,
            stdout=log,stderr=subprocess.STDOUT,pass_fds=(lock_fd,)).returncode


def run(output, timeout=300, reserve_gib=100, workers=1, gpus='3'):
    if type(workers) is not int or not 1<=workers<=64:raise ValueError('workers must be 1..64')
    if not math.isfinite(timeout) or timeout<=0 or not math.isfinite(reserve_gib) or reserve_gib<0:
        raise ValueError('Invalid timeout/disk reserve')
    devices=gpu_ids(gpus)
    root=Path(output).resolve()
    with (root/'campaign.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        manifest=check(root)
        run_id=str(time.time_ns())
        slots={i:devices[i%len(devices)] for i in range(workers)}
        save(root/'runs'/(run_id+'.json'),{'pid':os.getpid(),'started_at':now(),'timeout_seconds':timeout,
             'reserve_gib':reserve_gib,'workers':workers,'gpu_ids':devices,'worker_gpu_mapping':slots})
        queue=deque()
        for entry in manifest['scenes']:
            statefile=root/'scene-status'/(entry['scene_id']+'.json')
            if entry['status']=='scene_setup_error':continue
            if statefile.exists() and read(statefile)['status'] in ('complete','batch_error'):continue
            queue.append(entry)
        (root/'logs').mkdir(exist_ok=True)
        available=deque(range(workers));running={};paused=False
        last_report=time.monotonic()

        def should_pause():
            nonlocal paused
            if paused:return True
            reason=None
            if (root/'STOP').exists():reason='STOP requested'
            elif shutil.disk_usage(root).free < reserve_gib*1024**3:
                reason='disk reserve reached';(root/'STOP').touch()
            if reason:
                paused=True;save(root/'paused.json',{'at':now(),'reason':reason})
            return paused

        def finish(future):
            entry,slot,started=running.pop(future)
            detail=None
            try:code=future.result()
            except Exception as exc:code=-1;detail=f'{type(exc).__name__}: {exc}'
            # Nonzero failures stay failures even if another worker requested a pause.
            state={'status':'batch_error' if code else 'paused' if (root/'STOP').exists() else 'complete',
                'started_at':started,'finished_at':now(),'returncode':code,'worker_id':slot,'gpu_id':slots[slot],
                'log':str(root/'logs'/(entry['scene_id']+'.log'))}
            if detail:state['reason']=detail
            save(root/'scene-status'/(entry['scene_id']+'.json'),state)
            available.append(slot)
            print(now(),'END',entry['scene_id'],'worker',slot,'exit',code,flush=True)

        # Threads only supervise isolated batch processes. Only this main thread writes campaign state.
        with ThreadPoolExecutor(max_workers=workers) as pool:
            try:
                while queue or running:
                    while queue and available and not should_pause():
                        entry=queue.popleft();slot=available.popleft();started=now()
                        save(root/'scene-status'/(entry['scene_id']+'.json'),{'status':'running','started_at':started,
                             'worker_id':slot,'gpu_id':slots[slot]})
                        print(now(),'START',entry['scene_id'],'worker',slot,'gpu',slots[slot],flush=True)
                        future=pool.submit(_scene_worker,entry,root,timeout,slots[slot],lock.fileno())
                        running[future]=(entry,slot,started)
                    if not running:break
                    done,_=wait(running,timeout=1,return_when=FIRST_COMPLETED)
                    for future in done:finish(future)
                    should_pause()
                    if done or time.monotonic()-last_report>=30:
                        snapshot=status(root)
                        print(now(),'PROGRESS',snapshot['counts'],'active',snapshot['active_scenes'],flush=True)
                        last_report=time.monotonic()
            except BaseException:
                (root/'STOP').touch()
                save(root/'paused.json',{'at':now(),'reason':'Scheduler interrupted; stop after current attempts'})
                for future in list(running):
                    try:future.result()
                    except Exception:pass
                    finish(future)
                status(root)
                raise
        result=status(root)
        if result['remaining']==0:
            attempts=[];successes=[]
            for entry in manifest['scenes']:
                path=Path(entry['batch_dir'])
                if (path/'all-attempts.json').exists():attempts.extend(read(path/'all-attempts.json'))
                if (path/'successful-trajectories.json').exists():successes.extend(read(path/'successful-trajectories.json'))
            save(root/'all-attempts.json',attempts);save(root/'successful-trajectories.json',successes)
            save(root/'finished.json',result)
        return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('prepare');a.add_argument('--expanded',required=True);a.add_argument('--output',required=True)
    a=sub.add_parser('run');a.add_argument('--output',required=True);a.add_argument('--timeout',type=float,default=300);a.add_argument('--reserve-gib',type=float,default=100)
    a.add_argument('--workers',type=int,default=4);a.add_argument('--gpus',default='0,1,2,3')
    a=sub.add_parser('check');a.add_argument('--output',required=True)
    a=sub.add_parser('status');a.add_argument('--output',required=True)
    a=p.parse_args()
    if a.command=='prepare':result=prepare(a.expanded,a.output)
    elif a.command=='run':result=run(a.output,a.timeout,a.reserve_gib,a.workers,a.gpus)
    elif a.command=='check':result={'valid':True,'planned':check(a.output)['planned']}
    else:result=status(a.output)
    print(json.dumps(result,indent=2))
