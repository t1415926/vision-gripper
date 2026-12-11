import fcntl
import json
import os
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
import pytest
from vision_arm.data_generation import batch
from scripts import collect_campaign as campaign


def fixture(root,count=6):
    entries=[{'scene_id':f'scene_{i}','planned':1,'batch_dir':str(root/'batches'/f'scene_{i}'),'status':'pending'} for i in range(count)]
    for entry in entries:
        path=Path(entry['batch_dir']);batch.save(path/'plan.json',{'source_sha256':{}})
        (path/'plan.sha256').write_text(batch.digest(path/'plan.json'))
    batch.save(root/'campaign.json',{'planned':count,'scenes':entries})
    batch.save(root/'campaign.sha256.json',{'sha256':batch.digest(root/'campaign.json')})
    return entries


def completed(path):
    batch.save(path/'summary.json',{'counts':{'success':1}})
    batch.save(path/'all-attempts.json',[{'attempt_id':path.name,'status':'success'}])
    batch.save(path/'successful-trajectories.json',[{'attempt_id':path.name,'status':'success'}])


def test_real_process_parallel_limit_gpu_failure_and_no_duplicates(tmp_path,monkeypatch):
    fixture(tmp_path)
    stub=tmp_path/'stub.py'
    stub.write_text('''import json, os, sys, time
from pathlib import Path
p=Path(sys.argv[1]);start=time.time()
with (p/'executions.txt').open('a') as f:f.write(str(os.getpid())+'\\n')
time.sleep(.25)
(p/'timing.json').write_text(json.dumps({'start':start,'end':time.time(),'gpu':os.environ['MUJOCO_EGL_DEVICE_ID'],'pid':os.getpid()}))
if p.name=='scene_1':sys.exit(2)
(p/'summary.json').write_text(json.dumps({'counts':{'success':1}}))
rows=[{'attempt_id':p.name,'status':'success'}]
for name in ('all-attempts.json','successful-trajectories.json'):(p/name).write_text(json.dumps(rows))
''')
    real_run=campaign.subprocess.run
    def execute(command,**kwargs):
        path=command[command.index('--output')+1]
        return real_run([sys.executable,str(stub),path],**kwargs)
    monkeypatch.setattr(campaign.subprocess,'run',execute)
    original=os.environ.get('MUJOCO_EGL_DEVICE_ID')
    result=campaign.run(tmp_path,reserve_gib=0,workers=2,gpus='1,3')
    assert result['counts']=={'success':5,'batch_error':1}
    assert not result['active_scenes'] and os.environ.get('MUJOCO_EGL_DEVICE_ID')==original
    events=[];devices=set();pids=set()
    for path in (tmp_path/'batches').iterdir():
        value=batch.read(path/'timing.json');events.extend([(value['start'],1),(value['end'],-1)])
        devices.add(value['gpu']);pids.add(value['pid'])
        state=batch.read(tmp_path/'scene-status'/(path.name+'.json'))
        assert value['gpu']==state['gpu_id']=={0:'1',1:'3'}[state['worker_id']]
        assert len((path/'executions.txt').read_text().splitlines())==1
    current=peak=0
    for _,delta in sorted(events):current+=delta;peak=max(peak,current)
    assert peak==2 and current==0 and len(pids)==6 and devices=={'1','3'}
    before={str(p):p.read_bytes() for p in (tmp_path/'batches').rglob('executions.txt')}
    campaign.run(tmp_path,reserve_gib=0,workers=3,gpus='3')
    assert before=={str(p):p.read_bytes() for p in (tmp_path/'batches').rglob('executions.txt')}
    assert len(batch.read(tmp_path/'successful-trajectories.json'))==5


def test_pause_stops_new_dispatch_and_resume(tmp_path,monkeypatch):
    fixture(tmp_path,4);barrier=threading.Barrier(2);calls=[];guard=threading.Lock()
    def pause(command,**kwargs):
        path=Path(command[command.index('--output')+1])
        with guard:calls.append(path.name)
        barrier.wait(timeout=5)
        (tmp_path/'STOP').touch()
        batch.save(path/'summary.json',{'counts':{'pending':1}})
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(campaign.subprocess,'run',pause)
    result=campaign.run(tmp_path,reserve_gib=0,workers=2,gpus='3')
    assert len(calls)==2 and result['remaining']==4
    assert not (tmp_path/'finished.json').exists()
    (tmp_path/'STOP').unlink()
    def finish(command,**kwargs):
        path=Path(command[command.index('--output')+1]);completed(path)
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(campaign.subprocess,'run',finish)
    assert campaign.run(tmp_path,reserve_gib=0,workers=2,gpus='3')['remaining']==0


def test_duplicate_or_stale_plan_rejected_before_any_dispatch(tmp_path,monkeypatch):
    entries=fixture(tmp_path,2)
    monkeypatch.setattr(campaign.subprocess,'run',lambda *a,**k:pytest.fail('Must not start'))
    source=tmp_path/'changed.py';source.write_text('changed')
    p=Path(entries[0]['batch_dir'])/'plan.json';batch.save(p,{'source_sha256':{str(source):'incorrect'}})
    p.with_suffix('.sha256').write_text(batch.digest(p))
    with pytest.raises(ValueError,match='Source/config changed'):campaign.run(tmp_path,workers=2)
    m=batch.read(tmp_path/'campaign.json');m['scenes'][1]['batch_dir']=m['scenes'][0]['batch_dir']
    batch.save(tmp_path/'campaign.json',m);batch.save(tmp_path/'campaign.sha256.json',{'sha256':batch.digest(tmp_path/'campaign.json')})
    with pytest.raises(ValueError,match='Duplicate'):campaign.check(tmp_path)


def test_second_coordinator_rejected(tmp_path):
    fixture(tmp_path)
    with (tmp_path/'campaign.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):campaign.run(tmp_path,workers=2)


def test_worker_launch_exception_does_not_stop_other_scenes(tmp_path,monkeypatch):
    fixture(tmp_path,3)
    def execute(command,**kwargs):
        path=Path(command[command.index('--output')+1])
        if path.name=='scene_0':raise OSError('injected worker launch failure')
        completed(path);return SimpleNamespace(returncode=0)
    monkeypatch.setattr(campaign.subprocess,'run',execute)
    assert campaign.run(tmp_path,reserve_gib=0,workers=2)['counts']=={'batch_error':1,'success':2}


@pytest.mark.parametrize('workers,gpus',[(0,'3'),(65,'3'),(2,''),(2,'-1'),(2,'1,a')])
def test_invalid_configuration(tmp_path,workers,gpus):
    with pytest.raises(ValueError):campaign.run(tmp_path,workers=workers,gpus=gpus)
