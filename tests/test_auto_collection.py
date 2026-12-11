import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from vision_arm.data_generation import batch
from scripts import collect_campaign as campaign


def test_worker_timeout_and_next_worker(tmp_path):
    with (tmp_path/'lock').open('a') as lock,(tmp_path/'log').open('a') as log:
        start=time.monotonic()
        assert batch.worker([sys.executable,'-c','import time;time.sleep(60)'],log=log,lock_fd=lock.fileno(),timeout=.1)==124
        assert time.monotonic()-start<7
        assert batch.worker([sys.executable,'-c','pass'],log=log,lock_fd=lock.fileno(),timeout=5)==0
    assert 'WORKER_TIMEOUT' in (tmp_path/'log').read_text()


def campaign_fixture(root):
    entries=[]
    for name in ('failed_scene','next_scene'):
        entries.append({'scene_id':name,'planned':2,'batch_dir':str(root/'batches'/name),'status':'pending'})
    for entry in entries:
        folder=Path(entry['batch_dir'])
        batch.save(folder/'plan.json',{'source_sha256':{}})
        (folder/'plan.sha256').write_text(batch.digest(folder/'plan.json'))
    batch.save(root/'campaign.json',{'planned':4,'scenes':entries})
    batch.save(root/'campaign.sha256.json',{'sha256':batch.digest(root/'campaign.json')})
    return entries


def test_campaign_batch_failure_continues_and_does_not_retry(tmp_path,monkeypatch):
    entries=campaign_fixture(tmp_path);calls=[]
    def run(command,**kwargs):
        name=Path(command[command.index('--output')+1]).name;calls.append(name)
        if name=='failed_scene':return SimpleNamespace(returncode=2)
        path=Path(entries[1]['batch_dir'])
        batch.save(path/'summary.json',{'counts':{'success':1,'failure':1}})
        batch.save(path/'all-attempts.json',[{'attempt_id':'one'},{'attempt_id':'two'}])
        batch.save(path/'successful-trajectories.json',[{'attempt_id':'one'}])
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(campaign.subprocess,'run',run)
    result=campaign.run(tmp_path,reserve_gib=0)
    assert calls==['failed_scene','next_scene']
    assert result['remaining']==0 and result['counts']=={'batch_error':2,'success':1,'failure':1}
    campaign.run(tmp_path,reserve_gib=0)
    assert len(calls)==2 and (tmp_path/'finished.json').exists()


def test_stop_prevents_starting_next_scene(tmp_path,monkeypatch):
    campaign_fixture(tmp_path);(tmp_path/'STOP').touch()
    monkeypatch.setattr(campaign.subprocess,'run',lambda *a,**k:(_ for _ in ()).throw(AssertionError('Must not run')))
    assert campaign.run(tmp_path,reserve_gib=0)['remaining']==4
    assert not (tmp_path/'finished.json').exists()


def test_attempt_timeout_skips_to_next_attempt(tmp_path,monkeypatch):
    cfg=batch.load_config('configs/data_generation/cube_pair_wide.yaml').to_dict()
    rows=[{'attempt_id':str(i),'config':cfg,'expert':'geometry-fsm-v4','plugins':[]} for i in range(2)]
    batch.save(tmp_path/'plan.json',{'batch_id':'test','attempts':rows,'source_sha256':{}})
    (tmp_path/'plan.sha256').write_text(batch.digest(tmp_path/'plan.json'))
    calls=[]
    def worker(command,**kwargs):calls.append(command[-1]);return 124
    monkeypatch.setattr(batch,'worker',worker)
    assert batch.run_batch(tmp_path,worker_timeout=1)=={'collection_error':2}
    assert calls==['0','1']
