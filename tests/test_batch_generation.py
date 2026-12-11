import json
from pathlib import Path
from types import SimpleNamespace
import pytest
import yaml
from vision_arm.data_generation import batch as b
from vision_arm.data_generation.experts import registry
from vision_arm.data_generation.layouts import collection_plan

@pytest.fixture
def planned(tmp_path, monkeypatch):
    monkeypatch.setattr(b,'OUTPUT_ROOT',tmp_path)
    spec={'name':'test','jobs':[{'config':'configs/data_generation/cube_pair_wide.yaml',
          'initial_states':[0],'targets':['cube_1','cube_2'],'repeat':2}]}
    cfg=tmp_path/'batch.yaml';cfg.write_text(yaml.safe_dump(spec))
    root=tmp_path/'batch';payload=b.plan(cfg,root)
    return root,payload,cfg

def test_plan_repeat_identity_and_frozen_split(planned):
    root,p,cfg=planned
    assert len(p['attempts'])==4 and len({x['attempt_id'] for x in p['attempts']})==4
    assert {x['split'] for x in p['attempts']}=={'debug'}
    spec=yaml.safe_load(cfg.read_text());spec['jobs'][0]['initial_states']=[17];cfg.write_text(yaml.safe_dump(spec))
    with pytest.raises(ValueError,match='Frozen test'):b.plan(cfg,root.parent/'forbidden')

def test_unverified_development_is_planned():
    rows=collection_plan(['dev_grasp_box_0_v4c'], 'debug')
    assert len(rows)==1 and rows[0]['target']=='target'

def test_plugin_expert_requires_no_scheduler_change(tmp_path,monkeypatch):
    name='batch_test_plugin'
    (tmp_path/(name+'.py')).write_text('from vision_arm.data_generation.experts.registry import register\n'
        'class NewExpert:\n version="test-v1"\n phase=0\n stage="settle"\n'
        ' def __init__(self, config): self.config=config\n'
        ' def reset(self, target): self.target=target\n'
        ' def act(self, observation, truth): return [0,0,0,0,0,0,-1]\n'
        'register("test-plugin", NewExpert)\n')
    monkeypatch.syspath_prepend(str(tmp_path))
    expert=registry.create('test-plugin',object(),[name]);expert.reset('target')
    assert expert.act(None,None)[-1]==-1 and registry.describe(expert,'target')['geometry'] is None
    with pytest.raises(ValueError):registry.register('test-plugin',object)
    with pytest.raises(registry.UnsupportedExpert):registry.create('not-registered',None)

def test_resume_saved_and_incomplete_no_recollection(planned,monkeypatch):
    root,p,_=planned
    rows=p['attempts']
    # Saved episode, incomplete collection, unsupported expert, completed failure.
    run=root/'attempts'/rows[0]['attempt_id'];run.mkdir(parents=True)
    b.save(run/'result.json',{'path':str(run/'existing.h5'),'custom_success':True,'termination_reason':'custom_success'})
    (run/'existing.h5').write_bytes(b'untouched')
    incomplete=root/'attempts'/rows[1]['attempt_id'];incomplete.mkdir(parents=True)
    (incomplete/'partial').write_bytes(b'preserve')
    rows[2]['expert']='not-registered'
    b.event(root,dict(rows[3]),'failure',reason='previous failure')
    b.save(root/'plan.json',p);(root/'plan.sha256').write_text(b.digest(root/'plan.json'))
    calls=[]
    def execute(command,**kwargs):
        calls.append(command)
        assert 'worker-process' in command
        b.save(run/'postprocess.json',{'data_valid':True,'video_status':'pass'})
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(b.subprocess,'run',execute)
    assert b.run_batch(root)=={'failure':1,'interrupted':1,'skipped':1,'success':1}
    before={f:str(f.stat().st_mtime_ns) for f in (root/'states').glob('*.json')}
    b.run_batch(root)
    assert len(calls)==1
    assert before=={f:str(f.stat().st_mtime_ns) for f in (root/'states').glob('*.json')}
    assert (run/'existing.h5').read_bytes()==b'untouched'
    assert (incomplete/'partial').read_bytes()==b'preserve'
    assert len(b.read(root/'successful-trajectories.json'))==1

def test_plan_tamper_rejected(planned):
    root,p,_=planned;p['name']='changed';b.save(root/'plan.json',p)
    with pytest.raises(ValueError,match='Plan hash'):b.run_batch(root)

def test_recover_closed_publication_not_partial(tmp_path):
    from test_dataset_io import populated
    w,d,m=populated(tmp_path,success=True);path,_=w.finalize(m)
    recovered=b.recover_result(tmp_path)
    assert recovered['path']==str(path) and recovered['recovered_publication']
    assert b.recover_result(tmp_path)==recovered
    assert b.recover_result(tmp_path/'absent') is None

def test_processing_error_resumes_but_failure_does_not(planned,monkeypatch):
    root,p,_=planned;row=p['attempts'][0];run=root/'attempts'/row['attempt_id'];run.mkdir(parents=True)
    b.save(run/'result.json',{'path':'saved.h5','custom_success':False,'termination_reason':'expert_failure'})
    calls=[]
    def execute(*args,**kwargs):
        calls.append(args)
        if len(calls)==1:return SimpleNamespace(returncode=1)
        b.save(run/'postprocess.json',{'data_valid':True,'video_status':'pass'})
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(b.subprocess,'run',execute)
    b.run_batch(root,limit=1);assert b.read(root/'states'/(row['attempt_id']+'.json'))['status']=='processing_error'
    b.run_batch(root,limit=1);assert b.read(root/'states'/(row['attempt_id']+'.json'))['status']=='failure'
    assert len(list((root/'records'/row['attempt_id']).glob('*.json')))>=4
