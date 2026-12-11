"""Contracts, unbiased denominators and concurrent ownership for multi-model val."""
from concurrent.futures import ThreadPoolExecutor
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import Mock
import pytest
from vision_arm.validation import runner
from vision_arm.validation.comparison import tables, config_for, claim, CachedAdapter, supervise
from vision_arm.validation.web import HTML


def example():
    return dict(cases=[dict(group='static',scene=dict(task_name='s',target='t',max_steps=400)),
                       dict(group='dynamic_3',scene=dict(task_name='s',target='t',max_steps=600))],
                models={'a':dict(adapter='vision_mask_flow',num_steps=1,chunk_size=50),
                        'b':dict(adapter='vision_mask_flow',num_steps=1,chunk_size=50),
                        'new':dict(adapter='direct_action_motion')},
                model_inputs={'a':['rgb'],'b':['rgb'],'new':['rgb','pose']},noise_seed=100000)


def row(index,model,success=True,reason=None):
    return dict(case_index=index,model=model,group='static' if index==0 else 'dynamic_3',
                scene='s',target='t',reason=reason or ('success' if success else 'timeout'),success=success,
                valid=reason not in ('error','cancelled'),latencies=[.01],jitter_rms=[0]*7,reused=model!='new')


def test_three_models_denominators_and_pairwise_missing_errors():
    m=example();rows=[row(0,'a'),row(0,'b',False),row(0,'new'),row(1,'a',False),row(1,'b',False,'error')]
    summary,paired,triplets=tables(m,rows,[0,1])
    b=next(r for r in summary if r['model_id']=='b' and r['group']=='all')
    assert b['planned']==2 and b['finished']==2 and b['denominator']==1 and b['error']==1 and b['success_rate']==0
    assert triplets==1
    p=next(r for r in paired if r['model_a']=='a' and r['model_b']=='b' and r['group']=='all')
    assert p['completed_pairs']==1 and p['only_a']==1
    assert len([r for r in paired if r['group']=='all'])==3
    assert next(r for r in summary if r['model_id']=='new' and r['group']=='dynamic')['planned']==1
    assert next(r for r in summary if r['model_id']=='new' and r['group']=='all')['denominator']==1


def test_horizon_and_genuine_parameters():
    m=example();a=config_for(m,1,'a');n=config_for(m,1,'new')
    assert a['max_steps']==n['max_steps']==600 and a['execute_steps']==n['execute_steps']==5
    assert n['control_hz']==20 and n['noise_seed']==100000
    assert 'num_steps' not in n['model'] and 'chunk_size' not in n['model']
    assert n['inputs']==['rgb','pose'] and a['inputs']==['rgb']


def test_exclusive_case_claims():
    with tempfile.TemporaryDirectory() as temp:
        base=Path(temp);runner.save_json(base/'queue.json',dict(indices=list(range(80)),cursor=0,claims=[]))
        def take(worker):
            found=[]
            while True:
                i=claim(base,worker)
                if i is None:return found
                found.append(i)
        with ThreadPoolExecutor(max_workers=8) as pool:
            indices=sum(list(pool.map(take,range(8))),[])
        assert sorted(indices)==list(range(80))
        assert len(json.loads((base/'queue.json').read_text())['claims'])==80


def test_cached_load_once_reset_and_config_guard():
    adapter=Mock();cached=CachedAdapter(lambda:adapter)
    cached.load({'adapter':'test'});cached.reset();cached.close();cached.load({'adapter':'test'})
    assert adapter.load.call_count==1 and adapter.reset.call_count==2
    with pytest.raises(ValueError):cached.load({'adapter':'different'})


def test_fresh_process_registration():
    subprocess.run([sys.executable,'-c',"from vision_arm.validation.adapters import REGISTRY; a=REGISTRY['direct_action_motion'](); assert type(a).__name__=='DirectActionMotionAdapter'"],check=True)


def test_ui_does_not_override_direct_chunk_or_noise_steps():
    assert 'contract?.chunk_size||model.chunk_size||1' in HTML
    assert 'comparison_url' in HTML and 'model-contract' in HTML
    assert "model:JSON.parse($('parameters').value)" in HTML


def test_full_requires_matching_smoke_evidence():
    with tempfile.TemporaryDirectory() as temp:
        p=Path(temp);(p/'smoke').mkdir();(p/'full').mkdir()
        runner.save_json(p/'manifest.json',example())
        runner.save_json(p/'smoke/verification.json',dict(passed=True,manifest_sha256='wrong'))
        with pytest.raises(ValueError,match='Exact manifest'):supervise(p,'full',2)
