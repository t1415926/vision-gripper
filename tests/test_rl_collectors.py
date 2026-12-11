"""On-policy shard identity, integrity, and actual spawned IPC checks."""
import numpy as np
import pytest
from vision_arm.rl.collectors import state_digest,validate_shards,Collectors


def shard(rank,version=7,digest='abc'):
    return dict(rank=rank,version=version,policy_sha256=digest,batch={'logp':np.zeros(2,np.float32)})


def test_rejects_stale_mixed_duplicate_incomplete_and_nonfinite_shards():
    good=[shard(0),shard(1)];validate_shards(good,7,'abc',2,2)
    for bad in ([shard(0,6),shard(1)],[shard(0,digest='old'),shard(1)],[shard(0),shard(0)],[shard(0)]):
        with pytest.raises(ValueError):validate_shards(bad,7,'abc',2,2)
    with pytest.raises(ValueError):validate_shards(good,7,'abc',2,3)
    good[1]['batch']['logp'][0]=np.nan
    with pytest.raises(FloatingPointError):validate_shards(good,7,'abc',2,2)


def test_policy_hash_covers_dtype_shape_and_weights():
    a={'a':np.arange(4,dtype=np.float32)};h=state_digest(a)
    assert h==state_digest({'a':a['a'].copy()})
    assert h!=state_digest({'a':a['a'].reshape(2,2)})
    assert h!=state_digest({'a':a['a'].astype(np.float64)})
    a['a'][0]=1;assert h!=state_digest(a)


def fake_collector(pipe,rank,gpu,cfg,pools,root):
    pipe.send((True,dict(rank=rank,ready=True)))
    while True:
        cmd,payload=pipe.recv()
        if cmd=='close':break
        h=state_digest(payload['state'])
        if cmd=='evaluate':
            rows=[]
            for case in payload['cases']:
                row=dict(id=case['id'],family=case['family'],success=False,physical_audit=True,reason='timeout',
                         steps=10,sim_seconds=.5,reward_parts={},full_mask_visible=True,tracking_error_m=0.,collisions=0)
                if case.get('error'):row.update(error='physical reset error',physical_audit=False)
                rows.append(row)
            pipe.send((True,dict(rank=rank,version=payload['version'],policy_sha256=h,rows=rows,indices=payload['indices'])))
        else:pipe.send((True,shard(rank,payload['version'],h)))
    pipe.close()


def test_spawned_collectors_receive_same_policy_and_shutdown(tmp_path):
    import torch
    from torch import nn
    policy=nn.Linear(2,1)
    with Collectors(dict(collector_gpus=[0,1],workers=4),{},tmp_path,_target=fake_collector) as c:
        processes=list(c.processes)
        for version in (7,8):
            with torch.no_grad():policy.weight.add_(1)
            rows,h=c.collect(policy,version,0)
            validate_shards(rows,version,h,2,2)
    assert all(not p.is_alive() and p.exitcode==0 for p in processes)


def test_parallel_validation_keeps_all_cases_and_environment_errors(tmp_path):
    from torch import nn
    policy=nn.Linear(2,1)
    (tmp_path/'model.safetensors').write_bytes(b'test-model')
    cfg=dict(collector_gpus=[0,1],workers=4,checkpoint=str(tmp_path),noise_seed=1,num_steps=10,execute_steps=5)
    cases=[dict(id=str(i),family=('tilted','side','geometry','intercept')[i%4],error=i==3) for i in range(8)]
    with Collectors(cfg,{},tmp_path,_target=fake_collector) as c:
        report=c.evaluate(policy,9,cases,tmp_path/'evaluation',cfg)
    import json
    rows=json.loads((tmp_path/'evaluation/rows.json').read_text())
    assert [r['id'] for r in rows]==[str(i) for i in range(8)]
    assert report['groups']['all']['n']==8 and report['groups']['all']['errors']==1
    assert report['groups']['all']['rate'] is None and not report['physical_audit']
    assert report['policy_version']==9
