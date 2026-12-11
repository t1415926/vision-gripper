"""A fresh audit receipt must not weaken recovery or corruption checks."""
import json
from pathlib import Path
from types import SimpleNamespace as NS
import pytest
from scripts import collect_suspended_dataset_optimized as opt


def episode(folder):
    folder.mkdir(parents=True, exist_ok=True)
    path=folder/'episodes'/'one.h5'
    path.parent.mkdir()
    path.write_bytes(b'opaque already audited HDF5 fixture')
    result=dict(path=str(path),observations=3,custom_success=True,trajectory_status='success')
    audit=dict(passed=True,observations=3,episode_sha256=opt.sha(path),errors=[],
               visibility_failures=[],exact_frame_action_pairs=True,independent_geom_checks=1)
    opt.save(folder/'result.json',result)
    opt.save(folder/'suspended-audit.json',audit)
    return path,result,audit


def test_receipt_binds_exact_bytes(tmp_path):
    path,_,_=episode(tmp_path/'attempt')
    assert opt.fresh_receipt(path.parent.parent)[0]['passed']
    path.write_bytes(b'changed')
    with pytest.raises(ValueError,match='changed after worker audit'):
        opt.fresh_receipt(path.parent.parent)


@pytest.mark.parametrize('damage',['missing','escape','length','success','checks'])
def test_receipt_rejects_inconsistent_output(tmp_path,damage):
    folder=tmp_path/'attempt'
    path,result,audit=episode(folder)
    if damage=='missing': (folder/'suspended-audit.json').unlink()
    elif damage=='escape':
        outside=tmp_path/'outside.h5';outside.write_bytes(path.read_bytes())
        result['path']=str(outside);opt.save(folder/'result.json',result)
    elif damage=='length':
        result['observations']=5;opt.save(folder/'result.json',result)
    elif damage=='success':
        result['custom_success']=False;opt.save(folder/'result.json',result)
    else:
        audit['independent_geom_checks']=0;opt.save(folder/'suspended-audit.json',audit)
    with pytest.raises((ValueError,FileNotFoundError)):opt.fresh_receipt(folder)


def test_failed_audit_cannot_become_success(tmp_path):
    folder=tmp_path/'attempt';folder.mkdir()
    opt.save(folder/'result.json',dict(path=None,custom_success=False))
    opt.save(folder/'suspended-audit.json',dict(passed=False,reason='no_published_episode'))
    assert opt.fresh_receipt(folder)[0]['passed'] is False


def options():
    return NS(max_attempts=1,qualify=False,cpu_threads=2,timeout=30,policy={})


def test_existing_attempt_always_runs_full_reaudit(tmp_path,monkeypatch):
    folder=tmp_path/'attempts'/'000000-r00'
    episode(folder)
    calls=[]
    def recover(*args):
        calls.append(args)
        return dict(passed=False),dict(custom_success=False)
    monkeypatch.setattr(opt.original,'recover',recover)
    monkeypatch.setattr(opt,'fresh_receipt',lambda *_:pytest.fail('Stale receipt reused'))
    row=opt.execute(tmp_path,(0,0),dict(id='000000'),options())
    assert len(calls)==1 and row['status']=='failure'
    assert row['admission']=='full_reaudit_on_recovery'


def test_new_worker_does_not_duplicate_audit(tmp_path,monkeypatch):
    (tmp_path/'logs').mkdir()
    def worker(*args,**kwargs):episode(tmp_path/'attempts'/'000000-r00')
    monkeypatch.setattr(opt.subprocess,'run',worker)
    monkeypatch.setattr(opt.original,'recover',lambda *_:pytest.fail('Duplicated audit'))
    row=opt.execute(tmp_path,(0,0),dict(id='000000'),options())
    assert row['status']=='success'
    assert row['admission']=='fresh_worker_hash_receipt'


def test_runtime_pin_rejects_mismatch(tmp_path,monkeypatch):
    (tmp_path/'plan.json').write_text('{}')
    monkeypatch.setattr(opt,'ORIGINAL_VERIFY',lambda _: {'unchanged':True})
    assert opt.verify_with_runtime(tmp_path)=={'unchanged':True}
    pin=opt.read(tmp_path/'optimized-runtime.json');pin['sha256']='0'*64
    opt.save(tmp_path/'optimized-runtime.json',pin)
    with pytest.raises(ValueError,match='scheduler changed'):
        opt.verify_with_runtime(tmp_path)
