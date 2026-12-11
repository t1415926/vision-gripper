"""Publication, pairing, failure selection and corruption boundaries."""
from copy import deepcopy
import json
import h5py
import numpy as np
import pytest
from test_data_generation_contract import episode
from vision_arm.data_generation.config import config_from_dict
from vision_arm.datasets.writer import EpisodeWriter
from vision_arm.datasets.reader import validate_file, EpisodeReader, indexed_episodes


def populated(root, *, success=False):
    data, meta = episode()
    meta['episode_id'] = 'unit'
    if success:
        data['evaluation/custom_success'][-1] = True
        meta.update(custom_success=True, trajectory_status='success', termination_reason='custom_success')
    w = EpisodeWriter(root, config_from_dict(meta['config']), 'unit')
    def obs(i): return {n: a[i] for n,a in data.items() if n.startswith(('observations/', 'evaluation/'))}
    w.start(obs(0))
    for i in range(3):
        w.prepare(data['actions/control'][i], data['actions/expert_phase'][i], data['actions/sim_time'][i])
        w.commit(obs(i+1), data['transitions/env_done'][i])
    return w, data, meta


def test_lossless_roundtrip_success_and_policy(tmp_path):
    w,d,m = populated(tmp_path, success=True)
    path,report = w.finalize(m)
    assert report['transitions']==3 and report['observations']==4
    assert not w.temporary.exists()
    with EpisodeReader(path) as reader:
        for n,a in d.items(): np.testing.assert_array_equal(reader.file[n][:], a)
        policy,action,next_policy,done = reader.transition(2)
        assert set(policy)=={'rgb','mask','mask_valid','eef_pos','eef_quat','gripper_qpos','joint_pos','joint_vel','instruction'}
        assert next_policy['rgb'].shape==(32,32,3)
        with pytest.raises(IndexError):reader.transition(3)
    assert list(indexed_episodes(tmp_path))==[path]
    with pytest.raises(FileExistsError):EpisodeWriter(tmp_path,config_from_dict(m['config']),'unit')


def test_failure_excluded_by_default(tmp_path):
    w,d,m=populated(tmp_path);path,_=w.finalize(m)
    assert list(indexed_episodes(tmp_path))==[]
    assert list(indexed_episodes(tmp_path,include_failures=True))==[path]


def test_pending_action_abort_keeps_paired_prefix(tmp_path):
    w,d,m=populated(tmp_path)
    w.prepare(np.zeros(7,dtype=np.float32),0,float(d['observations/sim_time'][-1]))
    w.abort('simulation_error','test: physics may have advanced')
    assert not list((tmp_path/'index').glob('*.json')) and not w.final.exists()
    with h5py.File(w.temporary) as f:
        assert len(f['actions/control'])==3 and len(f['observations/rgb'])==4
        assert not f.attrs['storage_complete']
    with pytest.raises(ValueError):validate_file(w.temporary)
    with pytest.raises(ValueError):validate_file(w.temporary,allow_temporary=True)
    assert json.loads(next((tmp_path/'attempts').glob('*.json')).read_text())['unconfirmed_action']


def test_invalid_terminal_cannot_publish(tmp_path):
    w,d,m=populated(tmp_path)
    m.update(custom_success=True,trajectory_status='success',termination_reason='custom_success')
    with pytest.raises(ValueError):w.finalize(m)
    w.abort('simulation_error','validation failed')
    assert not w.final.exists() and not list((tmp_path/'index').glob('*.json'))


def test_exact_timestamp_and_raw_float32_required(tmp_path):
    w,d,m=populated(tmp_path)
    with pytest.raises(ValueError):w.prepare(np.zeros(7),0,.15)
    with pytest.raises(ValueError):w.prepare(np.zeros(7,dtype=np.float32),0,99.)
    w.abort('interrupted','test')


def test_tampering_detected(tmp_path):
    w,d,m=populated(tmp_path);path,_=w.finalize(m)
    with h5py.File(path,'r+') as f:f['observations/rgb'][0,0,0,0]=123
    with pytest.raises(ValueError,match='digest'):validate_file(path)


def test_no_image_full_materialization(tmp_path,monkeypatch):
    w,d,m=populated(tmp_path);path,_=w.finalize(m)
    original=h5py.Dataset.__getitem__
    def bounded(dataset,key):
        if dataset.name in ('/observations/rgb','/observations/mask'):
            assert isinstance(key,slice) and key.stop is not None and key.stop-key.start<=8
        return original(dataset,key)
    monkeypatch.setattr(h5py.Dataset,'__getitem__',bounded)
    assert validate_file(path)['transitions']==3


def test_link_collision_never_overwrites(tmp_path):
    w,d,m=populated(tmp_path)
    w.final.write_bytes(b'existing data')
    with pytest.raises(FileExistsError):w.finalize(m)
    assert w.final.read_bytes()==b'existing data'
    assert not list((tmp_path/'index').glob('*.json'))


def test_startup_without_transition_cannot_publish(tmp_path):
    data,meta=episode();w=EpisodeWriter(tmp_path,config_from_dict(meta['config']),'empty')
    w.start({n:a[0] for n,a in data.items() if n.startswith(('observations/','evaluation/'))})
    with pytest.raises(ValueError,match='No complete'):w.finalize(meta)
    w.abort('interrupted','zero-transition startup')
    assert not list(indexed_episodes(tmp_path,include_failures=True))


def test_abrupt_process_exit_is_not_discoverable(tmp_path):
    import subprocess
    import sys
    code='''
import os,sys
from vision_arm.data_generation.config import load_config
from vision_arm.datasets.writer import EpisodeWriter
w=EpisodeWriter(sys.argv[1],load_config('configs/data_generation/grasp_cube.yaml'),'hard-exit')
os._exit(17)
'''
    result=subprocess.run([sys.executable,'-c',code,str(tmp_path)],capture_output=True)
    assert result.returncode==17
    assert list((tmp_path/'episodes').glob('*.partial'))
    assert not list((tmp_path/'episodes').glob('*.h5'))
    assert not list(indexed_episodes(tmp_path,include_failures=True))


def test_missing_index_after_publication_not_discoverable(tmp_path,monkeypatch):
    import vision_arm.datasets.writer as module
    w,d,m=populated(tmp_path,success=True)
    def fail(*args,**kwargs):raise OSError('injected index failure')
    monkeypatch.setattr(module,'atomic_json',fail)
    with pytest.raises(OSError):w.finalize(m)
    assert w.final.exists()  # Fully validated but unindexed orphan, never auto-selected.
    assert not list(indexed_episodes(tmp_path))
