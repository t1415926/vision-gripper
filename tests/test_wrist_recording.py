from dataclasses import replace
import os
import json
import h5py
import numpy as np
import pytest
from test_data_generation_contract import episode
from vision_arm.data_generation.config import load_config
from vision_arm.datasets.schema import validate_episode,policy_fields_for_version
from vision_arm.datasets.writer import EpisodeWriter
from vision_arm.datasets.reader import EpisodeReader,validate_file,dataset_hash
from vision_arm.datasets.quality import check_episode
from scripts.inspect_episode import inspect


def dual_episode():
    d,m=episode()
    cfg=replace(load_config('configs/data_generation/grasp_cube_wrist.yaml'),image_size=32)
    m.update(format_version='1.2.0',config=cfg.to_dict(),target_identity='cube_1',benchmark_success=None)
    d['evaluation/benchmark_success']=np.full(4,-1,dtype=np.int8)
    for key in ('rgb','mask','mask_valid','mask_status','sim_time'):
        d['observations/wrist_'+key]=d['observations/'+key].copy()
    d['observations/wrist_rgb'][0,2,3]=[255,0,0]
    return d,m,cfg


def save_dual(root,d,m,cfg):
    w=EpisodeWriter(root,cfg,m['episode_id'])
    def obs(i):return {n:a[i] for n,a in d.items() if n.startswith(('observations/','evaluation/'))}
    w.start(obs(0))
    for i in range(3):
        w.prepare(d['actions/control'][i],d['actions/expert_phase'][i],d['actions/sim_time'][i]);w.commit(obs(i+1),False)
    return w.finalize(m)[0]


def test_two_view_roundtrip_and_exports(tmp_path):
    d,m,cfg=dual_episode();assert cfg.camera_names==('agentview','robot0_eye_in_hand')
    path=save_dual(tmp_path/'data',d,m,cfg)
    with EpisodeReader(path) as reader:
        inputs,action,following,done=reader.transition(0)
        assert set(inputs)=={k.split('/',1)[1] for k in policy_fields_for_version('1.2.0')}|{'instruction'}
        assert inputs['wrist_rgb'][2,3].tolist()==[255,0,0]
        assert action.shape==(7,) and reader.file['actions/control'].shape==(3,7)
        assert 'wrist_sim_time' not in inputs and 'wrist_mask_status' not in inputs
    r=inspect(path,tmp_path/'video')
    assert r['data_status']=='valid' and r['visualization']['status']=='pass'
    assert len(r['visualization']['videos'])==7
    np.testing.assert_array_equal(np.load(tmp_path/'video/actions.npy'),d['actions/control'])
    assert len((tmp_path/'video/actions.csv').read_text().splitlines())==4

@pytest.mark.parametrize('damage',['missing','length','timestamp','dtype','invalid_before_action'])
def test_wrist_damage_detected(damage):
    d,m,cfg=dual_episode()
    if damage=='missing':del d['observations/wrist_rgb']
    elif damage=='length':d['observations/wrist_mask']=d['observations/wrist_mask'][:-1]
    elif damage=='timestamp':d['observations/wrist_sim_time'][1]+=.01
    elif damage=='dtype':d['observations/wrist_mask']=d['observations/wrist_mask'].astype(np.float32)
    else:
        d['observations/wrist_mask'][1]=0;d['observations/wrist_mask_valid'][1]=False;d['observations/wrist_mask_status'][1]=2
    with pytest.raises(ValueError):validate_episode(d,m)


def test_empty_wrist_and_final_unavailable():
    d,m,cfg=dual_episode();d['observations/wrist_mask'][1]=0;d['observations/wrist_mask_status'][1]=1
    assert validate_episode(d,m)==3
    d['observations/wrist_mask'][-1]=0;d['observations/wrist_mask_status'][-1]=2;d['observations/wrist_mask_valid'][-1]=False
    m['termination_reason']='invalid_mask'
    assert validate_episode(d,m)==3 # primary view remains valid


def test_quality_explicit_camera_misalignment(tmp_path):
    d,m,cfg=dual_episode();path=save_dual(tmp_path,d,m,cfg)
    with h5py.File(path,'r+') as f:
        f['observations/wrist_sim_time'][1]+=.001
        hashes=json.loads(f.attrs['dataset_sha256_json']);hashes['observations/wrist_sim_time']=dataset_hash(f['observations/wrist_sim_time']);f.attrs['dataset_sha256_json']=json.dumps(hashes)
    r=check_episode(path);assert r['data_status']=='corrupt'
    assert any(c['name']=='camera_time_pairing' and c['status']=='fail' for c in r['checks'])


def test_bounded_wrist_reads(tmp_path,monkeypatch):
    d,m,cfg=dual_episode();path=save_dual(tmp_path,d,m,cfg)
    original=h5py.Dataset.__getitem__
    def limited(dataset,key):
        if dataset.name in ('/observations/wrist_rgb','/observations/wrist_mask'):
            assert isinstance(key,slice) and key.stop is not None and key.stop-key.start<=8
        return original(dataset,key)
    monkeypatch.setattr(h5py.Dataset,'__getitem__',limited)
    assert validate_file(path)['observations']==4


@pytest.mark.skipif(os.environ.get('VISION_RUN_SIM')!='1',reason='real dual-view EGL')
def test_real_dual_sync_target_switch_and_missing_segmentation():
    from vision_arm.data_generation.scene import GraspScene
    from scripts.validate_target_masks import audit_frame
    from vision_arm.data_generation.target_mask import TargetMappingError
    cfg=load_config('configs/data_generation/grasp_cube_wrist.yaml')
    with GraspScene(cfg) as scene:
        obs=scene.reset();old=scene._resolver;first_state=scene.sim.initial_state_vector.copy()
        first_wrist=obs.wrist.rgb.copy()
        def audit(o):
            audit_frame(scene,o)
            wrist=replace(o,rgb=o.wrist.rgb,mask=o.wrist.mask,mask_valid=o.wrist.mask_valid,
                          mask_status=o.wrist.mask_status,camera='robot0_eye_in_hand',wrist=None)
            audit_frame(scene,wrist)
        audit(obs)
        for i in range(25):
            obs=scene.step([.03,0,0,0,0,0,-1]).observation
            if i in (0,19,24):audit(obs)
        assert not np.array_equal(first_wrist,obs.wrist.rgb)
        assert obs.wrist.target_identity==obs.target_identity
        assert not obs.wrist.rgb.flags.writeable and not obs.wrist.mask.flags.writeable
        obs=scene.reset(target='cube_2');audit(obs)
        np.testing.assert_array_equal(first_state,scene.sim.initial_state_vector)
        assert obs.wrist.target_identity=='cube_2'
        with pytest.raises(TargetMappingError):old.assert_current(scene.sim._env.env,scene.sim.generation)
        raw=scene.sim._synchronized_observation();raw=dict(raw);raw.pop('robot0_eye_in_hand_segmentation_instance')
        obs=scene._frame(raw);assert obs.mask_valid and not obs.wrist.mask_valid
        scene._current=obs
        with pytest.raises(RuntimeError,match='unavailable mask'):scene.step([0,0,0,0,0,0,-1])
