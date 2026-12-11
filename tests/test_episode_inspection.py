import json
import h5py
import numpy as np
import pytest
from test_dataset_io import populated
from vision_arm.datasets.reader import dataset_hash
from vision_arm.datasets.quality import check_episode,file_hash
from scripts.inspect_episode import overlay,render_frame,inspect


def refresh(f):
    hashes=json.loads(f.attrs['dataset_sha256_json'])
    for name in hashes:
        if name in f:hashes[name]=dataset_hash(f[name])
    f.attrs['dataset_sha256_json']=json.dumps(hashes)

@pytest.mark.parametrize('damage,expected',[
 ('missing_frame','shape_dtype:observations/rgb'),('illegal_action','action_range'),
 ('length','shape_dtype:observations/joint_pos'),('missing_field','required_fields'),
 ('nan','finite:observations/eef_pos'),('time_gap','time_continuity'),
 ('action_shift','action_observation_pairing'),('mask255','mask_binary'),
 ('mask_dtype','shape_dtype:observations/mask'),('invalid_mask','mask_action_safety'),
 ('bad_terminal','termination')])
def test_independent_damage(tmp_path,damage,expected):
    w,d,m=populated(tmp_path);path,_=w.finalize(m)
    with h5py.File(path,'r+') as f:
        if damage=='missing_frame':f['observations/rgb'].resize(3,axis=0)
        elif damage=='illegal_action':f['actions/control'][1,0]=1.1
        elif damage=='length':f['observations/joint_pos'].resize(2,axis=0)
        elif damage=='missing_field':del f['observations/eef_quat']
        elif damage=='nan':f['observations/eef_pos'][0,0]=np.nan
        elif damage=='time_gap':f['observations/sim_time'][2]=.2
        elif damage=='action_shift':f['actions/sim_time'][0]=.05
        elif damage=='mask255':f['observations/mask'][0,0,0]=255
        elif damage=='mask_dtype':
            values=f['observations/mask'][:].astype(np.float32);del f['observations/mask'];f.create_dataset('observations/mask',data=values)
        elif damage=='invalid_mask':
            f['observations/mask'][1]=0;f['observations/mask_valid'][1]=False;f['observations/mask_status'][1]=2
        elif damage=='bad_terminal':f['transitions/env_done'][0]=True
        refresh(f) # Detect semantic damage independently of digest mismatch.
    report=check_episode(path)
    assert report['data_status']=='corrupt'
    assert expected in [c['name'] for c in report['checks'] if c['status']=='fail']


def test_valid_empty_is_not_corruption(tmp_path):
    w,d,m=populated(tmp_path);path,_=w.finalize(m)
    with h5py.File(path,'r+') as f:
        f['observations/mask'][1]=0;f['observations/mask_status'][1]=1;refresh(f)
    r=check_episode(path)
    assert r['classification']=='valid_task_failure' and r['mask_summary']['valid_empty']==1


def test_unavailable_final_is_explicit_failure(tmp_path):
    w,d,m=populated(tmp_path);path,_=w.finalize(m)
    with h5py.File(path,'r+') as f:
        f['observations/mask'][-1]=0;f['observations/mask_status'][-1]=2;f['observations/mask_valid'][-1]=False
        meta=json.loads(f.attrs['metadata_json']);meta['termination_reason']='invalid_mask';f.attrs['metadata_json']=json.dumps(meta);refresh(f)
    r=check_episode(path)
    assert r['data_status']=='valid' and r['mask_summary']['unavailable']==1


def test_no_flip_and_no_mutation():
    rgb=np.arange(4*5*3,dtype=np.uint8).reshape(4,5,3);original=rgb.copy();mask=np.zeros((4,5),dtype=np.uint8);mask[0,0]=1
    out=overlay(rgb,mask)
    np.testing.assert_array_equal(rgb,original)
    np.testing.assert_array_equal(out[1:],rgb[1:]);assert not np.array_equal(out[0,0],rgb[0,0])
    frame=render_frame(rgb,mask,'cube_1',0,1,'SETTLE','failure','expert_failure',True)
    np.testing.assert_array_equal(frame[80:84,:5],out)


def test_video_terminal_and_source_preservation(tmp_path):
    w,d,m=populated(tmp_path/'data',success=True);path,_=w.finalize(m);digest=file_hash(path)
    report=inspect(path,tmp_path/'preview')
    assert report['classification']=='valid_success' and report['visualization']['frames']==4
    assert report['source_unchanged'] and file_hash(path)==digest
    assert json.loads((tmp_path/'preview/quality.json').read_text())['failed_checks']==0


def test_missing_file_reports_error(tmp_path):
    r=check_episode(tmp_path/'absent.h5');assert r['data_status']=='corrupt' and r['failed_checks']>0
