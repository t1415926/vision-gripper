import copy
import numpy as np
import pytest
from dataclasses import replace
from scipy.spatial.transform import Rotation
from scripts import collect_spatial_v2 as c
from vision_arm.data_generation.config import GraspConfig
from vision_arm.data_generation.spatial_geometry import grasp_frame
from vision_arm.data_generation.experts.geometry import select_geometry

@pytest.mark.parametrize('family',c.FAMILIES)
def test_independent_rng_and_reproducible(family,monkeypatch):
    first=c.candidate(family,27)
    assert first==c.candidate(family,27)
    original=c.seed_for
    monkeypatch.setattr(c,'seed_for',lambda f,i,s:original(f,i,s)+(1 if s=='objects' else 0))
    second=c.candidate(family,27)
    a,b=first['config'],second['config']
    assert a['spatial']['robot_position']==b['spatial']['robot_position']
    assert a['spatial']['robot_euler_deg']==b['spatial']['robot_euler_deg']
    assert a['suspension']['origin_position']!=b['suspension']['origin_position']

@pytest.mark.parametrize('family',c.FAMILIES)
def test_every_family_dynamic_and_multiobject(family):
    rows=[c.candidate(family,i) for i in range(30)]
    modes={r['config']['suspension']['motion_type'] for r in rows}
    assert {'linear_pingpong_3d','ellipse_3d'}<=modes
    for row in rows:
        cfg=GraspConfig(**row['config'])
        assert cfg.settle_steps==0
        assert cfg.suspension.start_delay_s==0
        assert not cfg.suspension.start_at_approach
        assert cfg.spatial.distractor_variant in c.TARGETS

@pytest.mark.parametrize('family',c.FAMILIES)
def test_full_rotation_grasp_frames(family):
    cfg=GraspConfig(**c.candidate(family,7)['config'])
    g=select_geometry({'asset':cfg.suspension.target_asset,'size':cfg.suspension.target_size})
    matrix=grasp_frame(cfg.spatial,g,Rotation.from_euler('xyz',[12,8,31],degrees=True).as_matrix())
    np.testing.assert_allclose(matrix.T@matrix,np.eye(3),atol=1e-12)
    assert np.linalg.det(matrix)==pytest.approx(1.)
    tilt=np.rad2deg(np.arccos(np.clip(-matrix[2,2],-1,1)))
    if family=='side':assert tilt>70
    if family=='tilted':assert tilt>20

def test_old_reset_mode_cannot_enter_new_collection():
    row=c.candidate('side',5)
    row['config']['suspension']['start_at_approach']=True
    with pytest.raises(ValueError,match='independent'):GraspConfig(**row['config'])

def test_default_remains_legacy():
    cfg=c.load_config(c.ROOT/'configs/data_generation/suspended_target_grasp.yaml')
    assert cfg.spatial is None

def test_whole_condition_group_stays_in_one_split():
    # Object/robot seed changes do not assign repeats of a condition across splits.
    rows=[c.candidate('tilted',i) for i in range(500)]
    groups={}
    for row in rows:
        groups.setdefault(row['group'],set()).add(row['split'])
    assert all(len(s)==1 for s in groups.values())

@pytest.mark.parametrize('family,tilt,expected',[('tilted',0,False),('tilted',40,True),
    ('side',30,False),('side',80,True)])
def test_motion_audit_measures_actual_pose_and_precontact_motion(tmp_path,family,tilt,expected):
    import h5py,json
    from scipy.spatial.transform import Rotation
    # Last, post-contact movement cannot rescue a stationary pre-contact episode.
    path=tmp_path/'episode.h5'
    q=Rotation.from_euler('y',tilt,degrees=True).as_matrix()@np.diag([1.,-1.,-1.])
    with h5py.File(path,'w') as f:
        f.create_dataset('observations/eef_quat',data=np.tile(Rotation.from_matrix(q).as_quat(),(3,1)))
    rows=[]
    for i,p in enumerate(([0,0,0],[.01,0,0],[.2,0,0])):
        rows.append(dict(event='observation',step=i,sim_time=.05*i,
            diagnostic_truth={'cube_1':{'position':p}},
            evaluation={'physical_contact':{'robot_contact':i>0,'bilateral':i>0},'wrong_targets':[]},
            motion_state={'target_velocity':[.02,0,0]}))
    (tmp_path/'diagnostics.jsonl').write_text('\n'.join(json.dumps(r) for r in rows))
    c.save(tmp_path/'result.json',{'path':str(path)})
    c.save(tmp_path/'motion-path.json',{'spatial_initialization':{}})
    result=c.motion_audit(tmp_path,{'family':family,'motion_id':'linear_1'})
    assert result['passed']==expected
    assert result['actual_precontact_displacement_m']==pytest.approx(.01)
    rows[1]['diagnostic_truth']['cube_1']['position']=[0,0,0]
    (tmp_path/'diagnostics.jsonl').write_text('\n'.join(json.dumps(r) for r in rows))
    assert not c.motion_audit(tmp_path,{'family':family,'motion_id':'linear_1'})['passed']
