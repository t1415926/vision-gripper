import math
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from vision_arm.data_generation.experts.geometry import *

def test_local_offset_rotates_not_world_offset():
    r=Rotation.from_euler('z',math.pi/2).as_matrix()
    np.testing.assert_allclose(local_to_world([1,2,3],r,[.02,0,.004]),[1,2.02,3.004])

@pytest.mark.parametrize('yaw',[0,.37,-.72,2.8])
def test_closure_parallel_to_short_box_axis_and_pi_symmetry(yaw):
    g=select_geometry({'asset':'box','size':[.015,.025,.02],'yaw_rad':yaw})
    r=Rotation.from_euler('z',yaw).as_matrix();_,body=grasp_pose(g,np.zeros(3),r)
    assert abs(np.dot(body[:,1],r[:,0]))==pytest.approx(1)
    _,same=grasp_pose(g,np.zeros(3),Rotation.from_euler('z',yaw+math.pi).as_matrix())
    np.testing.assert_allclose(body,same,atol=1e-12)

def test_square_and_cylinder_symmetry():
    for asset,size in [('box',[.02]*3),('cylinder',[.025,.015])]:
        g=select_geometry({'asset':asset,'size':size,'yaw_rad':0})
        _,a=grasp_pose(g,np.zeros(3),np.eye(3))
        _,b=grasp_pose(g,np.zeros(3),Rotation.from_euler('z',math.pi/2).as_matrix())
        np.testing.assert_allclose(a,b,atol=1e-12)

@pytest.mark.parametrize('profile',[{'asset':'unknown'}, {'asset':'chocolate_pudding'}, {'asset':'box','size':[.02,float('nan'),.02]}, {'asset':'cylinder','size':[.04,.02]}, {'asset':'box','size':[True,.02,.02]}, {'asset':'butter','size':[.01]}])
def test_reject(profile):
    with pytest.raises(UnsupportedTarget):select_geometry(profile)

def test_native_clearance_tilt_and_offset():
    g=select_geometry({'asset':'butter'})
    assert g.width_m==pytest.approx(.03954)
    point,_=grasp_pose(g,np.zeros(3),np.eye(3));assert point[2]==.004
    with pytest.raises(UnsupportedTarget):grasp_pose(g,np.zeros(3),Rotation.from_euler('x',.4).as_matrix())

def test_target_binding():
    from vision_arm.data_generation.config import load_config
    from vision_arm.data_generation.experts.grasp_fsm import GraspFSM
    f=GraspFSM(load_config('configs/data_generation/grasp_cube.yaml'))
    with pytest.raises(UnsupportedTarget):f.reset(SimpleNamespace(name='cube_2'))

def test_ungraspable_audited_width_rejected(monkeypatch):
    monkeypatch.setitem(NATIVE,'too_wide',dict(dimensions_m=(.1,.08,.02),offset_m=(0,0,0)))
    with pytest.raises(UnsupportedTarget,match='ungraspable_width'):select_geometry({'asset':'too_wide'})

def test_native_requires_explicit_opt_in_and_yaw_validation():
    import json,copy
    from pathlib import Path
    from vision_arm.data_generation.scene_spec import validate_spec
    s=json.loads(Path('configs/scene_specs/table_blue_mixed.json').read_text())
    s['objects'][2]['role']='target'
    with pytest.raises(ValueError):validate_spec(s)
    s['objects'][2]['yaw_rad']=.5
    assert 'butter_1' in validate_spec(s)
    for value in [float('nan'),4,True]:
        changed=copy.deepcopy(s);changed['objects'][2]['yaw_rad']=value
        with pytest.raises(ValueError):validate_spec(changed)

def test_unverified_registered_scene_available_for_development(tmp_path,monkeypatch):
    from vision_arm.data_generation import layouts
    item=dict(scene_id='new_scene',targets=['target'],expert='geometry-fsm-v4',bddl_sha256='abc',initial_seeds=[10],splits={'debug':[0]})
    monkeypatch.setattr(layouts,'ROOT',tmp_path)
    monkeypatch.setattr(layouts,'get_layout',lambda name:item)
    rows=layouts.collection_plan(['new_scene'],'debug')
    assert len(rows)==1 and rows[0]['target']=='target'
    import json
    (tmp_path/'configs').mkdir()
    manifest={'verified':[dict(scene_id='new_scene',target='target',initial_state=0,bddl_sha256='abc',expert_version='geometry-fsm-v4',spec_sha256=__import__('hashlib').sha256(b'{}').hexdigest())]}
    (tmp_path/'configs/grasp-verification.json').write_text(json.dumps(manifest))
    assert len(layouts.collection_plan(['new_scene'],'debug'))==1
    item['bddl_sha256']='changed'
    rows=layouts.collection_plan(['new_scene'],'debug')
    assert len(rows)==1 and rows[0]['target']=='target'

def test_yaw_sampler_convention_and_legacy_preservation():
    from vision_arm.data_generation.placement import configure_yaw_sampler
    calls=[]
    old=lambda:(calls.append(1) or np.array([0,0,0,1.]))
    sampler=SimpleNamespace(mujoco_objects=[SimpleNamespace(name='a')],_sample_quat=old)
    configure_yaw_sampler(sampler,{'a':{}})
    assert sampler._sample_quat is old
    configure_yaw_sampler(sampler,{'a':{'yaw_rad':.7}})
    wxyz=sampler._sample_quat()
    assert len(calls)==1
    r=Rotation.from_quat(wxyz[[1,2,3,0]]).as_matrix()
    np.testing.assert_allclose(r,Rotation.from_euler('z',.7).as_matrix())
    assert r[2,2]==pytest.approx(1)

def test_random_yaw_sampler_is_reproducible_and_bounded():
    from vision_arm.data_generation.placement import configure_yaw_sampler
    sampler=SimpleNamespace(mujoco_objects=[SimpleNamespace(name='a')],_sample_quat=lambda:np.random.uniform())
    configure_yaw_sampler(sampler,{'a':{'yaw_range_rad':[-1.2,1.2]}})
    state=np.random.get_state()
    try:
        np.random.seed(154);first=[sampler._sample_quat() for _ in range(10)]
        np.random.seed(154);second=[sampler._sample_quat() for _ in range(10)]
        np.testing.assert_array_equal(first,second)
        angles=[2*np.arctan2(q[3],q[0]) for q in first]
        assert max(angles)<=1.2 and min(angles)>=-1.2 and np.std(angles)>.1
    finally:np.random.set_state(state)
