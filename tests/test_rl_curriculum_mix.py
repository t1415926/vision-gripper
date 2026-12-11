import numpy as np
import pytest
from vision_arm.rl.curriculum_mix import weights,sample_stage
from vision_arm.rl.resume import validate_resume_config

def test_sampling_reproducible_all_stages():
    cfg=dict(curriculum_stage_weights=[.1,.3,.3,.3])
    a=np.random.default_rng(2);b=np.random.default_rng(2)
    x=[sample_stage(cfg,a,0) for _ in range(4000)]
    assert x==[sample_stage(cfg,b,0) for _ in range(4000)]
    assert np.allclose(np.bincount(x)/4000,[.1,.3,.3,.3],atol=.03)
    assert sample_stage({},a,2)==2

def test_explicit_resume_only():
    old=dict(workers=16,rollout_decisions=16,gamma=.99)
    new=dict(old,curriculum_stage_weights=[.1,.3,.3,.3])
    with pytest.raises(ValueError):validate_resume_config(old,new)
    new['resume_curriculum_change']='stage-mixture-v1';validate_resume_config(old,new)
    with pytest.raises(ValueError):validate_resume_config(old,dict(new,gamma=.95))
    for v in [[0]*4,[-1,1,1,1],[1,1], [float('nan'),1,1,1]]:
        with pytest.raises(ValueError):weights(dict(curriculum_stage_weights=v))

def test_scene_stage_transform_does_not_mutate_source():
    from scripts.posttrain_spatial_ppo import curriculum_scene
    case=dict(config=dict(suspension=dict(motion_type='ellipse_3d',speed_mps=.05,origin_orientation=[0,1,0,0],background_style='wood'),spatial=dict(distractor_motion='ellipse_3d')))
    a=curriculum_scene(case,0);b=curriculum_scene(case,1);c=curriculum_scene(case,2);d=curriculum_scene(case,3)
    assert a['suspension']['origin_orientation']==[1,0,0,0]
    assert b['suspension']['origin_orientation']==[0,1,0,0] and b['suspension']['speed_mps']==0
    assert c['suspension']['speed_mps']==.01 and d['suspension']['speed_mps']==.05
    assert case['config']['suspension']['speed_mps']==.05
