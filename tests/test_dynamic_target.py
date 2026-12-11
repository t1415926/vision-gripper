"""Behavior contracts: deterministic timing, limits, API validation and preview isolation."""
import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pytest
from vision_arm.data_generation.motion import MotionConfig, make_profile
from vision_arm.data_generation.config import config_from_dict
from vision_arm.validation.runner import run, validate
from vision_arm.validation.backends import MockBackend

ROOT=Path(__file__).resolve().parents[1]

def profile(**kw):
    p=make_profile(MotionConfig(enabled=True,type='linear_pingpong',**kw));p.reset([.02,0,.907],42);return p

@pytest.mark.parametrize('kw',[{'speed_mps':-1},{'speed_mps':float('nan')},{'half_range_m':0},{'half_range_m':.07},{'direction_xy':[0,0]},{'direction_xy':[float('inf'),0]},{'type':'circle'},{'acceleration_mps2':0},{'seed':-1},{'enabled':1},{'speed_mps':True},{'extra':1},{'direction_xy':[1.7e308,1.7e308]},{'type':[]}])
def test_bad_config(kw):
    with pytest.raises(ValueError):MotionConfig.parse(kw)

def test_old_config_and_roundtrip():
    c=json.loads((ROOT/'configs/validation/catalog.json').read_text())['scenes']['combo_v2_color_primitives_base_n3']['config']
    cfg=config_from_dict(c);assert not cfg.motion.enabled
    assert config_from_dict(cfg.to_dict())==cfg
    c['motion']={'enabled':True};assert config_from_dict(c).motion.type=='static'
    c['target']='not_a_target'
    with pytest.raises(ValueError,match='unsupported target asset'):config_from_dict(c)

@pytest.mark.parametrize('speed',[.01,.03,.05])
def test_bounds_continuity_speed_acceleration_and_triangular(speed):
    p=profile(speed_mps=speed,direction_xy=[3,4]);times=np.arange(0,25,.001)
    samples=[p.sample(t) for t in times];x=np.array([s.position for s in samples]);v=np.array([s.velocity for s in samples]);a=np.array([s.acceleration for s in samples])
    assert np.max(np.linalg.norm(x-p.origin,axis=1))<=.03+1e-12
    assert np.max(np.linalg.norm(v,axis=1))<=speed+1e-12
    assert np.max(np.linalg.norm(a,axis=1))<=.05+1e-12
    assert np.max(np.linalg.norm(np.diff(v,axis=0)/.001,axis=1))<=.05+1e-8
    assert np.max(np.linalg.norm(np.diff(x,axis=0)/.001,axis=1))<=speed+1e-8
    assert np.max(np.linalg.norm(np.diff(x,axis=0)/.001-(v[1:]+v[:-1])/2,axis=1))<.00003
    if speed==.05:assert p.sample(1.3).peak_speed_mps<speed

def test_large_finite_direction_normalized():
    p=profile(direction_xy=[1e308,1e308])
    assert np.isclose(np.linalg.norm(p.axis),1.)

def test_static_zero_seed_queries_and_reset():
    for kind,speed in [('static',.05),('linear_pingpong',0)]:
        p=make_profile(MotionConfig(type=kind,speed_mps=speed));p.reset([1,2,3])
        for t in [0,1,10,123]:
            r=p.sample(t);np.testing.assert_array_equal(r.position,[1,2,3]);assert not r.velocity.any()
    p=profile();expected=p.sample(8)
    for t in [4,2,6,100,8]*20:p.sample(t)
    np.testing.assert_array_equal(p.sample(8).position,expected.position)
    p.reset([.02,0,.907],42);np.testing.assert_array_equal(p.sample(8).position,expected.position)
    np.testing.assert_array_equal(profile().sample(8).position,expected.position)
    np.testing.assert_array_equal(p.sample(0).position,p.origin)

def test_preview_no_policy_and_cancel(tmp_path):
    c=json.loads((ROOT/'configs/validation/mock.json').read_text())
    c['scene']['motion']={'enabled':True}
    class PreviewBackend(MockBackend):
        def reset(self,folder):
            self.frame=type('Frame',(),{'sim_time':0})()
            return super().reset(folder)
        def step(self,action):
            assert action.tolist()==[0,0,0,0,0,0,-1]
            if self.step_index==3:(tmp_path/'CANCEL').touch()
            return super().step(action)
    with patch('vision_arm.validation.runner.validate'),patch('vision_arm.validation.runner.MockBackend',PreviewBackend):
        r=run(c,tmp_path,motion_preview=True,adapter_factory=lambda:pytest.fail('preview loaded policy'))
    assert r['status']=='cancelled' and r['query_count']==0
    assert r['mode']=='motion_preview' and not r['counts_toward_success_rate']
    assert (tmp_path/'rollout.mp4').stat().st_size>0
    assert r['motion_notice']=='同步动态目标测试，未模拟推理延迟期间的目标运动'

def test_request_validation_and_ui_units():
    c=json.loads((ROOT/'configs/validation/mock.json').read_text())
    c['scene']['motion']={'speed_mps':float('inf')}
    with pytest.raises(ValueError):validate(c)
    from vision_arm.validation.web import HTML
    assert "+$('motion-speed').value/100" in HTML
    assert "start('motion-preview')" in HTML
