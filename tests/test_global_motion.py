"""Whole-path safety, continuously circulating motion and multi-scene compatibility."""
from dataclasses import replace
from pathlib import Path
import json,math
import numpy as np
import pytest
from vision_arm.data_generation.motion import MotionConfig,make_profile
from vision_arm.data_generation.motion_workspace import MotionWorkspace
from vision_arm.data_generation.config import GraspConfig

def profile(**kw):
    p=make_profile(MotionConfig(enabled=True,type='global_loop',**kw));p.reset([0,0,.907]);return p

@pytest.mark.parametrize('radius',[.1,.15,.22])
@pytest.mark.parametrize('speed',[0,.01,.05])
def test_circle_limits_continuity_and_no_reversals(radius,speed):
    p=profile(loop_radius_m=radius,speed_mps=speed)
    ts=np.arange(0,70,.01);samples=[p.sample(t) for t in ts]
    x=np.array([r.position for r in samples]);v=np.array([r.velocity for r in samples]);a=np.array([r.acceleration for r in samples])
    assert np.max(np.linalg.norm(v,axis=1))<=speed+1e-10
    assert np.max(np.linalg.norm(a,axis=1))<=p.config.acceleration_mps2+1e-10
    assert np.max(np.linalg.norm(np.diff(v,axis=0)/.01,axis=1))<=p.config.acceleration_mps2+1e-6
    assert np.max(np.linalg.norm(np.diff(x,axis=0)/.01-v[1:],axis=1))<.0004
    if speed:
        np.testing.assert_allclose(np.linalg.norm(x-p.center,axis=1),radius,atol=1e-12)
        after=v[ts>5];np.testing.assert_allclose(np.linalg.norm(after,axis=1),p.peak_speed,atol=1e-12)
        # No stopping at endpoints; tangential angular motion always has same sign.
        cross=np.cross(x-p.center,v)[:,2];assert np.max(cross)<=1e-12 and np.min(cross)<0
    else:np.testing.assert_array_equal(x,np.tile(p.origin,(len(x),1)))

def test_full_loop_reset_and_queries():
    p=profile(speed_mps=.05)
    ramp=p.peak_speed/(p.config.acceleration_mps2/2)
    lap=2*math.pi*p.radius/p.peak_speed
    np.testing.assert_allclose(p.sample(5).position,p.sample(5+10*lap).position,atol=1e-12)
    expected=p.sample(17).position
    for t in [1,100,5,.1,17]:p.sample(t)
    np.testing.assert_array_equal(p.sample(17).position,expected)
    p.reset([0,0,.907]);np.testing.assert_array_equal(p.sample(17).position,expected)
    np.testing.assert_allclose(p.sample(0).position,p.origin)
    assert p.preview_duration()>p.config.start_delay_s+lap+ramp/2

def workspace(obstacles=()):
    return MotionWorkspace(np.array([-.45,-.48,0]),np.array([.4,.48,1]),list(obstacles),np.array([.048,.048,.006]),np.array([.048,.048,.08]))

def test_obstacle_inside_loop_is_not_path_collision():
    p=profile()
    # Central obstacle is inside the circle but outside the swept carrier.
    w=workspace([('middle',np.array([.14,-.01,.9]),np.array([.16,.01,1.]))])
    w.validate(p)
    w.obstacles.append(('on path',np.array([.14,.14,.9]),np.array([.16,.16,1.])))
    with pytest.raises(ValueError,match='on path'):w.validate(p)

def test_planner_determinism_no_shrinking_and_no_fallback():
    c=MotionConfig(enabled=True,type='global_loop',speed_mps=.05)
    w=workspace([('block requested heading',np.array([.28,-.03,.9]),np.array([.32,.03,1.]))])
    a=w.plan(c,[0,0,.907]);b=w.plan(c,[0,0,.907])
    assert a.config==b.config and a.config.loop_radius_m==.15
    assert a.config.direction_xy!=(1.,0.)
    w.validate(a)
    w.obstacles.append(('enclosure',np.array([-.5,-.5,.8]),np.array([.5,.5,1.2])))
    with pytest.raises(ValueError,match='no local/static fallback'):w.plan(c,[0,0,.907])

def test_entire_arc_enclosed_between_checkpoints():
    p=profile(direction_xy=[.2,.3]);boxes=p.sweep_boxes()
    for i,(lo,hi) in enumerate(boxes):
        for angle in np.linspace(i*2*math.pi/128,(i+1)*2*math.pi/128,21):
            point=p.center+p.radius*(-p.axis*math.cos(angle)+p.tangent*math.sin(angle))
            assert np.all(point>=lo-1e-12) and np.all(point<=hi+1e-12)

@pytest.mark.parametrize('r',[.09,.23,float('nan'),float('inf'),True])
def test_illegal_global_radius(r):
    with pytest.raises(ValueError):MotionConfig(loop_radius_m=r)

def test_registered_scene_targets():
    root=Path(__file__).resolve().parents[1]
    catalog=json.loads((root/'configs/validation/catalog.json').read_text())
    from vision_arm.data_generation.layouts import get_layout
    checked=set();targets=set()
    for name,item in catalog['scenes'].items():
        spec=get_layout(name).get('spec',{})
        for obj in spec.get('objects',[]):
            if obj['role']!='target' or obj['asset'] not in ('box','cylinder','butter','cream_cheese'):continue
            c={**item['config'],'target':obj['name'],'motion':{'enabled':True,'type':'global_loop'}}
            GraspConfig(**c);checked.add(name);targets.add(obj['asset'])
    assert len(checked)==60 and targets=={'box','cylinder','butter','cream_cheese'}
