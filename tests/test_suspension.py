"""Behavioral contracts for spatial references and physical interaction logic."""
from dataclasses import replace
import math
import numpy as np
import pytest
from vision_arm.data_generation.suspension import SuspensionConfig,make_suspension_profile
from vision_arm.data_generation.interaction import InteractionController
from vision_arm.data_generation.config import load_config,config_from_dict

@pytest.mark.parametrize('change',[{'speed_mps':-1},{'speed_mps':float('nan')},{'speed_mps':float('inf')},
 {'direction_xyz':(0,0,0)},{'plane_normal':(0,0,0)},{'origin_orientation':(0,0,0,0)},
 {'origin_orientation':(2,0,0,0)},{'half_range_m':0},{'acceleration_mps2':0},
 {'fade_s':0},{'max_tracking_force_n':-1},{'motion_type':'free_drift'},
 {'reference_frame':'world'},{'target_asset':'butter'},{'ellipse_radii_m':(-1,1)},
 {'workspace_lower':(.7,0,0)},{'enabled':1},{'gravity_assistance':1}])
def test_reject_invalid(change):
 with pytest.raises(ValueError):SuspensionConfig(**change)

def test_tabletop_default_and_serialization():
 c=load_config('configs/data_generation/grasp_cube_wrist.yaml')
 assert not c.suspension.enabled
 assert config_from_dict(c.to_dict())==c
 legacy=c.to_dict();legacy.pop('suspension');assert config_from_dict(legacy)==c
 with pytest.raises(ValueError):replace(c,suspension={'enabled':True},target='cube_2')

@pytest.mark.parametrize('kind',['hover','linear_pingpong_3d','ellipse_3d'])
@pytest.mark.parametrize('speed',[0.,.01,.03,.05])
def test_reference_physical_bounds_and_reproducibility(kind,speed):
 c=SuspensionConfig(enabled=True,motion_type=kind,speed_mps=speed,start_delay_s=.1)
 p=make_suspension_profile(c);p.reset(c.origin_position)
 q=make_suspension_profile(c);q.reset(c.origin_position)
 times=np.arange(0,30,.002)
 states=[p.sample(float(t)) for t in times]
 x=np.array([s.position for s in states]);v=np.array([s.velocity for s in states]);a=np.array([s.acceleration for s in states])
 lo,hi=p.bounds()
 assert np.all(x>=lo-1e-10) and np.all(x<=hi+1e-10)
 assert np.linalg.norm(v,axis=1).max()<=speed+1e-9
 assert np.linalg.norm(a,axis=1).max()<=c.acceleration_mps2+1e-9
 assert np.max(np.linalg.norm(np.diff(x,axis=0),axis=1))<=speed*.002+1e-8
 assert np.max(np.linalg.norm(np.diff(v,axis=0),axis=1))<=c.acceleration_mps2*.002+1e-8
 assert np.allclose(x[0],c.origin_position)
 for t in [3.,.01,29.,3.,.1]:
  assert np.array_equal(p.sample(t).position,q.sample(t).position)
 if speed==0 or kind=='hover':assert np.all(x==np.asarray(c.origin_position))
 if kind=='ellipse_3d':assert np.max(np.abs((x-c.origin_position)@np.array(c.plane_normal)))<1e-10

def evidence(**kw):
 return dict(dict(robot_contact=False,bilateral=False,closed=False,relative_speed_mps=0.,relative_drift_m=0.,relative_angle_rad=0.),**kw)

def test_yield_capture_release_hysteresis_and_reset():
 c=SuspensionConfig(contact_recovery_s=.25,release_hysteresis_s=.25,fade_s=.3);i=InteractionController(c);dt=.01;t=0.
 def run(n,e):
  nonlocal t
  for _ in range(n):t+=dt;i.update(e,dt,t)
 run(5,evidence(robot_contact=True));assert i.state=='CONTACT_YIELD'
 run(10,evidence());assert i.state=='CONTACT_YIELD'
 run(30,evidence());assert i.state=='TRACKING'
 # Closure command / unilateral brush cannot capture.
 run(50,evidence(closed=True));assert i.state=='TRACKING'
 run(30,evidence(robot_contact=True,closed=True));assert i.state=='CONTACT_YIELD'
 run(20,evidence(robot_contact=True,bilateral=True,closed=True));assert i.state=='CAPTURED'
 run(50,evidence(robot_contact=True,bilateral=True,closed=True));assert i.track_weight==0 and i.gravity_weight==0
 run(10,evidence());assert i.state=='CAPTURED'
 run(30,evidence());assert i.state=='RELEASE_TRANSITION'
 run(100,evidence());assert i.track_weight==0 and i.gravity_weight==0
 assert all('reason' in x and 'sim_time' in x for x in i.transitions)
 i.reset();assert i.state=='TRACKING' and not i.transitions and i.confirm==0 and i.track_weight==1

def test_resume_hover_transition_is_smooth():
 c=SuspensionConfig(release_behavior='resume_hover');i=InteractionController(c)
 e=evidence(robot_contact=True,bilateral=True,closed=True)
 for k in range(100):i.update(e,.01,k*.01)
 assert i.state=='CAPTURED' and i.track_weight==0
 values=[]
 for k in range(120):i.update(evidence(),.01,1+k*.01);values.append(i.track_weight)
 assert i.state=='TRACKING' and values[-1]==1
 assert np.max(np.abs(np.diff(values)))<=.01/c.fade_s+1e-10


def test_independent_acceptance_rejects_labels_assistance_open_wrong_target(monkeypatch):
 from types import SimpleNamespace as NS
 from vision_arm.data_generation.suspension_evaluator import SuspensionEvaluator
 from vision_arm.data_generation.target_mask import TargetMappingError
 c=load_config('configs/data_generation/suspended_target_grasp.yaml')
 target=NS(name='cube_1',generation=1,body_id=0)
 raw=np.zeros((1,6));evd=dict(bilateral=True,closed=True,relative_speed_mps=0.,relative_drift_m=0.,relative_angle_rad=0.,unsafe_collision=False)
 monkeypatch.setattr('vision_arm.data_generation.suspension_evaluator.contact_evidence',lambda *args:evd.copy())
 state=dict(gravity_force=[0,0,0],tracking_force=[0,0,0],applied_torque=[0,0,0],failure_reason=None,interaction_state='CAPTURED')
 driver=NS(get_state=lambda:state)
 scene=NS(sim=NS(motion_driver=driver,_env=NS(env=NS(sim=NS(data=NS(xfrc_applied=raw))))))
 evaluator=SuspensionEvaluator(c,scene);evaluator.reset(target)
 truth=NS(target=target,position=np.zeros(3),grasped=True)
 def sample(step):return evaluator.update(NS(generation=1,target_identity='cube_1',step_index=step,sim_time=step*.05,benchmark_success=None),truth)
 for step in range(12):
  evd['bilateral']=False;truth.position[2]+=.01;assert not sample(step)['custom_success']
 evd['bilateral']=True;state['gravity_force']=[0,0,.3];raw[0,2]=.3
 for step in range(12,24):truth.position[2]+=.01;assert not sample(step)['custom_success']
 state['gravity_force']=[0,0,0];raw[:]=0
 for step in range(24,36):truth.position[2]+=.006;result=sample(step)
 assert result['custom_success'] and result['assistance_removed']
 evd['closed']=False;assert not sample(36)['custom_success']
 # Teaching mode still rejects an external torque outside the suspension channel.
 evaluator.config=replace(c,suspension=replace(c.suspension,gravity_assistance=True))
 evaluator.reset(target);evd['closed']=True;state['gravity_force']=[0,0,.3];raw[0,2]=.3;raw[0,3]=.01
 for step in range(12):truth.position[2]+=.006;assert not sample(step)['custom_success']
 raw[0,3]=0
 for step in range(12,24):truth.position[2]+=.006;result=sample(step)
 assert result['custom_success'] and result['acceptance_mode']=='gravity_assisted_teaching'
 evaluator.reset(target);truth.target=NS(name='wrong',generation=1,body_id=0)
 with pytest.raises(TargetMappingError):sample(0)
