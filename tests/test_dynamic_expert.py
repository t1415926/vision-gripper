"""Dynamic expert behavior: motion evidence, live closure, lift separation and resets."""
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import pytest
from test_grasp_expert import fixture,ID
from vision_arm.data_generation.config import load_config
from vision_arm.data_generation.experts.dynamic_grasp import DynamicGraspFSM
from vision_arm.data_generation.experts.grasp_fsm import ExpertFailure
from vision_arm.data_generation.experts.registry import create

CFG=load_config('configs/data_generation/combo_v2_color_primitives_base_n3.yaml')
CFG=replace(CFG,motion=dict(enabled=True,type='global_loop',speed_mps=.05))
TARGET=SimpleNamespace(name='cylinder_purple',generation=1)

def frame(step,x=0,contact=False):
 o,t=fixture(step,contact=contact)
 o.target_identity=TARGET.name;o.sim_time=step/20;o.masks_valid=True
 objects={TARGET.name:{'position':np.array([x,0,.932]),'grasped':contact}}
 t=replace(t,target=TARGET,position=np.array([x,0,.932]),objects=objects)
 return o,t

def expert():
 f=create('dynamic-geometry-fsm-v1',CFG);f.reset(TARGET);return f

def test_wait_for_actual_motion_no_static_success():
 f=expert()
 for i in range(100):
  a=f.act(*frame(i));np.testing.assert_array_equal(a,[0,0,0,0,0,0,-1])
 assert f.stage=='settle' and not f.moved
 f.act(*frame(100,.004));assert f.moved and f.stage!='settle'

def test_follow_while_closing_not_frozen_goal():
 f=expert();f.stage='close';f.entered=50
 o,t=frame(50,0);o.proprioception['eef_pos']=t.position.copy()
 f.act(o,t)
 o,t=frame(51,.0025);o.proprioception['eef_pos']=np.array([0,0,.932])
 a=f.act(o,t)
 assert a[0]>0 and a[6]==1
 assert f.tracking_diagnostics['goal'][0]==.0025
 assert f.tracking_diagnostics['feedforward_m'][0]>0
 assert f.stage=='close'

def test_lift_anchor_and_contact_required():
 f=expert();f.stage='close';f.entered=20
 for i in range(30,33):
  o,t=frame(i,.002*i,contact=True);o.proprioception['eef_pos']=t.position.copy();f.act(o,t)
 assert f.stage=='lift';goal=f.lift_goal.copy()
 f.act(*frame(33,.1,True));np.testing.assert_array_equal(f.lift_goal,goal)
 assert f.tracking_diagnostics['feedforward_m']==[0,0,0]
 f.reset(TARGET);assert not f.moved and f.previous_time is None and not f.velocity.any() and f.retries==0

def test_mask_contract_and_time():
 f=expert();o,t=frame(0);o.masks_valid=False
 with pytest.raises(ExpertFailure,match='invalid_mask'):f.act(o,t)
 f.reset(TARGET);f.act(*frame(0));o,t=frame(1);o.sim_time=0
 with pytest.raises(ExpertFailure,match='sim_time'):f.act(o,t)

@pytest.mark.parametrize('motion',[{'enabled':False},{'enabled':True,'type':'static'},{'enabled':True,'type':'global_loop','speed_mps':0}])
def test_reject_nondynamic(motion):
 with pytest.raises(ValueError,match='nonzero'):DynamicGraspFSM(replace(CFG,motion=motion))

def test_clipping_no_extra_policy_inputs():
 f=expert();f.stage='approach';o,t=frame(50,.3)
 a=f.act(o,t);assert a.shape==(7,) and np.isfinite(a).all() and np.max(abs(a))<=1
 assert set(o.proprioception)=={'eef_pos','eef_quat','gripper_qpos','joint_pos','joint_vel'}
