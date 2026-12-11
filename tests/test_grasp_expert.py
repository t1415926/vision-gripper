from types import SimpleNamespace
from dataclasses import replace
import numpy as np
import pytest
from vision_arm.data_generation.config import load_config
from vision_arm.data_generation.experts.base import Truth
from vision_arm.data_generation.experts.grasp_fsm import GraspFSM,ExpertFailure,PHASES,LIMITS
from vision_arm.data_generation.evaluator import GraspEvaluator
from vision_arm.data_generation.target_mask import TargetMappingError
from vision_arm.datasets.schema import ExpertPhase,validate_episode
from test_data_generation_contract import episode

CFG=load_config('configs/data_generation/grasp_cube.yaml')
ID=SimpleNamespace(name='cube_1',generation=1)
def fixture(step=0,z=.92,contact=False,other_z=.92,other_contact=False):
 p={'eef_pos':np.array([0.,0.,1.05]),'eef_quat':np.array([1.,0,0,0]),
 'gripper_qpos':np.array([.04,-.04]),'joint_vel':np.zeros(7),'joint_pos':np.zeros(7)}
 o=SimpleNamespace(step_index=step,generation=1,target_identity='cube_1',mask_valid=True,proprioception=p,benchmark_success=None)
 objects={'cube_1':{'position':np.array([0,0,z]),'grasped':contact},'cube_2':{'position':np.array([0,.2,other_z]),'grasped':other_contact}}
 t=Truth(ID,np.array([0,0,z]),np.eye(3),contact,objects,np.eye(3),np.zeros(3),np.eye(3))
 return o,t

def test_settle_actions_transition_and_reset():
 f=GraspFSM(CFG);f.reset(ID)
 for i in range(20):assert np.array_equal(f.act(*fixture(i)),[0,0,0,0,0,0,-1])
 f.act(*fixture(20));assert f.stage=='align'
 for i in range(21,24):f.act(*fixture(i))
 assert f.stage=='descend'
 assert f.phase==ExpertPhase.DESCEND
 f.reset(ID);assert f.stage=='settle' and f.last_step is None and f.lift_goal is None and f.contact_streak==0
 assert set(PHASES.values()) <= set(ExpertPhase)

@pytest.mark.parametrize('stage',list(LIMITS))
def test_phase_timeouts(stage):
 f=GraspFSM(CFG);f.reset(ID);f.stage=stage
 with pytest.raises(ExpertFailure,match=stage+'_timeout'):f.act(*fixture(LIMITS[stage]))

def test_total_timeout_mask_stale_nonfinite():
 f=GraspFSM(CFG);f.reset(ID)
 with pytest.raises(ExpertFailure,match='time_limit'):f.act(*fixture(400))
 f.reset(ID);o,t=fixture();o.mask_valid=False
 with pytest.raises(ExpertFailure,match='invalid_mask'):f.act(o,t)
 f.reset(ID);o,t=fixture();o.generation=2
 with pytest.raises(TargetMappingError):f.act(o,t)
 f.reset(ID);o,t=fixture();o.proprioception['eef_pos'][0]=np.nan
 with pytest.raises(ExpertFailure,match='nonfinite'):f.act(o,t)

def test_actions_bounded_and_quat_sign():
 acts=[]
 for sign in (1,-1):
  f=GraspFSM(CFG);f.reset(ID);f.stage='approach';f.entered=20
  o,t=fixture(20);o.proprioception['eef_pos'][:]=100;o.proprioception['eef_quat']*=sign
  action=f.act(o,t);assert np.isfinite(action).all() and (abs(action)<=1).all();acts.append(action)
 assert np.allclose(*acts)

def test_hold_counter_slip_and_reset():
 e=GraspEvaluator(CFG);e.reset(ID)
 for i in range(21):e.update(*fixture(i))
 for i in range(21,30):assert not e.update(*fixture(i,z=1.02,contact=True))['custom_success']
 r=e.update(*fixture(30,z=1.02,contact=False));assert r['hold_count']==0 and r['slipped']
 for i in range(31,41):r=e.update(*fixture(i,z=1.02,contact=True))
 assert r['custom_success'] and r['benchmark_success'] is None
 e.reset(ID);assert e.z_ref is None and e.hold_count==0 and e.last_step is None

@pytest.mark.parametrize('z,contact',[(.92,False),(.92,True),(1.02,False)])
def test_ee_lift_close_or_height_alone_not_success(z,contact):
 e=GraspEvaluator(CFG);e.reset(ID)
 for i in range(21):e.update(*fixture(i))
 for i in range(21,40):
  o,t=fixture(i,z=z,contact=contact);o.proprioception['eef_pos'][2]=2
  assert not e.update(o,t)['custom_success']

def test_wrong_target_requires_grasp_and_lift_not_touch():
 e=GraspEvaluator(CFG);e.reset(ID)
 for i in range(21):e.update(*fixture(i))
 for i in range(21,31):r=e.update(*fixture(i,other_contact=True))
 assert not r['wrong_targets']
 for i in range(31,41):r=e.update(*fixture(i,other_z=1.02,other_contact=True))
 assert not r['custom_success'] and r['failure_reason']=='wrong_target' and r['wrong_targets']==['cube_2']
 o,t=fixture(41);o.target_identity='cube_2'
 with pytest.raises(TargetMappingError):e.update(o,t)

def test_schema_v11_na_and_v10_compatibility():
 d,m=episode();assert validate_episode(d,m)==3
 cfg=replace(CFG,image_size=32)
 m.update(format_version='1.1.0',config=cfg.to_dict(),target_identity='cube_1',benchmark_success=None,benchmark_instruction='N/A: custom region predicate')
 d['evaluation/benchmark_success']=np.full(4,-1,dtype=np.int8)
 assert validate_episode(d,m)==3
 m['benchmark_success']=False
 with pytest.raises(ValueError):validate_episode(d,m)

@pytest.mark.parametrize('index',[20,-1])
def test_custom_state_count(index):
 with pytest.raises(ValueError):replace(CFG,initial_state=index)

def test_descend_close_lift_hold_transitions_require_feedback():
 f=GraspFSM(CFG);f.reset(ID);f.stage='descend';f.entered=20
 for step in range(20,23):
  o,t=fixture(step);o.proprioception['eef_pos']=t.position.copy();f.act(o,t)
 assert f.stage=='close' and f.phase==ExpertPhase.CLOSE
 for step in range(23,32):
  o,t=fixture(step,contact=False);o.proprioception['eef_pos']=t.position.copy();f.act(o,t)
 assert f.stage=='close'
 for step in range(32,35):
  o,t=fixture(step,contact=True);o.proprioception['eef_pos']=t.position.copy();f.act(o,t)
 assert f.stage=='lift'
 o,t=fixture(35,z=1.02,contact=True);o.proprioception['eef_pos']=f.lift_goal.copy();f.act(o,t)
 assert f.stage=='hold' and f.phase==ExpertPhase.HOLD


def test_environment_success_does_not_make_custom_success():
 e=GraspEvaluator(CFG);e.reset(ID)
 for step in range(35):
  o,t=fixture(step);o.benchmark_success=True
  result=e.update(o,t)
  assert result['benchmark_success'] and not result['custom_success']


def test_rotated_base_and_controller_site_offset():
 from scipy.spatial.transform import Rotation
 f=GraspFSM(CFG);f.reset(ID);f.stage='approach';f.entered=20
 o,t=fixture(20);o.proprioception['eef_pos']=np.array([-.01,0,1.05])
 t=replace(t,base_rotation=Rotation.from_euler('z',90,degrees=True).as_matrix())
 a=f.act(o,t)
 assert abs(a[0])<1e-8 and a[1]<0
