"""Opt-in real physical probes; impulses are labeled test interventions, never data."""
import os,json
from pathlib import Path
from dataclasses import replace
import numpy as np
import pytest
pytestmark=pytest.mark.skipif(os.environ.get('VISION_ARM_SUSPENSION_PHYSICS')!='1',reason='Isolated remote physics smoke required')

def build(tmp,**kwargs):
 from vision_arm.data_generation.config import load_config
 from vision_arm.validation.backends import GraspBackend
 c=replace(load_config('configs/data_generation/suspended_target_grasp.yaml'),image_size=64,
           suspension=dict(enabled=True,**kwargs))
 import uuid
 folder=Path(os.environ['SUSPENSION_SMOKE_ROOT'])/(tmp+'-'+uuid.uuid4().hex[:6]);folder.mkdir()
 b=GraspBackend({'scene':c.to_dict()},folder);b.reset(folder)
 return b,folder

def test_hover_push_actual_reference_mask_reset():
 b,folder=build('physical-push')
 try:
  b.evaluate();dr=b.scene.sim.motion_driver;d=dr.sim.data;m=dr.sim.model
  origin=d.body_xpos[dr.body].copy();records=[]
  for i in range(40):b.step([0,0,0,0,0,0,-1]);assert not b.evaluate()['custom_success']
  assert np.linalg.norm(d.body_xpos[dr.body]-origin)<1e-5
  assert b.independent_mask_audit()['equal']
  assert b.observe()[0].state.shape==(9,)
  # Add a finite force pulse without replacing the suspension contribution.
  pulse=np.array([.25,0.,0.]);d.xfrc_applied[dr.body,:3]+=pulse
  for i in range(2):b.step([0,0,0,0,0,0,-1]);assert not b.evaluate()['custom_success'];records.append(dr.get_state())
  np.testing.assert_allclose(d.xfrc_applied[dr.body,:3]-dr.previous_wrench[:3],pulse,atol=1e-10)
  d.xfrc_applied[dr.body,:3]-=pulse
  assert np.linalg.norm(d.body_xpos[dr.body]-origin)>.008
  assert np.linalg.norm(d.body_xpos[dr.body]-np.array(dr.get_state()['reference_position']))>.008
  for i in range(50):
   b.step([0,0,0,0,0,0,-1]);assert not b.evaluate()['custom_success'];records.append(dr.get_state())
  assert np.linalg.norm(d.body_xpos[dr.body]-origin)<.002
  # Force-induced off-axis motion is real; rendered geometry mask stays aligned.
  assert b.independent_mask_audit()['equal']
  (folder/'probe.json').write_text(json.dumps(dict(intervention='0.25N x pulse for 0.10 simulated seconds; no qpos writes',records=records)))
  dr.record=None;b.scene.reset();assert dr.interaction.state=='TRACKING' and not dr.interaction.transitions
  assert np.allclose(dr.previous_wrench,0) and dr.epoch==0
 finally:b.close()

@pytest.mark.parametrize('behavior',['fall','resume_hover'])
def test_real_grasp_transport_release(behavior):
 from vision_arm.data_generation.experts.registry import create
 from vision_arm.data_generation.experts.base import read_truth
 b,folder=build('physical-release-'+behavior,release_behavior=behavior)
 try:
  expert=create('suspended-geometry-fsm-v1',b.config);expert.reset(b.scene.target)
  records=[];ev=b.evaluate();success=False
  for _ in range(500):
   action=expert.act(b.frame,read_truth(b.scene));done=b.step(action);ev=b.evaluate();records.append(b.motion_state())
   if ev['custom_success']:success=True;break
   if done:break
  assert success,ev
  dr=b.scene.sim.motion_driver;captured=dr.get_state();assert captured['interaction_state']=='CAPTURED'
  assert np.linalg.norm(captured['applied_force'])<b.config.suspension.assistance_force_tolerance_n
  before=np.array(captured['target_position']);previous=before.copy();peak_jump=0.;observed=[];lost=False
  before_release=ev
  for _ in range(50):
   done=b.step([0,0,0,0,0,0,-1]);ev=b.evaluate();s=dr.get_state();observed.append(s);records.append(s)
   pos=np.array(s['target_position']);peak_jump=max(peak_jump,float(np.linalg.norm(pos-previous)));previous=pos
   lost |= not ev['physical_contact']['bilateral'] or not ev['physical_contact']['closed']
   if lost:assert not ev['custom_success']
   if done:break
  (folder/'release-debug.json').write_text(json.dumps(dict(before=captured,observed=observed,evaluation=ev)))
  assert lost
  assert any(t['to_state']=='RELEASE_TRANSITION' for s in observed for t in s['transitions'])
  if behavior=='fall':
   assert observed[-1]['gravity_weight']==0 and observed[-1]['target_position'][2]<before[2]-.03
  else:
   assert any(s['phase']=='resume_hover' for s in observed)
   assert observed[-1]['interaction_state']=='TRACKING',observed[-1]
   assert observed[-1]['failure_reason'] is None,observed[-1]
   assert np.linalg.norm(observed[-1]['target_velocity'])<.03
  assert peak_jump<.10
  (folder/'probe.json').write_text(json.dumps(dict(evaluation_before_release=before_release,peak_control_step_displacement_m=peak_jump,records=records)))
 finally:b.close()
