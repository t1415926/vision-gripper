"""Real custom-scene identity, reproducibility and final-state sensor audit."""
import os
from dataclasses import replace
import numpy as np
import pytest
pytestmark=pytest.mark.skipif(os.environ.get('VISION_RUN_SIM')!='1',reason='opt-in real EGL test')

def test_cube_reset_identity_sync_and_policy_boundary():
 from vision_arm.data_generation.config import load_config
 from vision_arm.data_generation.scene import GraspScene
 from vision_arm.data_generation.experts.base import read_truth
 from vision_arm.data_generation.experts.grasp_fsm import GraspFSM
 from vision_arm.data_generation.evaluator import GraspEvaluator
 from vision_arm.data_generation.target_mask import TargetMappingError
 from scripts.validate_target_masks import audit_frame
 with GraspScene(load_config('configs/data_generation/grasp_cube.yaml')) as scene:
  rng=np.random.get_state();first=scene.reset();after=np.random.get_state()
  np.testing.assert_array_equal(rng[1],after[1]);assert rng[2:]==after[2:]
  assert first.mask.any() and first.benchmark_success is None
  saved=scene.sim.initial_state_vector.copy();audit_frame(scene,first)
  f=GraspFSM(scene.config);f.reset(scene.target)
  evaluator=GraspEvaluator(scene.config);evaluator.reset(scene.target)
  t=read_truth(scene);initial={n:v['position'].copy() for n,v in t.objects.items()}
  assert np.linalg.norm(initial['cube_1'][:2]-initial['cube_2'][:2])>.15
  for i in range(20):
   o=scene.step([0,0,0,0,0,0,-1]).observation
   if i in (0,19):audit_frame(scene,o)
  t=read_truth(scene)
  for n,v in t.objects.items():
   assert np.linalg.norm(v['position'][:2]-initial[n][:2])<.002
   assert abs(v['position'][2]-.92)<.002
  second=scene.reset(target='cube_2');audit_frame(scene,second)
  np.testing.assert_array_equal(saved,scene.sim.initial_state_vector)
  assert second.mask.any() and not np.logical_and(first.mask,second.mask).any()
  assert set(second.policy_inputs())=={'rgb','mask','mask_valid','eef_pos','eef_quat','joint_pos','joint_vel','gripper_qpos','instruction'}
  with pytest.raises(TargetMappingError):f.act(second,read_truth(scene))
  with pytest.raises(TargetMappingError):evaluator.update(second,read_truth(scene))
  scene.config=replace(scene.config,initial_state=19)
  scene.reset();assert not np.array_equal(saved,scene.sim.initial_state_vector)
