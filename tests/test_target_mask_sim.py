"""Real EGL alignment at final control state, including reset and target swaps."""
import os
import numpy as np
import pytest
pytestmark=pytest.mark.skipif(os.environ.get('VISION_RUN_SIM')!='1',reason='opt-in real EGL test')


def test_real_scene_masks_sync_and_rebuild():
    from vision_arm.data_generation.config import load_config
    from vision_arm.data_generation.scene import GraspScene
    from vision_arm.data_generation.target_mask import TargetMappingError
    from vision_arm import Action
    from scripts.validate_target_masks import audit_frame
    cfg=load_config('configs/data_generation/grasp_baseline.yaml')
    with GraspScene(cfg) as scene:
        rng_before=np.random.get_state()
        first=scene.reset();old=scene._resolver;old_rgb=first.rgb.copy()
        rng_after=np.random.get_state()
        assert rng_before[0]==rng_after[0] and rng_before[2:]==rng_after[2:]
        np.testing.assert_array_equal(rng_before[1],rng_after[1])
        body_pos=scene.sim._env.sim.model.body_pos.copy()
        qpos=scene.sim._env.sim.data.qpos.copy()
        assert scene.sim.camera_names==('agentview',)
        assert first.mask.any();audit_frame(scene,first)
        for _ in range(8):
            f=scene.step(Action.delta(dx=.1,gripper=-1)).observation
            audit_frame(scene,f)
        np.testing.assert_array_equal(first.rgb,old_rgb)
        assert not first.rgb.flags.writeable
        assert set(first.policy_inputs())=={'rgb','mask','mask_valid','eef_pos','eef_quat','joint_pos','joint_vel','gripper_qpos','instruction'}
        second=scene.reset(target='akita_black_bowl_2')
        audit_frame(scene,second)
        assert second.mask.any() and not np.logical_and(first.mask,second.mask).any()
        np.testing.assert_array_equal(body_pos,scene.sim._env.sim.model.body_pos)
        np.testing.assert_array_equal(qpos,scene.sim._env.sim.data.qpos)
        np.testing.assert_allclose(first.rgb.astype(np.int16),second.rgb.astype(np.int16),atol=1,rtol=0)
        assert np.count_nonzero(first.rgb!=second.rgb)<=32
        assert second.generation!=first.generation
        with pytest.raises(TargetMappingError):old.assert_current(scene.sim._env.env,scene.sim.generation)
        with pytest.raises(ValueError):scene.reset(target='not_a_target')
        assert scene.target.name=='akita_black_bowl_2'
        scene.sim.step(Action.open_gripper())
        with pytest.raises(RuntimeError,match='outside scene'):scene.step(Action.open_gripper())
