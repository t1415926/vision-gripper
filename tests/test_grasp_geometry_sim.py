"""Opt-in development reset tests; never load frozen test initial states."""
import os
from dataclasses import replace
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
pytestmark=pytest.mark.skipif(os.environ.get('VISION_RUN_SIM')!='1',reason='opt-in EGL debug states')

def test_explicit_yaw_and_policy_truth_boundary():
    from vision_arm.data_generation.scene import GraspScene
    from vision_arm.data_generation.config import load_config
    from vision_arm.data_generation.experts.base import read_truth
    with GraspScene(load_config('configs/data_generation/dev_grasp_box_0_v4c.yaml')) as scene:
        obs=scene.reset();truth=read_truth(scene)
        np.testing.assert_allclose(truth.rotation,Rotation.from_euler('z',.37).as_matrix(),atol=1e-6)
        initial=scene.sim.initial_state_vector.copy()
        assert not {'rotation','body_velocity','position','mass_kg','diagnostic_truth'} & set(obs.policy_inputs())
        scene.reset();np.testing.assert_array_equal(initial,scene.sim.initial_state_vector)

def test_legacy_debug_reset_is_target_independent():
    from vision_arm.data_generation.scene import GraspScene
    from vision_arm.data_generation.config import load_config
    with GraspScene(load_config('configs/data_generation/table_blue_mixed.yaml')) as scene:
        scene.reset();initial=scene.sim.initial_state_vector.copy()
        scene.reset(target='cylinder_green');np.testing.assert_array_equal(initial,scene.sim.initial_state_vector)
        # Confirm intentional legacy orientation, not rewritten to explicit yaw=0.
        from vision_arm.data_generation.experts.base import read_truth
        assert read_truth(scene).rotation[0,0]<-.99
