"""Real single-camera contract probe; not an expert or collector."""
import os
import hashlib
from pathlib import Path
import numpy as np
import pytest

pytestmark = pytest.mark.skipif(os.environ.get("VISION_RUN_SIM") != "1", reason="opt-in EGL test")


def test_installed_scene_and_single_camera_contract():
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from vision_arm.data_generation.config import load_config, validate_installed_task, TARGETS
    from vision_arm.datasets.schema import validate_episode, MaskStatus
    from test_data_generation_contract import episode
    cfg=load_config("configs/data_generation/grasp_baseline.yaml")
    suite=benchmark.get_benchmark_dict()[cfg.suite]()
    task=validate_installed_task(cfg,suite)
    bddl=Path(get_libero_path("bddl_files"))/task.problem_folder/task.bddl_file
    states=suite.get_task_init_states(cfg.task_id)
    env=OffScreenRenderEnv(bddl_file_name=str(bddl), camera_names=[cfg.camera],
        camera_heights=cfg.image_size,camera_widths=cfg.image_size,camera_segmentations="instance",
        control_freq=cfg.control_hz,horizon=cfg.max_steps)
    try:
        env.seed(cfg.seed);env.reset();obs=env.set_init_state(states[cfg.initial_state])
        assert len(env.env.robots)==1 and env.env.camera_names==["agentview"]
        assert all(t in env.env.objects_dict and t in env.env.model.instances_to_ids for t in TARGETS)
        c=env.env.robots[0].part_controllers["right"]
        assert c.input_ref_frame=="base" and c.input_type=="delta"
        assert np.allclose(c.origin_ori,np.eye(3))
        assert np.allclose(c.output_max,[.05]*3+[.5]*3)
        assert np.allclose(c.output_min,[-.05]*3+[-.5]*3)
        assert np.allclose(c.input_min,-np.ones(6)) and np.allclose(c.input_max,np.ones(6))
        assert c._goal_update_mode == "achieved"
        assert env.env.robots[0].gripper["right"].__class__.__name__=="PandaGripper"
        low,high=env.env.action_spec
        assert np.array_equal(low,[-1]*7) and np.array_equal(high,[1]*7)
        data,meta=episode(n=1,size=cfg.image_size)
        # Test fixture only: pinned robosuite robot_env.py enumerates instances then adds 1.
        # Production identity/mapping/error handling is intentionally left to stage 3.
        pixel_id=list(env.env.model.instances_to_ids).index(cfg.target)+1
        frames=[];times=[];success=[]
        frames.append(obs);times.append(float(env.sim.data.time));success.append(bool(env.check_success()))
        data["actions/control"][0,-1]=-1
        obs,_,done,_=env.step(data["actions/control"][0])
        frames.append(obs);times.append(float(env.sim.data.time));success.append(bool(env.check_success()))
        for i,o in enumerate(frames):
            rgb=o["agentview_image"]
            seg=o["agentview_segmentation_instance"]
            assert seg.shape==(cfg.image_size,cfg.image_size,1) and seg.dtype==np.int32
            assert rgb.dtype==np.uint8 and rgb.std()>5
            data["observations/rgb"][i]=rgb[::-1]
            data["observations/mask"][i]=(seg[::-1,:,0]==pixel_id).astype(np.uint8)
            assert data["observations/mask"][i].sum()>0
            for key in ("eef_pos","eef_quat","gripper_qpos","joint_pos","joint_vel"):
                data["observations/"+key][i]=o["robot0_"+key]
        data["observations/sim_time"][:]=times
        data["observations/elapsed_time"][:]=np.asarray(times)-times[0]
        data["actions/sim_time"][:]=times[:-1]
        data["evaluation/benchmark_success"][:]=success
        data["transitions/env_done"][0]=done
        meta["benchmark_success"]=success[-1]
        meta["provenance"]["bddl_sha256"]=hashlib.sha256(bddl.read_bytes()).hexdigest()
        meta["provenance"]["initial_state_sha256"]=hashlib.sha256(
            np.asarray(states[0],dtype="<f8").tobytes()).hexdigest()
        assert validate_episode(data,meta)==1
    finally: env.close()
