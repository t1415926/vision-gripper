"""Contract failures that would silently mislabel training data."""
from copy import deepcopy
import numpy as np
import pytest
from vision_arm.data_generation.config import load_config, config_from_dict, validate_installed_task
from vision_arm.datasets.schema import (FIELDS, CONTROLLER, validate_episode, validate_metadata,
    policy_observation, MaskStatus)

CONFIG = "configs/data_generation/grasp_baseline.yaml"


def episode(n=3, size=32):
    cfg = load_config(CONFIG).to_dict()
    cfg["image_size"] = size
    dimensions = {"O": n+1, "T": n, "H": size, "W": size}
    data = {name: np.zeros(tuple(dimensions.get(x, x) for x in field.shape), dtype=field.dtype)
            for name, field in FIELDS.items()}
    data["observations/eef_quat"][:, 3] = 1
    data["observations/mask"][:, 0, 0] = 1
    data["observations/mask_valid"][:] = True
    data["observations/sim_time"][:] = np.arange(n+1) / 20
    data["observations/elapsed_time"][:] = data["observations/sim_time"]
    data["actions/sim_time"][:] = data["observations/sim_time"][:-1]
    meta = dict(format_version="1.0.0", episode_id="unit-test", scene_group_id="same-scene",
        created_at_utc="2026-10-29T06:00:00Z", config=cfg, target_identity=cfg["target"],
        instruction=cfg["instruction"], benchmark_instruction="place bowl on plate",
        provenance=dict(source_sha256={"test": "a"*64}, bddl_sha256="b"*64,
            initial_state_sha256="c"*64, libero_commit="d"*40, versions={"test":"1"},
            controller=deepcopy(CONTROLLER)), termination_reason="expert_failure",
        trajectory_status="failure", quality_errors=[], custom_success=False,
        benchmark_success=False, image_transform="vertical_flip_only", mask_source="sim_instance_gt")
    return data, meta


def test_defaults_and_policy_allowlist():
    cfg = load_config(CONFIG)
    assert cfg.time_limit_s == 20
    d,m = episode()
    assert validate_episode(d,m) == 3
    p = policy_observation(d,0,m)
    assert set(p) == {"rgb","mask","mask_valid","eef_pos","eef_quat","gripper_qpos",
                      "joint_pos","joint_vel","instruction"}
    p["rgb"][:] = 5
    assert not d["observations/rgb"].any()


@pytest.mark.parametrize("key,value", [
    ("control_hz",10),("control_hz",True),("task_id",1),("task_id",2.0),
    ("initial_state",50),("initial_state",-1),("seed",-1),("seed",2**32),
    ("camera",["agentview"]),("target",0),("target","missing"),("robot","Sawyer"),
    ("max_steps",0),("max_steps",30),("hold_steps",0),("settle_steps",-1),
    ("image_size",0),("lift_height_m",float("nan")),("lift_height_m",True),
    ("lift_height_m",-1),("output_dir","relative"),("output_dir","/aidata/Dts/../other"),
    ("format_version","2"),("instruction",""),("extra",1)])
def test_invalid_config(key,value):
    cfg = load_config(CONFIG).to_dict(); cfg[key]=value
    with pytest.raises(ValueError): config_from_dict(cfg)


def test_yaml_missing_duplicate_and_unsafe(tmp_path):
    p=tmp_path/"bad.yaml"
    for content in ("{}", "seed: 0\nseed: 1", "!!python/object:builtins.object {}"):
        p.write_text(content)
        with pytest.raises((ValueError, __import__("yaml").YAMLError)): load_config(p)


def test_task_order_checked():
    class Suite:
        def get_task(self, index):
            return type("Task", (), {"name":"wrong-task"})()
    with pytest.raises(ValueError): validate_installed_task(load_config(CONFIG), Suite())


def test_invisible_is_not_missing():
    d,m=episode();d["observations/mask"][1]=0
    d["observations/mask_status"][1]=MaskStatus.NOT_VISIBLE
    validate_episode(d,m)
    d["observations/mask_valid"][1]=False
    with pytest.raises(ValueError): validate_episode(d,m)
    d["observations/mask_status"][1]=MaskStatus.UNAVAILABLE
    with pytest.raises(ValueError): validate_episode(d,m)
    d,m=episode();d["observations/mask"][-1]=0
    d["observations/mask_valid"][-1]=False
    d["observations/mask_status"][-1]=MaskStatus.UNAVAILABLE
    m["termination_reason"]="invalid_mask"
    validate_episode(d,m)


@pytest.mark.parametrize("damage", [
    "terminal_frame", "action_shift", "time_gap", "elapsed", "range", "nan", "dtype",
    "quat", "mask255", "mask_status", "mask_valid", "phase", "early_done", "early_success",
    "target", "version", "metadata_success", "benchmark_confusion", "corrupt", "leak", "time_limit",
    "env_done", "hash", "controller", "utc"])
def test_invalid_episodes(damage):
    d,m=episode()
    if damage=="terminal_frame": d["observations/rgb"]=d["observations/rgb"][:-1]
    elif damage=="action_shift": d["actions/sim_time"]+=.05
    elif damage=="time_gap": d["observations/sim_time"][2]+=.05
    elif damage=="elapsed": d["observations/elapsed_time"]+=1
    elif damage=="range": d["actions/control"][0,0]=1.01
    elif damage=="nan": d["observations/joint_pos"][0,0]=np.nan
    elif damage=="dtype": d["actions/control"]=d["actions/control"].astype(np.float64)
    elif damage=="quat": d["observations/eef_quat"][0]=0
    elif damage=="mask255": d["observations/mask"][0,0,0]=255
    elif damage=="mask_status": d["observations/mask_status"][0]=9
    elif damage=="mask_valid": d["observations/mask_valid"][0]=False
    elif damage=="phase": d["actions/expert_phase"][0]=255
    elif damage=="early_done": d["transitions/env_done"][0]=True
    elif damage=="early_success": d["evaluation/custom_success"][1]=True
    elif damage=="target": m["target_identity"]="akita_black_bowl_2"
    elif damage=="version": m["format_version"]="0.0.1"
    elif damage=="metadata_success": m["benchmark_success"]=True
    elif damage=="benchmark_confusion": m["trajectory_status"]="success"
    elif damage=="corrupt": m["trajectory_status"]="corrupt";m["quality_errors"]=["bad"]
    elif damage=="leak": d["observations/target_pos"]=np.zeros((4,3))
    elif damage=="time_limit": m["termination_reason"]="time_limit"
    elif damage=="env_done": m["termination_reason"]="env_done"
    elif damage=="hash": m["provenance"]["bddl_sha256"]="bad"
    elif damage=="controller": m["provenance"]["controller"]["reference_frame"]="world"
    elif damage=="utc": m["created_at_utc"]="2026-10-29T10:00:00+08:00"
    with pytest.raises(ValueError): validate_episode(d,m)


def test_separate_success_and_terminal_observation():
    d,m=episode();d["evaluation/custom_success"][-1]=True
    m.update(custom_success=True,trajectory_status="success",termination_reason="custom_success")
    validate_episode(d,m)
    assert not m["benchmark_success"]
    assert policy_observation(d,3,m)["rgb"].shape == (32,32,3)
    with pytest.raises(ValueError): policy_observation(d,-1,m)
    with pytest.raises(ValueError): policy_observation(d,4,m)


def test_benchmark_success_can_still_be_custom_failure():
    d,m=episode();d["evaluation/benchmark_success"][-1]=True;m["benchmark_success"]=True
    validate_episode(d,m)


def test_second_target_config():
    d,m=episode();m["target_identity"]=m["config"]["target"]="akita_black_bowl_2"
    validate_episode(d,m)
