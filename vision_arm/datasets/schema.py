"""In-memory/HDF5 path contract v1. N actions require N+1 observations.

See docs/data-generation-schema.md for storage, timing and information boundaries.
Validators reject rather than silently casting, clipping, padding or repairing data.
"""
from dataclasses import dataclass
from enum import IntEnum
import json
import re
import numpy as np
from vision_arm.data_generation.config import FORMAT_VERSION, config_from_dict


class MaskStatus(IntEnum):
    VISIBLE = 0
    NOT_VISIBLE = 1  # valid identity and segmentation, zero target pixels
    UNAVAILABLE = 2  # no valid segmentation; never infer this from zero pixels


class ExpertPhase(IntEnum):
    SETTLE = 0
    APPROACH = 1
    DESCEND = 2
    CLOSE = 3
    LIFT = 4
    HOLD = 5
    RECOVER = 6


TERMINATION_REASONS = frozenset({"custom_success", "time_limit", "env_done", "visibility_rejected",
    "expert_failure", "invalid_mask", "target_config_error", "simulation_error", "interrupted"})


@dataclass(frozen=True)
class Field:
    dtype: str
    shape: tuple
    units: str
    visibility: str


# O=N+1; T=N; H/W=config.image_size. Scalars per time are rank-one arrays.
FIELDS = {
    "observations/rgb": Field("uint8", ("O", "H", "W", 3), "RGB 0..255", "policy"),
    "observations/mask": Field("uint8", ("O", "H", "W"), "binary 0/1", "policy"),
    "observations/mask_valid": Field("bool", ("O",), "available segmentation", "policy"),
    "observations/mask_status": Field("uint8", ("O",), "MaskStatus enum", "diagnostic"),
    "observations/eef_pos": Field("float32", ("O", 3), "m, world", "policy"),
    "observations/eef_quat": Field("float32", ("O", 4), "unit quaternion xyzw, world", "policy"),
    "observations/gripper_qpos": Field("float32", ("O", 2), "m, signed finger joints", "policy"),
    "observations/joint_pos": Field("float32", ("O", 7), "rad, Panda joint order", "policy"),
    "observations/joint_vel": Field("float32", ("O", 7), "rad/s, Panda joint order", "policy"),
    "observations/sim_time": Field("float64", ("O",), "s, MuJoCo time", "diagnostic"),
    "observations/elapsed_time": Field("float64", ("O",), "s since obs_0", "diagnostic"),
    "actions/control": Field("float32", ("T", 7), "normalized [-1,1]", "label"),
    "actions/sim_time": Field("float64", ("T",), "s, source observation time", "diagnostic"),
    "actions/expert_phase": Field("uint8", ("T",), "ExpertPhase enum before action", "privileged"),
    "transitions/env_done": Field("bool", ("T",), "done after action", "evaluation"),
    "evaluation/custom_success": Field("bool", ("O",), "lift AND grasp held for hold_steps", "evaluation"),
    "evaluation/benchmark_success": Field("bool", ("O",), "original LIBERO predicate", "evaluation"),
}
def fields_for_version(version):
    """v1.0 bool benchmark; v1.1 tri-state int8 for custom-task applicability."""
    if version not in ('1.0.0', '1.1.0', '1.2.0'):
        raise ValueError('Unsupported format version')
    specs=dict(FIELDS)
    if version in ('1.1.0', '1.2.0'):
        specs['evaluation/benchmark_success']=Field('int8', ('O',), '-1 N/A, 0 false, 1 true', 'evaluation')
    if version == '1.2.0':
        for key in ('rgb', 'mask', 'mask_valid', 'mask_status', 'sim_time'):
            specs['observations/wrist_'+key] = FIELDS['observations/'+key]
    return specs


def policy_fields_for_version(version):
    return tuple(k for k,v in fields_for_version(version).items() if v.visibility == 'policy')


def image_fields_for_version(version):
    return tuple(k for k,v in fields_for_version(version).items() if 'H' in v.shape)


POLICY_FIELDS = tuple(k for k, v in FIELDS.items() if v.visibility == "policy")
METADATA_KEYS = frozenset({"format_version", "episode_id", "scene_group_id", "created_at_utc",
    "config", "target_identity", "instruction", "benchmark_instruction", "provenance",
    "termination_reason", "trajectory_status", "quality_errors", "custom_success",
    "benchmark_success", "image_transform", "mask_source"})
PROVENANCE_KEYS = frozenset({"source_sha256", "bddl_sha256", "initial_state_sha256",
                           "libero_commit", "versions", "controller"})
CONTROLLER = {"type": "OSC_POSE", "input_type": "delta", "reference_frame": "base",
    "rotation_representation": "axis_angle_vector", "translation_scale_m": .05,
    "rotation_scale_rad": .5, "gripper_open": -1, "gripper_close": 1}


def validate_metadata(meta):
    if not isinstance(meta, dict) or set(meta) != METADATA_KEYS:
        raise ValueError("Missing or unknown metadata fields")
    try:
        json.dumps(meta, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("Metadata must be finite JSON") from exc
    cfg = config_from_dict(meta["config"])
    if meta["format_version"] not in (FORMAT_VERSION, "1.1.0", "1.2.0") or meta["format_version"] != cfg.format_version:
        raise ValueError("Unsupported format version")
    for key in ("episode_id", "scene_group_id", "instruction", "benchmark_instruction"):
        if not isinstance(meta[key], str) or not meta[key].strip():
            raise ValueError(f"{key} must be a nonempty string")
    from datetime import datetime
    try:
        date = datetime.fromisoformat(meta["created_at_utc"].replace("Z", "+00:00"))
        if date.utcoffset() is None or date.utcoffset().total_seconds() != 0:
            raise ValueError("not UTC")
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError("created_at_utc must be an ISO8601 UTC timestamp") from exc
    if meta["target_identity"] != cfg.target or meta["instruction"] != cfg.instruction:
        raise ValueError("Target/instruction does not match config")
    if meta["image_transform"] != "vertical_flip_only" or meta["mask_source"] != "sim_instance_gt":
        raise ValueError("v1 requires aligned vertical-flipped simulator RGB and mask")
    if meta["termination_reason"] not in TERMINATION_REASONS:
        raise ValueError("Unknown termination_reason")
    if meta["trajectory_status"] not in {"success", "failure", "corrupt"}:
        raise ValueError("Unknown trajectory_status")
    if not isinstance(meta["quality_errors"], list) or any(
            not isinstance(x, str) or not x for x in meta["quality_errors"]):
        raise ValueError("quality_errors must be a list of nonempty strings")
    if (meta["trajectory_status"] == "corrupt") != bool(meta["quality_errors"]):
        raise ValueError("Corrupt trajectories must carry quality_errors; other statuses must not")
    for key in ("custom_success", "benchmark_success"):
        if key == "benchmark_success" and cfg.suite == "custom_cube":
            if meta[key] is not None:
                raise ValueError("Custom task benchmark_success must be null (not applicable)")
            continue
        if type(meta[key]) is not bool:
            raise ValueError(f"{key} must be boolean")
    if meta["trajectory_status"] != "corrupt":
        if (meta["trajectory_status"] == "success") != meta["custom_success"]:
            raise ValueError("Trajectory status is determined by custom, not benchmark, success")
        if (meta["termination_reason"] == "custom_success") != meta["custom_success"]:
            raise ValueError("Stop immediately when the custom success condition is met")
    p = meta["provenance"]
    if not isinstance(p, dict) or set(p) != PROVENANCE_KEYS:
        raise ValueError("Missing or unknown provenance fields")
    for key in ("bddl_sha256", "initial_state_sha256"):
        if not isinstance(p[key], str) or not re.fullmatch(r"[0-9a-f]{64}", p[key]):
            raise ValueError(f"Invalid {key}")
    if not isinstance(p["libero_commit"], str) or not re.fullmatch(r"[0-9a-f]{40}", p["libero_commit"]):
        raise ValueError("libero_commit must be a full source revision")
    if not isinstance(p["source_sha256"], dict) or not p["source_sha256"] or any(
            not isinstance(k, str) or not isinstance(v, str) or not re.fullmatch(r"[0-9a-f]{64}", v)
            for k, v in p["source_sha256"].items()):
        raise ValueError("source_sha256 must contain source file hashes")
    if not isinstance(p["versions"], dict) or not p["versions"] or any(
            not isinstance(k, str) or not isinstance(v, str) or not v for k,v in p["versions"].items()):
        raise ValueError("versions must contain package version strings")
    if p["controller"] != CONTROLLER:
        raise ValueError("Controller contract mismatch; validate the live controller before collecting")
    return cfg


def validate_episode(data, metadata, *, stream_images=False):
    """Validate a complete, finite trajectory; corrupt artifacts go to quarantine.

    Input is a flat mapping of HDF5 dataset paths to exact NumPy arrays. No I/O.
    Config/identity errors before obs_0 belong in the run manifest, not fake frames.
    """
    cfg = validate_metadata(metadata)
    if metadata["trajectory_status"] == "corrupt":
        raise ValueError("Corrupt artifacts are excluded from valid episodes")
    specs = fields_for_version(cfg.format_version)
    if set(data) != set(specs):
        raise ValueError("Missing/unknown datasets (including privileged input leakage)")
    control = data["actions/control"]
    if not isinstance(control, np.ndarray) or control.ndim != 2:
        raise ValueError("actions/control must be a rank-two NumPy array")
    n = len(control)
    if not 1 <= n <= cfg.max_steps:
        raise ValueError("Episode must have 1..max_steps transitions")
    dims = {"T": n, "O": n + 1, "H": cfg.image_size, "W": cfg.image_size}
    for name, spec in specs.items():
        array = data[name]
        shape = tuple(dims.get(x, x) for x in spec.shape)
        image_dataset = False
        if stream_images and name in image_fields_for_version(cfg.format_version):
            import h5py
            image_dataset = isinstance(array, h5py.Dataset)
        if (not isinstance(array, np.ndarray) and not image_dataset) or array.shape != shape or array.dtype != np.dtype(spec.dtype):
            raise ValueError(f"{name}: expected {spec.dtype} {shape}")
        for start in range(0, len(array), 8):
            if not np.isfinite(array[start:start+8]).all():
                raise ValueError(f"{name}: nonfinite values")
    if np.any(np.abs(control) > 1):
        raise ValueError("Actions must be normalized in [-1,1]")
    quat = data["observations/eef_quat"]
    if not np.allclose(np.linalg.norm(quat, axis=1), 1, atol=1e-4, rtol=0):
        raise ValueError("eef_quat must be a unit xyzw quaternion")
    all_valid = np.ones(n+1, dtype=bool)
    for prefix in ('', 'wrist_') if cfg.format_version == '1.2.0' else ('',):
        mask = data['observations/'+prefix+'mask']
        status = data['observations/'+prefix+'mask_status']
        valid = data['observations/'+prefix+'mask_valid']
        mask_nonempty = np.zeros(n+1, dtype=bool)
        for start in range(0, n+1, 8):
            chunk = mask[start:start+8]
            if np.any(chunk > 1): raise ValueError(prefix+'Invalid binary mask')
            mask_nonempty[start:start+8] = chunk.any(axis=(1,2))
        if not np.isin(status, list(MaskStatus)).all(): raise ValueError(prefix+'Invalid mask status')
        if not np.array_equal(valid, status != MaskStatus.UNAVAILABLE):
            raise ValueError(prefix+'mask_valid must distinguish unavailable from invisible')
        if not np.array_equal(mask_nonempty, status == MaskStatus.VISIBLE):
            raise ValueError(prefix+'Only VISIBLE may have nonzero pixels')
        all_valid &= valid
    if not all_valid[:-1].all(): raise ValueError('No action may follow unavailable mask in either camera')
    if (not all_valid[-1]) != (metadata['termination_reason'] == 'invalid_mask'):
        raise ValueError('Unavailable final mask requires invalid_mask termination')
    if cfg.format_version == '1.2.0' and not np.array_equal(data['observations/wrist_sim_time'], data['observations/sim_time']):
        raise ValueError('Wrist/agentview observations must have exactly shared timestamps')
    if not np.isin(data["actions/expert_phase"], list(ExpertPhase)).all():
        raise ValueError("Unknown expert phase")
    times = data["observations/sim_time"]
    if times[0] < 0 or not np.allclose(np.diff(times), 1 / cfg.control_hz, atol=1e-8, rtol=0):
        raise ValueError("Observations must be consecutive control ticks")
    if not np.allclose(data["observations/elapsed_time"], times - times[0], atol=1e-8, rtol=0):
        raise ValueError("elapsed_time must be relative to obs_0")
    if not np.array_equal(data["actions/sim_time"], times[:-1]):
        raise ValueError("action_t must be paired with obs_t, not obs_(t+1)")
    done = data["transitions/env_done"]
    success = data["evaluation/custom_success"]
    if done[:-1].any() or success[:-1].any():
        raise ValueError("No actions may follow termination or custom success")
    if cfg.format_version in ("1.1.0", "1.2.0"):
        expected_values = [-1] if cfg.suite == "custom_cube" else [0, 1]
        if not np.isin(data["evaluation/benchmark_success"], expected_values).all():
            raise ValueError("Invalid benchmark applicability encoding")
    for key in ("custom_success", "benchmark_success"):
        if key == "benchmark_success" and metadata[key] is None:
            continue
        if bool(data["evaluation/" + key][-1]) != metadata[key]:
            raise ValueError(f"Final {key} disagrees with metadata")
    reason = metadata["termination_reason"]
    if reason == "time_limit" and n != cfg.max_steps:
        raise ValueError("time_limit requires max_steps transitions")
    if reason == "env_done" and not done[-1]:
        raise ValueError("env_done termination requires final done")
    if done[-1] and reason not in {"env_done", "custom_success", "time_limit"}:
        raise ValueError("Terminal environment state has inconsistent termination reason")
    return n


def policy_observation(data, index, metadata):
    """Explicit allowlist. Never forward raw simulator observations or metadata."""
    if type(index) is not int or index < 0 or index >= len(data["observations/rgb"]):
        raise ValueError("Invalid observation index")
    return {**{k.split("/", 1)[1]: np.array(data[k][index], copy=True) for k in policy_fields_for_version(metadata["format_version"])},
            "instruction": metadata["instruction"]}
