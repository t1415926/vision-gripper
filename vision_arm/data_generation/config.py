"""Strict configuration parsing, without importing or starting a simulator."""
from dataclasses import asdict, dataclass, fields
from .motion import MotionConfig
from .suspension import SuspensionConfig
from .spatial_config import SpatialConfig
import math
from pathlib import Path
import yaml

FORMAT_VERSION = "1.0.0"
TASK_NAME = "pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate"
TARGETS = ("akita_black_bowl_1", "akita_black_bowl_2")


def _integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


@dataclass(frozen=True)
class GraspConfig:
    format_version: str
    suite: str
    task_id: int
    task_name: str
    initial_state: int
    seed: int
    target: str
    instruction: str
    robot: str
    camera: str
    image_size: int
    control_hz: int
    max_steps: int
    settle_steps: int
    lift_height_m: float
    hold_steps: int
    output_dir: str

    motion: MotionConfig = MotionConfig()
    suspension: SuspensionConfig = SuspensionConfig()
    spatial: SpatialConfig | None = None

    def __post_init__(self):
        object.__setattr__(self, "spatial", SpatialConfig.parse(self.spatial))
        if self.spatial is not None and (not SuspensionConfig.parse(self.suspension).enabled or SuspensionConfig.parse(self.suspension).start_at_approach):
            raise ValueError("Spatial collection requires suspension and independent robot initialization")
        object.__setattr__(self, "motion", MotionConfig.parse(self.motion))
        object.__setattr__(self, "suspension", SuspensionConfig.parse(self.suspension))
        if self.suspension.enabled:
            if (self.motion.enabled or self.suite != 'custom_cube' or self.task_name != 'cube_tabletop'
                    or self.target != 'cube_1' or self.format_version != '1.2.0'):
                raise ValueError('Suspension requires single cube_1, custom_cube/cube_tabletop, dual view 1.2.0, no tabletop motion')
        if self.motion.enabled:
            from .motion_driver import validate_scene
            validate_scene(self)
        for name in ("format_version", "suite", "task_name", "target", "instruction",
                     "robot", "camera", "output_dir"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a nonempty string")
        for name in ("task_id", "initial_state", "seed", "settle_steps"):
            _integer(getattr(self, name), name)
        for name in ("image_size", "control_hz", "max_steps", "hold_steps"):
            _integer(getattr(self, name), name, 1)
        cube = self.suite == "custom_cube"
        layout = None
        if cube and self.task_name != "cube_tabletop":
            from .layouts import get_layout
            layout = get_layout(self.task_name)
            if self.format_version != "1.2.0": raise ValueError("Registered layouts require dual-view 1.2.0")
        fixed = {"format_version": ("1.2.0" if self.format_version == "1.2.0" else "1.1.0") if cube else FORMAT_VERSION,
                 "suite": "custom_cube" if cube else "libero_spatial",
                 "task_id": 0 if cube else 2,
                 "task_name": (layout["scene_id"] if layout else "cube_tabletop") if cube else TASK_NAME, "robot": "Panda",
                 "camera": "agentview", "control_hz": 20}
        for name, expected in fixed.items():
            if getattr(self, name) != expected:
                raise ValueError(f"v1 requires {name}={expected!r}")
        targets = tuple(layout["targets"]) if layout else (("cube_1", "cube_2") if cube else TARGETS)
        if self.target not in targets:
            raise ValueError(f"target must be one of {targets}; never use numeric segmentation IDs")
        state_count = len(layout["initial_seeds"]) if layout else (20 if cube else 50)
        if not 0 <= self.initial_state < state_count:
            raise ValueError(f"initial_state must be in [0, {state_count}) for this task")
        if not 0 <= self.seed < 2**32:
            raise ValueError("seed must be in [0, 2**32)")
        if not 32 <= self.image_size <= 1024:
            raise ValueError("image_size must be in [32, 1024]")
        if (type(self.lift_height_m) not in (int, float)
                or not math.isfinite(self.lift_height_m) or not 0 < self.lift_height_m <= .3):
            raise ValueError("lift_height_m must be finite in (0, 0.3] meters")
        if self.settle_steps + self.hold_steps >= self.max_steps:
            raise ValueError("max_steps must leave time for grasping after settling and holding")
        path = Path(self.output_dir)
        root = Path("/aidata/Dts")
        if not path.is_absolute() or root not in path.resolve().parents:
            raise ValueError("output_dir must resolve strictly below /aidata/Dts")

    @property
    def camera_names(self):
        """Version 1.2 fixes the explicit two-view contract; legacy is single-view."""
        return (self.camera, 'robot0_eye_in_hand') if self.format_version == '1.2.0' else (self.camera,)

    @property
    def time_limit_s(self):
        return self.max_steps / self.control_hz

    def to_dict(self):
        return asdict(self)


class _UniqueLoader(yaml.SafeLoader):
    pass


def _mapping(loader, node, deep=False):
    result = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if not isinstance(key, str) or key in result:
            raise ValueError(f"Non-string or duplicate YAML key: {key!r}")
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


_UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)


def config_from_dict(data):
    expected = {f.name for f in fields(GraspConfig)}
    if not isinstance(data, dict) or (set(data) - expected or expected - {"motion", "suspension", "spatial"} - set(data)):
        raise ValueError(f"Expected exactly config fields {sorted(expected)}")
    return GraspConfig(**data)


def load_config(path):
    with Path(path).open(encoding="utf-8") as stream:
        return config_from_dict(yaml.load(stream, Loader=_UniqueLoader))


def validate_installed_task(config, suite):
    """Call before env construction: do not trust a numeric benchmark task ID."""
    task = suite.get_task(config.task_id)
    if task.name != config.task_name:
        raise ValueError("Installed task order/name differs from the configured pinned task")
    states = suite.get_task_init_states(config.task_id)
    if not 0 <= config.initial_state < len(states):
        raise ValueError("Initial state is unavailable in installed task assets")
    return task


if __name__ == "__main__":
    import argparse
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path")
    args = parser.parse_args()
    cfg = load_config(args.path)
    print(json.dumps({**cfg.to_dict(), "time_limit_s": cfg.time_limit_s}, indent=2))
