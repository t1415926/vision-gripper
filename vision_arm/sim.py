"""Small synchronous interface for the pinned Panda / OSC_POSE simulator."""
from dataclasses import dataclass
import importlib
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def validate_action(value):
    """Return an owned, finite, normalized seven-element action; never clip."""
    action = np.array(value, dtype=np.float64, copy=True)
    if action.shape != (7,):
        raise ValueError(f'Expected action shape (7,), got {action.shape}')
    if not np.isfinite(action).all() or np.any(np.abs(action) > 1):
        raise ValueError('Action values must be finite and within [-1, 1]')
    return action


def validate_absolute_action(value):
    """World-frame OSC grip-site XYZ/meters + rotvec/radians + gripper.

    Pose coordinates are not normalized increments; never clip them to [-1,1].
    """
    action = np.array(value, dtype=np.float64, copy=True)
    if action.shape != (7,) or not np.isfinite(action).all() or abs(action[6]) > 1:
        raise ValueError('Expected finite absolute pose7 and normalized gripper')
    return action


class Action:
    """Normalized increments, NOT meters or absolute poses. Gripper 0 keeps command."""
    @staticmethod
    def delta(dx=0., dy=0., dz=0., rx=0., ry=0., rz=0., gripper=0.):
        return validate_action([dx, dy, dz, rx, ry, rz, gripper])

    @staticmethod
    def idle(gripper=0.):
        """Zero pose increment; this is not an emergency stop or exact pose lock."""
        return Action.delta(gripper=gripper)

    @staticmethod
    def open_gripper():
        return Action.idle(gripper=-1.)

    @staticmethod
    def close_gripper():
        return Action.idle(gripper=1.)


@dataclass(frozen=True)
class StepResult:
    observation: dict
    reward: float
    done: bool
    success: bool
    info: dict
    step_index: int
    sim_time: float


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value <= 0:
        raise ValueError(f'{name} must be a positive integer')
    return int(value)


class LiberoSim:
    """One benchmark family per process. Call reset before step; close when done."""
    def __init__(self, *, pro=False, suite=None, task_id=0, image_size=256,
                 control_hz=20, horizon=1000, camera_names=None, camera_segmentations=None):
        image_size = _positive_int(image_size, 'image_size')
        control_hz = _positive_int(control_hz, 'control_hz')
        horizon = _positive_int(horizon, 'horizon')
        if camera_names is None:
            camera_names = ('agentview', 'robot0_eye_in_hand')
        if (not isinstance(camera_names, (list, tuple)) or not camera_names
                or any(c not in ('agentview', 'robot0_eye_in_hand') for c in camera_names)
                or len(set(camera_names)) != len(camera_names)):
            raise ValueError('camera_names must be unique supported camera names')
        if camera_segmentations not in (None, 'instance'):
            raise ValueError('Only instance segmentation is supported by this adapter')
        self.camera_names = tuple(camera_names)
        self.camera_segmentations = camera_segmentations
        self.generation = 0
        package = 'liberopro.liberopro' if pro else 'libero.libero'
        other = 'libero.libero' if pro else 'liberopro.liberopro'
        if other in sys.modules:
            raise RuntimeError('Use separate processes for LIBERO and LIBERO-PRO')
        config = ROOT / '.local' / ('liberopro' if pro else 'libero')
        if package in sys.modules:
            loaded = Path(sys.modules[package].libero_config_path).resolve()
            if loaded != config.resolve():
                raise RuntimeError('Benchmark already imported with a different config path')
        config.mkdir(parents=True, exist_ok=True)
        os.environ['LIBERO_CONFIG_PATH'] = str(config)
        module = importlib.import_module(package)
        benchmark = importlib.import_module(package + '.benchmark')
        envs = importlib.import_module(package + '.envs')
        self.suite_name = suite or ('libero_object_swap' if pro else 'libero_object')
        suites = benchmark.get_benchmark_dict()
        if self.suite_name not in suites:
            raise ValueError(f'Unknown suite: {self.suite_name}; available: {sorted(suites)}')
        self.suite = suites[self.suite_name]()
        if isinstance(task_id, bool) or not isinstance(task_id, int) or not 0 <= task_id < self.suite.n_tasks:
            raise ValueError(f'task_id must be in [0, {self.suite.n_tasks})')
        self.task_id = task_id
        self.task = self.suite.get_task(task_id)
        self.instruction = self.task.language
        self.control_hz = control_hz
        bddl = Path(module.get_libero_path('bddl_files')) / self.task.problem_folder / self.task.bddl_file
        self._env = envs.OffScreenRenderEnv(bddl_file_name=str(bddl),
            camera_heights=image_size, camera_widths=image_size,
            control_freq=control_hz, horizon=horizon,
            camera_names=list(camera_names), camera_segmentations=camera_segmentations)
        low, high = self._env.env.action_spec
        if not (np.array_equal(low, [-1.] * 7) and np.array_equal(high, [1.] * 7)):
            self._env.close()
            raise RuntimeError('This adapter requires the normalized 7-D Panda action interface')
        self._closed = False
        self._ready = False
        self._done = False
        self.step_index = 0

    @property
    def sim_time(self):
        self._ensure_open()
        return float(self._env.sim.data.time)

    def _ensure_open(self):
        if self._closed:
            raise RuntimeError('Simulator is closed')

    def reset(self, *, seed=0, initial_state=0):
        """Load a benchmark initial state. No hidden settling actions are executed."""
        self._ensure_open()
        states = self.suite.get_task_init_states(self.task_id)
        if isinstance(initial_state, bool) or not isinstance(initial_state, int) or not 0 <= initial_state < len(states):
            raise ValueError(f'initial_state must be in [0, {len(states)})')
        self._ready = False
        self.generation += 1
        self._env.seed(seed)
        self._env.reset()
        observation = self._env.set_init_state(states[initial_state])
        if self.camera_segmentations is not None:
            observation = self._synchronized_observation()
        self.step_index = 0
        self._done = False
        self._ready = True
        return observation

    def step(self, action):
        """Apply one control step, nominally 1/control_hz simulated seconds."""
        self._ensure_open()
        if not self._ready or self._done:
            raise RuntimeError('Call reset before stepping a new or terminated episode')
        if getattr(self, 'native_absolute_control', False):
            live=self._env.env.robots[0].part_controllers['right']
            if live.input_type != 'absolute' or live.input_ref_frame != 'world':
                raise RuntimeError('Native absolute controller contract changed')
            action = validate_absolute_action(action)
        else:
            action = validate_action(action)
        obs, reward, done, info = self._env.step(action)
        if self.camera_segmentations is not None:
            obs = self._synchronized_observation()
        self.step_index += 1
        self._done = bool(done)
        if not np.isfinite(self._env.sim.get_state().flatten()).all():
            self._ready = False
            raise RuntimeError('Non-finite simulator state; reset is required')
        return StepResult(obs, float(reward), self._done, bool(self._env.check_success()),
                          info, self.step_index, self.sim_time)

    def _synchronized_observation(self):
        """Refresh every sensor at the final control state without advancing time.

        Default robosuite sensor caches may predate the last physics substep.
        forward recomputes derived poses; force=True samples RGB, segmentation
        and proprioception from that exact state. This adapter is synchronous.
        """
        self._env.sim.forward()
        self._env._update_observables(force=True)
        return self._env.env._get_observations()

    def validate_openpi_controller(self):
        """Verify identity mapping from upstream world-frame LIBERO OSC actions.

        robosuite 1.5 defaults to base-frame deltas, whereas upstream used world
        deltas. Identity is valid only when the base rotation is identity.
        """
        self._ensure_open()
        controller = self._env.env.robots[0].part_controllers['right']
        gripper = self._env.env.robots[0].gripper['right']
        if gripper.__class__.__name__ != 'PandaGripper' or gripper.dof != 1:
            raise RuntimeError('Official sign adapter requires PandaGripper')
        expected = np.array([.05, .05, .05, .5, .5, .5])
        if (controller.__class__.__name__ != 'OperationalSpaceController'
                or controller.input_type != 'delta'
                or not np.allclose(controller.input_min, -np.ones(6))
                or not np.allclose(controller.input_max, np.ones(6))
                or not np.allclose(controller.output_min, -expected)
                or not np.allclose(controller.output_max, expected)):
            raise RuntimeError('Controller is incompatible with official LIBERO actions')
        if controller.input_ref_frame == 'base':
            if not np.allclose(controller.origin_ori, np.eye(3), atol=1e-6):
                raise RuntimeError('Rotated base requires an explicit world-to-base adapter')
        elif controller.input_ref_frame != 'world':
            raise RuntimeError('Unknown controller reference frame')
        return {'type': 'OSC_POSE', 'input_type': 'delta',
                'reference_frame': controller.input_ref_frame,
                'world_to_environment_action': 'identity-verified',
                'translation_scale_m': .05, 'rotation_scale_rad': .5,
                'gripper_open': -1, 'gripper_close': 1}

    def execute(self, actions, *, max_steps=None):
        """Execute an (N,7) chunk synchronously, stopping at done.

        Validate the entire chunk before any movement. max_steps limits the
        executed prefix; unused actions are discarded, never queued.
        """
        chunk = np.asarray(actions, dtype=np.float64)
        if chunk.ndim != 2 or chunk.shape[1] != 7 or len(chunk) == 0:
            raise ValueError('Expected nonempty action chunk with shape (N, 7)')
        validated = [validate_action(action) for action in chunk]
        limit = len(validated) if max_steps is None else _positive_int(max_steps, 'max_steps')
        results = []
        for action in validated[:limit]:
            result = self.step(action)
            results.append(result)
            if result.done:
                break
        return results

    def repeat(self, action, *, steps):
        """Repeat an increment (movement accumulates); stop when episode terminates."""
        steps = _positive_int(steps, 'steps')
        return self.execute(np.tile(validate_action(action), (steps, 1)))

    @staticmethod
    def camera_rgb(observation, camera='agentview', *, upright=True):
        """Owned RGB uint8 image; upright flips MuJoCo's raw vertical convention."""
        if camera not in ('agentview', 'robot0_eye_in_hand'):
            raise ValueError('Unsupported camera')
        image = np.asarray(observation[camera + '_image'])
        return np.array(image[::-1] if upright else image, copy=True, order='C')

    @staticmethod
    def proprioception(observation):
        """Named arrays, not an assumed policy-specific concatenation or normalization."""
        return {name: np.array(observation['robot0_' + name], copy=True)
                for name in ('eef_pos', 'eef_quat', 'gripper_qpos', 'joint_pos', 'joint_vel')}

    def close(self):
        if not self._closed:
            self._env.close()
            self._closed = True
            self._ready = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
