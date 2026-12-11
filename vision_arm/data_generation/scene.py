"""Synchronous single-camera scene boundary for external-mask data generation."""
from dataclasses import dataclass, replace
from types import MappingProxyType
import numpy as np
from vision_arm.sim import LiberoSim
from vision_arm.data_generation.config import GraspConfig, validate_installed_task
from vision_arm.data_generation.target_mask import TargetResolver, ObservationAlignmentError


@dataclass(frozen=True)
class SceneObservation:
    rgb: np.ndarray
    mask: np.ndarray
    mask_valid: bool
    mask_status: object
    proprioception: object
    instruction: str
    target_identity: str
    camera: str
    sim_time: float
    step_index: int
    generation: int
    benchmark_success: bool | None

    wrist: object = None

    @property
    def masks_valid(self):
        return self.mask_valid and (self.wrist is None or self.wrist.mask_valid)

    def policy_inputs(self):
        """Owned whitelist: excludes identities, true object pose and evaluation."""
        inputs = {'rgb': self.rgb.copy(), 'mask': self.mask.copy(), 'mask_valid': self.mask_valid,
                **{key: value.copy() for key,value in self.proprioception.items()},
                'instruction': self.instruction}
        if self.wrist is not None:
            inputs.update(wrist_rgb=self.wrist.rgb.copy(), wrist_mask=self.wrist.mask.copy(),
                          wrist_mask_valid=self.wrist.mask_valid)
        return inputs


@dataclass(frozen=True)
class SceneStep:
    observation: SceneObservation
    reward: float
    done: bool
    benchmark_success: bool | None


class GraspScene:
    """One owner, synchronous reset/step. Never share this environment across threads.

    Target changes require reset(target=...), creating a new episode/generation.
    Private simulator mutation is unsupported; validation probes may use it only
    when explicitly labelled as interventions, never as expert trajectory data.
    """
    def __init__(self, config: GraspConfig, *, object_count=None):
        self.config = config
        if config.suite == "custom_cube":
            from .cube_scene import CubeSim
            self.sim = CubeSim(config, (2 if config.spatial is not None else 1) if config.suspension.enabled and object_count is None else object_count)
        else:
            self.sim = LiberoSim(suite=config.suite, task_id=config.task_id,
            camera_names=list(config.camera_names), camera_segmentations='instance',
            image_size=config.image_size, control_hz=config.control_hz, horizon=config.max_steps)
        self._resolver = None
        self._current = None
        try:
            if config.suite != "custom_cube":
                validate_installed_task(config, self.sim.suite)
            import robosuite
            from robosuite import macros
            if robosuite.__version__ != '1.5.2' or macros.IMAGE_CONVENTION != 'opengl':
                raise RuntimeError('Mask adapter requires robosuite 1.5.2 with opengl image convention')
        except Exception:
            self.sim.close()
            raise

    @property
    def target(self):
        if self._resolver is None:
            raise RuntimeError('Reset the scene before accessing target identity')
        self._resolver.assert_current(self.sim._env.env, self.sim.generation)
        return self._resolver.identity

    def reset(self, *, target=None):
        # Validate before changing the running scene; no mid-episode target switch.
        config = self.config if target is None else replace(self.config, target=target)
        self._resolver = None
        self._current = None
        # LIBERO fixture samplers still use legacy np.random. The wrapper's
        # env.rng seed alone does not reproduce static cabinet/stove transforms,
        # which are absent from the benchmark flattened dynamic initial state.
        rng_state = np.random.get_state()
        try:
            np.random.seed(config.seed)
            obs = self.sim.reset(seed=config.seed, initial_state=config.initial_state)
        finally:
            np.random.set_state(rng_state)
        self.sim.validate_openpi_controller()
        resolver = TargetResolver(self.sim._env.env, config.target, self.sim.generation)
        self.config = config
        self._resolver = resolver
        try:
            frame = self._frame(obs)
        except Exception:
            self._resolver = None
            raise
        self._current = frame
        return frame

    def _frame(self, observation):
        env = self.sim._env.env
        pair = self._resolver.extract(observation, camera=self.config.camera,
            env=env, generation=self.sim.generation)
        wrist = None
        if 'robot0_eye_in_hand' in self.config.camera_names:
            wrist = self._resolver.extract(observation, camera='robot0_eye_in_hand',
                env=env, generation=self.sim.generation)
            wrist.rgb.flags.writeable = False
            wrist.mask.flags.writeable = False
        proprio = self.sim.proprioception(observation)
        shapes = {'eef_pos':(3,), 'eef_quat':(4,), 'gripper_qpos':(2,), 'joint_pos':(7,), 'joint_vel':(7,)}
        for name, value in proprio.items():
            if value.shape != shapes[name] or not np.isfinite(value).all():
                raise ObservationAlignmentError(f'Invalid proprioception {name}')
            proprio[name] = value.astype(np.float32)
            proprio[name].flags.writeable = False
        pair.rgb.flags.writeable = False
        pair.mask.flags.writeable = False
        return SceneObservation(pair.rgb, pair.mask, pair.mask_valid, pair.mask_status,
            MappingProxyType(proprio), self.config.instruction, pair.target_identity, pair.camera,
            self.sim.sim_time, self.sim.step_index, self.sim.generation, None if self.config.suite == "custom_cube" else bool(self.sim._env.check_success()), wrist)

    def step(self, action):
        if self._current is None or self._resolver is None:
            raise RuntimeError('Reset scene before stepping')
        if not self._current.masks_valid:
            raise RuntimeError('Cannot step with an unavailable mask; terminate invalid_mask')
        self._resolver.assert_current(self.sim._env.env, self.sim.generation)
        if self.sim.step_index != self._current.step_index or self.sim.sim_time != self._current.sim_time:
            raise RuntimeError('Simulator advanced outside scene owner')
        previous = self._current
        self._current = None  # Failed post-step extraction cannot be retried as if no action ran.
        result = self.sim.step(action)
        frame = self._frame(result.observation)
        if (frame.step_index != previous.step_index + 1
                or not np.isclose(frame.sim_time - previous.sim_time, 1/self.config.control_hz, atol=1e-8, rtol=0)):
            raise ObservationAlignmentError('Nonconsecutive scene observations')
        self._current = frame
        driver=getattr(self.sim,'motion_driver',None)
        unsafe=bool(getattr(driver,'failure_reason',None))
        return SceneStep(frame, result.reward, result.done or unsafe, frame.benchmark_success)

    def close(self):
        self._current = None
        self._resolver = None
        driver = getattr(self.sim, "motion_driver", None)
        for other in reversed(getattr(self.sim,"other_drivers",[])):other.close()
        if driver is not None: driver.close()
        self.sim.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
