"""One shared offline/online estimator; no actions, objects or outcome inputs."""
from collections import deque
import numpy as np
from scipy.spatial.transform import Rotation

MOTION_SPEC = dict(history_length=4, control_dt=.05, min_dt=.025, max_dt=.075,
                   ema_alpha=.5, linear_clip_m_s=.5, angular_clip_rad_s=4.,
                   quaternion="xyzw", frame="world axes from measured eef pose; conditioning only, not an action command",
                   translation_scale_m=.05, rotation_scale_rad=.5,
                   semantics="five per-cycle increments, constant current filtered twist; no gripper")


def estimate_velocity(positions, quaternions, times):
    p, q, t = (np.asarray(x, dtype=np.float64) for x in (positions, quaternions, times))
    n = len(t)
    if not 1 <= n <= 4 or p.shape != (n, 3) or q.shape != (n, 4):
        raise ValueError("Expected 1..4 aligned past/current poses and timestamps")
    if not all(np.isfinite(x).all() for x in (p, q, t)) or np.any(np.linalg.norm(q, axis=-1) < 1e-8):
        raise ValueError("Nonfinite pose/time or zero quaternion")
    if np.any(np.diff(t) <= 0):
        raise ValueError("Observation times must strictly increase")
    velocity = np.zeros(6, dtype=np.float64)
    for i in range(1, n):
        dt = t[i] - t[i-1]
        if not MOTION_SPEC["min_dt"] <= dt <= MOTION_SPEC["max_dt"]:
            velocity[:] = 0  # Missing control observations invalidate prior filter history.
            continue
        linear = (p[i] - p[i-1]) / dt
        angular = (Rotation.from_quat(q[i]) * Rotation.from_quat(q[i-1]).inv()).as_rotvec() / dt
        raw = np.concatenate([np.clip(linear, -.5, .5), np.clip(angular, -4., 4.)])
        velocity = .5 * raw + .5 * velocity
    return velocity.astype(np.float32)


def motion_increments(velocity):
    """[5,6], stepwise (not cumulative), normalized using OSC physical scales."""
    v = np.asarray(velocity, dtype=np.float32)
    if v.shape != (6,) or not np.isfinite(v).all():
        raise ValueError("Expected finite twist [6]")
    return np.repeat((v * .05 / np.array([.05]*3 + [.5]*3, np.float32))[None], 5, axis=0)


class PoseHistory:
    def __init__(self):
        self.reset()

    def reset(self):
        self.history = deque(maxlen=4)

    def observe(self, position, quaternion, sim_time):
        item = (np.array(position, copy=True), np.array(quaternion, copy=True), float(sim_time))
        if self.history and sim_time == self.history[-1][2]:
            if not all(np.array_equal(a,b) for a,b in zip(item[:2], self.history[-1][:2])):
                raise ValueError("Same timestamp with changed pose")
        else:
            if self.history and sim_time < self.history[-1][2]:
                raise ValueError("Reset history explicitly at episode boundary")
            self.history.append(item)
        p,q,t = zip(*self.history)
        return motion_increments(estimate_velocity(p,q,t))
