"""Timing of joint-space and straight-line moves so they stay inside the velocity and acceleration limits.

Every function returns absolute joint targets, one row per control step, ending exactly at the goal.
"""

from __future__ import annotations

import math

import numpy as np

from parol6_manipulation.control.kinematics import Kinematics

MARGIN = 0.8  # plan at this fraction of the limits so the safety filter has nothing to clip


def min_jerk(s: np.ndarray) -> np.ndarray:
    s = np.clip(s, 0.0, 1.0)
    return 10 * s**3 - 15 * s**4 + 6 * s**5


def _steps_for(dist: np.ndarray, vel_max: np.ndarray, acc_max: np.ndarray, dt: float) -> int:
    """Control steps a minimum-jerk move of `dist` needs: peak speed 1.875 D/T, peak acceleration 5.774 D/T^2."""
    dist = np.abs(np.asarray(dist, dtype=np.float64))
    t_vel = 1.875 * dist / (MARGIN * vel_max)
    t_acc = np.sqrt(5.774 * dist / (MARGIN * acc_max))
    return max(2, math.ceil(float(max(t_vel.max(), t_acc.max())) / dt))


def within_limits(path: np.ndarray, start: np.ndarray, vel_max: np.ndarray, acc_max: np.ndarray, dt: float,
                  margin: float = MARGIN) -> bool:
    """True if a path (rows = steps), starting and ending at rest, stays under margin * limits."""
    q = np.vstack([start, path])
    v = np.diff(q, axis=0) / dt
    a = np.diff(np.vstack([np.zeros_like(start), v, np.zeros_like(start)]), axis=0) / dt
    return bool((np.abs(v) <= margin * vel_max + 1e-9).all() and (np.abs(a) <= margin * acc_max + 1e-9).all())


def joint_move(q_from: np.ndarray, q_to: np.ndarray, vel_max: np.ndarray, acc_max: np.ndarray, dt: float,
               min_steps: int = 2) -> np.ndarray:
    """Minimum-jerk joint-space move. Works for any vector (arm joints, or the gripper as a 1-vector)."""
    q_from, q_to = np.asarray(q_from, dtype=np.float64), np.asarray(q_to, dtype=np.float64)
    n = max(min_steps, _steps_for(q_to - q_from, vel_max, acc_max, dt))
    while True:
        s = min_jerk(np.arange(1, n + 1) / n)[:, None]
        path = q_from + s * (q_to - q_from)
        if within_limits(path, q_from, vel_max, acc_max, dt):
            return path
        n = math.ceil(n * 1.15) + 1  # the discrete profile peaks slightly above the continuous one


class LineError(RuntimeError):
    """A straight-line move has no IK solution somewhere along the way."""


def line_move(kin: Kinematics, q_from: np.ndarray, pos_to: np.ndarray, vel_max: np.ndarray, acc_max: np.ndarray,
              dt: float, *, axis_target: np.ndarray, speed: float = 0.10) -> np.ndarray:
    """Straight TCP line from the pose at q_from to pos_to, keeping the TCP z axis along axis_target.

    `speed` is the average TCP speed asked for [m/s]; the move is slowed down until every joint is within limits.
    """
    p0, _ = kin.tcp(q_from)
    pos_to = np.asarray(pos_to, dtype=np.float64)
    n = max(4, math.ceil(1.875 * float(np.linalg.norm(pos_to - p0)) / speed / dt))
    for _ in range(12):
        q, path = np.asarray(q_from, dtype=np.float64), []
        for s in min_jerk(np.arange(1, n + 1) / n):
            r = kin.ik(q, p0 + s * (pos_to - p0), axis_target=axis_target, iters=60)
            if not r.ok:
                raise LineError(f"no IK solution at {np.round(p0 + s * (pos_to - p0), 3)}")
            q = r.q
            path.append(q)
        path = np.array(path)
        if within_limits(path, q_from, vel_max, acc_max, dt):
            return path
        n = math.ceil(n * 1.3)
    raise LineError("line move could not be slowed down enough to respect the joint limits")
