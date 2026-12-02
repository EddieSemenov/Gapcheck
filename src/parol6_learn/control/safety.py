"""Joint position, velocity and acceleration limiter for a fixed-rate command stream.

Ported from Eddie's Reality Check prep (aiengine-nov26/safety.py). The algorithm is unchanged; the UR12e limits
are replaced by PAROL6 limits read from configs/parol6_limits.json.

Commands are 7-D: 6 joint positions [rad] then the gripper, normalised (0 = open, 1 = closed).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

LIMITS_FILE = Path(__file__).resolve().parents[3] / "configs" / "parol6_limits.json"


@dataclass
class Limits:
    pos_min: np.ndarray
    pos_max: np.ndarray
    vel_max: np.ndarray
    acc_max: np.ndarray

    @classmethod
    def parol6(cls, path: Path = LIMITS_FILE) -> "Limits":
        c = json.loads(Path(path).read_text())
        return cls(
            pos_min=np.append(np.array(c["position_min"], dtype=np.float64), 0.0),
            pos_max=np.append(np.array(c["position_max"], dtype=np.float64), 1.0),
            vel_max=np.append(np.array(c["velocity_max"], dtype=np.float64), c["gripper_velocity_max"]),
            acc_max=np.append(np.array(c["acceleration_max"], dtype=np.float64), c["gripper_acceleration_max"]),
        )


@dataclass
class SafetyFilter:
    """Stateful limiter: each call moves the command toward the target as far as the limits allow."""

    dt: float
    limits: Limits = field(default_factory=Limits.parol6)
    _pos: np.ndarray | None = field(default=None, init=False)
    _vel: np.ndarray | None = field(default=None, init=False)

    def reset(self, current_pos: np.ndarray) -> None:
        """Start from the current command, at rest."""
        self._pos = np.clip(np.asarray(current_pos, dtype=np.float64), self.limits.pos_min, self.limits.pos_max)
        self._vel = np.zeros_like(self._pos)

    @property
    def last_command(self) -> np.ndarray:
        assert self._pos is not None, "SafetyFilter.reset() must be called first"
        return self._pos.copy()

    def __call__(self, target: np.ndarray) -> tuple[np.ndarray, bool]:
        """Return (safe_command, was_modified) for one control step."""
        assert self._pos is not None, "SafetyFilter.reset() must be called first"
        lim = self.limits
        target = np.asarray(target, dtype=np.float64)

        dt, a = self.dt, lim.acc_max
        goal = np.clip(target, lim.pos_min, lim.pos_max)
        v_des = (goal - self._pos) / dt

        # Braking bound: moving toward a position limit, keep v small enough to stop in time at acc_max:
        # v*dt + v^2/(2a) <= d  =>  v <= a * (sqrt(dt^2 + 2d/a) - dt).
        def v_stop(d):
            return a * (np.sqrt(dt**2 + 2 * np.maximum(d, 0.0) / a) - dt)

        v_hi = np.minimum(lim.vel_max, v_stop(lim.pos_max - self._pos))
        v_lo = np.maximum(-lim.vel_max, -v_stop(self._pos - lim.pos_min))
        v = np.clip(v_des, v_lo, v_hi)
        # Acceleration limit last so it always holds (it wins if braking already started too late).
        v = np.clip(v, self._vel - a * dt, self._vel + a * dt)
        pos = np.clip(self._pos + v * dt, lim.pos_min, lim.pos_max)

        self._vel = (pos - self._pos) / self.dt
        self._pos = pos
        modified = not np.allclose(pos, target, atol=1e-9)
        return pos.copy(), modified


def filter_trajectory(targets: np.ndarray, start: np.ndarray, dt: float,
                      limits: Limits | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Run commanded targets through the SafetyFilter. Returns (commands (T, D), clipped (T,) bool).

    Record demonstrations from the returned commands, not the raw targets: a policy trained on motions the
    filter would cut short undershoots every fast move."""
    f = SafetyFilter(dt=dt, limits=limits or Limits.parol6())
    f.reset(start)
    out = [f(t) for t in np.asarray(targets, dtype=np.float64)]
    return np.array([c for c, _ in out]), np.array([m for _, m in out], dtype=bool)
