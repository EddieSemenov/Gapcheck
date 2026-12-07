"""Joint position, velocity and acceleration limiter for a fixed-rate command stream.

Ported from Eddie's Reality Check prep (aiengine-nov26/safety.py). The algorithm is unchanged; the UR12e limits
are replaced by PAROL6 limits read from configs/parol6_limits.json.

Added here (not in the original): an optional Cartesian keep-out (control/keepout.py). With one set, a command
is accepted only if it, and every pose the arm would pass through while braking from it at the acceleration
limit, is clear of the scene. Otherwise the filter brakes from its previous state instead, whose braking path
was checked when that state was accepted. Poses are checked once per control step, so an obstacle thinner than
one step of travel plus the minimum distance could be skipped; keep the minimum distance above that.

Commands are 7-D: 6 joint positions [rad] then the gripper, normalised (0 = open, 1 = closed).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np

if TYPE_CHECKING:
    from parol6_manipulation.control.keepout import Keepout

LIMITS_FILE = Path(__file__).resolve().parents[3] / "configs" / "parol6_limits.json"


def keepout_from_config(path: Path = LIMITS_FILE) -> "Keepout | None":
    """The keep-out in the limits file, or None when it is absent or disabled (the default)."""
    c = json.loads(Path(path).read_text()).get("keepout")
    if not c or not c.get("enabled"):
        return None
    from parol6_manipulation.control.keepout import Keepout  # only needed, and only imports MuJoCo, when enabled
    return Keepout.from_config(path)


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
    # "config": whatever configs/parol6_limits.json says (off by default). None: no Cartesian check.
    keepout: "Keepout | None | Literal['config']" = "config"
    keepout_stops: int = field(default=0, init=False)  # steps on which the keep-out made the filter brake
    last_breach: str | None = field(default=None, init=False)
    _pos: np.ndarray | None = field(default=None, init=False)
    _vel: np.ndarray | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        if isinstance(self.keepout, str):
            self.keepout = keepout_from_config()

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

        if self.keepout is not None:
            breach = self._braking_breach(pos, (pos - self._pos) / dt)
            if breach is not None:
                self.keepout_stops += 1
                self.last_breach = breach
                pos = np.clip(self._pos + self._brake(self._vel) * dt, lim.pos_min, lim.pos_max)

        self._vel = (pos - self._pos) / self.dt
        self._pos = pos
        modified = not np.allclose(pos, target, atol=1e-9)
        return pos.copy(), modified


    def _brake(self, v: np.ndarray) -> np.ndarray:
        """One step of slowing every joint toward rest at the acceleration limit."""
        return np.sign(v) * np.maximum(np.abs(v) - self.limits.acc_max * self.dt, 0.0)

    def _braking_breach(self, pos: np.ndarray, vel: np.ndarray) -> str | None:
        """The first keep-out breach at `pos` or on the way to rest from it, or None."""
        while True:
            breach = self.keepout.breach(pos)
            if breach is not None or not vel.any():
                return breach
            vel = self._brake(vel)
            pos = np.clip(pos + vel * self.dt, self.limits.pos_min, self.limits.pos_max)


def filter_trajectory(targets: np.ndarray, start: np.ndarray, dt: float,
                      limits: Limits | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Run commanded targets through the SafetyFilter. Returns (commands (T, D), clipped (T,) bool).

    Record demonstrations from the returned commands, not the raw targets: a policy trained on motions the
    filter would cut short undershoots every fast move."""
    f = SafetyFilter(dt=dt, limits=limits or Limits.parol6())
    f.reset(start)
    out = [f(t) for t in np.asarray(targets, dtype=np.float64)]
    return np.array([c for c, _ in out]), np.array([m for _, m in out], dtype=bool)
