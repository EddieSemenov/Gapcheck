"""What every environment and every policy agree on.

Control runs at CONTROL_HZ. One action is a joint delta for the six arm joints plus an absolute gripper target.
The environment keeps a commanded joint target; deltas are added to that target (not to the measured joints),
clamped per step to what the joint can physically do and to the joint range.

Radians, metres, seconds. Gripper values are normalised: 0 = open, 1 = closed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

CONTROL_HZ = 20.0
DT = 1.0 / CONTROL_HZ
MAX_CHUNK = 16  # most actions a policy may return from one act() call


@dataclass
class Action:
    joint_delta: np.ndarray  # (6,) rad, added to the commanded target
    gripper: float  # absolute target, 0 = open, 1 = closed


@dataclass
class Observation:
    step: int
    instruction: str
    joint_pos: np.ndarray  # (6,) measured
    joint_vel: np.ndarray  # (6,) measured
    joint_cmd: np.ndarray  # (6,) the commanded target the next delta is added to
    gripper: float  # measured closure, 0 = open, 1 = closed
    gripper_cmd: float
    ee_pos: np.ndarray  # (3,) TCP in the world frame
    ee_quat: np.ndarray  # (4,) TCP orientation, w x y z
    image: np.ndarray | None = None  # HxWx3 uint8 RGB from the gripper camera, when rendering is on
    # Ground truth. Filled in only for policies that declare `privileged = True`.
    truth: dict[str, Any] | None = None


@dataclass
class StepResult:
    obs: Observation
    done: bool
    info: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Task:
    name: str
    distractors: int = 0
    min_clear_squares: int = 0


class Env(Protocol):
    max_steps: int

    def reset(self, task: Task, seed: int, *, privileged: bool = False) -> Observation: ...

    def step(self, action: Action) -> StepResult: ...

    def state_hash(self) -> str:
        """sha256 over the full simulation state and the current command."""
        ...
