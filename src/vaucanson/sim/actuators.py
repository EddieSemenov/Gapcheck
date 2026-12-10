"""An imperfect arm around a perfect simulated one.

ImperfectArm wraps any Env and makes it behave like a stepper arm that does not know its own errors:

- hidden joint offsets: the arm stands at reported + offset (a homing zero that is slightly wrong);
- backlash: when a joint reverses, the output does not move until the play is taken up;
- rounded readings: reported joint angles come in steps;
- delay: readings are a few control steps old, and commands take effect a few steps late.

The policy sees what the real arm would report: joint angles in the arm's own (wrong) frame, and a TCP pose
computed from those angles, not the true one. Success is still judged by the simulator on the true state.

Profiles live in configs/actuator_profiles.json. The numbers in `guess_v0` are placeholders until they are
measured on the arm during bring-up. Gravity sag and friction are not modelled here. The play starts centred
and gravity does not preload it, so this backlash is the worst case for a reversing joint.

Radians, metres, control steps.
"""

from __future__ import annotations

import hashlib
import json
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path

import mujoco
import numpy as np

from vaucanson.control.kinematics import Kinematics
from vaucanson.sim.chess import stream
from vaucanson.sim.env import Action, Env, Observation, StepResult, Task
from vaucanson.sim.model import REPO

PROFILES_FILE = REPO / "configs" / "actuator_profiles.json"
LIMITS_FILE = REPO / "configs" / "parol6_limits.json"


@dataclass(frozen=True)
class ActuatorProfile:
    name: str
    joint_offset_max: np.ndarray  # (6,) rad
    backlash: np.ndarray  # (6,) rad, total play
    reading_step: np.ndarray  # (6,) rad, 0 = exact readings
    obs_delay_steps: int = 0
    cmd_delay_steps: int = 0

    @classmethod
    def load(cls, name: str, path: Path = PROFILES_FILE) -> "ActuatorProfile":
        profiles = json.loads(Path(path).read_text())["profiles"]
        if name not in profiles:
            raise ValueError(f"unknown actuator profile {name!r}; known: {sorted(profiles)}")
        p = profiles[name]
        return cls(name, *(np.array(p[k], dtype=np.float64) for k in ("joint_offset_max", "backlash", "reading_step")),
                   obs_delay_steps=int(p["obs_delay_steps"]), cmd_delay_steps=int(p["cmd_delay_steps"]))

    @classmethod
    def offsets_only(cls, max_rad: float) -> "ActuatorProfile":
        """Hidden joint offsets of up to max_rad on every joint and nothing else (for the offset sweep)."""
        z = np.zeros(6)
        return cls(f"offset_{np.degrees(max_rad):g}deg", np.full(6, float(max_rad)), z, z)

    @property
    def perfect(self) -> bool:
        return not (self.joint_offset_max.any() or self.backlash.any() or self.reading_step.any()
                    or self.obs_delay_steps or self.cmd_delay_steps)


class ImperfectArm:
    """Implements the Env protocol in sim/env.py around another Env."""

    def __init__(self, env: Env, profile: ActuatorProfile, kin: Kinematics | None = None):
        self.env, self.profile = env, profile
        self.max_steps = env.max_steps
        self.kin = kin if kin is not None else Kinematics(limits_file=None)
        limits = json.loads(LIMITS_FILE.read_text())
        self.q_min, self.q_max = np.array(limits["position_min"]), np.array(limits["position_max"])
        self.offset = np.zeros(6)
        self.play = np.zeros(6)

    def __getattr__(self, name):  # close(), evaluate() and the like go to the wrapped env
        return getattr(self.env, name)

    # -- frames ----------------------------------------------------------------------------------------
    def _reported(self, actual: np.ndarray) -> np.ndarray:
        """Motor-side angle the arm reports for a true joint angle."""
        return actual - self.offset + self.play

    def _read(self, actual: np.ndarray) -> np.ndarray:
        q = self._reported(actual)
        step = self.profile.reading_step
        return np.where(step > 0, np.round(q / np.where(step > 0, step, 1.0)) * step, q)

    def _wrap(self, obs: Observation, old: Observation) -> Observation:
        """The observation the arm would give: commands are current, readings and the image are `old`."""
        q = self._read(old.joint_pos)
        pos, rot = self.kin.tcp(q)
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, rot.ravel())
        return replace(obs, joint_pos=q, joint_vel=old.joint_vel, joint_cmd=self.sent_q.copy(),
                       gripper=old.gripper, gripper_cmd=self.sent_g, ee_pos=pos, ee_quat=quat, image=old.image)

    # -- Env -------------------------------------------------------------------------------------------
    def reset(self, task: Task, seed: int, *, privileged: bool = False) -> Observation:
        m = self.profile.joint_offset_max
        self.offset = stream(seed, task.name, "actuators").uniform(-m, m)
        self.play = np.zeros(6)
        obs = self.env.reset(task, seed, privileged=privileged)
        self.sent_q = self._reported(obs.joint_cmd)  # the arm believes it is commanded here
        self.sent_g = obs.gripper_cmd
        self._pending: deque[Action] = deque()
        self._seen: deque[Observation] = deque([obs], maxlen=self.profile.obs_delay_steps + 1)
        return self._wrap(obs, obs)

    def step(self, action: Action) -> StepResult:
        # What the arm is told now. Clamped as the env would, so `sent_q` is exactly what the policy is
        # shown as its commanded target, whenever the command takes effect.
        delta = np.clip(np.asarray(action.joint_delta, dtype=np.float64).reshape(6), -self.env.max_delta,
                        self.env.max_delta)
        target = np.clip(self.sent_q + delta, self.q_min, self.q_max)
        self._pending.append(Action(target - self.sent_q, float(np.clip(action.gripper, 0.0, 1.0))))
        self.sent_q, self.sent_g = target, self._pending[-1].gripper

        # What reaches the joints now: the command from cmd_delay_steps ago, less whatever the play absorbs.
        if len(self._pending) > self.profile.cmd_delay_steps:
            due = self._pending.popleft()
            half = self.profile.backlash / 2
            play = np.clip(self.play + due.joint_delta, -half, half)
            moved = due.joint_delta - (play - self.play)
            self.play = play
            result = self.env.step(Action(moved, due.gripper))
        else:
            result = self.env.step(Action(np.zeros(6), self._held_gripper()))
        self._seen.append(result.obs)
        return StepResult(self._wrap(result.obs, self._seen[0]), result.done, result.info)

    def _held_gripper(self) -> float:
        return self._seen[-1].gripper_cmd

    def state_hash(self) -> str:
        h = hashlib.sha256(self.env.state_hash().encode())
        for a in (self.offset, self.play, self.sent_q, np.array([self.sent_g])):
            h.update(np.ascontiguousarray(a, dtype=np.float64).tobytes())
        for a in self._pending:
            h.update(np.append(a.joint_delta, a.gripper).tobytes())
        return h.hexdigest()
