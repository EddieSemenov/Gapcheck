"""Scripted pick-and-place baseline: look, plan, grasp, check the grasp, place, look again.

The structure follows Eddie's Reality Check picker (cre-a-team-policy/policy/picker_policy.py): the policy
plans from a scene estimate, executes in segments, and after the lift reads the gripper to decide whether the
pawn actually came up. It never reads simulator state; the only inputs are the Observation and the estimator.

A segment is a list of absolute joint targets plus gripper values. Segments are planned from the commanded
joint target reported in the observation, so the plan cannot drift from what the arm was actually told.
"""

from __future__ import annotations

import re
from typing import Generator

import numpy as np

from parol6_learn.control import motion
from parol6_learn.control.kinematics import DOWN, Kinematics
from parol6_learn.control.safety import Limits
from parol6_learn.policy.base import Policy
from parol6_learn.policy.estimator import Estimator, OracleEstimator, SceneEstimate
from parol6_learn.sim.chess import (
    BOARD_THICKNESS, PAWN_HEIGHT, PAWN_RADIUS, POS_TOL, READY_Q, SQUARE, parse_square, square_centre,
)
from parol6_learn.sim.env import DT, MAX_CHUNK, Action, Observation
from parol6_learn.sim.model import FINGER_TRAVEL

MAX_ATTEMPTS = 3
# TCP heights above the table. The fingertips reach 11 mm below the TCP.
Z_GRASP = BOARD_THICKNESS + PAWN_HEIGHT * 0.55
Z_HOVER = BOARD_THICKNESS + PAWN_HEIGHT + 0.06
Z_RELEASE = Z_GRASP + 0.001
# Gripper values (0 = open, 1 = closed).
G_PREGRASP = 1.0 - (PAWN_RADIUS + 0.009) / FINGER_TRAVEL  # 9 mm clear of the pawn on each side
G_CLOSED = 0.97  # 3 mm jaw gap; short of the position limit so the safety filter never has to brake the ramp
G_HELD_MAX = 1.0 - (PAWN_RADIUS * 0.5) / FINGER_TRAVEL  # closed further than this: nothing between the jaws
SETTLE_STEPS = 6  # control steps to wait after the gripper stops, and before a look
LINE_SPEED = 0.08  # m/s, vertical moves near the board
CARRY_SCALE = 0.5  # fraction of the joint speed and acceleration limits used while holding a pawn

_SQUARES = re.compile(r"\bfrom\s+([a-f][1-6])\s+to\s+([a-f][1-6])\b", re.IGNORECASE)

Segment = list[tuple[np.ndarray, float]]  # (absolute joint target, gripper)


class PlanFailure(RuntimeError):
    pass


def parse_instruction(text: str) -> tuple[tuple[int, int], tuple[int, int]]:
    m = _SQUARES.search(text)
    if not m:
        raise PlanFailure(f"cannot read squares from instruction {text!r}")
    return parse_square(m.group(1)), parse_square(m.group(2))


class ScriptedPolicy(Policy):
    name = "scripted"

    def __init__(self, estimator: Estimator | None = None, seed: int = 0):
        self.estimator = estimator or OracleEstimator()
        self.privileged = bool(getattr(self.estimator, "privileged", False))
        self.seed = seed

    def load(self) -> None:
        self.kin = Kinematics()
        lim = Limits.parol6()
        self.vel, self.acc = lim.vel_max[:6], lim.acc_max[:6]
        self.gvel, self.gacc = lim.vel_max[6:], lim.acc_max[6:]

    def reset(self, seed: int | None = None) -> None:
        self.estimator.reset(self.seed if seed is None else seed)
        self._script: Generator[Segment, Observation, None] | None = None
        self._queue: Segment = []
        self._finished = False
        self._report = {"attempts": 0, "failure": None, "grasp_checks_failed": 0, "finished": False}

    def report(self) -> dict:
        return dict(self._report)

    # -- chunking --------------------------------------------------------------------------------------
    def act(self, obs: Observation) -> list[Action]:
        if not self._queue and not self._finished:
            try:
                if self._script is None:
                    self._script = self._run(obs)
                    self._queue = list(next(self._script))
                else:
                    self._queue = list(self._script.send(obs))
            except StopIteration:
                self._finished = self._report["finished"] = True
            except PlanFailure as e:
                self._report["failure"] = str(e)
                self._finished = self._report["finished"] = True
        if not self._queue:
            return [Action(np.zeros(6), obs.gripper_cmd)] * MAX_CHUNK  # hold
        chunk, self._queue = self._queue[:MAX_CHUNK], self._queue[MAX_CHUNK:]
        actions, q = [], obs.joint_cmd.copy()
        for target, grip in chunk:
            actions.append(Action(target - q, float(grip)))
            q = target
        return actions

    # -- segment builders ------------------------------------------------------------------------------
    def _joint(self, q_from: np.ndarray, q_to: np.ndarray, grip: float, scale: float = 1.0) -> Segment:
        """Joint-space move; scale < 1 slows it down (used while carrying a pawn)."""
        return [(q, grip) for q in motion.joint_move(q_from, q_to, scale * self.vel, scale * self.acc, DT)]

    def _line(self, q_from: np.ndarray, pos: np.ndarray, grip: float) -> Segment:
        try:
            path = motion.line_move(self.kin, q_from, pos, self.vel, self.acc, DT, axis_target=DOWN, speed=LINE_SPEED)
        except motion.LineError as e:
            raise PlanFailure(f"ik: {e}") from e
        return [(q, grip) for q in path]

    def _grip(self, q: np.ndarray, g_from: float, g_to: float) -> Segment:
        ramp = motion.joint_move(np.array([g_from]), np.array([g_to]), self.gvel, self.gacc, DT)
        return [(q, float(g)) for g in ramp[:, 0]] + [(q, float(g_to))] * SETTLE_STEPS

    def _above(self, q_seed: np.ndarray, xy: np.ndarray, z: float) -> np.ndarray:
        r = self.kin.ik_best(q_seed, [xy[0], xy[1], z], axis_target=DOWN, seeds=[READY_Q])
        if not r.ok:
            raise PlanFailure(f"ik: cannot reach {np.round([*xy, z], 3)} pointing down")
        return r.q

    # -- the task --------------------------------------------------------------------------------------
    def _run(self, obs: Observation) -> Generator[Segment, Observation, None]:
        from_sq, to_sq = parse_instruction(obs.instruction)
        for attempt in range(MAX_ATTEMPTS):
            self._report["attempts"] = attempt + 1
            scene: SceneEstimate = self.estimator(obs)
            from_xy = square_centre(*from_sq, scene.board_xy, scene.board_yaw)
            to_xy = square_centre(*to_sq, scene.board_xy, scene.board_yaw)
            if not scene.pawns:
                raise PlanFailure("perception: no pawn seen")
            # Done already? A pawn standing on the target square.
            at_target = min(scene.pawns, key=lambda p: np.linalg.norm(p.xy - to_xy))
            if attempt > 0 and at_target.upright and np.linalg.norm(at_target.xy - to_xy) <= POS_TOL:
                return
            # The pawn to move: nearest the start square on the first look; afterwards wherever it ended up,
            # i.e. the pawn that is not where any pawn was expected (nearest to the last known position).
            ref = from_xy if attempt == 0 else self._last_pawn_xy
            pawn = min(scene.pawns, key=lambda p: np.linalg.norm(p.xy - ref))
            if attempt == 0 and np.linalg.norm(pawn.xy - from_xy) > SQUARE:
                raise PlanFailure("perception: no pawn on the start square")
            if not pawn.upright:
                raise PlanFailure("plan: the pawn has fallen over; no skill for that yet")
            self._last_pawn_xy = pawn.xy.copy()

            q = obs.joint_cmd.copy()
            g = obs.gripper_cmd
            # Approach and grasp.
            seg: Segment = []
            q_hover = self._above(q, pawn.xy, Z_HOVER)
            seg += self._joint(q, q_hover, g)
            seg += self._grip(q_hover, g, G_PREGRASP)
            down = self._line(q_hover, np.array([*pawn.xy, Z_GRASP]), G_PREGRASP)
            seg += down
            q_grasp = down[-1][0]
            seg += self._grip(q_grasp, G_PREGRASP, G_CLOSED)
            up = self._line(q_grasp, np.array([*pawn.xy, Z_HOVER]), G_CLOSED)
            seg += up + [(up[-1][0], G_CLOSED)] * SETTLE_STEPS
            obs = yield seg

            # Grasp check: jaws closed all the way means the pawn is not between them.
            if obs.gripper > G_HELD_MAX:
                self._report["grasp_checks_failed"] += 1
                q = obs.joint_cmd.copy()
                seg = self._grip(q, G_CLOSED, G_PREGRASP) + self._joint(q, READY_Q, G_PREGRASP)
                seg += [(READY_Q, G_PREGRASP)] * SETTLE_STEPS
                obs = yield seg
                continue

            # Carry and place.
            q = obs.joint_cmd.copy()
            seg = []
            q_over = self._above(q, to_xy, Z_HOVER)
            seg += self._joint(q, q_over, G_CLOSED, scale=CARRY_SCALE)
            down = self._line(q_over, np.array([*to_xy, Z_RELEASE]), G_CLOSED)
            seg += down + [(down[-1][0], G_CLOSED)] * SETTLE_STEPS
            q_place = down[-1][0]
            seg += self._grip(q_place, G_CLOSED, G_PREGRASP)
            up = self._line(q_place, np.array([*to_xy, Z_HOVER]), G_PREGRASP)
            seg += up
            seg += self._joint(up[-1][0], READY_Q, G_PREGRASP) + [(READY_Q, G_PREGRASP)] * SETTLE_STEPS
            self._last_pawn_xy = to_xy.copy()
            obs = yield seg
        # Out of attempts: one last look decides nothing more; the episode ends on the env's verdict.
