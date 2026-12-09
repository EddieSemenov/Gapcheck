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

from vaucanson.control import motion
from vaucanson.control.kinematics import DOWN, Kinematics
from vaucanson.control.safety import Limits, keepout_from_config
from vaucanson.policy.base import Policy
from vaucanson.policy.estimator import Estimator, OracleEstimator, SceneEstimate
from vaucanson.sim.chess import (
    BOARD_THICKNESS, PAWN_HEIGHT, PAWN_RADIUS, POS_TOL, READY_Q, SQUARE, parse_square, square_centre,
)
from vaucanson.sim.env import DT, MAX_CHUNK, Action, Observation
from vaucanson.sim.model import FINGER_TRAVEL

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
DETOUR_RISE = (0.08, 0.16)  # m; extra TCP heights tried when a transit move would breach the keep-out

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

    def __init__(self, estimator: Estimator | None = None, seed: int = 0, keepout="config", *,
                 name: str | None = None, max_attempts: int = MAX_ATTEMPTS, speed_scale: float = 1.0,
                 table_z: float = 0.0):
        """keepout: a control.keepout.Keepout the planner checks every move against (the static scene is a known
        map, not privileged state); None for no check; "config" for whatever configs/parol6_limits.json says.

        max_attempts: looks at the scene, each followed by one grasp attempt. An estimator that cannot see
        (KnownBoardEstimator) gets 1: a second look would tell it nothing new.
        speed_scale: fraction of the joint speed and acceleration limits, and of the line speed, to plan with.
        table_z: height of the surface the board lies on, in the world frame (0 in sim; on the real desk, the z
        of the calibrated board frame)."""
        if not 0.0 < speed_scale <= 1.0:
            raise ValueError("speed_scale must be in (0, 1]")
        if name is not None:
            self.name = name
        self.max_attempts, self.speed_scale, self.table_z = int(max_attempts), float(speed_scale), float(table_z)
        self.estimator = estimator or OracleEstimator()
        self.privileged = bool(getattr(self.estimator, "privileged", False))
        self.seed = seed
        self.keepout = keepout

    def load(self) -> None:
        self.kin = Kinematics()
        lim = Limits.parol6()
        self.vel, self.acc = self.speed_scale * lim.vel_max[:6], self.speed_scale * lim.acc_max[:6]
        self.gvel, self.gacc = lim.vel_max[6:], lim.acc_max[6:]
        if isinstance(self.keepout, str):
            self.keepout = keepout_from_config()

    def reset(self, seed: int | None = None) -> None:
        self.estimator.reset(self.seed if seed is None else seed)
        self._script: Generator[Segment, Observation, None] | None = None
        self._queue: Segment = []
        self._finished = False
        self._report = {"attempts": 0, "failure": None, "grasp_checks_failed": 0, "finished": False, "detours": 0}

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
    def _breach(self, seg: Segment) -> str | None:
        """The first keep-out breach along a segment, or None (also None when no keep-out is set)."""
        if self.keepout is not None:
            for q, grip in seg:
                why = self.keepout.breach(np.append(q, grip))
                if why is not None:
                    return why
        return None

    def _joint(self, q_from: np.ndarray, q_to: np.ndarray, grip: float, scale: float = 1.0) -> Segment:
        """Joint-space transit; scale < 1 slows it down (used while carrying a pawn).

        If the direct move would breach the keep-out, detour: straight up, across at height, straight down.
        Gives up with a PlanFailure when no detour is clear either."""
        def direct(a, b):
            return [(q, grip) for q in motion.joint_move(a, b, scale * self.vel, scale * self.acc, DT)]

        seg = direct(q_from, q_to)
        why = self._breach(seg)
        if why is None:
            return seg
        p_from, p_to = self.kin.tcp(q_from)[0], self.kin.tcp(q_to)[0]
        for rise in DETOUR_RISE:
            z = max(p_from[2], p_to[2]) + rise
            try:
                up = self._line(q_from, np.array([p_from[0], p_from[1], z]), grip)
                q_high = self._above(up[-1][0], p_to[:2], z)
                across = direct(up[-1][0], q_high)
                down = self._line(q_high, p_to, grip)
            except PlanFailure:
                continue
            detour = up + across + down + direct(down[-1][0], q_to)
            if self._breach(detour) is None:
                self._report["detours"] += 1
                return detour
        raise PlanFailure(f"plan: no transit path clear of the scene ({why})")

    def _line(self, q_from: np.ndarray, pos: np.ndarray, grip: float) -> Segment:
        try:
            path = motion.line_move(self.kin, q_from, pos, self.vel, self.acc, DT, axis_target=DOWN,
                                    speed=self.speed_scale * LINE_SPEED)
        except motion.LineError as e:
            raise PlanFailure(f"ik: {e}") from e
        seg = [(q, grip) for q in path]
        why = self._breach(seg)
        if why is not None:
            raise PlanFailure(f"plan: straight move would breach the keep-out ({why})")
        return seg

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
        z_grasp, z_hover, z_release = (self.table_z + z for z in (Z_GRASP, Z_HOVER, Z_RELEASE))
        for attempt in range(self.max_attempts):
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
            q_hover = self._above(q, pawn.xy, z_hover)
            seg += self._joint(q, q_hover, g)
            seg += self._grip(q_hover, g, G_PREGRASP)
            down = self._line(q_hover, np.array([*pawn.xy, z_grasp]), G_PREGRASP)
            seg += down
            q_grasp = down[-1][0]
            seg += self._grip(q_grasp, G_PREGRASP, G_CLOSED)
            up = self._line(q_grasp, np.array([*pawn.xy, z_hover]), G_CLOSED)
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
            q_over = self._above(q, to_xy, z_hover)
            seg += self._joint(q, q_over, G_CLOSED, scale=CARRY_SCALE)
            down = self._line(q_over, np.array([*to_xy, z_release]), G_CLOSED)
            seg += down + [(down[-1][0], G_CLOSED)] * SETTLE_STEPS
            q_place = down[-1][0]
            seg += self._grip(q_place, G_CLOSED, G_PREGRASP)
            up = self._line(q_place, np.array([*to_xy, z_hover]), G_PREGRASP)
            seg += up
            seg += self._joint(up[-1][0], READY_Q, G_PREGRASP) + [(READY_Q, G_PREGRASP)] * SETTLE_STEPS
            self._last_pawn_xy = to_xy.copy()
            obs = yield seg
        # Out of attempts: one last look decides nothing more; the episode ends on the env's verdict.
