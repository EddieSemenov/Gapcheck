"""The live-run loop (eval/live.py), with the simulator standing in for the arm. No hardware code is imported."""

import json

import numpy as np
import pytest

from vaucanson.eval.live import LiveRefused, run_live
from vaucanson.eval.testvectors import record
from vaucanson.policy.base import Policy
from vaucanson.policy.estimator import KnownBoardEstimator, OracleEstimator
from vaucanson.policy.scripted import ScriptedPolicy
from vaucanson.sim.chess import ChessEnv
from vaucanson.sim.env import Action, Task

TASK = Task("pawn_move")
SEED = 0


class FakeClock:
    """Time passes only by sleeping, plus whatever `extra` adds on each reading."""

    def __init__(self, extra=lambda n: 0.0):
        self.t, self.n, self.extra = 0.0, 0, extra

    def now(self) -> float:
        self.n += 1
        self.t += self.extra(self.n)
        return self.t

    def sleep_until(self, t: float) -> None:
        self.t = max(self.t, t)


class SimArm:
    """ChessEnv with the stop() a live arm has; optionally with joints that stop following."""

    def __init__(self, stuck_after: int | None = None, fail_at: int | None = None, judge: bool = True):
        self.env = ChessEnv()
        self.max_steps = self.env.max_steps
        self.stops, self.steps, self.stuck_after, self.fail_at, self.judge = 0, 0, stuck_after, fail_at, judge

    def reset(self, task, seed, *, privileged=False):
        self.steps = 0
        return self.env.reset(task, seed, privileged=privileged)

    def step(self, action: Action):
        self.steps += 1
        if self.fail_at is not None and self.steps >= self.fail_at:
            raise RuntimeError("connection lost")
        r = self.env.step(action)
        if not self.judge:  # like the real arm: it cannot tell that the task is done
            r.done = False
        if self.stuck_after is not None and self.steps > self.stuck_after:
            r.obs.joint_pos = self._frozen
        else:
            self._frozen = r.obs.joint_pos.copy()
        return r

    def state_hash(self):
        return self.env.state_hash()

    def stop(self):
        self.stops += 1

    def close(self):
        self.env.close()


def blind_policy(arm: SimArm, **kw) -> ScriptedPolicy:
    """A blind policy told where this seed's board really is (as a calibration would tell it)."""
    arm.reset(TASK, SEED)
    policy = ScriptedPolicy(KnownBoardEstimator(arm.env.board_xy, arm.env.board_yaw), name="scripted-blind",
                            max_attempts=1, **kw)
    policy.load()
    return policy


@pytest.fixture()
def arm():
    a = SimArm()
    yield a
    a.close()


@pytest.fixture()
def vectors(arm, tmp_path):
    path = tmp_path / "blind.npz"
    record(arm.env, blind_policy(arm), TASK, SEED, path)
    return path


def test_runs_an_episode_and_logs_it(arm, vectors, tmp_path):
    log = tmp_path / "trial.jsonl"
    result = run_live(arm, blind_policy(arm), TASK, SEED, vectors=vectors, clock=FakeClock(), log_path=log)
    assert result.stopped is None and arm.stops == 0
    assert result.info["success"] and result.info["placement_error"] < 0.007
    assert result.late_steps == 0 and result.pauses == 0 and result.max_tracking_error < 0.15
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert rows[0]["event"] == "start" and rows[-1]["event"] == "end" and rows[-1]["steps"] == result.steps
    assert len(rows) == result.steps + 2 and len(rows[1]["joint_pos"]) == 6


def test_ends_when_the_policy_is_finished(vectors):
    arm = SimArm(judge=False)
    try:
        result = run_live(arm, blind_policy(arm), TASK, SEED, vectors=vectors, clock=FakeClock())
    finally:
        arm.close()
    assert result.stopped is None and result.finished and result.steps < arm.max_steps
    assert result.info["goal_met"]  # the pawn is on the target square when the policy says it is done


def test_slow_plan_still_reproduces_and_succeeds(arm, tmp_path):
    slow = blind_policy(arm, speed_scale=0.5)
    path = tmp_path / "slow.npz"
    record(arm.env, slow, TASK, SEED, path)
    fast = run_live(arm, blind_policy(arm), TASK, SEED, vectors=None, allow_unverified=True, clock=FakeClock())
    result = run_live(arm, blind_policy(arm, speed_scale=0.5), TASK, SEED, vectors=path, clock=FakeClock())
    assert result.stopped is None and result.info["success"] and result.steps > 1.3 * fast.steps


def test_refuses_without_matching_vectors(arm, vectors):
    with pytest.raises(LiveRefused, match="no test vectors"):
        run_live(arm, blind_policy(arm), TASK, SEED, vectors=None, clock=FakeClock())
    steps_before = arm.steps
    with pytest.raises(LiveRefused, match="does not reproduce"):  # same code, planned at another speed
        run_live(arm, blind_policy(arm, speed_scale=0.5), TASK, SEED, vectors=vectors, clock=FakeClock())
    assert arm.steps == steps_before  # the arm was never stepped
    oracle = ScriptedPolicy(OracleEstimator())
    oracle.load()
    with pytest.raises(LiveRefused, match="ground truth"):
        run_live(arm, oracle, TASK, SEED, vectors=vectors, clock=FakeClock())


def test_stops_when_the_joints_stop_following(vectors):
    arm = SimArm(stuck_after=60)
    try:
        result = run_live(arm, blind_policy(arm), TASK, SEED, vectors=vectors, clock=FakeClock(),
                          tracking_tol=0.02, tracking_steps=5)
    finally:
        arm.close()
    assert result.stopped == "tracking" and arm.stops == 1 and 65 <= result.steps < arm.max_steps


def test_stops_on_an_env_error_and_on_ctrl_c(vectors):
    arm = SimArm(fail_at=30)
    try:
        result = run_live(arm, blind_policy(arm), TASK, SEED, vectors=vectors, clock=FakeClock())
        assert result.stopped == "error" and "connection lost" in result.detail and arm.stops == 1

        arm.fail_at = None

        def interrupt(n):
            if n == 40:
                raise KeyboardInterrupt
            return 0.0

        result = run_live(arm, blind_policy(arm), TASK, SEED, vectors=vectors, clock=FakeClock(interrupt))
        assert result.stopped == "operator" and arm.stops == 2
    finally:
        arm.close()


def test_overrun_inside_a_chunk_stops_but_a_slow_act_only_pauses(arm, vectors):
    # Every reading of the clock costs 0.3 s: the first step of the first chunk is already too late.
    result = run_live(arm, blind_policy(arm), TASK, SEED, vectors=vectors, clock=FakeClock(lambda n: 0.3))
    assert result.stopped == "overrun" and arm.stops == 1

    class SlowThinker(ScriptedPolicy):
        clock = None

        def act(self, obs):
            self.clock.t += 1.0  # a second of planning before every chunk
            return super().act(obs)

    arm.reset(TASK, SEED)
    policy = SlowThinker(KnownBoardEstimator(arm.env.board_xy, arm.env.board_yaw), name="scripted-blind", max_attempts=1)
    policy.load()
    policy.clock = FakeClock()
    result = run_live(arm, policy, TASK, SEED, vectors=None, allow_unverified=True, clock=policy.clock)
    assert result.stopped is None and result.info["success"] and result.pauses > 3


def test_bad_actions_stop_the_arm(arm):
    class Broken(Policy):
        name = "broken"

        def act(self, obs):
            return [Action(np.full(6, np.nan), 0.0)]

    result = run_live(arm, Broken(), TASK, SEED, vectors=None, allow_unverified=True, clock=FakeClock())
    assert result.stopped == "action" and result.steps == 0 and arm.stops == 1
