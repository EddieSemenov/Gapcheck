"""The pawn environment, the scripted baseline and the runner. Physics only, no rendering."""

import numpy as np
import pytest

from parol6_manipulation.eval.runner import run_episode, wilson
from parol6_manipulation.policy.estimator import OracleEstimator
from parol6_manipulation.policy.scripted import PlanFailure, ScriptedPolicy, parse_instruction
from parol6_manipulation.sim import chess
from parol6_manipulation.sim.env import Action, Task


@pytest.fixture(scope="module")
def env():
    e = chess.ChessEnv()
    yield e
    e.close()


@pytest.fixture(scope="module")
def policy():
    p = ScriptedPolicy(OracleEstimator())
    p.load()
    return p


def test_square_names_round_trip():
    for f in range(chess.N_SQUARES):
        for r in range(chess.N_SQUARES):
            assert chess.parse_square(chess.square_name(f, r)) == (f, r)
    assert np.allclose(chess.square_centre(0, 0, np.zeros(2), 0.0), [-0.07, -0.07])
    with pytest.raises(ValueError):
        chess.parse_square("h9")


def test_parse_instruction():
    assert parse_instruction("Move the pawn from b2 to d4.") == ((1, 1), (3, 3))
    with pytest.raises(PlanFailure):
        parse_instruction("Tidy up the board.")


def test_reset_is_deterministic_and_seeds_differ(env):
    task = Task("pawn_move_clutter", distractors=3, min_clear_squares=2)
    a = env.reset(task, 5)
    h1 = env.state_hash()
    b = env.reset(task, 5)
    assert env.state_hash() == h1 and a.instruction == b.instruction
    env.reset(task, 6)
    assert env.state_hash() != h1


def test_ready_pose_points_down_over_the_board(env):
    obs = env.reset(Task("pawn_move"), 0)
    assert np.allclose(obs.ee_pos, [0.21, 0.0, 0.16], atol=2e-3)
    assert np.abs(obs.joint_pos - obs.joint_cmd).max() < 1e-3  # gravity feedforward: no sag


def test_non_privileged_observation_has_no_truth(env):
    assert env.reset(Task("pawn_move"), 0).truth is None
    assert env.reset(Task("pawn_move"), 0, privileged=True).truth is not None


def test_distractors_keep_clear_of_start_and_target(env):
    task = Task("pawn_move_clutter", distractors=3, min_clear_squares=2)
    for seed in range(30):
        env.reset(task, seed)
        assert len(env.distractor_sq) == 3
        for s in env.distractor_sq:
            for g in (env.from_sq, env.to_sq):
                assert max(abs(s[0] - g[0]), abs(s[1] - g[1])) >= 2


def test_env_clamps_an_oversized_delta(env):
    obs = env.reset(Task("pawn_move"), 0)
    r = env.step(Action(np.full(6, 1.0), 0.0))
    assert (np.abs(r.obs.joint_cmd - obs.joint_cmd) <= env.max_delta + 1e-12).all()
    assert r.info["env_clamped_steps"] == 1


def test_idle_policy_does_not_succeed(env):
    env.reset(Task("pawn_move"), 0)
    for _ in range(40):
        r = env.step(Action(np.zeros(6), 0.0))
    assert not r.info["success"] and r.info["placement_error"] > chess.POS_TOL


def test_scripted_baseline_places_the_pawn_and_repeats_exactly(env, policy):
    task = Task("pawn_move_clutter", distractors=3, min_clear_squares=2)
    first = run_episode(env, policy, task, 3)
    second = run_episode(env, policy, task, 3)
    assert first.success and first.failure is None
    assert first.placement_error_mm < 1000 * chess.POS_TOL
    assert first.safety_clipped_steps == 0
    assert (first.steps, first.final_state_hash) == (second.steps, second.final_state_hash)


def test_wilson_interval():
    lo, hi = wilson(20, 20)
    assert 0.83 < lo < 0.85 and hi == 1.0
    lo, hi = wilson(0, 10)
    assert lo == 0.0 and 0.25 < hi < 0.31
