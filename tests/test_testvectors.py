"""Policy test vectors (eval/testvectors.py): the same policy reproduces them, a different one does not."""

import numpy as np
import pytest

from vaucanson.eval.testvectors import load, record, verify
from vaucanson.policy.estimator import OracleEstimator
from vaucanson.policy.scripted import ScriptedPolicy
from vaucanson.sim.chess import ChessEnv
from vaucanson.sim.env import Task


@pytest.fixture(scope="module")
def vectors(tmp_path_factory):
    path = tmp_path_factory.mktemp("vectors") / "scripted.npz"
    env = ChessEnv()
    policy = ScriptedPolicy(OracleEstimator())
    policy.load()
    try:
        calls = record(env, policy, Task("pawn_move"), 0, path)
    finally:
        env.close()
    return path, calls


def fresh(**kw) -> ScriptedPolicy:
    policy = ScriptedPolicy(OracleEstimator(**kw))
    policy.load()
    return policy


def test_record_stores_one_episode(vectors):
    path, calls = vectors
    meta, observations, expected = load(path)
    assert meta["calls"] == calls == len(observations) == len(expected) > 3
    assert meta["policy"] == "scripted" and meta["seed"] == 0
    assert observations[0].truth["pawns"][0]["xy"].shape == (2,)  # ground truth survives the round trip
    assert all(1 <= len(d) <= 16 and d.shape[1] == 6 and len(g) == len(d) for d, g in expected)
    assert not np.isnan(np.concatenate([d.ravel() for d, _ in expected])).any()


def test_same_policy_reproduces(vectors):
    assert verify(fresh(), vectors[0]) == []


def test_different_policy_is_caught(vectors):
    problems = verify(fresh(noise_m=0.002), vectors[0])  # same code, a 2 mm different belief about the scene
    assert problems and "call 0" in problems[0]


def test_wrong_policy_name_is_caught(vectors):
    other = fresh()
    other.name = "something-else"
    assert any("recorded from policy" in p for p in verify(other, vectors[0]))
