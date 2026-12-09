"""The no-perception estimator (KnownBoardEstimator) and the policy built on it."""

import json

import numpy as np
import pytest

from vaucanson.calib.touch import SYNTHETIC_TRUTH, fit_touches, synthetic_touches
from vaucanson.eval.run import make_policy
from vaucanson.policy.estimator import KnownBoardEstimator
from vaucanson.sim.chess import BOARD_CENTRE, ChessEnv, square_centre
from vaucanson.sim.env import Task


def test_pawn_is_assumed_on_the_named_square():
    env = ChessEnv()
    try:
        obs = env.reset(Task("pawn_move"), 4)
        est = KnownBoardEstimator()
        scene = est(obs)
        assert not est.privileged and obs.truth is None
        assert np.allclose(scene.board_xy, BOARD_CENTRE) and scene.board_yaw == 0.0
        assert np.allclose(scene.pawns[0].xy, square_centre(*env.from_sq, BOARD_CENTRE, 0.0))
    finally:
        env.close()


def test_board_pose_comes_from_a_touch_fit(tmp_path):
    truth = {k: v for k, v in SYNTHETIC_TRUTH.items() if not k.startswith("off_")}
    fit = fit_touches(synthetic_touches(12, noise_m=0.0, truth=truth))
    path = tmp_path / "touch_fit.json"
    path.write_text(json.dumps({"frame": "board", **fit.to_json()}))
    est = KnownBoardEstimator.from_touch_fit(path)
    # The board frame seen from the base is the inverse of the base seen from the board.
    c, s = np.cos(truth["base_yaw"]), np.sin(truth["base_yaw"])
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    expected = -R.T @ np.array([truth["base_x"], truth["base_y"], truth["base_z"]])
    assert np.allclose(est.board_xy, expected[:2], atol=1e-5) and est.table_z == pytest.approx(expected[2], abs=1e-5)
    assert est.board_yaw == pytest.approx(-truth["base_yaw"], abs=1e-5)

    policy = make_policy("scripted-blind", 0.0, board=path, speed_scale=0.2)
    assert policy.name == "scripted-blind" and not policy.privileged and policy.max_attempts == 1
    assert policy.table_z == est.table_z and policy.speed_scale == 0.2

    path.write_text(json.dumps({"frame": "desk", **fit.to_json()}))
    with pytest.raises(ValueError, match="not the board"):
        KnownBoardEstimator.from_touch_fit(path)
    doc = {"frame": "board", **fit.to_json(), "weak": ["tip_z"]}
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="not trustworthy"):
        KnownBoardEstimator.from_touch_fit(path)


def test_table_height_shifts_the_plan():
    env = ChessEnv()
    try:
        obs = env.reset(Task("pawn_move"), 0)
    finally:
        env.close()
    lowest = []
    for z in (0.0, 0.01):
        from vaucanson.policy.scripted import ScriptedPolicy

        policy = ScriptedPolicy(KnownBoardEstimator(), max_attempts=1, table_z=z)
        policy.load()
        policy.reset(0)
        policy.act(obs)
        heights = [policy.kin.tcp(q)[0][2] for q, _ in policy._queue] + [policy.kin.tcp(obs.joint_cmd)[0][2]]
        # The first segment ends hovering after the grasp; its lowest point is the grasp height.
        script_low = min(heights)
        lowest.append(script_low)
    assert lowest[1] - lowest[0] == pytest.approx(0.01, abs=5e-4)
