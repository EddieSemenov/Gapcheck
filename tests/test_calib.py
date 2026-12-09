"""Touch-point calibration (calib/touch.py). Generated touches only; nothing here reads a log from the arm."""

import json

import numpy as np
import pytest

from vaucanson.calib.touch import (
    SYNTHETIC_TRUTH, Touch, board_point, fit_touches, load_log, parameter_names, predict, synthetic_touches,
)
from vaucanson.control.kinematics import Kinematics
from vaucanson.sim.chess import BOARD_THICKNESS, SQUARE

BASE_AND_TIP = {k: v for k, v in SYNTHETIC_TRUTH.items() if not k.startswith("off_")}


@pytest.fixture(scope="module")
def kin():
    return Kinematics(limits_file=None)


def tip_miss(kin, fit, truth):
    """How far the fitted model's tip is from the true tip at 50 fresh poses, m."""
    fresh = synthetic_touches(50, noise_m=0.0, truth=truth, seed=1, kin=kin)
    full = {**dict.fromkeys(parameter_names(False), 0.0), **truth}
    return np.linalg.norm(predict(kin, fresh, fit.params, False) - predict(kin, fresh, full, False), axis=1)


def test_exact_touches_recover_the_truth(kin):
    fit = fit_touches(synthetic_touches(12, noise_m=0.0, truth=BASE_AND_TIP, kin=kin), kin=kin)
    assert fit.converged and fit.rms_m < 1e-6
    assert fit.rms_before_m > 0.1  # the start (base at the origin, yaw 0) is a long way off
    for name, value in BASE_AND_TIP.items():
        assert abs(fit.params[name] - value) < 1e-5, name


def test_noisy_touches_predict_the_tip(kin):
    fit = fit_touches(synthetic_touches(12, noise_m=0.0005, truth=BASE_AND_TIP, kin=kin), kin=kin)
    miss = tip_miss(kin, fit, BASE_AND_TIP)
    assert np.median(miss) < 0.001 and miss.max() < 0.002
    assert not fit.weak
    for name, value in BASE_AND_TIP.items():
        assert abs(fit.params[name] - value) < 4 * fit.stderr[name], name


def test_joint_offsets_are_recovered(kin):
    joints = ("shoulder_joint", "elbow_joint")
    touches = synthetic_touches(24, noise_m=0.0005, kin=kin)
    fit = fit_touches(touches, joint_offsets=joints, kin=kin)
    assert tip_miss(kin, fit, SYNTHETIC_TRUTH).max() < 0.002
    for j in joints:
        assert abs(fit.params[f"off_{j}"] - SYNTHETIC_TRUTH[f"off_{j}"]) < np.radians(0.3)
    # Ignoring the offsets leaves an error the residual shows.
    without = fit_touches(touches, kin=kin)
    assert without.rms_m > 1.5 * fit.rms_m


def test_straight_down_touches_are_flagged(kin):
    fit = fit_touches(synthetic_touches(12, tilt_deg=0.0, truth=BASE_AND_TIP, kin=kin), kin=kin)
    assert "tip_z" in fit.weak and "base_z" in fit.weak
    # Holding the tip at a known value makes the base height observable again.
    held = fit_touches(synthetic_touches(12, tilt_deg=0.0, truth=BASE_AND_TIP, kin=kin), kin=kin,
                       fix=("tip_x", "tip_y", "tip_z"), start={k: BASE_AND_TIP[k] for k in ("tip_x", "tip_y", "tip_z")})
    assert not held.weak
    assert abs(held.params["base_z"] - BASE_AND_TIP["base_z"]) < 0.001


def test_full_rotation_finds_a_tilted_base(kin):
    truth = dict(BASE_AND_TIP)
    flat = synthetic_touches(16, noise_m=0.0, truth=truth, kin=kin)
    # Tilt the reference points 1 degree about x, as a base that does not sit flat would.
    a = np.radians(1.0)
    Rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    tilted = [Touch(t.name, Rx @ t.p, t.q) for t in flat]
    planar = fit_touches(tilted, kin=kin)
    full = fit_touches(tilted, full=True, kin=kin)
    assert full.rms_m < 1e-5 < planar.rms_m
    assert abs(full.params["base_tilt_x"] - a) < 1e-4


def test_too_few_touches_and_bad_names(kin):
    touches = synthetic_touches(2, truth=BASE_AND_TIP, kin=kin)
    with pytest.raises(ValueError, match="equations"):
        fit_touches(touches, kin=kin)
    with pytest.raises(ValueError, match="unknown"):
        fit_touches(touches, fix=("nonsense",), kin=kin)


def test_board_points_and_log(tmp_path):
    a1, f6 = board_point("a1"), board_point("f6")
    assert np.allclose(f6 - a1, [5 * SQUARE, 5 * SQUARE, 0.0])
    assert a1[2] == BOARD_THICKNESS
    log = tmp_path / "touch.json"
    log.write_text(json.dumps({"frame": "board", "touches": [
        {"name": "a1", "q": [0, 0.2, 0, 0, -1.3, 0]},
        {"name": "corner", "q": [0.1, 0.2, 0, 0, -1.3, 0], "p": [0.1, 0.0, 0.0]}]}))
    touches, doc = load_log(log)
    assert doc["frame"] == "board" and np.allclose(touches[0].p, a1) and np.allclose(touches[1].p, [0.1, 0, 0])
    log.write_text(json.dumps({"touches": [{"name": "a1", "q": [0, 90, 0, 0, -75, 0]}]}))
    with pytest.raises(ValueError, match="degrees"):
        load_log(log)
