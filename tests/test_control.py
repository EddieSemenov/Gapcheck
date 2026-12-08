"""Kinematics, motion timing and the safety filter. No simulation stepping, no rendering."""

import numpy as np
import pytest

from parol6_manipulation.control import motion
from parol6_manipulation.control.kinematics import DOWN, Kinematics, rotation_error, topdown_rotation
from parol6_manipulation.control.safety import Limits, SafetyFilter, filter_trajectory

DT = 0.05


@pytest.fixture(scope="module")
def kin():
    return Kinematics()


def test_home_tcp_matches_the_model(kin):
    pos, R = kin.tcp(np.zeros(6))
    assert np.allclose(pos, [0.3347, 0.0, 0.3056], atol=1e-3)
    assert np.allclose(R[:, 2], [1, 0, 0], atol=1e-4)  # at home the gripper points along world x


def test_ik_round_trip_pointing_down(kin):
    rng = np.random.default_rng(0)
    seed = np.array([0.0, 0.183187, -0.020416, 0.0, -1.36719, 0.0])
    for _ in range(20):
        target = np.array([rng.uniform(0.14, 0.28), rng.uniform(-0.07, 0.07), rng.uniform(0.03, 0.12)])
        r = kin.ik(seed, target, axis_target=DOWN)
        assert r.ok
        pos, R = kin.tcp(r.q)
        assert np.linalg.norm(pos - target) < 5e-4
        assert R[:, 2] @ DOWN > np.cos(3e-3)
        assert (r.q >= kin.lower).all() and (r.q <= kin.upper).all()


def test_ik_full_orientation(kin):
    seed = np.array([0.0, 0.183187, -0.020416, 0.0, -1.36719, 0.0])
    R_target = topdown_rotation(0.4)
    r = kin.ik(seed, [0.22, 0.03, 0.06], R_target)
    assert r.ok
    assert np.linalg.norm(rotation_error(R_target, kin.tcp(r.q)[1])) < 3e-3


def test_ik_reports_failure_out_of_reach(kin):
    assert not kin.ik(np.zeros(6), [0.6, 0.0, 0.05], axis_target=DOWN).ok


def test_joint_move_ends_at_goal_and_respects_limits():
    lim = Limits.parol6()
    a, b = np.zeros(6), np.array([1.0, -0.5, 0.8, 1.5, -1.0, 2.0])
    path = motion.joint_move(a, b, lim.vel_max[:6], lim.acc_max[:6], DT)
    assert np.allclose(path[-1], b)
    assert motion.within_limits(path, a, lim.vel_max[:6], lim.acc_max[:6], DT)
    # and the safety filter therefore leaves it alone
    _, clipped = filter_trajectory(np.column_stack([path, np.zeros(len(path))]), np.zeros(7), DT)
    assert not clipped.any()


def test_safety_filter_holds_position_velocity_and_acceleration_limits():
    lim = Limits.parol6()
    f = SafetyFilter(dt=DT)
    f.reset(np.zeros(7))
    rng = np.random.default_rng(1)
    prev, prev_v = np.zeros(7), np.zeros(7)
    for _ in range(400):
        cmd, _ = f(rng.uniform(-10, 10, 7))  # wild targets
        v = (cmd - prev) / DT
        assert (cmd >= lim.pos_min - 1e-9).all() and (cmd <= lim.pos_max + 1e-9).all()
        assert (np.abs(v) <= lim.vel_max + 1e-9).all()
        assert (np.abs(v - prev_v) / DT <= lim.acc_max + 1e-6).all()
        prev, prev_v = cmd, v


def test_safety_filter_passes_a_reachable_target_unchanged():
    f = SafetyFilter(dt=DT)
    f.reset(np.zeros(7))
    cmd, modified = f(np.full(7, 1e-4))
    assert not modified and np.allclose(cmd, 1e-4)


def test_ik_uses_the_config_joint_limits(kin):
    limits = Limits.parol6()
    assert np.all(kin.lower >= limits.pos_min[:6] - 1e-12)
    assert np.all(kin.upper <= limits.pos_max[:6] + 1e-12)
    # A target that wrist_2 could only reach past its firmware limit: IK must stay inside the limits anyway.
    rng = np.random.default_rng(0)
    for _ in range(20):
        q0 = rng.uniform(kin.lower, kin.upper)
        r = kin.ik(q0, [0.25, 0.0, 0.05], axis_target=DOWN)
        assert np.all(r.q >= kin.lower - 1e-9) and np.all(r.q <= kin.upper + 1e-9)
