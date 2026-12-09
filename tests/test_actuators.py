"""The imperfect-arm wrapper (sim/actuators.py)."""

import numpy as np
import pytest

from vaucanson.control.kinematics import Kinematics
from vaucanson.sim.actuators import ActuatorProfile, ImperfectArm
from vaucanson.sim.chess import ChessEnv
from vaucanson.sim.env import Action, Task

TASK = Task("pawn_move")
Z = np.zeros(6)


def profile(**kw) -> ActuatorProfile:
    base = dict(name="test", joint_offset_max=Z, backlash=Z, reading_step=Z, obs_delay_steps=0, cmd_delay_steps=0)
    base.update(kw)
    return ActuatorProfile(**base)


@pytest.fixture(scope="module")
def kin():
    return Kinematics(limits_file=None)


@pytest.fixture()
def env():
    e = ChessEnv()
    yield e
    e.close()


def move(joint: int, amount: float, grip: float = 0.0) -> Action:
    d = np.zeros(6)
    d[joint] = amount
    return Action(d, grip)


def test_profiles_load():
    assert ActuatorProfile.load("none").perfect
    guess = ActuatorProfile.load("guess_v0")
    assert not guess.perfect and guess.joint_offset_max.shape == (6,)
    assert ActuatorProfile.offsets_only(0.0).perfect and not ActuatorProfile.offsets_only(0.01).perfect
    with pytest.raises(ValueError, match="unknown"):
        ActuatorProfile.load("nope")


def test_perfect_profile_changes_nothing(env, kin):
    bare = env.reset(TASK, 3)
    bare_next = env.step(move(0, 0.01)).obs
    arm = ImperfectArm(env, ActuatorProfile.load("none"), kin)
    obs = arm.reset(TASK, 3)
    nxt = arm.step(move(0, 0.01)).obs
    for a, b in ((bare, obs), (bare_next, nxt)):
        assert np.array_equal(a.joint_pos, b.joint_pos) and np.array_equal(a.joint_cmd, b.joint_cmd)
        # The env's TCP comes from the last physics substep, the wrapper's from the joint readings: equal at
        # rest, a few tens of micrometres apart while moving.
        assert np.allclose(a.ee_pos, b.ee_pos, atol=1e-4)


def test_hidden_offset_shifts_what_the_arm_reports(env, kin):
    arm = ImperfectArm(env, profile(joint_offset_max=np.full(6, 0.02)), kin)
    obs = arm.reset(TASK, 5)
    truth = env.data.qpos[env.qadr].copy()
    assert np.abs(arm.offset).max() <= 0.02 and np.abs(arm.offset).min() > 0
    assert np.allclose(obs.joint_pos + arm.offset, truth, atol=1e-12)
    assert np.allclose(obs.joint_cmd + arm.offset, env.q_cmd, atol=1e-12)
    # The reported TCP is the forward kinematics of the reported joints, so it is wrong by millimetres.
    assert np.allclose(obs.ee_pos, kin.tcp(obs.joint_pos)[0])
    miss = np.linalg.norm(obs.ee_pos - env.data.site_xpos[env.site])
    assert 0.0005 < miss < 0.03
    # Same seed, same offsets; another seed, other offsets.
    first = arm.offset.copy()
    arm.reset(TASK, 5)
    assert np.array_equal(first, arm.offset)
    arm.reset(TASK, 6)
    assert not np.array_equal(first, arm.offset)


def test_backlash_absorbs_a_reversal(env, kin):
    play = 0.01
    arm = ImperfectArm(env, profile(backlash=np.full(6, play)), kin)
    arm.reset(TASK, 0)
    start = env.q_cmd[0]
    arm.step(move(0, 0.02))  # takes up half the play (it starts centred), then moves
    assert env.q_cmd[0] - start == pytest.approx(0.02 - play / 2)
    there = env.q_cmd[0]
    obs = arm.step(move(0, -0.006)).obs  # reversal inside the play: the output stays put
    assert env.q_cmd[0] == pytest.approx(there)
    assert obs.joint_cmd[0] == pytest.approx(start + 0.014)  # the arm believes it moved
    arm.step(move(0, -0.006))  # 12 mrad back in total: 10 absorbed, 2 delivered
    assert env.q_cmd[0] == pytest.approx(there - 0.002)


def test_readings_are_rounded(env, kin):
    step = 0.001
    arm = ImperfectArm(env, profile(reading_step=np.full(6, step)), kin)
    obs = arm.reset(TASK, 0)
    obs = arm.step(move(1, 0.0123)).obs
    assert np.allclose(obs.joint_pos / step, np.round(obs.joint_pos / step), atol=1e-9)
    assert np.abs(obs.joint_pos - env.data.qpos[env.qadr]).max() <= step / 2 + 1e-12
    assert obs.joint_cmd[1] == pytest.approx(arm.sent_q[1])  # commands are not rounded


def test_command_delay(env, kin):
    arm = ImperfectArm(env, profile(cmd_delay_steps=2), kin)
    obs0 = arm.reset(TASK, 0)
    start = env.q_cmd.copy()
    o1 = arm.step(move(0, 0.01, grip=0.5)).obs
    assert np.array_equal(env.q_cmd, start) and env.g_cmd == 0.0  # nothing has reached the joints yet
    assert o1.joint_cmd[0] == pytest.approx(obs0.joint_cmd[0] + 0.01) and o1.gripper_cmd == 0.5
    arm.step(move(0, 0.01, grip=0.5))
    assert np.array_equal(env.q_cmd, start)
    arm.step(move(0, 0.0, grip=0.5))
    assert env.q_cmd[0] == pytest.approx(start[0] + 0.01) and env.g_cmd == 0.5
    o4 = arm.step(move(0, 0.0, grip=0.5)).obs
    assert env.q_cmd[0] == pytest.approx(start[0] + 0.02)
    assert o4.joint_cmd[0] == pytest.approx(start[0] + 0.02)


def test_observation_delay(env, kin):
    arm = ImperfectArm(env, profile(obs_delay_steps=2), kin)
    arm.reset(TASK, 0)
    true_pos = [env.data.qpos[env.qadr].copy()]
    seen = []
    for _ in range(5):
        seen.append(arm.step(move(0, 0.02)).obs)
        true_pos.append(env.data.qpos[env.qadr].copy())
    assert seen[-1].step == 5  # the step counter is current
    for k in (2, 3, 4):  # after step k+1 the reading is the state after step k-1
        assert np.allclose(seen[k].joint_pos, true_pos[k - 1])


def test_same_seed_same_episode(env, kin):
    arm = ImperfectArm(env, ActuatorProfile.load("guess_v0"), kin)
    hashes = []
    for _ in range(2):
        arm.reset(TASK, 2)
        for i in range(20):
            arm.step(move(i % 6, 0.01 if i % 4 < 2 else -0.01, grip=0.3))
        hashes.append(arm.state_hash())
    assert hashes[0] == hashes[1]
