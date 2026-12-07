"""Cartesian keep-out: the checker, the safety filter's braking rule and the planner's detour. No stepping."""

import json

import numpy as np
import pytest

from parol6_manipulation.control.keepout import Keepout
from parol6_manipulation.control.safety import Limits, SafetyFilter, keepout_from_config
from parol6_manipulation.policy.scripted import Z_HOVER, PlanFailure, ScriptedPolicy
from parol6_manipulation.sim.chess import READY_Q
from parol6_manipulation.sim.scene import BasePose

DT = 0.05
WORLD = BasePose(0.0, 0.0)  # room frame = world frame
GRIP = 0.9  # jaws nearly closed, as when carrying a pawn
DESK = {"name": "desk_top", "type": "box", "size": [0.5, 0.3, 0.01], "pos": [0.3, 0.0, -0.01]}


def write_scene(tmp_path, geoms):
    (tmp_path / "scene.json").write_text(json.dumps({"floor_z": -0.7, "geoms": geoms}))
    return tmp_path


@pytest.fixture(scope="module")
def desk_keepout():
    return Keepout.from_config(force=True)  # the settings in configs/parol6_limits.json, on desk_v0


def test_off_by_default():
    assert keepout_from_config() is None
    assert SafetyFilter(dt=DT).keepout is None
    p = ScriptedPolicy()
    p.load()
    assert p.keepout is None


def test_breach_reasons(tmp_path):
    post = {"name": "post", "type": "box", "size": [0.05, 0.05, 0.2], "pos": [0.335, 0.0, 0.2]}  # at the home TCP
    k = Keepout(write_scene(tmp_path, [DESK, post]), WORLD, min_distance=0.02,
                min_distance_by_geom={"desk_top": 0.005},
                workspace={"over": "desk_top", "z_min": 0.01, "z_max": 0.4})
    assert "env_post" in k.breach(np.zeros(6))
    assert k.clearance(np.zeros(6))[0] < 0
    turned = np.array([1.2, 0.0, 0.0, 0.0, 0.0, 0.0])  # swung away from the post, but past the desk's side edge
    assert k.breach(turned) == "workspace: TCP is not over the desk"
    free = Keepout(write_scene(tmp_path, [DESK]), WORLD, min_distance_by_geom={"desk_top": 0.005},
                   workspace={"over": "desk_top", "z_min": 0.01, "z_max": 0.4})
    assert free.clear(READY_Q) and free.clearance(READY_Q)[0] > 0
    with pytest.raises(ValueError):
        Keepout(tmp_path, WORLD, min_distance_by_geom={"nothing": 0.1})


def test_margin_is_a_distance(tmp_path):
    """A wall 30 mm beyond the open fingertips at home: a breach at 40 mm minimum distance, clear at 20 mm."""
    k0 = Keepout(write_scene(tmp_path, [DESK]), WORLD)
    k0._set(np.zeros(6))
    tip_x = k0.data.site_xpos[k0.site][0] + 0.011  # fingertips are 11 mm beyond the TCP
    wall = {"name": "wall", "type": "box", "size": [0.01, 0.3, 0.3], "pos": [tip_x + 0.03 + 0.01, 0.0, 0.3]}
    scene = write_scene(tmp_path, [DESK, wall])
    near, far = Keepout(scene, WORLD, min_distance=0.04), Keepout(scene, WORLD, min_distance=0.02)
    gap = far.clearance(np.zeros(6))[0] + 0.02
    assert 0.02 < gap < 0.04
    assert not near.clear(np.zeros(6)) and far.clear(np.zeros(6))


def test_filter_never_commands_a_breach(desk_keepout):
    """Random wild targets: every command is clear, the joint limits still hold, and the test is not vacuous."""
    lim = Limits.parol6()
    start = np.append(READY_Q, 0.0)
    guarded, plain = SafetyFilter(dt=DT, keepout=desk_keepout), SafetyFilter(dt=DT, keepout=None)
    guarded.reset(start)
    plain.reset(start)
    rng = np.random.default_rng(0)
    prev, prev_v, plain_breaches, worst = start, np.zeros(7), 0, np.inf
    for i in range(1500):
        if i % 40 == 0:
            target = rng.uniform(lim.pos_min, lim.pos_max)
        cmd, _ = guarded(target)
        assert desk_keepout.clear(cmd), f"step {i}: {desk_keepout.breach(cmd)}"
        v = (cmd - prev) / DT
        assert (np.abs(v) <= lim.vel_max + 1e-9).all()
        assert (np.abs(v - prev_v) / DT <= lim.acc_max + 1e-6).all()
        prev, prev_v = cmd, v
        if i % 10 == 0:
            worst = min(worst, desk_keepout.clearance(cmd)[0])
        plain_breaches += not desk_keepout.clear(plain(target)[0])
    assert worst > -1e-6
    assert guarded.keepout_stops > 0 and plain_breaches > 0


def test_filter_leaves_a_clear_move_alone(desk_keepout):
    f = SafetyFilter(dt=DT, keepout=desk_keepout)
    f.reset(np.append(READY_Q, 0.0))
    target = np.append(READY_Q, 0.0) + 1e-4
    cmd, modified = f(target)
    assert not modified and f.keepout_stops == 0


def _policy(keepout):
    p = ScriptedPolicy(keepout=keepout)
    p.load()
    p.reset(0)
    return p


def test_planner_detours_over_an_obstacle(tmp_path):
    post = {"name": "post", "type": "box", "size": [0.01, 0.01, 0.06], "pos": [0.21, 0.0, 0.06]}
    k = Keepout(write_scene(tmp_path, [DESK, post]), WORLD, min_distance_by_geom={"desk_top": 0.005})
    p = _policy(k)
    a = p._above(READY_Q, np.array([0.21, -0.084]), Z_HOVER)
    b = p._above(READY_Q, np.array([0.21, 0.084]), Z_HOVER)
    assert k.clear(np.append(a, GRIP)) and k.clear(np.append(b, GRIP))
    assert p._breach(_policy(None)._joint(a, b, GRIP)) is not None  # the direct move hits the post
    seg = p._joint(a, b, GRIP)
    assert p._breach(seg) is None and p.report()["detours"] == 1
    assert np.allclose(seg[-1][0], b)
    assert max(p.kin.tcp(q)[0][2] for q, _ in seg) > Z_HOVER + 0.05


def test_planner_gives_up_when_nothing_is_clear(tmp_path):
    slab = {"name": "slab", "type": "box", "size": [0.01, 0.01, 0.09], "pos": [0.21, 0.0, 0.09]}
    k = Keepout(write_scene(tmp_path, [DESK, slab]), WORLD, min_distance_by_geom={"desk_top": 0.005})
    p = _policy(k)
    a = p._above(READY_Q, np.array([0.21, -0.12]), Z_HOVER)
    b = p._above(READY_Q, np.array([0.21, 0.12]), Z_HOVER)
    assert k.clear(np.append(a, GRIP)) and k.clear(np.append(b, GRIP))
    with pytest.raises(PlanFailure, match="no transit path"):
        p._joint(a, b, GRIP)
