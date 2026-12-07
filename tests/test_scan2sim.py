"""Scan-to-scene on a synthetic room with known planes. No scan file, no rendering."""

import copy
import json
import math

import numpy as np
import pytest

trimesh = pytest.importorskip("trimesh")
pytest.importorskip("coacd")

from parol6_manipulation.scene import scan2sim  # noqa: E402
from parol6_manipulation.sim import scene  # noqa: E402
from parol6_manipulation.sim.model import load_spec  # noqa: E402

ROOM = {
    "desk": {"width": 1.0, "depth": 0.5, "height": 0.75, "top_thickness": 0.015},
    "wall": {"gap_behind_desk": 0.0},
    "base_pose": {"x": 0.15, "y": 0.25, "z": 0.0, "yaw": 0.0},
}
NEAR_BOX = np.array([0.05, 0.10, 0.04])  # 8 cm cube on the desk, behind the arm, 0.18 m from its base
FAR_BOX = np.array([0.90, 0.25, 0.04])  # 0.75 m away: outside the clutter radius


def patch(origin, u, v, step=0.05):
    """A flat rectangle from `origin` spanned by u and v, as a grid of triangles with normal u x v."""
    origin, u, v = (np.asarray(a, dtype=np.float64) for a in (origin, u, v))
    nu, nv = max(1, round(np.linalg.norm(u) / step)), max(1, round(np.linalg.norm(v) / step))
    s, t = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1), indexing="ij")
    verts = origin + s.reshape(-1, 1) * u + t.reshape(-1, 1) * v
    i, j = np.meshgrid(np.arange(nu), np.arange(nv), indexing="ij")
    a = (i * (nv + 1) + j).ravel()
    b, c, d = a + (nv + 1), a + (nv + 1) + 1, a + 1
    return verts, np.vstack([np.column_stack([a, b, c]), np.column_stack([a, c, d])])


def synthetic_room(seed=0, y_up=True, scale=1.0):
    """Floor, desk top, wall behind, a cabinet top at desk height 11 cm to the left, two boxes on the desk.
    Built in the room frame, then noised, turned 37 degrees, moved, tilted and (optionally) made y-up."""
    parts = [
        patch([-1.0, -1.5, -0.75], [3, 0, 0], [0, 2, 0], 0.1),  # floor
        patch([0, 0, 0], [1.0, 0, 0], [0, 0.5, 0]),  # desk top
        patch([-1.0, 0.5, -0.75], [3, 0, 0], [0, 0, 2.0], 0.1),  # wall, facing -y
        patch([-0.41, -0.5, 0], [0.3, 0, 0], [0, 1.0, 0]),  # cabinet top at desk height
    ]
    for centre in (NEAR_BOX, FAR_BOX):
        box = trimesh.creation.box(extents=[0.08, 0.08, 0.08]).subdivide().subdivide()
        parts.append((np.asarray(box.vertices) + centre, np.asarray(box.faces)))
    verts, faces, offset = [], [], 0
    for pv, pf in parts:
        verts.append(pv)
        faces.append(pf + offset)
        offset += len(pv)
    v, f = np.vstack(verts), np.vstack(faces)
    v = v + np.random.default_rng(seed).normal(0, 0.001, v.shape)
    yaw, tilt = math.radians(37), math.radians(0.4)
    Rz = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, math.cos(tilt), -math.sin(tilt)], [0, math.sin(tilt), math.cos(tilt)]])
    v = v @ Rz.T @ Rx.T + [2.0, 1.0, 0.3]
    if y_up:
        v = np.column_stack([v[:, 0], v[:, 2], -v[:, 1]])
    return v * scale, f


@pytest.fixture(scope="module")
def converted(tmp_path_factory):
    d = tmp_path_factory.mktemp("scan")
    v, f = synthetic_room()
    trimesh.Trimesh(v, f, process=False).export(str(d / "room.ply"))
    fit = scan2sim.convert(d / "room.ply", d / "scene", room=ROOM, log=lambda *_: None)
    return d / "scene", fit


def test_recovers_the_known_planes(converted):
    _, fit = converted
    assert fit.up_axis == "y"
    assert abs(fit.desk_height - 0.75) < 0.005
    assert abs(fit.desk_width - 1.0) < 0.015 and abs(fit.desk_depth - 0.5) < 0.015
    assert abs(fit.wall_yaw_deg) < 1.0 and abs(fit.wall_gap) < 0.01
    assert scan2sim.compare_with_tape(fit, ROOM) == []


def test_scene_has_the_desk_the_wall_and_only_nearby_clutter(converted):
    out, fit = converted
    sc = scene.load_scene(out)
    assert sc.source == "scan" and abs(sc.floor_z + 0.75) < 0.005
    top = next(g for g in sc.geoms if g.name == "desk_top")
    assert np.allclose(top.pos[:2], [0.5, 0.25], atol=0.01) and abs(top.pos[2] + top.size[2]) < 1e-9
    wall = next(g for g in sc.geoms if g.name.startswith("wall_"))
    assert abs(wall.pos[1] - 0.51) < 0.01 and abs(math.sin(wall.yaw)) < 0.02
    hulls = [g for g in sc.geoms if g.name.startswith("hull_")]
    assert 1 <= len(hulls) and fit.collision_geoms < scan2sim.MAX_COLLISION_GEOMS
    verts = np.vstack([np.asarray(trimesh.load(str(out / g.file), process=False).vertices) for g in hulls])
    on_near = np.all(np.abs(verts - NEAR_BOX) < 0.04 + 0.03, axis=1)
    assert on_near.sum() >= 8  # the near box is there, where it should be in the room frame
    assert not np.any(np.all(np.abs(verts - FAR_BOX) < 0.08, axis=1))  # the far one was dropped
    visual = next(g for g in sc.geoms if g.name == "scan_visual")
    assert not visual.collide and all(not g.visible for g in sc.geoms if g is not visual)


def test_scene_compiles_next_to_the_arm(converted):
    out, _ = converted
    spec = load_spec()
    info = scene.add_scene(spec, out, scene.BasePose(0.15, 0.25))
    m = spec.compile()
    assert m.geom("env_scan_visual").contype[0] == 0
    assert m.geom("env_desk_top").group[0] == scene.HIDDEN_GROUP
    assert all(m.geom(n).id >= 0 for n in info["geoms"])


def test_z_up_scan_gives_the_same_desk(tmp_path):
    v, f = synthetic_room(y_up=False)
    trimesh.Trimesh(v, f, process=False).export(str(tmp_path / "room.ply"))
    fit = scan2sim.convert(tmp_path / "room.ply", tmp_path / "scene", room=ROOM, log=lambda *_: None)
    assert fit.up_axis == "z" and abs(fit.desk_height - 0.75) < 0.005 and abs(fit.wall_yaw_deg) < 1.0


def test_rejects_a_scan_that_is_not_in_metres(tmp_path):
    v, f = synthetic_room(scale=1000.0)  # millimetres
    trimesh.Trimesh(v, f, process=False).export(str(tmp_path / "room.ply"))
    with pytest.raises(scan2sim.ScanError, match="metres"):
        scan2sim.convert(tmp_path / "room.ply", tmp_path / "scene", room=ROOM)


def test_tape_comparison_flags_a_wrong_height():
    fit = scan2sim.Fit(1.0, 0.5, 0.765, 0.3, 0.0, "y", 1, 2, 4, 1000)
    assert any("desk height" in p for p in scan2sim.compare_with_tape(fit, ROOM))
    crooked = copy.copy(fit)
    crooked.desk_height, crooked.wall_yaw_deg = 0.752, 3.0
    assert any("desk edge" in p for p in scan2sim.compare_with_tape(crooked, ROOM))
