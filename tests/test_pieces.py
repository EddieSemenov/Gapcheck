"""Piece shapes (sim/pieces.py): the profile, the mesh, the printable STL and the env that uses them."""

from pathlib import Path

import numpy as np
import pytest
import trimesh

from vaucanson.sim import chess
from vaucanson.sim.env import Task
from vaucanson.sim.pieces import PAWN, PLA_DENSITY, write_stl

REPO = Path(__file__).resolve().parents[1]


def test_pawn_fits_where_the_cylinder_did():
    assert PAWN.height == pytest.approx(chess.PAWN_HEIGHT) and PAWN.base_radius == pytest.approx(chess.PAWN_RADIUS)
    assert max(PAWN.radius_at(z) for z in np.linspace(0, PAWN.height, 400)) <= chess.PAWN_RADIUS + 1e-9
    # Collar and head are the same width, so parallel jaws meet the pawn at two heights.
    assert PAWN.radius_at(0.026) == pytest.approx(PAWN.grip_radius) == pytest.approx(PAWN.head_radius)
    # Nothing thinner than 3.4 mm in radius: thinner would snap when printed.
    assert min(PAWN.radius_at(z) for z in np.linspace(0, PAWN.head_centre, 400)) >= 0.0034 - 1e-9


def test_mesh_is_closed_and_matches_the_collision_stack():
    verts, faces = PAWN.mesh()
    mesh = trimesh.Trimesh(verts, faces, process=False)
    assert mesh.is_watertight and mesh.is_winding_consistent and mesh.volume > 0
    assert mesh.volume == pytest.approx(PAWN.volume())
    assert np.allclose(mesh.bounds, [[-0.007, -0.007, 0.0], [0.007, 0.007, 0.04]], atol=1e-6)
    stack = sum(np.pi * r * r * 2 * half for _, half, r in PAWN.slices())
    assert all(half <= 0.001 + 1e-9 for _, half, _ in PAWN.slices())
    assert 0.9 * mesh.volume < stack + 4 / 3 * np.pi * PAWN.head_radius ** 3 < 1.15 * mesh.volume


def test_committed_stl_is_the_generated_one(tmp_path):
    fresh = tmp_path / "pawn.stl"
    write_stl(PAWN, fresh)
    assert fresh.read_bytes() == (REPO / "assets" / "tasks" / "pawn.stl").read_bytes()
    printed = trimesh.load(fresh)
    assert printed.is_watertight and np.allclose(printed.bounds[:, 2], [0.0, 40.0], atol=1e-4)  # mm, on its base


@pytest.mark.parametrize("piece", ["pawn", "cylinder"])
def test_env_with_each_piece(piece):
    env = chess.ChessEnv(piece=piece)
    try:
        m = env.model
        env.reset(Task("pawn_move_clutter", distractors=3, min_clear_squares=2), 1)
        for _ in range(40):
            env.step(chess.Action(np.zeros(6), 0.0))
        info = env.evaluate()
        assert info["upright"] and info["resting"] and not info["finger_contact"]
        z = env.data.xpos[env.pawn_body[0]][2]
        assert z == pytest.approx(chess.BOARD_THICKNESS + chess.PAWN_HEIGHT / 2, abs=1e-3)  # standing, not sunk
        mass = m.body_mass[env.pawn_body[0]]
        if piece == "cylinder":
            assert len(env.pawn_geoms[0]) == 1 and mass == pytest.approx(chess.PAWN_MASS)
        else:
            assert len(env.pawn_geoms[0]) > 10
            assert 0.9 * PLA_DENSITY * PAWN.volume() < mass < 1.15 * PLA_DENSITY * PAWN.volume()
            assert m.body_ipos[env.pawn_body[0]][2] < 0  # heavy base: centre of mass below mid-height
    finally:
        env.close()


def test_unknown_piece():
    with pytest.raises(ValueError, match="unknown piece"):
        chess.build_spec(piece="queen")
