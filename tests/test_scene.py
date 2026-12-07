"""Static scenes: file format, room-to-world transform, and the optional scene on the pawn env. No rendering."""

import json
import math

import numpy as np
import pytest

from parol6_manipulation.sim import chess, scene
from parol6_manipulation.sim.model import load_spec


def write_scene(tmp_path, geoms, floor_z=-0.7):
    (tmp_path / "scene.json").write_text(json.dumps({"floor_z": floor_z, "geoms": geoms}))
    return tmp_path


BOX = {"name": "block", "type": "box", "size": [0.1, 0.05, 0.02], "pos": [1.0, 3.0, 0.5], "yaw": 0.3}
POST = {"name": "post", "type": "cylinder", "size": [0.02, 0.1], "pos": [2.0, 2.0, 0.1], "collide": False}


def test_base_pose_transform():
    base = scene.BasePose(1.0, 2.0, 0.1, math.pi / 2)  # arm forward points along room +y
    assert np.allclose(base.to_world([1.0, 3.0, 0.1]), [1.0, 0.0, 0.0])
    assert np.allclose(base.to_world([0.0, 2.0, 0.6]), [0.0, 1.0, 0.5])
    assert np.allclose(scene.BasePose(0.2, 0.3).to_world([0.5, 0.3, -0.1]), [0.3, 0.0, -0.1])


def test_add_scene_places_geoms_in_world_frame(tmp_path):
    d = write_scene(tmp_path, [BOX, POST])
    base = scene.BasePose(1.0, 2.0, 0.1, math.pi / 2)
    spec = load_spec()
    info = scene.add_scene(spec, d, base)
    m = spec.compile()
    assert info["geoms"] == ["env_block", "env_post"]
    block, post = m.geom("env_block"), m.geom("env_post")
    assert np.allclose(block.pos, [1.0, 0.0, 0.4])
    yaw = 0.3 - math.pi / 2
    assert np.allclose(block.quat, [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
    assert np.allclose(block.size, BOX["size"])
    assert np.allclose(post.size[:2], POST["size"])
    assert block.contype[0] == 1 and post.contype[0] == 0 and post.conaffinity[0] == 0
    assert m.body(block.bodyid[0]).name == "world"
    assert np.isclose(m.geom("floor").pos[2], -0.8) and np.isclose(info["floor_z"], -0.8)


@pytest.mark.parametrize("bad", [
    {**BOX, "type": "sphere"},
    {**BOX, "size": [0.1, 0.05]},
    {**BOX, "size": [0.1, -0.05, 0.02]},
    {**BOX, "size": [100.0, 50.0, 2.0]},  # centimetres
    {**BOX, "pos": [1.0, float("nan"), 0.0]},
    {**BOX, "name": ""},
])
def test_bad_geoms_are_rejected(tmp_path, bad):
    with pytest.raises(scene.SceneError):
        scene.load_scene(write_scene(tmp_path, [bad]))


def test_duplicate_names_and_missing_file_are_rejected(tmp_path):
    with pytest.raises(scene.SceneError):
        scene.load_scene(write_scene(tmp_path, [BOX, BOX]))
    with pytest.raises(scene.SceneError):
        scene.load_scene(tmp_path / "nowhere")


def test_default_env_has_no_scene():
    m = chess.build_spec().compile()
    assert not [g for g in range(m.ngeom) if m.geom(g).name.startswith(scene.PREFIX)]
    assert np.allclose(m.geom("floor").pos, 0.0)
    assert np.allclose(m.body("pawn_1").pos, [-0.3, -0.05, chess.PAWN_HEIGHT / 2])


def test_env_with_scene(tmp_path):
    desk = {"name": "desk_top", "type": "box", "size": [0.5, 0.25, 0.01], "pos": [0.5, 0.25, -0.01]}
    env = chess.ChessEnv(scene=write_scene(tmp_path, [desk]), base_pose=scene.BasePose(0.15, 0.25))
    try:
        m = env.model
        assert np.allclose(m.geom("env_desk_top").pos, [0.35, 0.0, -0.01])
        assert np.isclose(m.geom("floor").pos[2], -0.7)
        env.reset(chess.load_tasks()[0], 0)
        goal = env.data.xpos[env.pawn_body[0]]
        assert abs(goal[2] - (chess.BOARD_THICKNESS + chess.PAWN_HEIGHT / 2)) < 1e-3  # still standing on the board
        spare = env.data.xpos[env.pawn_body[-1]]
        assert abs(spare[2] - (-0.7 + chess.PAWN_HEIGHT / 2)) < 2e-3  # waiting on the real floor
    finally:
        env.close()


def test_desk_v0_matches_room_file():
    sc = scene.load_scene("desk_v0")
    desk = json.loads(scene.ROOM_FILE.read_text())["desk"]
    top = next(g for g in sc.geoms if g.name == "desk_top")
    assert np.isclose(top.pos[2] + top.size[2], 0.0)
    assert np.allclose([2 * top.size[0], 2 * top.size[1]], [desk["width"], desk["depth"]])
    assert np.isclose(sc.floor_z, -desk["height"])


def test_floor_texture_changes_looks_only(tmp_path):
    from parol6_manipulation.scene.textures import wood_floor
    from parol6_manipulation.sim.check_model import write_png

    image = wood_floor(seed=0, pixels=96)
    assert image.dtype == np.uint8 and image.shape[2] == 3 and image.shape[0] == image.shape[1]
    assert np.array_equal(image, wood_floor(seed=0, pixels=96))  # same seed, same boards
    r, g, b = image.reshape(-1, 3).mean(axis=0)
    assert r > g > b and r < 130  # brown, and dark
    write_png(tmp_path / "boards.png", image)
    (tmp_path / "scene.json").write_text(json.dumps(
        {"floor_z": -0.7, "floor": {"texture": "boards.png", "tile": 1.44}, "geoms": [BOX]}))
    spec = load_spec()
    scene.add_scene(spec, tmp_path, scene.BasePose(0.0, 0.0))
    m = spec.compile()
    floor = m.geom("floor")
    assert m.material(floor.matid[0]).name == "env_floor" and floor.contype[0] == 1
    assert np.allclose(m.material("env_floor").texrepeat, 1 / 1.44)

    (tmp_path / "scene.json").write_text(json.dumps({"floor": {"texture": "missing.png"}, "geoms": [BOX]}))
    with pytest.raises(scene.SceneError):
        scene.load_scene(tmp_path)
