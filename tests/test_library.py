"""Library objects: USD to a converted package, and a scene that places one. No network, no rendering."""

import json

import numpy as np
import pytest

pxr = pytest.importorskip("pxr")
trimesh = pytest.importorskip("trimesh")
pytest.importorskip("coacd")

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade  # noqa: E402

from parol6_manipulation.scene import library  # noqa: E402
from parol6_manipulation.sim import scene  # noqa: E402
from parol6_manipulation.sim.model import load_spec  # noqa: E402

RED = (0.8, 0.1, 0.1)


def box_mesh(stage, path, size, centre):
    """A box as a quad mesh, given in the stage's units."""
    sx, sy, sz = (s / 2 for s in size)
    pts = [Gf.Vec3f(centre[0] + x * sx, centre[1] + y * sy, centre[2] + z * sz)
           for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    quads = [0, 1, 3, 2, 4, 6, 7, 5, 0, 4, 5, 1, 2, 3, 7, 6, 0, 2, 6, 4, 1, 5, 7, 3]
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(pts)
    mesh.CreateFaceVertexCountsAttr([4] * 6)
    mesh.CreateFaceVertexIndicesAttr(quads)
    return mesh


def write_usd(path, *, y_up=False, units=1.0):
    """A 0.2 x 0.1 x 0.3 m red block (z is the 0.3 m side) standing off-centre, with a hidden collision copy.
    Authored in the stage's own units and up axis."""
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y if y_up else UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, units)
    root = UsdGeom.Xform.Define(stage, "/thing")
    stage.SetDefaultPrim(root.GetPrim())
    material = UsdShade.Material.Define(stage, "/thing/Looks/red")
    shader = UsdShade.Shader.Define(stage, "/thing/Looks/red/shader")
    shader.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*RED))
    size, centre = np.array([0.2, 0.1, 0.3]) / units, np.array([1.0, 2.0, 0.65]) / units
    if y_up:  # z-up (x, y, z) is y-up (x, z, -y)
        size, centre = size[[0, 2, 1]], np.array([centre[0], centre[2], -centre[1]])
    link = UsdGeom.Xform.Define(stage, "/thing/link")
    link.AddTranslateOp().Set(Gf.Vec3d(*(np.array([0.0, 0.0, 0.0]))))
    visual = box_mesh(stage, "/thing/link/visual", size, centre)
    UsdShade.MaterialBindingAPI.Apply(visual.GetPrim()).Bind(material)
    collider = box_mesh(stage, "/thing/link/collision", size, centre)
    collider.CreatePurposeAttr(UsdGeom.Tokens.guide)
    UsdPhysics.CollisionAPI.Apply(collider.GetPrim())
    stage.GetRootLayer().Save()
    return path


@pytest.fixture()
def converted(tmp_path):
    out = tmp_path / "library" / "test" / "block"
    info = library.convert(write_usd(tmp_path / "block.usd"), out, asset="test/block",
                           meta={"licence": "CC-BY-4.0", "credit": "nobody"})
    return tmp_path / "library", out, info


def test_convert_recentres_colours_and_decomposes(converted):
    _, out, info = converted
    assert np.allclose(info["extents"], [0.2, 0.1, 0.3], atol=1e-4)
    assert info["collision_from"] == "package collision meshes" and info["credit"] == "nobody"
    visuals = [p for p in info["parts"] if not p["collide"]]
    hulls = [p for p in info["parts"] if p["collide"]]
    assert len(visuals) == 1 and np.allclose(visuals[0]["rgba"], [*RED, 1.0], atol=1e-3)
    assert hulls and all(not p["visible"] for p in hulls)
    v = np.asarray(trimesh.load(str(out / visuals[0]["file"]), process=False).vertices)
    assert np.allclose(v.min(axis=0), [-0.1, -0.05, 0.0], atol=1e-4)  # origin under the footprint, on z = 0
    assert np.allclose(v.max(axis=0), [0.1, 0.05, 0.3], atol=1e-4)
    hv = np.vstack([np.asarray(trimesh.load(str(out / p["file"]), process=False).vertices) for p in hulls])
    assert np.allclose(hv.min(axis=0), [-0.1, -0.05, 0.0], atol=0.01) and np.allclose(hv.max(axis=0), [0.1, 0.05, 0.3], atol=0.01)


@pytest.mark.parametrize("y_up,units", [(True, 1.0), (False, 0.01), (True, 0.01)])
def test_convert_handles_up_axis_and_units(tmp_path, y_up, units):
    info = library.convert(write_usd(tmp_path / "block.usd", y_up=y_up, units=units), tmp_path / "out",
                           asset="test/block", meta={})
    assert np.allclose(info["extents"], [0.2, 0.1, 0.3], atol=1e-4)


def test_scene_places_a_library_object(converted, tmp_path, monkeypatch):
    lib, _, info = converted
    monkeypatch.setattr(scene, "LIBRARY", lib)
    d = tmp_path / "scene"
    d.mkdir()
    (d / "scene.json").write_text(json.dumps({"geoms": [
        {"name": "desk_top", "type": "box", "size": [0.5, 0.25, 0.01], "pos": [0.5, 0.25, -0.01]},
        {"name": "block", "type": "asset", "asset": "test/block", "pos": [0.8, 0.3, 0.0], "yaw": 0.5}]}))
    sc = scene.load_scene(d)
    parts = [g for g in sc.geoms if g.name.startswith("block_")]
    assert len(parts) == len(info["parts"]) and all(g.type == "mesh" and g.pos == (0.8, 0.3, 0.0) for g in parts)
    spec = load_spec()
    scene.add_scene(spec, d, scene.BasePose(0.15, 0.25))
    m = spec.compile()
    vis = m.geom("env_block_visual_0")
    assert vis.contype[0] == 0 and np.allclose(vis.rgba, [*RED, 1.0], atol=1e-3)
    hull = m.geom("env_block_hull_000")
    assert hull.contype[0] == 1 and hull.group[0] == scene.HIDDEN_GROUP
    # MuJoCo re-centres meshes; the hull's centre must still be where the block stands (0.15 m above pos)
    assert np.allclose(hull.pos, [0.65, 0.05, 0.15], atol=0.02)


def test_scene_rejects_unknown_or_escaping_assets(tmp_path, monkeypatch):
    monkeypatch.setattr(scene, "LIBRARY", tmp_path / "library")
    d = tmp_path / "scene"
    d.mkdir()
    for ref in ("test/missing", "../outside", 7):
        (d / "scene.json").write_text(json.dumps({"geoms": [
            {"name": "x", "type": "asset", "asset": ref, "pos": [0, 0, 0]}]}))
        with pytest.raises(scene.SceneError):
            scene.load_scene(d)


def test_convert_gltf_scales_recolours_and_stands_upright(tmp_path):
    """A y-up GLB of a 0.2 x 0.6 x 0.1 block (0.6 is up), scaled to 0.3 m tall with a colour given by name."""
    block = trimesh.creation.box(extents=[0.2, 0.6, 0.1])
    block.apply_translation([3.0, 1.0, -2.0])
    block.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(name="thing_leaves"))
    trimesh.Scene(block).export(str(tmp_path / "block.glb"))
    info = library.convert(tmp_path / "block.glb", tmp_path / "out", asset="test/block", meta={}, height=0.3,
                           colours={"leaves": (0.1, 0.5, 0.1, 1.0)})
    assert np.allclose(info["extents"], [0.1, 0.05, 0.3], atol=1e-4) and np.isclose(info["scale"], 0.5)
    visual = next(p for p in info["parts"] if not p["collide"])
    assert np.allclose(visual["rgba"], [0.1, 0.5, 0.1, 1.0])
    v = np.asarray(trimesh.load(str(tmp_path / "out" / visual["file"]), process=False).vertices)
    assert np.allclose(v.min(axis=0), [-0.05, -0.025, 0.0], atol=1e-4)
    assert any(p["collide"] for p in info["parts"])


def test_build_refuses_ids_that_are_not_listed():
    with pytest.raises(library.LibraryError, match="not listed"):
        library.build("polyhaven", "some_other_model")


def test_fetch_refuses_odd_ids():
    with pytest.raises(library.LibraryError):
        library.fetch_projectsim("../etc")


def test_desk_v0_library_objects_are_in_the_repo():
    sc = scene.load_scene("desk_v0")
    for name in ("lamp", "plant", "rocket", "mug"):
        assert any(g.name.startswith(f"{name}_hull_") for g in sc.geoms)
