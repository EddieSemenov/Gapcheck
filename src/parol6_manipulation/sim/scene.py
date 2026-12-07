"""Static surroundings (desk, walls, clutter) added to the robot scene.

A scene is a directory with a scene.json: boxes and cylinders in a room frame (see configs/room.json for the
frame and assets/scenes/desk_v0/scene.json for the format). add_scene() transforms them into the world frame
(origin at the arm base) and adds them to an MjSpec as static geoms named env_<name>. The vendored model is not
touched.

Metres and radians. Sizes follow MuJoCo: box = half-extents, cylinder = [radius, half-height]. A mesh geom
names an STL or OBJ file in the scene directory, already in room-frame coordinates; MuJoCo collides with its
convex hull, so collision meshes should be convex pieces (scene/scan2sim.py writes them that way).

A top-level "floor": {"texture": "<file>.png", "tile": <metres one copy covers>} gives the floor that look.

An entry {"type": "asset", "asset": "<library>/<id>", "name", "pos", "yaw"} places a converted library object
(assets/library/<library>/<id>/, written by scene/library.py). pos is the point on the surface it stands on,
under the middle of its footprint. It expands into that object's visual meshes and hidden collision hulls,
named <name>_<part>.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from parol6_manipulation.sim.model import REPO

SCENES = REPO / "assets" / "scenes"
LIBRARY = REPO / "assets" / "library"  # converted objects from asset libraries (see scene/library.py)
ROOM_FILE = REPO / "configs" / "room.json"
PREFIX = "env_"
FLOOR_GEOM = "floor"
MAX_EXTENT = 20.0  # m; anything larger is taken to be a unit mistake (millimetres or centimetres)

_TYPES = {"box": (mujoco.mjtGeom.mjGEOM_BOX, 3), "cylinder": (mujoco.mjtGeom.mjGEOM_CYLINDER, 2),
          "mesh": (mujoco.mjtGeom.mjGEOM_MESH, 0)}
HIDDEN_GROUP = 3  # geom group the renderer does not draw by default (the arm's collision geoms use it too)


class SceneError(ValueError):
    pass


@dataclass(frozen=True)
class BasePose:
    """The arm base frame in the room frame."""
    x: float
    y: float
    z: float = 0.0
    yaw: float = 0.0

    def to_world(self, p_room) -> np.ndarray:
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        dx, dy, dz = np.asarray(p_room, dtype=np.float64) - [self.x, self.y, self.z]
        return np.array([c * dx + s * dy, -s * dx + c * dy, dz])


@dataclass(frozen=True)
class SceneGeom:
    name: str
    type: str
    size: tuple[float, ...]
    pos: tuple[float, float, float]
    yaw: float = 0.0
    rgba: tuple[float, float, float, float] = (0.6, 0.6, 0.6, 1.0)
    collide: bool = True
    visible: bool = True
    file: str | None = None  # mesh geoms only: absolute path of the mesh file


@dataclass(frozen=True)
class Scene:
    geoms: tuple[SceneGeom, ...]
    floor_z: float | None  # room-frame height of the real floor; None leaves the model's floor where it is
    source: str = "tape"  # "tape": measured by hand; "scan": written by scene/scan2sim.py
    floor_texture: str | None = None  # absolute path of a PNG for the floor; None keeps the model's floor look
    floor_tile: float = 1.0  # metres of floor one copy of the texture covers
    path: Path | None = None  # the scene directory


def scene_dir(scene: str | Path) -> Path:
    """A scene name (a directory under assets/scenes/) or a path to a scene directory."""
    p = Path(scene)
    return p if p.is_dir() else SCENES / str(scene)


def load_base_pose(room_file: Path = ROOM_FILE) -> BasePose:
    b = json.loads(Path(room_file).read_text())["base_pose"]
    return BasePose(float(b["x"]), float(b["y"]), float(b.get("z", 0.0)), float(b.get("yaw", 0.0)))


def _numbers(g: dict, key: str, n: int, where: str) -> tuple[float, ...]:
    v = g.get(key)
    if not isinstance(v, list) or len(v) != n or not all(isinstance(x, (int, float)) for x in v):
        raise SceneError(f"{where}: {key!r} must be a list of {n} numbers, got {v!r}")
    if not all(math.isfinite(x) for x in v):
        raise SceneError(f"{where}: {key!r} has a non-finite value")
    return tuple(float(x) for x in v)


def _asset_geoms(g: dict, name: str, where: str) -> list[SceneGeom]:
    """The mesh geoms a library object expands into, all sharing the entry's pos and yaw."""
    ref = g.get("asset")
    if not isinstance(ref, str) or ".." in Path(ref).parts or Path(ref).is_absolute():
        raise SceneError(f"{where}: 'asset' must be '<library>/<id>', got {ref!r}")
    folder = LIBRARY / ref
    if not (folder / "asset.json").is_file():
        raise SceneError(f"{where}: no converted asset at {folder}; run parol6_manipulation.scene.library first")
    pos = _numbers(g, "pos", 3, where)
    if max(abs(p) for p in pos) > MAX_EXTENT:
        raise SceneError(f"{where}: position exceeds {MAX_EXTENT} m; is the scene in metres?")
    out = []
    for part in json.loads((folder / "asset.json").read_text())["parts"]:
        file = folder / part["file"]
        if not file.is_file():
            raise SceneError(f"{where}: {file} is missing")
        out.append(SceneGeom(f"{name}_{file.stem}", "mesh", (), pos, float(g.get("yaw", 0.0)),
                             tuple(part.get("rgba", SceneGeom.rgba)), bool(part.get("collide", True)),
                             bool(part.get("visible", True)), str(file.resolve())))
    return out


def load_scene(scene: str | Path) -> Scene:
    path = scene_dir(scene) / "scene.json"
    if not path.is_file():
        raise SceneError(f"no scene file at {path}")
    raw = json.loads(path.read_text())
    geoms, seen = [], set()
    for i, g in enumerate(raw.get("geoms", [])):
        name = g.get("name")
        where = f"{path.name} geom {i} ({name!r})"
        if not isinstance(name, str) or not name or name in seen:
            raise SceneError(f"{where}: needs a unique, non-empty name")
        seen.add(name)
        if g.get("type") == "asset":
            geoms.extend(_asset_geoms(g, name, where))
            continue
        if g.get("type") not in _TYPES:
            raise SceneError(f"{where}: type must be one of {sorted(_TYPES)}, got {g.get('type')!r}")
        file = None
        if g["type"] == "mesh":
            file = g.get("file")
            if not isinstance(file, str) or not (path.parent / file).is_file():
                raise SceneError(f"{where}: mesh file {file!r} not found in {path.parent}")
            file = str((path.parent / file).resolve())
            size = ()
            pos = _numbers(g, "pos", 3, where) if "pos" in g else (0.0, 0.0, 0.0)
        else:
            size = _numbers(g, "size", _TYPES[g["type"]][1], where)
            pos = _numbers(g, "pos", 3, where)
            if min(size) <= 0:
                raise SceneError(f"{where}: sizes must be positive, got {size}")
        if max(*size, *(abs(p) for p in pos)) > MAX_EXTENT:
            raise SceneError(f"{where}: a size or position exceeds {MAX_EXTENT} m; is the scene in metres?")
        rgba = _numbers(g, "rgba", 4, where) if "rgba" in g else SceneGeom.rgba
        geoms.append(SceneGeom(name, g["type"], size, pos, float(g.get("yaw", 0.0)), rgba,
                               bool(g.get("collide", True)), bool(g.get("visible", True)), file))
    if not geoms:
        raise SceneError(f"{path}: no geoms")
    floor_z = raw.get("floor_z")
    floor = raw.get("floor") or {}
    texture = None
    if "texture" in floor:
        texture = path.parent / str(floor["texture"])
        if not texture.is_file() or texture.suffix.lower() != ".png":
            raise SceneError(f"{path}: floor texture {floor['texture']!r} must be a PNG in the scene directory")
        texture = str(texture.resolve())
    tile = float(floor.get("tile", 1.0))
    if not 0.01 <= tile <= MAX_EXTENT:
        raise SceneError(f"{path}: floor tile {tile} m is not plausible")
    return Scene(tuple(geoms), None if floor_z is None else float(floor_z), str(raw.get("source", "tape")),
                 floor_texture=texture, floor_tile=tile, path=path.parent)


def add_scene(spec: mujoco.MjSpec, scene: str | Path, base_pose: BasePose | None = None) -> dict:
    """Add the scene's geoms to the spec's world body as static env_* geoms, in the world frame.

    base_pose defaults to the one in configs/room.json. If the scene gives floor_z, the model's floor plane is
    moved down to it, so the desk top (not an infinite plane) is what things rest on.
    Returns {"geoms": [names added], "floor_z": world z of the floor, or None if it was not moved}.
    """
    sc = load_scene(scene)
    base = base_pose if base_pose is not None else load_base_pose()
    names = []
    for g in sc.geoms:
        yaw = g.yaw - base.yaw
        on = 1 if g.collide else 0
        common = dict(name=PREFIX + g.name, type=_TYPES[g.type][0], pos=base.to_world(g.pos),
                      quat=[math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)], rgba=list(g.rgba), contype=on,
                      conaffinity=on, group=0 if g.visible else HIDDEN_GROUP)
        if g.type == "mesh":
            mesh = spec.add_mesh(name=PREFIX + g.name, file=g.file)
            if not g.collide:  # an open scan surface has no volume to take inertia from
                mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
            spec.worldbody.add_geom(meshname=PREFIX + g.name, **common)
        else:
            spec.worldbody.add_geom(size=[*g.size, 0.0, 0.0][:3], **common)
        names.append(PREFIX + g.name)
    floor_z = None
    if sc.floor_z is not None:
        floor_z = sc.floor_z - base.z
        spec.geom(FLOOR_GEOM).pos = [0.0, 0.0, floor_z]
    if sc.floor_texture is not None:  # looks only: a matt, textured floor in place of the model's checker
        spec.add_texture(name=PREFIX + "floor", type=mujoco.mjtTexture.mjTEXTURE_2D, file=sc.floor_texture)
        mat = spec.add_material(name=PREFIX + "floor", texuniform=True, texrepeat=[1 / sc.floor_tile] * 2)
        textures = [""] * len(mat.textures)
        textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = PREFIX + "floor"
        mat.textures = textures
        floor = spec.geom(FLOOR_GEOM)
        floor.material = PREFIX + "floor"
        floor.quat = [math.cos(-base.yaw / 2), 0.0, 0.0, math.sin(-base.yaw / 2)]  # boards follow the room
    return {"geoms": names, "floor_z": floor_z}
