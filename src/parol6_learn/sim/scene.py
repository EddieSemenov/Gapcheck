"""Static surroundings (desk, walls, clutter) added to the robot scene.

A scene is a directory with a scene.json: boxes and cylinders in a room frame (see configs/room.json for the
frame and assets/scenes/desk_v0/scene.json for the format). add_scene() transforms them into the world frame
(origin at the arm base) and adds them to an MjSpec as static geoms named env_<name>. The vendored model is not
touched.

Metres and radians. Sizes follow MuJoCo: box = half-extents, cylinder = [radius, half-height].
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from parol6_learn.sim.model import REPO

SCENES = REPO / "assets" / "scenes"
ROOM_FILE = REPO / "configs" / "room.json"
PREFIX = "env_"
FLOOR_GEOM = "floor"
MAX_EXTENT = 20.0  # m; anything larger is taken to be a unit mistake (millimetres or centimetres)

_TYPES = {"box": (mujoco.mjtGeom.mjGEOM_BOX, 3), "cylinder": (mujoco.mjtGeom.mjGEOM_CYLINDER, 2)}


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


@dataclass(frozen=True)
class Scene:
    geoms: tuple[SceneGeom, ...]
    floor_z: float | None  # room-frame height of the real floor; None leaves the model's floor where it is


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
        if g.get("type") not in _TYPES:
            raise SceneError(f"{where}: type must be one of {sorted(_TYPES)}, got {g.get('type')!r}")
        size = _numbers(g, "size", _TYPES[g["type"]][1], where)
        pos = _numbers(g, "pos", 3, where)
        if min(size) <= 0:
            raise SceneError(f"{where}: sizes must be positive, got {size}")
        if max(*size, *(abs(p) for p in pos)) > MAX_EXTENT:
            raise SceneError(f"{where}: a size or position exceeds {MAX_EXTENT} m; is the scene in metres?")
        rgba = _numbers(g, "rgba", 4, where) if "rgba" in g else SceneGeom.rgba
        geoms.append(SceneGeom(name, g["type"], size, pos, float(g.get("yaw", 0.0)), rgba,
                               bool(g.get("collide", True))))
    if not geoms:
        raise SceneError(f"{path}: no geoms")
    floor_z = raw.get("floor_z")
    return Scene(tuple(geoms), None if floor_z is None else float(floor_z))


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
        spec.worldbody.add_geom(
            name=PREFIX + g.name, type=_TYPES[g.type][0], size=[*g.size, 0.0][:3], pos=base.to_world(g.pos),
            quat=[math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)], rgba=list(g.rgba), contype=on, conaffinity=on)
        names.append(PREFIX + g.name)
    floor_z = None
    if sc.floor_z is not None:
        floor_z = sc.floor_z - base.z
        spec.geom(FLOOR_GEOM).pos = [0.0, 0.0, floor_z]
    return {"geoms": names, "floor_z": floor_z}
