"""Turn a phone LiDAR scan of the desk into a scene the env can load (same format as assets/scenes/desk_v0).

    PYTHONPATH=src .venv/bin/python -m parol6_manipulation.scene.scan2sim <mesh> [--name desk_scan] [--check]

Steps:
  1. load the mesh; refuse it if its size says it is not in metres
  2. find which way is up (y or z, either sign) by looking for a floor with a desk-sized surface at about the
     tape desk height above it; fit a plane to that surface (RANSAC) and rotate the scan so it is level
  3. fit the desk top as a rectangle and put the room frame on it (origin at the front-left top corner, x along
     the front edge, y towards the wall, z up; the wall side is the long edge with something tall behind it)
  4. fit large vertical surfaces (walls, cabinet sides) as thin boxes
  5. cut out everything else within --clutter-radius of the arm base at or above desk level and decompose it
     into convex hulls with CoACD; the rest of the scan is dropped from collision
  6. keep a decimated copy of the scan as a visual-only mesh; the collision geoms are hidden in renders

The tape values in configs/room.json are used to recognise the desk (its rough height and size) and to place the
arm base; the fitted values are then reported against them. --check applies the S2 pass criteria and the S1
checks to the result.

Scan without the arm on the desk, or pass --exclude-radius: an arm in the scan would be turned into obstacles.

Metres and radians. Needs trimesh and coacd.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from parol6_manipulation.sim.model import REPO
from parol6_manipulation.sim.scene import ROOM_FILE, SCENES

MIN_EXTENT, MAX_EXTENT = 0.5, 30.0  # m; a desk scan outside this range is not in metres
N_SAMPLES = 300_000
UP_COS = 0.9  # a sample faces up if its normal is within about 26 degrees of up
DESK_HEIGHT_WINDOW = 0.10  # m; how far from the tape height the desk surface is looked for
DESK_SIZE_WINDOW = 0.15  # m; |length error| + |depth error| allowed when recognising the desk top
PLANE_TOL = 0.005  # m; RANSAC inlier distance for the desk plane
SURFACE_BAND = 0.012  # m; samples this close to the desk plane belong to the desk top
CELL = 0.02  # m; occupancy grid used to separate surfaces at desk height
WALL_TOL = 0.015
WALL_MIN_AREA = 0.5  # m^2 of scanned surface for a vertical plane to become a box
WALL_THICKNESS = 0.02
MAX_WALLS = 4
CLUTTER_RADIUS = 0.6  # m from the arm base, horizontally
CLUTTER_BELOW = 0.05  # m below the desk top still counted (edges of things standing next to the desk)
CLUTTER_ABOVE = 1.2
MAX_HULLS = 120
MIN_HULL_VOLUME = 2e-6  # m^3, about a 13 mm cube
MAX_COLLISION_GEOMS = 150
VISUAL_RADIUS = 3.0
VISUAL_MAX_FACES = 150_000
HEIGHT_TOL = 0.010  # S2 pass criteria against the tape values
YAW_TOL_DEG = 2.0


class ScanError(ValueError):
    pass


@dataclass
class Fit:
    """What the scan says, in the room frame, next to nothing else: compare with room.json."""
    desk_width: float
    desk_depth: float
    desk_height: float | None  # None if the floor is not in the scan
    wall_yaw_deg: float | None  # angle between the wall behind the desk and the desk's back edge
    wall_gap: float | None  # distance from the desk's back edge to that wall
    up_axis: str
    walls: int
    hulls: int
    collision_geoms: int
    visual_faces: int


# -- geometry helpers ------------------------------------------------------------------------------------
def sample_surface(v: np.ndarray, f: np.ndarray, n: int, rng: np.random.Generator):
    """n points spread evenly over the surface. Returns points, their face normals, and area per point."""
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    cross = np.cross(b - a, c - a)
    area = np.linalg.norm(cross, axis=1) / 2
    ok = area > 1e-12
    total = float(area[ok].sum())
    idx = rng.choice(np.flatnonzero(ok), size=n, p=area[ok] / total)
    r1, r2 = np.sqrt(rng.random(n))[:, None], rng.random(n)[:, None]
    pts = (1 - r1) * a[idx] + r1 * (1 - r2) * b[idx] + r1 * r2 * c[idx]
    return pts, cross[idx] / (2 * area[idx])[:, None], total / n


def fit_plane(pts: np.ndarray, rng: np.random.Generator, tol: float = PLANE_TOL, iters: int = 300):
    """RANSAC plane, then a least-squares fit to its inliers. Returns unit normal n and d with n.p = d."""
    if len(pts) < 50:
        raise ScanError("too few points to fit a plane")
    best = None
    for _ in range(iters):
        p = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(p[1] - p[0], p[2] - p[0])
        norm = np.linalg.norm(n)
        if norm < 1e-9:
            continue
        n /= norm
        inl = np.abs(pts @ n - p[0] @ n) < tol
        if best is None or inl.sum() > best.sum():
            best = inl
    centre = pts[best].mean(axis=0)
    n = np.linalg.svd(pts[best] - centre, full_matrices=False)[2][2]
    return n, float(n @ centre)


def rotation_onto_z(n: np.ndarray) -> np.ndarray:
    """Rotation matrix R with R @ n = +z, turning about the axis perpendicular to both."""
    n = n / np.linalg.norm(n)
    axis = np.cross(n, [0.0, 0.0, 1.0])
    s, c = np.linalg.norm(axis), n[2]
    if s < 1e-12:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    k = axis / s
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + s * K + (1 - c) * K @ K


def components(cells: np.ndarray) -> list[np.ndarray]:
    """8-connected groups of occupied grid cells (rows of integer ij). Returns index arrays into `cells`."""
    index = {tuple(c): i for i, c in enumerate(cells.tolist())}
    seen, out = np.zeros(len(cells), bool), []
    for start in range(len(cells)):
        if seen[start]:
            continue
        seen[start] = True
        queue, group = deque([start]), []
        while queue:
            i = queue.popleft()
            group.append(i)
            ci, cj = cells[i]
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    j = index.get((ci + di, cj + dj))
                    if j is not None and not seen[j]:
                        seen[j] = True
                        queue.append(j)
        out.append(np.array(group))
    return out


def convex_hull_2d(p: np.ndarray) -> np.ndarray:
    """Andrew's monotone chain."""
    p = np.unique(p, axis=0)
    if len(p) < 3:
        return p

    def half(points):
        h: list = []
        for q in points:
            while len(h) >= 2 and (h[-1][0] - h[-2][0]) * (q[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (q[0] - h[-2][0]) <= 0:
                h.pop()
            h.append(q)
        return h

    lower, upper = half(p), half(p[::-1])
    return np.array(lower[:-1] + upper[:-1])


def _robust_slope(t: np.ndarray, c: np.ndarray) -> float | None:
    """Slope of c against t, refitted after dropping points more than 10 mm off the line."""
    keep = np.ones(len(t), bool)
    for _ in range(4):
        if keep.sum() < 4:
            return None
        slope, offset = np.polyfit(t[keep], c[keep], 1)
        keep = np.abs(c - (slope * t + offset)) < 0.010
    return float(slope)


def fit_rectangle(xy: np.ndarray) -> tuple[np.ndarray, float, float, float]:
    """Rectangle around a flat patch of points. Returns centre, yaw of the long axis, length, width.

    Yaw starts from the minimum-area box of the convex hull and is then refined on the two long edges, which
    are less sensitive to a ragged outline than the hull is."""
    hull = convex_hull_2d(np.round(xy / CELL) * CELL)
    edges = np.diff(np.vstack([hull, hull[:1]]), axis=0)
    best = (np.inf, 0.0)
    for ang in np.unique(np.round(np.arctan2(edges[:, 1], edges[:, 0]) % (np.pi / 2), 4)):
        c, s = np.cos(ang), np.sin(ang)
        q = hull @ np.array([[c, -s], [s, c]])
        area = np.ptp(q[:, 0]) * np.ptp(q[:, 1])
        if area < best[0]:
            best = (area, float(ang))
    yaw = best[1]
    for _ in range(3):
        c, s = np.cos(yaw), np.sin(yaw)
        q = xy @ np.array([[c, -s], [s, c]])  # columns: along yaw, across
        lo, hi = np.percentile(q, 0.5, axis=0), np.percentile(q, 99.5, axis=0)
        if hi[1] - lo[1] > hi[0] - lo[0]:  # make the first axis the long one
            yaw += np.pi / 2
            continue
        bins = np.linspace(lo[0], hi[0], max(6, int((hi[0] - lo[0]) / 0.05)) + 1)
        which = np.digitize(q[:, 0], bins)
        t, low, high = [], [], []
        for b in range(2, len(bins) - 1):  # skip the end bins, where the short edges are
            sel = q[which == b, 1]
            if len(sel) >= 20:
                t.append((bins[b - 1] + bins[b]) / 2)
                low.append(np.percentile(sel, 1))
                high.append(np.percentile(sel, 99))
        slopes = [m for m in (_robust_slope(np.array(t), np.array(low)), _robust_slope(np.array(t), np.array(high)))
                  if m is not None]
        if not slopes:
            break
        yaw += math.atan(float(np.mean(slopes)))
    c, s = np.cos(yaw), np.sin(yaw)
    q = xy @ np.array([[c, -s], [s, c]])
    lo, hi = np.percentile(q, 0.5, axis=0), np.percentile(q, 99.5, axis=0)
    mid = (lo + hi) / 2
    lo, hi = mid + (lo - mid) / 0.99, mid + (hi - mid) / 0.99  # the percentiles cut 1% off an evenly covered patch
    centre = np.array([c * mid[0] - s * mid[1], s * mid[0] + c * mid[1]])
    return centre, float(yaw), float(hi[0] - lo[0]), float(hi[1] - lo[1])


def cluster_decimate(v: np.ndarray, f: np.ndarray, max_faces: int) -> tuple[np.ndarray, np.ndarray]:
    """Merge vertices on a grid, coarsening it until the mesh has at most max_faces faces."""
    size = 0.01
    while True:
        keys, inverse = np.unique(np.floor(v / size).astype(np.int64), axis=0, return_inverse=True)
        inverse = inverse.reshape(-1)
        nf = inverse[f]
        nf = nf[(nf[:, 0] != nf[:, 1]) & (nf[:, 1] != nf[:, 2]) & (nf[:, 0] != nf[:, 2])]
        nf = np.unique(nf, axis=0)
        if len(nf) <= max_faces:
            nv = np.zeros((len(keys), 3))
            np.add.at(nv, inverse, v)
            nv /= np.bincount(inverse, minlength=len(keys))[:, None]
            return nv, nf
        size *= 1.5


def hull_volume(v: np.ndarray, f: np.ndarray) -> float:
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    return abs(float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum())) / 6


# -- the pipeline ----------------------------------------------------------------------------------------
def find_up(pts: np.ndarray, nrm: np.ndarray, desk_height: float, up: str = "auto"):
    """Which way is up. Returns (unit vector, name, floor height or None, desk height) along that vector."""
    names = {"y": [0, 1, 0], "-y": [0, -1, 0], "z": [0, 0, 1], "-z": [0, 0, -1]}
    wanted = list(names) if up == "auto" else [up]
    best, fallback = None, None
    for name in wanted:
        a = np.array(names[name], dtype=np.float64)
        h = (pts @ a)[nrm @ a > UP_COS]
        if len(h) < 500:
            continue
        edges = np.arange(h.min() - 0.03, h.max() + 0.04, 0.01)
        mass = np.convolve(np.histogram(h, edges)[0], np.ones(5), "same")  # 5 cm windows
        centres = (edges[:-1] + edges[1:]) / 2
        top = int(np.argmax(mass))
        if fallback is None or mass[top] > fallback[0]:
            fallback = (mass[top], a, name, None, centres[top])
        strong = np.flatnonzero(mass >= 0.05 * len(h))
        if not len(strong):
            continue
        floor = centres[strong[0]:strong[0] + 5][int(np.argmax(mass[strong[0]:strong[0] + 5]))]
        window = np.flatnonzero(np.abs(centres - (floor + desk_height)) <= DESK_HEIGHT_WINDOW)
        if not len(window):
            continue
        k = window[int(np.argmax(mass[window]))]
        if mass[k] >= 0.01 * len(pts) and (best is None or mass[k] > best[0]):
            best = (mass[k], a, name, floor, centres[k])
    chosen = best or fallback
    if chosen is None:
        raise ScanError("no upward-facing surface found; is this a scan of a room?")
    return chosen[1:]


def convert(mesh_path: str | Path, out_dir: str | Path, *, room: dict | None = None, up: str = "auto",
            clutter_radius: float = CLUTTER_RADIUS, exclude_radius: float = 0.0, seed: int = 0,
            log=print) -> Fit:
    import coacd
    import trimesh

    room = room if room is not None else json.loads(ROOM_FILE.read_text())
    tape = room["desk"]
    base = np.array([room["base_pose"]["x"], room["base_pose"]["y"]])
    rng = np.random.default_rng(seed)

    mesh = trimesh.load(str(mesh_path), force="mesh", process=False)
    v, f = np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int64)
    if len(f) < 100:
        raise ScanError(f"{mesh_path}: only {len(f)} faces")
    extent = float(np.ptp(v, axis=0).max())
    if not MIN_EXTENT <= extent <= MAX_EXTENT:
        raise ScanError(f"the scan is {extent:.3g} units across; expected {MIN_EXTENT} to {MAX_EXTENT} m. "
                        "Export it in metres")

    # 2. up, then level on the desk plane
    pts, nrm, _ = sample_surface(v, f, N_SAMPLES, rng)
    a, up_name, floor_h, desk_h = find_up(pts, nrm, tape["height"], up)
    band = (nrm @ a > UP_COS) & (np.abs(pts @ a - desk_h) < 0.03)
    n, _ = fit_plane(pts[band], rng)
    n = n if n @ a > 0 else -n
    R = rotation_onto_z(n)
    v = v @ R.T
    pts, nrm, area_per_point = sample_surface(v, f, N_SAMPLES, rng)
    faces_up = nrm[:, 2] > UP_COS
    h = pts[:, 2]
    z_desk = float(np.median(h[faces_up & (np.abs(h - (R @ a)[2] * desk_h) < 0.03)]))
    height = None
    if floor_h is not None:
        near_floor = faces_up & (np.abs(h - (z_desk - (desk_h - floor_h))) < 0.05)
        if near_floor.sum() > 200:
            height = z_desk - float(np.median(h[near_floor]))
    v[:, 2] -= z_desk
    pts[:, 2] -= z_desk

    # 3. the desk top among everything flat at that height
    flat = faces_up & (np.abs(pts[:, 2]) < SURFACE_BAND)
    cell_of = np.floor(pts[flat, :2] / CELL).astype(np.int64)
    cells, inverse, counts = np.unique(cell_of, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    solid = counts >= 2
    remap = -np.ones(len(cells), dtype=np.int64)
    remap[solid] = np.arange(solid.sum())
    candidates = []
    for group in components(cells[solid]):
        if len(group) * CELL * CELL < 0.1:
            continue
        member = np.isin(remap[inverse], group)
        centre, yaw, length, width = fit_rectangle(pts[flat][member, :2])
        candidates.append((abs(length - tape["width"]) + abs(width - tape["depth"]), centre, yaw, length, width))
    if not candidates:
        raise ScanError("no flat surface of desk size found at desk height")
    cost, centre, yaw, length, width = min(candidates, key=lambda c: c[0])
    if cost > DESK_SIZE_WINDOW:
        raise ScanError(f"the best desk candidate is {length:.2f} x {width:.2f} m; room.json says "
                        f"{tape['width']} x {tape['depth']} m")

    long_axis = np.array([np.cos(yaw), np.sin(yaw)])
    across = np.array([-long_axis[1], long_axis[0]])
    rel = pts[:, :2] - centre
    along, cross = rel @ long_axis, rel @ across
    tall = (pts[:, 2] > 0.1) & (pts[:, 2] < 0.6) & (np.abs(along) < length / 2)
    behind = [int((tall & (s * cross > width / 2) & (s * cross < width / 2 + 0.15)).sum()) for s in (1, -1)]
    if max(behind) < 200 or max(behind) < 2 * min(behind):
        raise ScanError("cannot tell which long edge of the desk is against the wall: nothing tall behind either "
                        f"edge, or something behind both ({behind} samples)")
    y_dir = across if behind[0] > behind[1] else -across
    x_dir = np.array([y_dir[1], -y_dir[0]])
    origin = centre - x_dir * length / 2 - y_dir * width / 2
    T = np.array([x_dir, y_dir])  # rows: room x and y in scan coordinates

    def to_room(p: np.ndarray) -> np.ndarray:
        return np.column_stack([(p[:, :2] - origin) @ T.T, p[:, 2]])

    v, pts = to_room(v), to_room(pts)
    nrm = np.column_stack([nrm[:, :2] @ T.T, nrm[:, 2]])

    # 4. large vertical surfaces as thin boxes
    geoms = [{"name": "desk_top", "type": "box",
              "size": [length / 2, width / 2, tape["top_thickness"] / 2],
              "pos": [length / 2, width / 2, -tape["top_thickness"] / 2],
              "source": "fitted to the scan; thickness from room.json"}]
    floor_z = -(height if height is not None else tape["height"])
    upright = (np.abs(nrm[:, 2]) < 0.3) & (pts[:, 2] > floor_z + 0.1)
    wp, wn = pts[upright], nrm[upright]
    walls = []  # (normal xy, d, box)
    for _ in range(MAX_WALLS):
        if len(wp) < 500:
            break
        best = None
        for _ in range(300):
            i, j = rng.choice(len(wp), 2, replace=False)
            t = wp[j, :2] - wp[i, :2]
            if np.linalg.norm(t) < 0.2:
                continue
            m = np.array([-t[1], t[0]]) / np.linalg.norm(t)
            inl = (np.abs((wp[:, :2] - wp[i, :2]) @ m) < WALL_TOL) & (np.abs(wn[:, :2] @ m) > 0.8)
            if best is None or inl.sum() > best.sum():
                best = inl
        if best is None or best.sum() * area_per_point < WALL_MIN_AREA:
            break
        q = wp[best]
        mid = q[:, :2].mean(axis=0)
        t = np.linalg.svd(q[:, :2] - mid, full_matrices=False)[2][0]
        m = np.array([-t[1], t[0]])
        if np.median(wn[best][:, :2] @ m) < 0:  # make the normal point at the scanned side
            m = -m
        d = float(mid @ m)
        s = (q[:, :2] - mid) @ t
        s_lo, s_hi = np.percentile(s, [0.5, 99.5])
        z_lo, z_hi = np.percentile(q[:, 2], [0.5, 99.5])
        box_mid = mid + t * (s_lo + s_hi) / 2 - m * WALL_THICKNESS / 2
        walls.append((m, d))
        geoms.append({"name": f"wall_{len(walls) - 1}", "type": "box",
                      "size": [float(s_hi - s_lo) / 2, WALL_THICKNESS / 2, float(z_hi - z_lo) / 2],
                      "pos": [float(box_mid[0]), float(box_mid[1]), float(z_lo + z_hi) / 2],
                      "yaw": float(math.atan2(t[1], t[0])), "source": "vertical plane fitted to the scan"})
        wp, wn = wp[~best], wn[~best]
    wall_yaw = wall_gap = None
    facing = [(m, d) for m, d in walls if -m[1] > 0.9 and d / m[1] > width - 0.1]  # faces the desk from behind
    if facing:
        m, d = min(facing, key=lambda w: w[1] / w[0][1])
        wall_yaw = math.degrees(math.atan2(-m[0], -m[1]))  # 0 when the wall is parallel to the desk's back edge
        wall_gap = float((d - m[0] * length / 2) / m[1] - width)

    # 5. clutter near the arm, as convex hulls
    cen = v[f].mean(axis=1)
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    fn /= np.maximum(np.linalg.norm(fn, axis=1), 1e-12)[:, None]
    dist = np.linalg.norm(cen[:, :2] - base, axis=1)
    keep = (dist < clutter_radius) & (dist >= exclude_radius) & (cen[:, 2] > -CLUTTER_BELOW) & (cen[:, 2] < CLUTTER_ABOVE)
    on_desk = ((np.abs(cen[:, 2]) < SURFACE_BAND) & (fn[:, 2] > UP_COS) & (cen[:, 0] > -0.01)
               & (cen[:, 0] < length + 0.01) & (cen[:, 1] > -0.01) & (cen[:, 1] < width + 0.01))
    keep &= ~on_desk
    for m, d in walls:
        keep &= np.abs(cen[:, :2] @ m - d) > 2 * WALL_TOL
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in list(out_dir.glob("hull_*.stl")) + list(out_dir.glob("visual.stl")):
        old.unlink()
    hulls = []
    if keep.sum() >= 4:
        used, inv = np.unique(f[keep], return_inverse=True)
        coacd.set_log_level("error")
        parts = coacd.run_coacd(coacd.Mesh(v[used], inv.reshape(-1, 3)), threshold=0.1,
                                max_convex_hull=MAX_HULLS, preprocess_mode="on", seed=seed)
        parts = [(np.asarray(pv, dtype=np.float64), np.asarray(pf)) for pv, pf in parts]
        parts = [p for p in parts if len(p[0]) >= 4 and hull_volume(*p) >= MIN_HULL_VOLUME]
        parts.sort(key=lambda p: -hull_volume(*p))
        budget = MAX_COLLISION_GEOMS - 1 - len(geoms)
        if len(parts) > budget:
            log(f"note: {len(parts)} hulls, keeping the {budget} largest")
        for i, (pv, pf) in enumerate(parts[:budget]):
            name = f"hull_{i:03d}"
            trimesh.Trimesh(pv, pf, process=False).export(str(out_dir / f"{name}.stl"))
            hulls.append(name)
            geoms.append({"name": name, "type": "mesh", "file": f"{name}.stl",
                          "source": "CoACD hull of scan clutter near the arm base"})

    # 6. visual copy; collision geoms stay hidden behind it
    near = np.linalg.norm(cen[:, :2] - [length / 2, width / 2], axis=1) < VISUAL_RADIUS
    used, inv = np.unique(f[near], return_inverse=True)
    vv, vf = cluster_decimate(v[used], inv.reshape(-1, 3), VISUAL_MAX_FACES)
    trimesh.Trimesh(vv, vf, process=False).export(str(out_dir / "visual.stl"))
    for g in geoms:
        g["visible"] = False
    geoms.append({"name": "scan_visual", "type": "mesh", "file": "visual.stl", "collide": False,
                  "rgba": [0.7, 0.7, 0.7, 1.0], "source": "decimated scan, for rendering only"})

    fit = Fit(desk_width=length, desk_depth=width, desk_height=height, wall_yaw_deg=wall_yaw, wall_gap=wall_gap,
              up_axis=up_name, walls=len(walls), hulls=len(hulls), collision_geoms=len(geoms) - 1,
              visual_faces=len(vf))
    (out_dir / "scene.json").write_text(json.dumps({
        "_comment": "Written by parol6_manipulation.scene.scan2sim from a phone scan. Room frame of configs/room.json. "
                    "Do not edit by hand; re-run the converter.",
        "source": "scan", "scan_file": Path(mesh_path).name, "fit": fit.__dict__,
        "floor_z": floor_z, "geoms": geoms}, indent=2) + "\n")
    return fit


def compare_with_tape(fit: Fit, room: dict) -> list[str]:
    """The S2 pass criteria. Returns the problems found."""
    problems = []
    tape = room["desk"]
    if fit.desk_height is None:
        problems.append("the floor is not in the scan, so the desk height cannot be measured")
    elif abs(fit.desk_height - tape["height"]) > HEIGHT_TOL:
        problems.append(f"desk height {fit.desk_height:.3f} m differs from the tape value {tape['height']} m by "
                        f"more than {1000 * HEIGHT_TOL:.0f} mm")
    tape_yaw = math.degrees(room.get("wall", {}).get("yaw_to_desk", 0.0))
    if fit.wall_yaw_deg is None:
        problems.append("no wall found behind the desk, so the desk edge yaw cannot be measured")
    elif abs(fit.wall_yaw_deg - tape_yaw) > YAW_TOL_DEG:
        problems.append(f"desk edge is {fit.wall_yaw_deg:.1f} deg from the wall; tape says {tape_yaw:.1f} deg")
    if fit.collision_geoms >= MAX_COLLISION_GEOMS:
        problems.append(f"{fit.collision_geoms} collision geoms; the limit is {MAX_COLLISION_GEOMS - 1}")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("mesh", help="scan export in metres (OBJ, PLY, STL or GLB)")
    ap.add_argument("--name", default="desk_scan", help="scene name under assets/scenes/")
    ap.add_argument("--up", default="auto", choices=["auto", "y", "-y", "z", "-z"])
    ap.add_argument("--clutter-radius", type=float, default=CLUTTER_RADIUS)
    ap.add_argument("--exclude-radius", type=float, default=0.0,
                    help="ignore scan geometry this close to the arm base (use if the arm is in the scan)")
    ap.add_argument("--check", action="store_true", help="apply the S2 pass criteria and the S1 checks")
    ap.add_argument("--no-baseline", action="store_true", help="with --check: skip the eval runs")
    args = ap.parse_args()

    room = json.loads(ROOM_FILE.read_text())
    out_dir = SCENES / args.name
    try:
        fit = convert(args.mesh, out_dir, room=room, up=args.up, clutter_radius=args.clutter_radius,
                      exclude_radius=args.exclude_radius)
    except ScanError as e:
        print(f"FAIL  {e}")
        return 1
    tape = room["desk"]
    print(f"Wrote {out_dir.relative_to(REPO)} (up axis {fit.up_axis})")
    print(f"  desk top   {fit.desk_width:.3f} x {fit.desk_depth:.3f} m   (tape {tape['width']} x {tape['depth']})")
    print("  desk height " + ("not measured: no floor in the scan" if fit.desk_height is None else
                             f"{fit.desk_height:.3f} m   (tape {tape['height']})"))
    print("  wall behind " + ("not found" if fit.wall_yaw_deg is None else
                             f"{fit.wall_yaw_deg:+.1f} deg to the desk edge, {1000 * fit.wall_gap:.0f} mm behind it"))
    print(f"  {fit.walls} vertical planes, {fit.hulls} clutter hulls, {fit.collision_geoms} collision geoms, "
          f"visual mesh {fit.visual_faces} faces")
    if not args.check:
        return 0

    problems = compare_with_tape(fit, room)
    print(f"{'FAIL' if problems else 'PASS'}  scan against tape")
    for p in problems:
        print(f"      {p}")
    from parol6_manipulation.sim import check_scene
    model, info, warns = check_scene.build(args.name)
    checks = [("load", lambda: check_scene.check_load(args.name, model, info, warns)),
              ("clearance", lambda: check_scene.check_clearance(model))]
    if not args.no_baseline:
        checks.append(("baseline", lambda: check_scene.check_baseline(args.name)))
    failed = bool(problems)
    for name, fn in checks:
        r = fn()
        failed |= bool(r["problems"])
        print(f"{'FAIL' if r['problems'] else 'PASS'}  {name}")
        for p in r["problems"]:
            print(f"      {p}")
    print("S2 FAIL" if failed else "S2 PASS")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
