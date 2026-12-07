"""Bring objects from an asset library into the repo as small, MuJoCo-loadable packages.

    PYTHONPATH=src .venv/bin/python -m parol6_manipulation.scene.library projectsim articulated_desk_lamp mug ...
    PYTHONPATH=src .venv/bin/python -m parol6_manipulation.scene.library polyhaven potted_plant_02
    PYTHONPATH=src .venv/bin/python -m parol6_manipulation.scene.library nasa saturn_v

Libraries:
  projectsim  the Hugging Face dataset projectsim/simready-assets (OpenUSD packages for Isaac Sim, CC BY 4.0,
              credit "projectsim by Kaedim"), pinned to one commit; any asset id in it
  polyhaven   Poly Haven models (glTF, CC0); the ids listed in POLYHAVEN
  nasa        NASA 3D Resources on GitHub (GLB; not copyrighted, credit NASA); the ids listed in NASA

For each object this downloads the geometry (not the textures) into runs/asset_cache/ (not tracked by git) and
writes assets/library/<library>/<id>/:

  visual_<n>.stl   the visible shapes, one file per material colour, decimated
  hull_<nnn>.stl   convex pieces for collision (CoACD on the package's own collision meshes)
  asset.json       the parts, the size, where it came from, its licence and the credit line

The object is written as it sits in its source file at the default joint pose, as one rigid shape: joints
are not carried over. POLYHAVEN and NASA entries give the height the object is scaled to. Its frame has z up, the origin under the middle of its footprint, resting on z = 0.
A scene uses it with {"type": "asset", "asset": "projectsim/<id>", "pos": [...], "yaw": ...} (see sim/scene.py).

Colours are the materials' constant colours, or the ones named in the entry where the source only has a
texture; textures are not converted. Metres. Needs usd-core, trimesh, coacd.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

from parol6_manipulation.scene.scan2sim import cluster_decimate, hull_volume
from parol6_manipulation.sim.model import REPO
from parol6_manipulation.sim.scene import LIBRARY

CACHE = REPO / "runs" / "asset_cache"
USER_AGENT = "generic-client"
SKIP_SUFFIXES = {".png", ".jpg", ".jpeg", ".exr", ".hdr", ".webp", ".tga", ".ktx2", ".dds"}
MAX_VISUAL_FACES = 12_000
MAX_HULLS = 12
MIN_HULL_VOLUME = 1e-7  # m^3
COLOUR_INPUTS = ("diffuse_color_constant", "diffuseColor", "base_color", "glass_color", "diffuse_tint")
DEFAULT_RGBA = (0.6, 0.6, 0.6, 1.0)

PROJECTSIM = {
    "dataset": "projectsim/simready-assets",
    "commit": "8a5930e0fc4abb6cb7cd2dcf3fcd0e01d67dc2f2",
    "licence": "CC-BY-4.0",
    "credit": "projectsim by Kaedim",
}


# Poly Haven and NASA objects in use. height: what the object is scaled to [m]. colours: rgba by a word in the
# material name, for materials that only have a texture.
POLYHAVEN = {
    "potted_plant_02": {
        "name": "Potted Plant 02", "author": "Rico Cilliers", "height": 0.5,
        "colours": {"leaves": (0.20, 0.42, 0.18, 1.0), "pot": (0.45, 0.33, 0.25, 1.0)},
    },
}
NASA = {
    "saturn_v": {
        "name": "Saturn V", "height": 0.75, "colours": {},
        "url": "https://raw.githubusercontent.com/nasa/NASA-3D-Resources/master/3D%20Models/Saturn%20V/Saturn%20V.glb",
        "page": "https://github.com/nasa/NASA-3D-Resources/tree/master/3D%20Models/Saturn%20V",
    },
}
WHITE = (0.92, 0.92, 0.92, 1.0)


class LibraryError(RuntimeError):
    pass


# -- download ---------------------------------------------------------------------------------------------
def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def fetch_projectsim(asset_id: str, log=print) -> Path:
    """Download the package's USD layers (no textures) into the cache. Returns the root USD file."""
    if not asset_id.replace("_", "").isalnum():
        raise LibraryError(f"not an asset id: {asset_id!r}")
    ds, commit = PROJECTSIM["dataset"], PROJECTSIM["commit"]
    dest = CACHE / "projectsim" / commit[:12] / asset_id
    root = dest / "simready_usd" / f"{asset_id}.usd"
    if root.is_file():
        return root
    tree = json.loads(_get(f"https://huggingface.co/api/datasets/{ds}/tree/{commit}/{asset_id}/simready_usd"
                           "?recursive=true"))
    files = [e for e in tree if e.get("type") == "file" and "/.thumbs/" not in e["path"]
             and Path(e["path"]).suffix.lower() not in SKIP_SUFFIXES]
    if not any(e["path"].endswith(f"/{asset_id}.usd") for e in files):
        raise LibraryError(f"{asset_id}: no simready_usd/{asset_id}.usd in the dataset at {commit[:12]}")
    for e in files:
        rel = Path(e["path"]).relative_to(asset_id)
        if ".." in rel.parts:
            raise LibraryError(f"unexpected path in the dataset listing: {e['path']}")
        out = dest / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        log(f"  downloading {e['path']} ({e['size'] / 1e6:.1f} MB)")
        out.write_bytes(_get(f"https://huggingface.co/datasets/{ds}/resolve/{commit}/{urllib.parse.quote(e['path'])}"))
    return root


def fetch_polyhaven(asset_id: str, log=print) -> Path:
    """Download a Poly Haven model's 1k glTF and its geometry buffer (no textures). Returns the .gltf file."""
    dest = CACHE / "polyhaven" / asset_id
    root = dest / f"{asset_id}_1k.gltf"
    if root.is_file():
        return root
    entry = json.loads(_get(f"https://api.polyhaven.com/files/{asset_id}"))["gltf"]["1k"]["gltf"]
    wanted = {root.name: entry["url"]}
    wanted.update({rel: e["url"] for rel, e in entry.get("include", {}).items() if rel.endswith(".bin")})
    for rel, url in wanted.items():
        if Path(rel).is_absolute() or ".." in Path(rel).parts or not url.startswith("https://dl.polyhaven.org/"):
            raise LibraryError(f"unexpected file in the Poly Haven listing: {rel} -> {url}")
        out = dest / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        log(f"  downloading {rel}")
        out.write_bytes(_get(url))
    return root


def fetch_nasa(asset_id: str, log=print) -> Path:
    dest = CACHE / "nasa" / asset_id / f"{asset_id}.glb"
    if not dest.is_file():
        dest.parent.mkdir(parents=True, exist_ok=True)
        log(f"  downloading {NASA[asset_id]['url']}")
        dest.write_bytes(_get(NASA[asset_id]["url"]))
    return dest


# -- source file to parts -----------------------------------------------------------------------------------------
def _material_rgba(material) -> tuple[float, float, float, float]:
    from pxr import Usd, UsdShade

    if not material:
        return DEFAULT_RGBA
    rgb, alpha = None, 1.0
    for prim in Usd.PrimRange(material.GetPrim()):
        if not prim.IsA(UsdShade.Shader):
            continue
        shader = UsdShade.Shader(prim)
        for name in COLOUR_INPUTS:
            value = shader.GetInput(name).Get() if shader.GetInput(name) else None
            if value is not None and rgb is None:
                rgb = tuple(float(np.clip(c, 0.0, 1.0)) for c in value)[:3]
                if name == "glass_color":
                    alpha = 0.35
        for name in ("opacity_constant", "opacity"):
            value = shader.GetInput(name).Get() if shader.GetInput(name) else None
            if isinstance(value, (int, float)) and value < 1.0:
                alpha = max(0.2, float(value))
    return (*rgb, alpha) if rgb is not None else DEFAULT_RGBA


def read_usd(usd_path: Path):
    """Triangles of every mesh in world coordinates (metres, z up) at the default pose.

    Returns (visual, collision): visual is {rgba: (vertices, faces)}, collision is (vertices, faces) or None."""
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        raise LibraryError(f"cannot open {usd_path}")
    scale = UsdGeom.GetStageMetersPerUnit(stage)
    y_up = UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.y
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    visual: dict[tuple, list] = {}
    collision: list = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        img = UsdGeom.Imageable(prim)
        if img.ComputeVisibility() == UsdGeom.Tokens.invisible:
            continue
        mesh = UsdGeom.Mesh(prim)
        pts, counts, idx = mesh.GetPointsAttr().Get(), mesh.GetFaceVertexCountsAttr().Get(), mesh.GetFaceVertexIndicesAttr().Get()
        if not pts or not counts:
            continue
        M = np.array(cache.GetLocalToWorldTransform(prim))  # row-vector convention: p_world = p @ M
        v = (np.c_[np.array(pts, dtype=np.float64), np.ones(len(pts))] @ M)[:, :3] * scale
        if y_up:
            v = np.column_stack([v[:, 0], -v[:, 2], v[:, 1]])
        counts, idx = np.array(counts), np.array(idx)
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
        faces = [[idx[s], idx[s + k], idx[s + k + 1]] for s, c in zip(starts, counts) for k in range(1, c - 1)]
        if not faces:
            continue
        faces = np.array(faces, dtype=np.int64)
        is_collider = prim.HasAPI(UsdPhysics.CollisionAPI)
        purpose = img.ComputePurpose()
        if is_collider and purpose != UsdGeom.Tokens.default_:
            collision.append((v, faces))
        elif purpose in (UsdGeom.Tokens.default_, UsdGeom.Tokens.render):
            rgba = _material_rgba(UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0])
            visual.setdefault(rgba, []).append((v, faces))
            if is_collider:
                collision.append((v, faces))
    if not visual:
        raise LibraryError(f"{usd_path.name}: no visible meshes")
    merged = {rgba: _merge(parts) for rgba, parts in visual.items()}
    return merged, (_merge(collision) if collision else None)


def read_mesh_file(path: Path, colours: dict | None = None):
    """Triangles of a glTF/GLB (y up, metres) as z-up world coordinates, grouped by colour. No collision meshes.

    A material's colour is the first entry of `colours` whose key is in its name, else its constant base
    colour, else white (the usual case for a material that only has a texture)."""
    import trimesh

    loaded = trimesh.load(str(path), process=False)
    world = loaded if isinstance(loaded, trimesh.Scene) else trimesh.Scene(loaded)
    visual: dict[tuple, list] = {}
    for node in world.graph.nodes_geometry:
        T, geom_name = world.graph[node]
        g = world.geometry[geom_name]
        if not hasattr(g, "faces") or len(g.faces) == 0:
            continue
        v = trimesh.transformations.transform_points(np.asarray(g.vertices, dtype=np.float64), T)
        v = np.column_stack([v[:, 0], -v[:, 2], v[:, 1]])
        material = getattr(g.visual, "material", None)
        name = str(getattr(material, "name", "") or "")
        rgba = next((tuple(c) for key, c in (colours or {}).items() if key in name), None)
        if rgba is None:
            base = getattr(material, "baseColorFactor", None)
            rgba = WHITE if base is None else tuple(round(float(c) / 255.0, 4) for c in base)
        visual.setdefault(tuple(rgba), []).append((v, np.asarray(g.faces, dtype=np.int64)))
    if not visual:
        raise LibraryError(f"{path.name}: no meshes")
    return {rgba: _merge(parts) for rgba, parts in visual.items()}, None


def _merge(parts: list) -> tuple[np.ndarray, np.ndarray]:
    verts, faces, offset = [], [], 0
    for v, f in parts:
        verts.append(v)
        faces.append(f + offset)
        offset += len(v)
    return np.vstack(verts), np.vstack(faces)


def convert(src_path: Path, out_dir: Path, *, asset: str, meta: dict, height: float | None = None,
            colours: dict | None = None, seed: int = 0) -> dict:
    """Write the package for one object from a USD, glTF or GLB file. Returns its asset.json content.

    height: scale the object uniformly to this height [m]; None keeps the source size."""
    import coacd
    import trimesh

    usd_path = src_path
    if src_path.suffix.lower().startswith(".usd"):
        visual, collision = read_usd(src_path)
    else:
        visual, collision = read_mesh_file(src_path, colours)
    everything = np.vstack([v for v, _ in visual.values()])
    lo, hi = everything.min(axis=0), everything.max(axis=0)
    scale = 1.0 if height is None else float(height) / float(hi[2] - lo[2])
    if scale != 1.0:
        visual = {rgba: (v * scale, f) for rgba, (v, f) in visual.items()}
        collision = None if collision is None else (collision[0] * scale, collision[1])
        lo, hi = lo * scale, hi * scale
    shift = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
    extents = hi - lo
    if not 0.005 < extents.max() < 5.0:
        raise LibraryError(f"{asset}: size {extents} m is not plausible; wrong units?")

    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.stl"):
        old.unlink()
    total_faces = sum(len(f) for _, f in visual.values())
    parts = []
    for i, (rgba, (v, f)) in enumerate(sorted(visual.items(), key=lambda kv: -len(kv[1][1]))):
        budget = max(200, int(MAX_VISUAL_FACES * len(f) / total_faces))
        dv, df = cluster_decimate(v - shift, f, budget) if len(f) > budget else (v - shift, f)
        if len(df) < 1:
            continue
        name = f"visual_{i}.stl"
        trimesh.Trimesh(dv, df, process=False).export(str(out_dir / name))
        parts.append({"file": name, "rgba": [round(c, 4) for c in rgba], "collide": False})

    cv, cf = collision if collision is not None else _merge(list(visual.values()))
    coacd.set_log_level("error")
    hulls = coacd.run_coacd(coacd.Mesh(cv - shift, cf), threshold=0.08, max_convex_hull=MAX_HULLS,
                            preprocess_mode="on", seed=seed)
    hulls = [(np.asarray(hv, dtype=np.float64), np.asarray(hf)) for hv, hf in hulls]
    hulls = sorted((h for h in hulls if len(h[0]) >= 4 and hull_volume(*h) >= MIN_HULL_VOLUME),
                   key=lambda h: -hull_volume(*h))
    if not hulls:
        raise LibraryError(f"{asset}: no collision hulls came out of the decomposition")
    for i, (hv, hf) in enumerate(hulls):
        name = f"hull_{i:03d}.stl"
        trimesh.Trimesh(hv, hf, process=False).export(str(out_dir / name))
        parts.append({"file": name, "collide": True, "visible": False})

    info = {
        "_comment": "Written by parol6_manipulation.scene.library. Frame: z up, origin under the middle of the footprint, "
                    "resting on z = 0. Rigid: the source's joints are frozen at their default pose.",
        "asset": asset, "extents": [round(float(e), 4) for e in extents], "scale": round(scale, 6), **meta,
        "source_sha256": hashlib.sha256(usd_path.read_bytes()).hexdigest(),
        "collision_from": "package collision meshes" if collision is not None else "visual meshes",
        "parts": parts,
    }
    (out_dir / "asset.json").write_text(json.dumps(info, indent=2) + "\n")
    return info


def build(lib: str, asset_id: str) -> dict:
    """Fetch one object and write its package under assets/library/<lib>/<id>/."""
    out = LIBRARY / lib / asset_id
    dropped = "meshes merged per material colour and decimated, textures dropped"
    if lib == "projectsim":
        ds, commit = PROJECTSIM["dataset"], PROJECTSIM["commit"]
        return convert(fetch_projectsim(asset_id), out, asset=f"projectsim/{asset_id}", meta={
            "source": f"https://huggingface.co/datasets/{ds}/tree/{commit}/{asset_id}",
            "licence": PROJECTSIM["licence"], "credit": PROJECTSIM["credit"],
            "changes": f"Converted from OpenUSD to STL: {dropped}, joints frozen, collision shapes replaced by "
                       "convex hulls"})
    table = {"polyhaven": POLYHAVEN, "nasa": NASA}[lib]
    if asset_id not in table:
        raise LibraryError(f"{asset_id!r} is not listed for {lib}; known: {sorted(table)}")
    e = table[asset_id]
    if lib == "polyhaven":
        src = fetch_polyhaven(asset_id)
        meta = {"source": f"https://polyhaven.com/a/{asset_id}", "licence": "CC0-1.0",
                "credit": f"{e['name']} by {e['author']}, Poly Haven"}
    else:
        src = fetch_nasa(asset_id)
        meta = {"source": e["page"], "licence": "Not copyrighted (NASA media usage guidelines)",
                "credit": f"{e['name']} model courtesy of NASA (NASA 3D Resources). Use does not imply NASA "
                          "endorsement"}
    meta["changes"] = (f"Converted from glTF to STL: scaled to {e['height']} m tall, {dropped}, flat colours "
                       "assigned, convex hulls added for collision")
    return convert(src, out, asset=f"{lib}/{asset_id}", meta=meta, height=e["height"], colours=e["colours"])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("library", choices=["projectsim", "polyhaven", "nasa"])
    ap.add_argument("assets", nargs="+", help="asset ids, e.g. articulated_desk_lamp")
    args = ap.parse_args()
    failed = False
    for asset_id in args.assets:
        try:
            info = build(args.library, asset_id)
        except (LibraryError, OSError, ValueError, KeyError) as e:
            print(f"FAIL  {asset_id}: {e}")
            failed = True
            continue
        folder = LIBRARY / args.library / asset_id
        n_hull = sum(p["collide"] for p in info["parts"])
        size = sum((folder / p["file"]).stat().st_size for p in info["parts"]) / 1e6
        print(f"ok    {asset_id}: {info['extents']} m, {len(info['parts']) - n_hull} visual parts, {n_hull} hulls, "
              f"{size:.2f} MB")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
