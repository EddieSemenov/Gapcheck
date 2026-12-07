"""Bring objects from an asset library into the repo as small, MuJoCo-loadable packages.

    PYTHONPATH=src .venv/bin/python -m parol6_learn.scene.library projectsim articulated_desk_lamp mug ...

Library "projectsim": the Hugging Face dataset projectsim/simready-assets (OpenUSD packages for Isaac Sim,
CC BY 4.0, credit "projectsim by Kaedim"), pinned to one commit. For each object this downloads the USD layers
(not the textures) into runs/asset_cache/ (not tracked by git) and writes assets/library/projectsim/<id>/:

  visual_<n>.stl   the visible shapes, one file per material colour, decimated
  hull_<nnn>.stl   convex pieces for collision (CoACD on the package's own collision meshes)
  asset.json       the parts, the size, where it came from, its licence and the credit line

The object is written as it sits in its USD at the default joint pose, as one rigid shape: joints are not
carried over. Its frame has z up, the origin under the middle of its footprint, resting on z = 0.
A scene uses it with {"type": "asset", "asset": "projectsim/<id>", "pos": [...], "yaw": ...} (see sim/scene.py).

Colours are the materials' constant colours; textures are not converted. Metres. Needs usd-core, trimesh, coacd.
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

from parol6_learn.scene.scan2sim import cluster_decimate, hull_volume
from parol6_learn.sim.model import REPO
from parol6_learn.sim.scene import LIBRARY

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


# -- USD to parts -----------------------------------------------------------------------------------------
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


def _merge(parts: list) -> tuple[np.ndarray, np.ndarray]:
    verts, faces, offset = [], [], 0
    for v, f in parts:
        verts.append(v)
        faces.append(f + offset)
        offset += len(v)
    return np.vstack(verts), np.vstack(faces)


def convert(usd_path: Path, out_dir: Path, *, asset: str, meta: dict, seed: int = 0) -> dict:
    """Write the package for one object. Returns its asset.json content."""
    import coacd
    import trimesh

    visual, collision = read_usd(usd_path)
    everything = np.vstack([v for v, _ in visual.values()])
    lo, hi = everything.min(axis=0), everything.max(axis=0)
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
        "_comment": "Written by parol6_learn.scene.library. Frame: z up, origin under the middle of the footprint, "
                    "resting on z = 0. Rigid: the source's joints are frozen at their default pose.",
        "asset": asset, "extents": [round(float(e), 4) for e in extents], **meta,
        "source_sha256": hashlib.sha256(usd_path.read_bytes()).hexdigest(),
        "collision_from": "package collision meshes" if collision is not None else "visual meshes",
        "parts": parts,
    }
    (out_dir / "asset.json").write_text(json.dumps(info, indent=2) + "\n")
    return info


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("library", choices=["projectsim"])
    ap.add_argument("assets", nargs="+", help="asset ids, e.g. articulated_desk_lamp")
    args = ap.parse_args()
    failed = False
    for asset_id in args.assets:
        try:
            usd = fetch_projectsim(asset_id)
            ds, commit = PROJECTSIM["dataset"], PROJECTSIM["commit"]
            info = convert(usd, LIBRARY / "projectsim" / asset_id, asset=f"projectsim/{asset_id}", meta={
                "source": f"https://huggingface.co/datasets/{ds}/tree/{commit}/{asset_id}",
                "licence": PROJECTSIM["licence"], "credit": PROJECTSIM["credit"],
                "changes": "Converted from OpenUSD to STL: meshes merged per material colour and decimated, "
                           "textures dropped, joints frozen, collision shapes replaced by convex hulls",
            })
        except (LibraryError, OSError, ValueError) as e:
            print(f"FAIL  {asset_id}: {e}")
            failed = True
            continue
        n_hull = sum(p["collide"] for p in info["parts"])
        size = sum((LIBRARY / "projectsim" / asset_id / p["file"]).stat().st_size for p in info["parts"]) / 1e6
        print(f"ok    {asset_id}: {info['extents']} m, {len(info['parts']) - n_hull} visual parts, {n_hull} hulls, "
              f"{size:.2f} MB")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
