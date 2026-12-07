"""S1 check: a static scene loads next to the arm and does not get in its way.

    MUJOCO_GL=egl PYTHONPATH=src .venv/bin/python -m parol6_manipulation.sim.check_scene desk_v0 [--out runs/s1]
        [--no-baseline] [--no-render]

Checks (each prints PASS or FAIL; exit code 1 if any fails):
  load       compiles with no warnings; every scene geom is env_*; desk top and floor agree with configs/room.json
  clearance  no contact between the arm and env_* geoms at the home and parked keyframes or over a 5 s settle
             from each; reports the smallest arm-to-scene distance
  baseline   scripted baseline on the dev bank with and without the scene, same seeds: the success rate with
             the scene lies inside the 95% Wilson interval of the run without it; parked pawns touch no env_* geom
  render     one msg_camera frame and one overview frame

Metres, radians, seconds.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")  # headless rendering; must be set before mujoco is imported

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from parol6_manipulation.sim.model import ARM_BODIES, CAMERA, REPO, load_spec  # noqa: E402
from parol6_manipulation.sim.scene import PREFIX, ROOM_FILE, add_scene, load_base_pose, load_scene  # noqa: E402

SETTLE_SECONDS = 5.0
KEYFRAMES = ("home", "parked")
DIST_MAX = 2.0  # m; distances beyond this are not resolved
TOL = 1e-6
SCAN_SIZE_TOL, SCAN_HEIGHT_TOL = 0.03, 0.010  # m, for scenes written by scene/scan2sim.py


def build(scene: str) -> tuple[mujoco.MjModel, dict, list[str]]:
    """Robot plus scene, the scene info from add_scene, and any compile warnings."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        spec = load_spec()
        info = add_scene(spec, scene)
        model = spec.compile()
    return model, info, [str(w.message) for w in caught]


def env_geoms(model: mujoco.MjModel, *, colliding: bool = False) -> list[int]:
    """Scene geoms; with colliding=True only those that take part in contacts (not visual-only meshes)."""
    return [g for g in range(model.ngeom) if model.geom(g).name.startswith(PREFIX)
            and (not colliding or model.geom_contype[g] or model.geom_conaffinity[g])]


def arm_geoms(model: mujoco.MjModel) -> list[int]:
    bodies = {model.body(b).id for b in ARM_BODIES}
    return [g for g in range(model.ngeom)
            if model.geom_bodyid[g] in bodies and (model.geom_contype[g] or model.geom_conaffinity[g])]


def check_load(scene: str, model: mujoco.MjModel, info: dict, compile_warnings: list[str]) -> dict:
    problems = [f"compile warning: {w}" for w in compile_warnings]
    sc = load_scene(scene)
    found = sorted(model.geom(g).name for g in env_geoms(model))
    if found != sorted(info["geoms"]) or len(found) != len(sc.geoms):
        problems.append(f"env geoms in the model {found} do not match the scene file")
    room = json.loads(ROOM_FILE.read_text())
    desk = room["desk"]
    # A tape scene must repeat room.json exactly; a scanned one is a measurement of it.
    size_tol, height_tol = (SCAN_SIZE_TOL, SCAN_HEIGHT_TOL) if sc.source == "scan" else (TOL, TOL)
    top = next((g for g in sc.geoms if g.name == "desk_top"), None)
    if top is None:
        problems.append("no geom named desk_top")
    else:
        if top.type != "box":
            problems.append("desk_top is not a box")
        else:
            if abs(top.pos[2] + top.size[2]) > TOL:
                problems.append(f"desk top surface is at z = {top.pos[2] + top.size[2]:.4f} in the room frame, not 0")
            if abs(2 * top.size[0] - desk["width"]) > size_tol or abs(2 * top.size[1] - desk["depth"]) > size_tol:
                problems.append(f"desk_top is {2 * top.size[0]:.3f} x {2 * top.size[1]:.3f} m; room.json says "
                                f"{desk['width']} x {desk['depth']}")
    if sc.floor_z is None or abs(sc.floor_z + desk["height"]) > height_tol:
        problems.append(f"floor_z is {sc.floor_z}; room.json desk height is {desk['height']}")
    base = load_base_pose()
    return {"problems": problems, "env_geoms": found, "base_pose": [base.x, base.y, base.z, base.yaw],
            "floor_z_world": info["floor_z"]}


def arm_env_contacts(model: mujoco.MjModel, data: mujoco.MjData, arm: set[int], env: set[int]) -> set[tuple]:
    hits = set()
    for c in data.contact[:data.ncon]:
        if (c.geom1 in arm and c.geom2 in env) or (c.geom2 in arm and c.geom1 in env):
            a, e = (c.geom1, c.geom2) if c.geom1 in arm else (c.geom2, c.geom1)
            hits.add((model.body(model.geom_bodyid[a]).name, model.geom(e).name))
    return hits


def min_distance(model: mujoco.MjModel, data: mujoco.MjData, arm: list[int], env: list[int]) -> tuple[float, str, str]:
    best = (DIST_MAX, "", "")
    for a in arm:
        for e in env:
            d = mujoco.mj_geomDistance(model, data, a, e, DIST_MAX, None)
            if d < best[0]:
                best = (float(d), model.body(model.geom_bodyid[a]).name, model.geom(e).name)
    return best


def check_clearance(model: mujoco.MjModel) -> dict:
    problems, out = [], {}
    arm, env = arm_geoms(model), env_geoms(model, colliding=True)
    arm_set, env_set = set(arm), set(env)
    steps = int(round(SETTLE_SECONDS / model.opt.timestep))
    for key in KEYFRAMES:
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, model.key(key).id)
        mujoco.mj_forward(model, data)
        hits = arm_env_contacts(model, data, arm_set, env_set)
        dist = min_distance(model, data, arm, env)
        for i in range(steps):
            mujoco.mj_step(model, data)
            hits |= arm_env_contacts(model, data, arm_set, env_set)
            if i % 100 == 0:
                dist = min(dist, min_distance(model, data, arm, env))
        dist = min(dist, min_distance(model, data, arm, env))
        if hits:
            problems.append(f"{key}: arm touches the scene: {sorted(hits)}")
        if not np.all(np.isfinite(data.qpos)) or sum(w.number for w in data.warning):
            problems.append(f"{key}: NaN or solver warnings during the settle")
        out[key] = {"contacts": sorted(map(list, hits)), "min_distance_m": dist[0], "between": list(dist[1:])}
    return {"problems": problems, **out}


def check_baseline(scene: str) -> dict:
    from parol6_manipulation.eval.runner import run_eval
    from parol6_manipulation.policy.estimator import OracleEstimator
    from parol6_manipulation.policy.scripted import ScriptedPolicy
    from parol6_manipulation.sim.chess import ChessEnv, load_tasks

    seeds = json.loads((REPO / "configs" / "seed_banks.json").read_text())["dev"]
    tasks = load_tasks()
    problems, summaries = [], {}
    for label, which in (("plain", None), ("scene", scene)):
        env = ChessEnv(scene=which)
        policy = ScriptedPolicy(OracleEstimator())
        policy.load()
        try:
            if which is not None:  # unused pawns wait on the floor; they must not sit inside scene geometry
                env.reset(tasks[0], seeds[0])
                m, d = env.model, env.data
                envg, pawns = set(env_geoms(m)), set(env.pawn_geom[env.active:])
                stuck = sorted({m.geom(c.geom1 if c.geom1 in envg else c.geom2).name for c in d.contact[:d.ncon]
                                if {c.geom1, c.geom2} & envg and {c.geom1, c.geom2} & pawns})
                if stuck:
                    problems.append(f"parked pawns touch {stuck}")
            s = run_eval(env, policy, tasks, seeds, verbose=False)
        finally:
            env.close()
        summaries[label] = {k: s["overall"][k] for k in (
            "episodes", "successes", "success_rate", "wilson95", "failures", "median_placement_error_mm",
            "median_time_s", "safety_clipped_fraction")}
    lo, hi = summaries["plain"]["wilson95"]
    rate = summaries["scene"]["success_rate"]
    if not lo <= rate <= hi:
        problems.append(f"success rate with the scene {rate:.1%} is outside the plain-table interval "
                        f"[{lo:.0%}, {hi:.0%}]")
    return {"problems": problems, **summaries}


def check_render(scene: str, out_dir: Path) -> dict:
    from parol6_manipulation.sim.check_model import write_png
    from parol6_manipulation.sim.chess import ChessEnv, load_tasks

    problems, files = [], []
    try:
        env = ChessEnv(render=True, scene=scene)  # 640x360, the env's default image size
        try:
            obs = env.reset(load_tasks()[0], 0)
            out_dir.mkdir(parents=True, exist_ok=True)
            write_png(out_dir / f"{CAMERA}.png", obs.image)
            files.append(str(out_dir / f"{CAMERA}.png"))
            cam = mujoco.MjvCamera()
            cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            base = load_base_pose()
            desk = json.loads(ROOM_FILE.read_text())["desk"]
            cam.lookat[:] = base.to_world([desk["width"] / 2, desk["depth"] / 2, 0.1])
            cam.distance, cam.azimuth, cam.elevation = 1.9, 110.0 - np.degrees(base.yaw), -25.0  # from the front right
            env._renderer.update_scene(env.data, camera=cam, scene_option=env._vopt)
            overview = env._renderer.render().copy()
            write_png(out_dir / "overview.png", overview)
            files.append(str(out_dir / "overview.png"))
            for name, img in ((CAMERA, obs.image), ("overview", overview)):
                if img.std() < 1.0:
                    problems.append(f"{name} frame is blank")
        finally:
            env.close()
    except Exception as e:  # no GL backend, or the renderer failed
        problems.append(f"render failed: {type(e).__name__}: {e}")
    return {"problems": problems, "files": files}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("scene", help="name under assets/scenes/, or a scene directory")
    ap.add_argument("--out", default=str(REPO / "runs" / "s1"))
    ap.add_argument("--no-baseline", action="store_true", help="skip the two eval runs")
    ap.add_argument("--no-render", action="store_true")
    args = ap.parse_args()
    out_dir = Path(args.out)

    model, info, compile_warnings = build(args.scene)
    checks = [("load", lambda: check_load(args.scene, model, info, compile_warnings)),
              ("clearance", lambda: check_clearance(model))]
    if not args.no_baseline:
        checks.append(("baseline", lambda: check_baseline(args.scene)))
    if not args.no_render:
        checks.append(("render", lambda: check_render(args.scene, out_dir)))

    report, failed = {"scene": args.scene}, False
    for name, fn in checks:
        r = fn()
        report[name] = r
        failed |= bool(r["problems"])
        print(f"{'FAIL' if r['problems'] else 'PASS'}  {name}")
        for p in r["problems"]:
            print(f"      {p}")
        if name == "clearance":
            for key in KEYFRAMES:
                print(f"      {key}: nearest {1000 * r[key]['min_distance_m']:.0f} mm "
                      f"({r[key]['between'][0]} to {r[key]['between'][1]})")
        if name == "baseline":
            for label in ("plain", "scene"):
                b = r[label]
                print(f"      {label}: {b['successes']}/{b['episodes']} = {b['success_rate']:.0%}  "
                      f"95% CI [{b['wilson95'][0]:.0%}, {b['wilson95'][1]:.0%}]  "
                      f"median error {b['median_placement_error_mm']:.2f} mm  median time {b['median_time_s']:.1f} s  "
                      f"clipped {b['safety_clipped_fraction']:.1%}  failures {b['failures'] or '-'}")
        if name == "render":
            for f in r["files"]:
                print(f"      wrote {f}")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2))
    print(f"\nWrote {out_dir / 'report.json'}")
    print("S1 FAIL" if failed else "S1 PASS")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
