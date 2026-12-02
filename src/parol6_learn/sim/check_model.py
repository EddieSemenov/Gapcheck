"""M0 check: the vendored PAROL6 + MSG model loads and is stable.

    MUJOCO_GL=egl .venv/bin/python -m parol6_learn.sim.check_model [--out runs/m0] [--no-render]

Checks (each prints PASS or FAIL; exit code 1 if any fails):
  structure     joints, actuators, ranges, camera and keyframes are what CLAUDE.md says
  zero-torque   actuation disabled, 5 s: no NaN, no solver warnings, energy does not grow
  gravity-comp  actuation disabled, qfrc_bias fed back as joint torque, 5 s: joints do not drift
                (run on the model as shipped and on a copy with arm damping and friction loss zeroed)
  move-and-hold default position actuators drive from home to a target and hold: reports final error
  render        one msg_camera frame through the GL backend named by MUJOCO_GL

All angles are radians, lengths metres, times seconds.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import warnings
import zlib
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")  # headless rendering; must be set before mujoco is imported

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
SCENE = REPO / "assets" / "parol6" / "scene_msg.xml"

ARM_JOINTS = ("base_joint", "shoulder_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint")
FINGER_JOINTS = ("left_finger_joint", "right_finger_joint")
ACTUATORS = ("base_actuator", "shoulder_actuator", "elbow_actuator", "wrist_1_actuator", "wrist_2_actuator",
             "wrist_3_actuator", "gripper_actuator")
# Expected position ranges; None = unlimited in the MJCF.
ARM_RANGES = {
    "base_joint": (-1.7, 1.7),
    "shoulder_joint": (-0.98, 1.0),
    "elbow_joint": (-1.3, 2.0),
    "wrist_1_joint": (-2.0, 2.0),
    "wrist_2_joint": (-2.1, 2.1),
    "wrist_3_joint": None,
}
FINGER_TRAVEL = 0.0525
CAMERA = "msg_camera"
CAMERA_W, CAMERA_H, CAMERA_FOVY_DEG = 1280, 720, 51.5

DURATION = 5.0
SEED = 0
N_ZERO_TORQUE_POSES = 10
N_POSES = 20
ENERGY_TOL = 1e-3  # J, allowed rise above the lowest energy seen so far
DRIFT_TOL = 1e-3  # rad, gravity-comp joint drift over DURATION
HOLD_TOL = 0.05  # rad, move-and-hold final error


# The shipped MJCF excludes contact between "world" and shoulder_link, but the base mesh belongs to the fixed
# body base_link, so the exclusion does not apply and the two meshes collide permanently (about 9 mm overlap).
# The vendored file stays untouched; the missing exclusion is added here when the model is compiled.
EXTRA_EXCLUDES = (("base_link", "shoulder_link"),)


def load(*, as_shipped: bool = False) -> tuple[mujoco.MjModel, list[str]]:
    """Compile the vendored scene. Returns the model and any warnings raised while compiling.

    as_shipped=True compiles the files exactly as vendored; the default adds EXTRA_EXCLUDES."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        spec = mujoco.MjSpec.from_file(str(SCENE))
        if not as_shipped:
            for a, b in EXTRA_EXCLUDES:
                spec.add_exclude(name=f"{a}__{b}", bodyname1=a, bodyname2=b)
        model = spec.compile()
    return model, [str(w.message) for w in caught]


def contacts_at(model: mujoco.MjModel, qpos: np.ndarray) -> list[tuple[str, str, float]]:
    """(body, body, penetration depth) for every contact at a static pose."""
    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    mujoco.mj_forward(model, data)
    return [(model.body(model.geom_bodyid[c.geom1]).name, model.body(model.geom_bodyid[c.geom2]).name,
             float(-c.dist)) for c in data.contact[:data.ncon]]


def arm_qpos_adr(model: mujoco.MjModel) -> np.ndarray:
    return np.array([model.jnt_qposadr[model.joint(j).id] for j in ARM_JOINTS])


def arm_dof_adr(model: mujoco.MjModel) -> np.ndarray:
    return np.array([model.jnt_dofadr[model.joint(j).id] for j in ARM_JOINTS])


def check_structure(model: mujoco.MjModel, compile_warnings: list[str]) -> dict:
    problems = [f"compile warning: {w}" for w in compile_warnings]
    joints = [model.joint(i).name for i in range(model.njnt)]
    if joints != list(ARM_JOINTS + FINGER_JOINTS):
        problems.append(f"joints are {joints}")
    actuators = [model.actuator(i).name for i in range(model.nu)]
    if actuators != list(ACTUATORS):
        problems.append(f"actuators are {actuators}")
    ranges = {}
    for name, want in ARM_RANGES.items():
        if name not in joints:
            continue
        j = model.joint(name)
        limited = bool(model.jnt_limited[j.id])
        got = tuple(float(x) for x in model.jnt_range[j.id]) if limited else None
        ranges[name] = got
        if (got is None) != (want is None) or (got is not None and not np.allclose(got, want, atol=1e-6)):
            problems.append(f"{name} range is {got}, expected {want}")
    for name, want in (("left_finger_joint", (-FINGER_TRAVEL, 0.0)), ("right_finger_joint", (0.0, FINGER_TRAVEL))):
        if name in joints:
            got = tuple(float(x) for x in model.jnt_range[model.joint(name).id])
            if not np.allclose(got, want, atol=1e-6):
                problems.append(f"{name} range is {got}, expected {want}")
    if model.neq != 1:
        problems.append(f"{model.neq} equality constraints, expected 1 (finger coupling)")
    cams = [model.camera(i).name for i in range(model.ncam)]
    if CAMERA not in cams:
        problems.append(f"cameras are {cams}")
    else:
        fovy = float(model.cam_fovy[model.camera(CAMERA).id])
        if abs(fovy - CAMERA_FOVY_DEG) > 1e-6:
            problems.append(f"{CAMERA} fovy is {fovy}")
    keys = [model.key(i).name for i in range(model.nkey)]
    if keys != ["home", "parked"]:
        problems.append(f"keyframes are {keys}")
    shipped, _ = load(as_shipped=True)
    shipped_contacts = contacts_at(shipped, shipped.key("home").qpos)
    for key in ("home", "parked"):
        left = contacts_at(model, model.key(key).qpos)
        if left:
            problems.append(f"contacts at {key} after the exclusion fix: {left}")
    return {
        "ok": not problems, "problems": problems, "joints": joints, "actuators": actuators, "arm_ranges": ranges,
        "as_shipped_contacts_at_home": sorted({(a, b, round(d, 4)) for a, b, d in shipped_contacts}),
        "timestep": float(model.opt.timestep), "total_mass_kg": float(model.body_subtreemass[0]),
        "mujoco": mujoco.__version__,
    }


def sample_poses(model: mujoco.MjModel, n: int, rng: np.random.Generator) -> list[np.ndarray]:
    """Random in-limit arm poses (wrist_3 in +-pi), fingers open, with no contact anywhere in the scene."""
    data = mujoco.MjData(model)
    adr = arm_qpos_adr(model)
    lo = np.array([-np.pi if r is None else r[0] for r in ARM_RANGES.values()])
    hi = np.array([np.pi if r is None else r[1] for r in ARM_RANGES.values()])
    poses: list[np.ndarray] = []
    for _ in range(10_000):
        if len(poses) == n:
            break
        qpos = np.zeros(model.nq)
        qpos[adr] = rng.uniform(lo, hi)
        data.qpos[:] = qpos
        mujoco.mj_forward(model, data)
        if data.ncon == 0:
            poses.append(qpos)
    if len(poses) < n:
        raise RuntimeError(f"only found {len(poses)} contact-free poses out of {n}")
    return poses


def keyframe_poses(model: mujoco.MjModel) -> list[np.ndarray]:
    return [model.key(i).qpos.copy() for i in range(model.nkey)]


def _rollout(model: mujoco.MjModel, qpos0: np.ndarray, *, gravity_comp: bool = False,
             ctrl: np.ndarray | None = None) -> dict:
    """Simulate DURATION seconds from rest at qpos0 and return what happened."""
    data = mujoco.MjData(model)
    data.qpos[:] = qpos0
    if ctrl is not None:
        data.ctrl[:] = ctrl
    mujoco.mj_forward(model, data)
    adr = arm_qpos_adr(model)
    energy_min, energy_rise, finite, max_speed, max_ncon = float("inf"), 0.0, True, 0.0, 0
    for _ in range(int(round(DURATION / model.opt.timestep))):
        if gravity_comp:
            mujoco.mj_step1(model, data)
            data.qfrc_applied[:] = data.qfrc_bias
            mujoco.mj_step2(model, data)
        else:
            mujoco.mj_step(model, data)
        if not (np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()):
            finite = False
            break
        energy = float(data.energy[0] + data.energy[1])
        energy_rise = max(energy_rise, energy - energy_min)
        energy_min = min(energy_min, energy)
        max_speed = max(max_speed, float(np.abs(data.qvel).max()))
        max_ncon = max(max_ncon, int(data.ncon))
    return {
        "finite": finite,
        "warnings": int(sum(w.number for w in data.warning)),
        "energy_rise": energy_rise,
        "arm_motion": np.abs(data.qpos[adr] - qpos0[adr]).tolist() if finite else None,
        "arm_final": data.qpos[adr].tolist() if finite else None,
        "max_speed": max_speed,
        "max_contacts": max_ncon,
    }


def _passive_copy(model: mujoco.MjModel, *, frictionless: bool = False) -> mujoco.MjModel:
    """A copy with actuation disabled and energy tracking on; optionally no arm damping or friction loss."""
    m, _ = load()
    m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_ACTUATION
    m.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_ENERGY
    if frictionless:
        dofs = arm_dof_adr(m)
        m.dof_damping[dofs] = 0.0
        m.dof_frictionloss[dofs] = 0.0
    return m


def check_zero_torque(model: mujoco.MjModel, rng: np.random.Generator) -> dict:
    m = _passive_copy(model)
    runs = [_rollout(m, q) for q in keyframe_poses(m) + sample_poses(m, N_ZERO_TORQUE_POSES, rng)]
    problems = []
    for i, r in enumerate(runs):
        if not r["finite"]:
            problems.append(f"run {i}: NaN or inf")
        if r["warnings"]:
            problems.append(f"run {i}: {r['warnings']} solver warnings")
        if r["energy_rise"] > ENERGY_TOL:
            problems.append(f"run {i}: energy rose by {r['energy_rise']:.2e} J")
    motion = np.array([r["arm_motion"] for r in runs if r["arm_motion"] is not None])
    return {
        "ok": not problems, "problems": problems, "runs": len(runs),
        "max_energy_rise_J": max(r["energy_rise"] for r in runs),
        "max_joint_motion_rad": motion.max(axis=0).tolist() if len(motion) else None,
        "median_joint_motion_rad": np.median(motion, axis=0).tolist() if len(motion) else None,
        "max_contacts": max(r["max_contacts"] for r in runs),
    }


def check_gravity_comp(model: mujoco.MjModel, rng: np.random.Generator) -> dict:
    poses = sample_poses(model, N_POSES, rng)
    out: dict = {"ok": True, "problems": []}
    for label, frictionless in (("as_shipped", False), ("no_damping_no_friction", True)):
        m = _passive_copy(model, frictionless=frictionless)
        runs = [_rollout(m, q, gravity_comp=True) for q in poses]
        bad = [i for i, r in enumerate(runs) if not r["finite"] or r["warnings"]]
        drift = np.array([r["arm_motion"] for r in runs if r["arm_motion"] is not None])
        worst = float(drift.max()) if len(drift) else float("inf")
        if bad:
            out["problems"].append(f"{label}: runs {bad} had NaN or solver warnings")
        if worst > DRIFT_TOL:
            out["problems"].append(f"{label}: joint drift {worst:.2e} rad exceeds {DRIFT_TOL:.0e}")
        out[label] = {"runs": len(runs), "max_drift_rad": worst,
                      "max_speed_rad_s": max(r["max_speed"] for r in runs)}
    # Control run: the same frictionless model without compensation must fall, or the test above proves nothing.
    free = _rollout(_passive_copy(model, frictionless=True), poses[0])
    out["uncompensated_motion_rad"] = float(np.max(free["arm_motion"])) if free["arm_motion"] else float("nan")
    if not out["uncompensated_motion_rad"] > 0.1:
        out["problems"].append("frictionless arm did not move without compensation; the test is not sensitive")
    out["ok"] = not out["problems"]
    return out


def check_move_and_hold(model: mujoco.MjModel, rng: np.random.Generator) -> dict:
    """From rest at home, command each target pose on the position actuators and read the error after DURATION."""
    m, _ = load()
    m.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_ENERGY
    adr = arm_qpos_adr(m)
    home = m.key("home").qpos.copy()
    problems, errors, contacts = [], [], 0
    for i, target in enumerate(sample_poses(m, N_POSES, rng)):
        ctrl = np.append(target[adr], 0.0)  # gripper open
        r = _rollout(m, home, ctrl=ctrl)
        if not r["finite"] or r["warnings"]:
            problems.append(f"target {i}: NaN or solver warnings")
            continue
        contacts = max(contacts, r["max_contacts"])
        errors.append(np.abs(np.array(r["arm_final"]) - target[adr]))
    err = np.array(errors)
    worst = float(err.max()) if len(err) else float("inf")
    if worst > HOLD_TOL:
        problems.append(f"final error {worst:.3f} rad exceeds {HOLD_TOL}")
    return {
        "ok": not problems, "problems": problems, "targets": len(errors),
        "max_error_rad": err.max(axis=0).tolist() if len(err) else None,
        "median_error_rad": np.median(err, axis=0).tolist() if len(err) else None,
        "max_contacts_on_the_way": contacts,
    }


def write_png(path: Path, rgb: np.ndarray) -> None:
    """Minimal 8-bit RGB PNG writer (stdlib only)."""
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(tag: bytes, payload: bytes) -> bytes:
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", zlib.crc32(tag + payload))

    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def check_render(model: mujoco.MjModel, out_dir: Path) -> dict:
    backend = os.environ.get("MUJOCO_GL", "")
    result: dict = {"ok": False, "problems": [], "MUJOCO_GL": backend}
    try:
        m, _ = load()
        m.vis.global_.offwidth, m.vis.global_.offheight = CAMERA_W, CAMERA_H
        data = mujoco.MjData(m)
        data.qpos[:] = m.key("parked").qpos
        mujoco.mj_forward(m, data)
        with mujoco.Renderer(m, height=CAMERA_H, width=CAMERA_W) as renderer:
            renderer.update_scene(data, camera=CAMERA)
            rgb = renderer.render().copy()
            try:
                from OpenGL import GL
                result["gl_renderer"] = (GL.glGetString(GL.GL_RENDERER) or b"").decode(errors="replace")
                result["gl_vendor"] = (GL.glGetString(GL.GL_VENDOR) or b"").decode(errors="replace")
            except Exception as e:  # the frame is what matters; the driver name is extra information
                result["gl_renderer"] = f"unknown ({e})"
    except Exception as e:
        result["problems"].append(f"render failed: {type(e).__name__}: {e}")
        return result
    if rgb.shape != (CAMERA_H, CAMERA_W, 3) or rgb.dtype != np.uint8:
        result["problems"].append(f"frame is {rgb.shape} {rgb.dtype}")
    if float(rgb.std()) < 1.0:
        result["problems"].append("frame is a single flat colour")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "msg_camera.png"
    write_png(path, rgb)
    name = result.get("gl_renderer", "").lower()
    result.update(ok=not result["problems"], image=str(path), pixel_std=float(rgb.std()),
                  software_rendering=any(s in name for s in ("llvmpipe", "softpipe", "swrast")))
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(REPO / "runs" / "m0"))
    ap.add_argument("--no-render", action="store_true", help="skip the camera frame (no GL needed)")
    args = ap.parse_args()
    out_dir = Path(args.out)

    model, compile_warnings = load()
    report = {"scene": str(SCENE.relative_to(REPO)), "duration_s": DURATION, "seed": SEED}
    checks = [
        ("structure", lambda: check_structure(model, compile_warnings)),
        ("zero-torque", lambda: check_zero_torque(model, np.random.default_rng([SEED, 1]))),
        ("gravity-comp", lambda: check_gravity_comp(model, np.random.default_rng([SEED, 2]))),
        ("move-and-hold", lambda: check_move_and_hold(model, np.random.default_rng([SEED, 3]))),
    ]
    if not args.no_render:
        checks.append(("render", lambda: check_render(model, out_dir)))

    ok = True
    for name, fn in checks:
        result = report[name] = fn()
        ok &= result["ok"]
        print(f"{'PASS' if result['ok'] else 'FAIL'}  {name}")
        for p in result["problems"]:
            print(f"        {p}")
        for key, value in result.items():
            if key not in ("ok", "problems", "joints", "actuators"):
                if isinstance(value, list) and all(isinstance(v, float) for v in value):
                    value = "[" + ", ".join(f"{v:.4g}" for v in value) + "]"
                elif isinstance(value, float):
                    value = f"{value:.4g}"
                print(f"        {key}: {value}")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2))
    print(f"\n{'M0 PASS' if ok else 'M0 FAIL'}  (report: {out_dir / 'report.json'})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
