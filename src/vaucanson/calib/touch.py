"""Touch-point calibration: where the arm base really is, from the arm's own joint readings.

Procedure on the arm (done by Eddie, logged by hardware/touch_log.py): bring the tool tip onto N points whose
positions are known in some reference frame (the printed board is the obvious one), and record the reported
joint angles at each. This module then fits, by least squares:

- the arm base pose in the reference frame (planar: x, y, z, yaw; or all six degrees of freedom),
- the tool-tip offset in the TCP frame (the real jaw tip against the model's `tcp` site),
- optionally a constant offset on chosen joints (a wrong homing zero).

Model, for touch i with reported joints q_i and offsets o:

    p_i = R_base @ (tcp_pos(q_i + o) + tcp_rot(q_i + o) @ tip) + t_base

It reads logs only. Nothing here talks to the arm (hard rule 1).

Not every parameter can be seen from every set of touches. If every touch points the gripper straight down,
the tip offset along the approach axis cannot be told apart from the base height, and joint offsets trade
against the base pose unless the touches spread over the workspace. The fit reports a standard error per
parameter and warns about the ones the data does not pin down; fix those with `fix=` or add tilted touches.

The idea of letting the arm measure its own scene is from Micah Zinnerman's "Sim to real on one desk" talk
(NVIDIA Robotics Office Hours, December 2026), where a base placed by eye was 40 degrees out. No code from it.

    PYTHONPATH=src .venv/bin/python -m vaucanson.calib.touch <touch_log.json>
    PYTHONPATH=src .venv/bin/python -m vaucanson.calib.touch --synthetic      # recovery check, PASS or FAIL

Metres and radians in files and code; the printed report uses millimetres and degrees.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from vaucanson.control.kinematics import Kinematics
from vaucanson.sim.chess import BOARD_THICKNESS, parse_square, square_centre
from vaucanson.sim.model import ARM_JOINTS, REPO

DEFAULT_TIP = np.array([0.0, 0.0, 0.011])  # the model's fingertips: 11 mm beyond the TCP origin along z
# A parameter whose standard error is above this is reported as not determined by the data.
WEAK_M = 0.005
WEAK_RAD = float(np.radians(2.0))


@dataclass
class Touch:
    name: str
    p: np.ndarray  # (3,) the touched point in the reference frame, m
    q: np.ndarray  # (6,) reported joint angles, rad, MJCF convention


@dataclass
class TouchFit:
    params: dict[str, float]  # every parameter, fitted or fixed, by name
    fitted: list[str]
    stderr: dict[str, float]  # standard error of each fitted parameter (inf when unobservable)
    residual_m: np.ndarray  # (N,) distance between model and touched point, after the fit
    residual_before_m: np.ndarray  # (N,) the same at the starting values
    names: list[str]
    full: bool
    weak: list[str] = field(default_factory=list)
    converged: bool = True

    @property
    def rms_m(self) -> float:
        return float(np.sqrt(np.mean(self.residual_m ** 2)))

    @property
    def rms_before_m(self) -> float:
        return float(np.sqrt(np.mean(self.residual_before_m ** 2)))

    def base_rotation(self) -> np.ndarray:
        return _rotation(self.params, self.full)

    def base_position(self) -> np.ndarray:
        return np.array([self.params["base_x"], self.params["base_y"], self.params["base_z"]])

    def reference_in_base(self) -> tuple[np.ndarray, np.ndarray]:
        """Pose of the reference frame seen from the arm base (the world frame of this repo)."""
        R = self.base_rotation()
        return -R.T @ self.base_position(), R.T

    def to_json(self) -> dict:
        pos, R = self.reference_in_base()
        return {
            "_comment": "Metres and radians. base_*: the arm base in the reference frame. tip_*: tool tip in the "
                        "TCP frame. off_*: constant added to a reported joint angle. stderr: one standard "
                        "error, from the residuals; null means the touches do not determine that parameter.",
            "params": self.params, "fitted": self.fitted,
            "stderr": {k: (None if not np.isfinite(v) else v) for k, v in self.stderr.items()},
            "weak": self.weak, "full_rotation": self.full, "converged": self.converged,
            "rms_m": self.rms_m, "rms_before_m": self.rms_before_m,
            "residual_m": dict(zip(self.names, self.residual_m.tolist())),
            "reference_in_base": {"xyz": pos.tolist(), "yaw": float(np.arctan2(R[1, 0], R[0, 0]))},
        }


def _rotvec(v: np.ndarray) -> np.ndarray:
    angle = float(np.linalg.norm(v))
    if angle < 1e-12:
        return np.eye(3)
    k = v / angle
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def _rotation(p: dict[str, float], full: bool) -> np.ndarray:
    c, s = np.cos(p["base_yaw"]), np.sin(p["base_yaw"])
    Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    if not full:
        return Rz
    # Yaw first, then a small tilt as a rotation vector about the reference x and y axes.
    return _rotvec(np.array([p["base_tilt_x"], p["base_tilt_y"], 0.0])) @ Rz


def parameter_names(full: bool) -> list[str]:
    names = ["base_x", "base_y", "base_z", "base_yaw"]
    if full:
        names += ["base_tilt_x", "base_tilt_y"]
    names += ["tip_x", "tip_y", "tip_z"]
    return names + [f"off_{j}" for j in ARM_JOINTS]


def predict(kin: Kinematics, touches: list[Touch], p: dict[str, float], full: bool) -> np.ndarray:
    """(N, 3) where the model puts the tool tip, in the reference frame."""
    R = _rotation(p, full)
    t = np.array([p["base_x"], p["base_y"], p["base_z"]])
    tip = np.array([p["tip_x"], p["tip_y"], p["tip_z"]])
    off = np.array([p[f"off_{j}"] for j in ARM_JOINTS])
    out = np.empty((len(touches), 3))
    for i, touch in enumerate(touches):
        pos, rot = kin.tcp(touch.q + off)
        out[i] = R @ (pos + rot @ tip) + t
    return out


def fit_touches(touches: list[Touch], *, full: bool = False, joint_offsets: tuple[str, ...] = (),
                fix: tuple[str, ...] = (), start: dict[str, float] | None = None,
                kin: Kinematics | None = None, iters: int = 100) -> TouchFit:
    """Least-squares fit (Levenberg-Marquardt, numerical Jacobian).

    full: fit a base tilt as well as its yaw. joint_offsets: joints whose zero offset is fitted (none by
    default). fix: parameter names held at their starting value. start: starting values by name; anything
    missing starts at zero, the tip at the model's fingertip. Limits are not applied to q + offset.
    """
    # No joint limits here: a reported angle plus a fitted offset may sit just outside the nominal range.
    kin = kin if kin is not None else Kinematics(limits_file=None)
    names = parameter_names(full)
    unknown = [j for j in joint_offsets if j not in ARM_JOINTS] + [f for f in fix if f not in names]
    if unknown:
        raise ValueError(f"unknown joint or parameter: {unknown}; parameters are {names}")
    p = dict.fromkeys(names, 0.0)
    p.update(tip_x=DEFAULT_TIP[0], tip_y=DEFAULT_TIP[1], tip_z=DEFAULT_TIP[2])
    p.update(start or {})
    fitted = [n for n in names if n not in fix and (not n.startswith("off_") or n[4:] in joint_offsets)]
    if 3 * len(touches) < len(fitted):
        raise ValueError(f"{len(touches)} touches give {3 * len(touches)} equations for {len(fitted)} unknowns")
    target = np.array([t.p for t in touches])

    def residual(x: np.ndarray) -> np.ndarray:
        trial = dict(p)
        trial.update(zip(fitted, x))
        return (predict(kin, touches, trial, full) - target).ravel()

    def jacobian(x: np.ndarray) -> np.ndarray:
        J = np.empty((3 * len(touches), len(x)))
        for k in range(len(x)):
            h = np.zeros(len(x))
            h[k] = 1e-6
            J[:, k] = (residual(x + h) - residual(x - h)) / 2e-6
        return J

    x = np.array([p[n] for n in fitted])
    r = residual(x)
    before = np.linalg.norm(r.reshape(-1, 3), axis=1)
    lam, converged = 1e-3, False
    for _ in range(iters):
        J = jacobian(x)
        A, g = J.T @ J, J.T @ r
        step = np.linalg.lstsq(A + lam * np.diag(np.diag(A) + 1e-12), -g, rcond=None)[0]
        r_new = residual(x + step)
        if r_new @ r_new < r @ r:
            done = np.abs(step).max() < 1e-10
            x, r, lam = x + step, r_new, max(lam / 3, 1e-9)
            if done:
                converged = True
                break
        else:
            lam *= 5
            if lam > 1e9:
                converged = True  # no downhill step left
                break
    p.update(zip(fitted, x.tolist()))

    # Standard errors from the residual variance. A direction the touches do not constrain shows up as a
    # singular value near zero; every parameter with weight in such a direction is marked unobservable.
    J = jacobian(x)
    dof = max(3 * len(touches) - len(fitted), 1)
    sigma2 = float(r @ r) / dof
    _, s, Vt = np.linalg.svd(J, full_matrices=False)
    ok = s > s.max() * 1e-7
    var = sigma2 * ((Vt[ok].T / s[ok]) ** 2).sum(axis=1)
    blind = (np.abs(Vt[~ok]) > 1e-3).any(axis=0) if (~ok).any() else np.zeros(len(x), dtype=bool)
    stderr = {n: (float("inf") if blind[k] else float(np.sqrt(var[k]))) for k, n in enumerate(fitted)}
    weak = [n for n in fitted if stderr[n] > (WEAK_RAD if _is_angle(n) else WEAK_M)]
    return TouchFit(params=p, fitted=fitted, stderr=stderr, residual_m=np.linalg.norm(r.reshape(-1, 3), axis=1),
                    residual_before_m=before, names=[t.name for t in touches], full=full, weak=weak,
                    converged=converged)


def _is_angle(name: str) -> bool:
    return name.startswith("off_") or name in ("base_yaw", "base_tilt_x", "base_tilt_y")


# -- reference points and log files ------------------------------------------------------------------------
def board_point(square: str) -> np.ndarray:
    """Centre of a square on the board's top surface, in the board frame: origin at the board centre on the
    surface it lies on, x along the ranks (rank 1 nearest the robot), y along the files, z up."""
    xy = square_centre(*parse_square(square), np.zeros(2), 0.0)
    return np.array([xy[0], xy[1], BOARD_THICKNESS])


def load_log(path: Path) -> tuple[list[Touch], dict]:
    """A touch log: {"frame": ..., "touches": [{"name": ..., "q": [6 rad], "p": [x, y, z]}]}.
    "p" may be left out when "name" is a board square; the point is then that square's centre."""
    doc = json.loads(Path(path).read_text())
    touches = []
    for t in doc["touches"]:
        p = np.array(t["p"], dtype=np.float64) if "p" in t else board_point(t["name"])
        q = np.array(t["q"], dtype=np.float64)
        if q.shape != (6,) or p.shape != (3,):
            raise ValueError(f"touch {t.get('name')!r}: need 6 joint angles and a 3-vector point")
        if np.abs(q).max() > 2 * np.pi + 1e-6:
            raise ValueError(f"touch {t.get('name')!r}: joint angles look like degrees; the log is in radians")
        touches.append(Touch(str(t["name"]), p, q))
    return touches, doc


def print_fit(fit: TouchFit) -> None:
    def show(name: str) -> str:
        v, angle = fit.params[name], _is_angle(name)
        text = f"{np.degrees(v):9.3f} deg" if angle else f"{1000 * v:9.2f} mm "
        if name not in fit.fitted:
            return f"  {name:<22}{text}   fixed"
        e = fit.stderr[name]
        err = "not determined" if not np.isfinite(e) else \
            (f"+-{np.degrees(e):.3f} deg" if angle else f"+-{1000 * e:.2f} mm")
        return f"  {name:<22}{text}   {err}{'   WEAK' if name in fit.weak else ''}"

    for name in parameter_names(fit.full):
        if name in fit.fitted or not name.startswith("off_"):
            print(show(name))
    print(f"  residual: rms {1000 * fit.rms_before_m:.2f} mm at the start, {1000 * fit.rms_m:.2f} mm after the fit; "
          f"worst {1000 * fit.residual_m.max():.2f} mm at {fit.names[int(fit.residual_m.argmax())]}")
    pos, R = fit.reference_in_base()
    print(f"  reference frame seen from the base: xyz {np.round(1000 * pos, 1)} mm, "
          f"yaw {np.degrees(np.arctan2(R[1, 0], R[0, 0])):.2f} deg")
    if fit.weak:
        print(f"  WARNING: the touches do not pin down {fit.weak}. Add touches with the wrist tilted and spread "
              "over the workspace, or hold these with --fix.")
    if not fit.converged:
        print("  WARNING: the fit did not converge.")


# -- synthetic recovery check ------------------------------------------------------------------------------
SYNTHETIC_TRUTH = {
    "base_x": -0.214, "base_y": 0.012, "base_z": -0.003, "base_yaw": float(np.radians(50.0)),
    "tip_x": 0.002, "tip_y": -0.001, "tip_z": 0.019,
    "off_shoulder_joint": float(np.radians(0.8)), "off_elbow_joint": float(np.radians(-0.6)),
}


def synthetic_touches(n: int = 12, *, noise_m: float = 0.0005, tilt_deg: float = 25.0, seed: int = 0,
                      truth: dict[str, float] | None = None, kin: Kinematics | None = None) -> list[Touch]:
    """Touches generated from a hidden truth: arm poses over the board with the wrist tilted up to tilt_deg from
    straight down, the touched point computed from the truth, then noise added to the point."""
    kin = kin if kin is not None else Kinematics(limits_file=None)
    solver = Kinematics()  # limits on: only poses the real arm could take
    rng = np.random.default_rng(seed)
    names = parameter_names(False)
    p = dict.fromkeys(names, 0.0)
    p.update(truth if truth is not None else SYNTHETIC_TRUTH)
    off = np.array([p[f"off_{j}"] for j in ARM_JOINTS])
    touches: list[Touch] = []
    q_seed = np.array([0.0, 0.183187, -0.020416, 0.0, -1.36719, 0.0])
    while len(touches) < n:
        xyz = [rng.uniform(0.14, 0.28), rng.uniform(-0.08, 0.08), rng.uniform(0.02, 0.06)]
        tilt, around = np.radians(rng.uniform(0, tilt_deg)), rng.uniform(0, 2 * np.pi)
        axis = np.array([np.sin(tilt) * np.cos(around), np.sin(tilt) * np.sin(around), -np.cos(tilt)])
        r = solver.ik(q_seed, xyz, axis_target=axis)
        if not r.ok:
            continue
        reported = r.q - off  # the arm stands at r.q and reports this
        point = predict(kin, [Touch("", np.zeros(3), reported)], p, False)[0]
        touches.append(Touch(f"s{len(touches)}", point + rng.normal(0.0, noise_m, 3), reported))
    return touches


def synthetic_check() -> bool:
    """Hidden base pose 50 degrees out, tip offset and two joint offsets; are they recovered from noisy touches?

    The base position and the tip offset partly trade against each other, so single parameters are only good
    to about their standard error. What the arm needs is where the tip ends up, so the check is on that: the
    fitted model must predict the tip at 50 fresh poses, and each parameter must sit within 4 standard errors."""
    ok = True
    kin = Kinematics(limits_file=None)
    for label, n, joints in [("base and tip, joint offsets known", 12, ()),
                             ("base, tip, shoulder and elbow offsets", 24, ("shoulder_joint", "elbow_joint"))]:
        t = dict(SYNTHETIC_TRUTH) if joints else {k: v for k, v in SYNTHETIC_TRUTH.items() if not k.startswith("off_")}
        full_truth = {**dict.fromkeys(parameter_names(False), 0.0), **t}
        fit = fit_touches(synthetic_touches(n, truth=t, kin=kin), joint_offsets=joints, kin=kin)
        fresh = synthetic_touches(50, noise_m=0.0, truth=t, seed=1, kin=kin)
        miss = np.linalg.norm(predict(kin, fresh, fit.params, False) - predict(kin, fresh, full_truth, False), axis=1)
        sigmas = max(abs(fit.params[k] - t[k]) / fit.stderr[k] for k in t)
        passed = bool(np.median(miss) <= 0.001 and miss.max() <= 0.002 and sigmas <= 4.0 and fit.converged
                      and not fit.weak)
        ok &= passed
        print(f"{'PASS' if passed else 'FAIL'}  {label}: {n} touches with 0.5 mm noise. Tip at 50 fresh poses: "
              f"median {1000 * np.median(miss):.2f} mm (limit 1), worst {1000 * miss.max():.2f} mm (limit 2). "
              f"Parameters within {sigmas:.1f} standard errors (limit 4). Fit rms {1000 * fit.rms_before_m:.0f} -> "
              f"{1000 * fit.rms_m:.2f} mm")
    flat = synthetic_touches(12, tilt_deg=0.0, kin=kin,
                             truth={k: v for k, v in SYNTHETIC_TRUTH.items() if not k.startswith("off_")})
    fit = fit_touches(flat, kin=kin)
    passed = "tip_z" in fit.weak and "base_z" in fit.weak
    ok &= passed
    print(f"{'PASS' if passed else 'FAIL'}  straight-down touches only: tip_z and base_z are reported as not "
          f"determined (weak: {fit.weak})")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("log", nargs="?", help="touch log (JSON)")
    ap.add_argument("--synthetic", action="store_true", help="run the recovery check on generated touches")
    ap.add_argument("--full", action="store_true", help="also fit a base tilt")
    ap.add_argument("--joint-offsets", default="", help="comma-separated joints whose zero offset is fitted")
    ap.add_argument("--fix", default="", help="comma-separated parameters to hold at their starting value")
    ap.add_argument("--out", default=str(REPO / "runs" / "calib" / "touch_fit.json"))
    args = ap.parse_args()
    if args.synthetic:
        ok = synthetic_check()
        print("CALIB PASS" if ok else "CALIB FAIL")
        return 0 if ok else 1
    if not args.log:
        ap.error("give a touch log, or --synthetic")
    touches, doc = load_log(Path(args.log))
    split = lambda s: tuple(x for x in s.split(",") if x)  # noqa: E731
    fit = fit_touches(touches, full=args.full, joint_offsets=split(args.joint_offsets), fix=split(args.fix))
    print(f"{len(touches)} touches, reference frame {doc.get('frame', '?')!r}")
    print_fit(fit)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"log": str(args.log), "frame": doc.get("frame"), **fit.to_json()}, indent=2))
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
