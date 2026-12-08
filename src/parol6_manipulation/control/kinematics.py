"""Forward kinematics and damped-least-squares IK for the PAROL6 TCP.

The solver follows the one in Eddie's Reality Check policy (cre-a-team-policy/policy/kin.py): damped least squares
on TCP position and orientation error. Here the forward kinematics and Jacobian come from MuJoCo on a private
copy of the robot model, so the policy side never touches the simulator's state.

TCP frame (site "tcp"): z is the approach direction (out of the gripper), y is the axis the jaws move along,
the fingertips are 11 mm beyond the origin along z. Radians and metres throughout.

Joint limits: the MJCF ranges intersected with configs/parol6_limits.json, so IK never plans a pose that the
environment or the safety filter would clamp.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from parol6_manipulation.sim.model import ARM_JOINTS, CAMERA, TCP_SITE, load_model

DOWN = np.array([0.0, 0.0, -1.0])
LIMITS_FILE = Path(__file__).resolve().parents[3] / "configs" / "parol6_limits.json"


def topdown_rotation(yaw: float) -> np.ndarray:
    """TCP orientation pointing straight down with the jaw axis at angle `yaw` from world x."""
    y = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    z = DOWN
    return np.column_stack([np.cross(y, z), y, z])


def rotation_error(R_target: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Rotation vector (world frame) that takes R to R_target."""
    Re = R_target @ R.T
    cos = np.clip((np.trace(Re) - 1.0) / 2.0, -1.0, 1.0)
    angle = np.arccos(cos)
    axis = np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]])
    n = np.linalg.norm(axis)
    if n < 1e-9:
        if angle < 1e-6:
            return np.zeros(3)
        # Half turn: the axis is the eigenvector of Re with eigenvalue 1.
        w, v = np.linalg.eigh((Re + Re.T) / 2.0)
        return np.pi * v[:, int(np.argmax(w))]
    return axis / n * angle


@dataclass
class IKResult:
    q: np.ndarray
    ok: bool
    pos_error: float  # m
    rot_error: float  # rad
    iterations: int


class Kinematics:
    def __init__(self, model: mujoco.MjModel | None = None, limits_file: Path | None = LIMITS_FILE):
        self.model = model if model is not None else load_model()
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.qadr = np.array([m.jnt_qposadr[m.joint(j).id] for j in ARM_JOINTS])
        self.dadr = np.array([m.jnt_dofadr[m.joint(j).id] for j in ARM_JOINTS])
        self.site = m.site(TCP_SITE).id
        self.cam = m.camera(CAMERA).id
        lo, hi = [], []
        for j in ARM_JOINTS:
            jid = m.joint(j).id
            limited = bool(m.jnt_limited[jid])
            lo.append(m.jnt_range[jid][0] if limited else -np.inf)
            hi.append(m.jnt_range[jid][1] if limited else np.inf)
        self.lower, self.upper = np.array(lo), np.array(hi)
        if limits_file is not None:
            c = json.loads(Path(limits_file).read_text())
            self.lower = np.maximum(self.lower, np.array(c["position_min"], dtype=np.float64))
            self.upper = np.minimum(self.upper, np.array(c["position_max"], dtype=np.float64))

    def _set(self, q: np.ndarray) -> None:
        self.data.qpos[:] = 0.0
        self.data.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)

    def tcp(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """TCP position and rotation matrix in the world frame."""
        self._set(q)
        return self.data.site_xpos[self.site].copy(), self.data.site_xmat[self.site].reshape(3, 3).copy()

    def camera(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Camera position and rotation (MuJoCo convention: looks along -z, x right, y up)."""
        self._set(q)
        mujoco.mj_camlight(self.model, self.data)
        return self.data.cam_xpos[self.cam].copy(), self.data.cam_xmat[self.cam].reshape(3, 3).copy()

    def jacobian(self, q: np.ndarray) -> np.ndarray:
        """6x6 TCP Jacobian: rows 0-2 linear, 3-5 angular, world frame."""
        self._set(q)
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self.site)
        return np.vstack([jacp[:, self.dadr], jacr[:, self.dadr]])

    def ik(self, q0: np.ndarray, pos: np.ndarray, R_target: np.ndarray | None = None, *,
           axis_target: np.ndarray | None = None, iters: int = 200, pos_tol: float = 2e-4, rot_tol: float = 2e-3,
           damping: float = 1e-3, rot_weight: float = 0.3, max_step: float = 0.2, margin: float = 0.02) -> IKResult:
        """Solve for joint angles that put the TCP at `pos`.

        Orientation: give R_target for a full orientation, or axis_target (unit vector) to point the TCP z axis
        along it and leave the rotation about that axis free, or neither for position only.
        Joint limits are respected with `margin` rad to spare.
        """
        q = np.array(q0, dtype=np.float64)
        lower, upper = self.lower + margin, self.upper - margin
        q = np.clip(q, lower, upper)
        pos = np.asarray(pos, dtype=np.float64)
        ep, er = np.inf, np.inf
        for it in range(iters):
            p, R = self.tcp(q)
            e_pos = pos - p
            if R_target is not None:
                e_rot = rotation_error(R_target, R)
            elif axis_target is not None:
                z = R[:, 2]
                c = np.cross(z, axis_target)
                s, d = np.linalg.norm(c), float(z @ axis_target)
                e_rot = c / s * np.arctan2(s, d) if s > 1e-9 else np.zeros(3)
                if s <= 1e-9 and d < 0:  # pointing exactly the wrong way: turn about any perpendicular axis
                    e_rot = np.pi * R[:, 0]
            else:
                e_rot = np.zeros(3)
            ep, er = float(np.linalg.norm(e_pos)), float(np.linalg.norm(e_rot))
            if ep < pos_tol and er < rot_tol:
                return IKResult(q, True, ep, er, it)
            J = self.jacobian(q)
            err = np.concatenate([e_pos, rot_weight * e_rot])
            J[3:] *= rot_weight
            if R_target is None and axis_target is None:
                J, err = J[:3], err[:3]
            dq = J.T @ np.linalg.solve(J @ J.T + damping * np.eye(len(err)), err)
            biggest = np.abs(dq).max()
            if biggest > max_step:
                dq *= max_step / biggest
            q = np.clip(q + dq, lower, upper)
        return IKResult(q, False, ep, er, iters)

    def ik_best(self, q0: np.ndarray, pos: np.ndarray, R_target: np.ndarray | None = None, *,
                axis_target: np.ndarray | None = None, seeds: list[np.ndarray] | None = None, **kwargs) -> IKResult:
        """Run ik() from q0 and from extra seeds; return the solution closest to q0 (or the best failure)."""
        best: IKResult | None = None
        for start in [np.asarray(q0)] + list(seeds or []):
            r = self.ik(start, pos, R_target, axis_target=axis_target, **kwargs)
            if r.ok:
                r_cost = float(np.abs(r.q - q0).max())
                if best is None or not best.ok or r_cost < float(np.abs(best.q - q0).max()):
                    best = r
            elif best is None or (not best.ok and r.pos_error < best.pos_error):
                best = r
        assert best is not None
        return best
