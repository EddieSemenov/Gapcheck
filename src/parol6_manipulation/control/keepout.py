"""Cartesian keep-out: is a commanded arm pose clear of the static scene?

Two tests on one 7-D command (six joints [rad], then the normalised gripper):
  distance   every colliding geom of the moving arm is at least min_distance from every env_* geom of the scene
             (per-geom overrides allowed, e.g. the desk top, which the fingers must get close to)
  workspace  the TCP is over the desk top: inside its footprint and between z_min and z_max above its surface

It works on a private model of the robot plus the scene (sim/scene.py), so it never touches simulator state and
could run next to the real arm. Distances are MuJoCo's: env geoms carry a collision margin equal to their
minimum distance, so a "contact" is reported as soon as an arm geom comes closer than that. Meshes are tested
as their convex hulls, which errs on the safe side.

Settings live under "keepout" in configs/parol6_limits.json; from_config() returns None when it is disabled.
Metres and radians.
"""

from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np

from parol6_manipulation.sim.model import ARM_BODIES, ARM_JOINTS, FINGER_JOINTS, FINGER_TRAVEL, REPO, TCP_SITE, load_spec
from parol6_manipulation.sim.scene import PREFIX, BasePose, add_scene

LIMITS_FILE = REPO / "configs" / "parol6_limits.json"
DIST_MAX = 2.0


class Keepout:
    def __init__(self, scene: str | Path, base_pose: BasePose | None = None, *, min_distance: float = 0.02,
                 min_distance_by_geom: dict[str, float] | None = None, workspace: dict | None = None):
        """min_distance_by_geom: scene geom name (without the env_ prefix) -> its own minimum distance.
        workspace: {"over": scene geom name of a box, "z_min", "z_max", "edge_margin"}, or None for no box."""
        self.min_distance = float(min_distance)
        spec = load_spec()
        names = add_scene(spec, scene, base_pose)["geoms"]
        overrides = {PREFIX + k: float(v) for k, v in (min_distance_by_geom or {}).items()}
        unknown = sorted(set(overrides) - set(names))
        if unknown:
            raise ValueError(f"min_distance_by_geom names geoms that are not in the scene: {unknown}")
        self.margins = {n: overrides.get(n, self.min_distance) for n in names}
        for n, margin in self.margins.items():
            spec.geom(n).margin = margin
        self.model = m = spec.compile()
        self.data = mujoco.MjData(m)
        self.qadr = np.array([m.jnt_qposadr[m.joint(j).id] for j in ARM_JOINTS])
        self.fadr = np.array([m.jnt_qposadr[m.joint(j).id] for j in FINGER_JOINTS])
        self.site = m.site(TCP_SITE).id
        arm_bodies = {m.body(b).id for b in ARM_BODIES}
        self.arm_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] in arm_bodies
                          and (m.geom_contype[g] or m.geom_conaffinity[g])]
        self.env_geoms = [m.geom(n).id for n in names if m.geom(n).contype[0] or m.geom(n).conaffinity[0]]
        self._arm, self._env = set(self.arm_geoms), set(self.env_geoms)

        self.workspace = None
        if workspace is not None:
            over = m.geom(PREFIX + workspace["over"])
            if over.type[0] != mujoco.mjtGeom.mjGEOM_BOX:
                raise ValueError(f"workspace.over must name a box, got {workspace['over']!r}")
            self.workspace = {
                "pos": over.pos.copy(), "rot": m.geom_quat[over.id].copy(), "half": over.size.copy(),
                "z_min": float(workspace.get("z_min", 0.0)), "z_max": float(workspace.get("z_max", 1.0)),
                "edge_margin": float(workspace.get("edge_margin", 0.0)),
            }
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, self.workspace["rot"])
            self.workspace["R"] = R.reshape(3, 3)

    @classmethod
    def from_config(cls, path: Path = LIMITS_FILE, *, force: bool = False) -> "Keepout | None":
        """The keep-out described in the limits file; None if it is absent or disabled (force ignores "enabled")."""
        c = json.loads(Path(path).read_text()).get("keepout")
        if not c or not (c.get("enabled") or force):
            return None
        return cls(c["scene"], min_distance=c.get("min_distance", 0.02),
                   min_distance_by_geom={k: v for k, v in c.get("min_distance_by_geom", {}).items()},
                   workspace=c.get("workspace"))

    def _set(self, cmd: np.ndarray) -> None:
        cmd = np.asarray(cmd, dtype=np.float64)
        g = float(np.clip(cmd[6], 0.0, 1.0)) if cmd.size > 6 else 0.0
        self.data.qpos[self.qadr] = cmd[:6]
        self.data.qpos[self.fadr] = [-g * FINGER_TRAVEL, g * FINGER_TRAVEL]
        mujoco.mj_kinematics(self.model, self.data)

    def breach(self, cmd: np.ndarray) -> str | None:
        """Why this command is not allowed, or None if it is clear."""
        m, d = self.model, self.data
        self._set(cmd)
        if self.workspace is not None:
            w = self.workspace
            local = w["R"].T @ (d.site_xpos[self.site] - w["pos"])
            height = local[2] - w["half"][2]
            if (np.abs(local[:2]) > w["half"][:2] - w["edge_margin"]).any():
                return "workspace: TCP is not over the desk"
            if not w["z_min"] <= height <= w["z_max"]:
                return f"workspace: TCP is {height:.3f} m above the desk (allowed {w['z_min']} to {w['z_max']})"
        mujoco.mj_collision(m, d)
        for c in d.contact[:d.ncon]:
            if (c.geom1 in self._arm and c.geom2 in self._env) or (c.geom2 in self._arm and c.geom1 in self._env):
                a, e = (c.geom1, c.geom2) if c.geom1 in self._arm else (c.geom2, c.geom1)
                name = m.geom(e).name
                return (f"distance: {m.body(m.geom_bodyid[a]).name} is {c.dist:.3f} m from {name} "
                        f"(minimum {self.margins[name]})")
        return None

    def clear(self, cmd: np.ndarray) -> bool:
        return self.breach(cmd) is None

    def clearance(self, cmd: np.ndarray) -> tuple[float, str, str]:
        """Smallest (distance - that geom's minimum distance) over all arm/scene pairs, with the pair. Negative
        means a breach. Exact but slow (every pair); for reports and tests, not for the control loop."""
        m, d = self.model, self.data
        self._set(cmd)
        best = (DIST_MAX, "", "")
        for e in self.env_geoms:
            name = m.geom(e).name
            for a in self.arm_geoms:
                dist = mujoco.mj_geomDistance(m, d, a, e, DIST_MAX, None) - self.margins[name]
                if dist < best[0]:
                    best = (float(dist), m.body(m.geom_bodyid[a]).name, name)
        return best
