"""Pawn-on-a-board placement environment for the PAROL6 with the MSG gripper.

Scene: a 6x6 board of 28 mm squares lying on the table in front of the arm, and up to four pawns (14 mm base,
40 mm tall). The pawns have the shape in sim/pieces.py, which is also the printable part; `piece="cylinder"`
gives the plain 14 mm cylinders used before 2026-12-10. A task instance: "Move the pawn from b2 to d4."

Board squares: files a..f run along the board's local y, ranks 1..6 along its local x; rank 1 is nearest the
robot. With the board unrotated, local x is world x (away from the robot) and local y is world y.

Success: the goal pawn stands upright and at rest with its centre within POS_TOL of the target square's
centre, the fingers are not touching it, no distractor has moved more than DISTRACTOR_TOL, and all of that has
held for HOLD_STEPS consecutive control steps.

Everything random is drawn from streams keyed by (seed, name), so one seed always gives the same episode.
"""

from __future__ import annotations

import hashlib
import json
import zlib
from pathlib import Path

import mujoco
import numpy as np

from vaucanson.sim.env import DT, Action, Observation, StepResult, Task
from vaucanson.sim.model import (
    ARM_ACTUATORS, ARM_JOINTS, CAMERA, DEFAULT_GRIP_FORCE, FINGER_JOINTS, FINGER_TRAVEL, GRIPPER_ACTUATOR, REPO, TCP_SITE, load_spec,
)
from vaucanson.sim.pieces import PIECES, PLA_DENSITY
from vaucanson.sim.scene import BasePose, add_scene

N_SQUARES = 6
SQUARE = 0.028
BOARD_THICKNESS = 0.004
BOARD_CENTRE = np.array([0.21, 0.0])
FILES = "abcdef"

PAWN_RADIUS = 0.007
PAWN_HEIGHT = 0.040
PAWN_MASS = 0.008
N_PAWNS = 4

# Arm start pose: TCP 0.16 m above the board centre, pointing straight down.
READY_Q = np.array([0.0, 0.183187, -0.020416, 0.0, -1.36719, 0.0])

EPISODE_SECONDS = 30.0
SETTLE_STEPS = 10
HOLD_STEPS = 10
POS_TOL = SQUARE / 4  # 7 mm
UPRIGHT_COS = float(np.cos(np.radians(10.0)))
REST_SPEED = 0.01  # m/s
DISTRACTOR_TOL = 0.010

# Variation ranges.
BOARD_XY_JITTER = 0.005
BOARD_YAW_JITTER = float(np.radians(5.0))
PIECE_XY_JITTER = 0.003

LIMITS_FILE = REPO / "configs" / "parol6_limits.json"
TASKS_FILE = REPO / "configs" / "tasks.json"


def load_tasks(path: Path = TASKS_FILE) -> list[Task]:
    return [Task(**t) for t in json.loads(Path(path).read_text())["tasks"]]


def stream(seed: int, task: str, name: str) -> np.random.Generator:
    """Independent random stream for one mechanism of one episode of one task."""
    return np.random.default_rng([int(seed), zlib.crc32(task.encode()), zlib.crc32(name.encode())])


def square_name(file: int, rank: int) -> str:
    return f"{FILES[file]}{rank + 1}"


def parse_square(name: str) -> tuple[int, int]:
    name = name.strip().lower()
    if len(name) != 2 or name[0] not in FILES or not name[1].isdigit() or not 1 <= int(name[1]) <= N_SQUARES:
        raise ValueError(f"not a square on this board: {name!r}")
    return FILES.index(name[0]), int(name[1]) - 1


def square_centre(file: int, rank: int, board_xy: np.ndarray, board_yaw: float) -> np.ndarray:
    """World xy of a square's centre."""
    local = np.array([(rank - (N_SQUARES - 1) / 2) * SQUARE, (file - (N_SQUARES - 1) / 2) * SQUARE])
    c, s = np.cos(board_yaw), np.sin(board_yaw)
    return np.asarray(board_xy) + np.array([c * local[0] - s * local[1], s * local[0] + c * local[1]])


def _add_piece(spec: mujoco.MjSpec, body, i: int, piece: str, rgba: list[float]) -> None:
    """Geoms of pawn i. The body origin is at mid-height for every shape, so placement code is shape-blind.
    Collision geoms are named pawn_<i>_geom, pawn_<i>_geom1, ...; the first name is the cylinder's old one."""
    contact = dict(condim=4, friction=[1.0, 0.005, 0.0001])
    if piece == "cylinder":
        body.add_geom(name=f"pawn_{i}_geom", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                      size=[PAWN_RADIUS, PAWN_HEIGHT / 2, 0], mass=PAWN_MASS, rgba=rgba, **contact)
        return
    if piece not in PIECES:
        raise ValueError(f"unknown piece {piece!r}; known: cylinder, {', '.join(sorted(PIECES))}")
    shape = PIECES[piece]
    mid = shape.height / 2
    mesh = f"{piece}_visual"
    if mesh not in {m.name for m in spec.meshes}:
        verts, faces = shape.mesh(origin_height=mid)
        spec.add_mesh(name=mesh, uservert=verts.ravel().tolist(), userface=faces.ravel().tolist())
    hidden = [*rgba[:3], 0.0]  # collision shapes are not drawn; the mesh is
    parts = [(mujoco.mjtGeom.mjGEOM_CYLINDER, [r, half, 0], z - mid) for z, half, r in shape.slices()]
    parts.append((mujoco.mjtGeom.mjGEOM_SPHERE, [shape.head_radius, 0, 0], shape.head_centre - mid))
    for k, (kind, size, z) in enumerate(parts):
        body.add_geom(name=f"pawn_{i}_geom{k or ''}", type=kind, size=size, pos=[0, 0, z], density=PLA_DENSITY,
                      rgba=hidden, group=3, **contact)
    body.add_geom(name=f"pawn_{i}_visual", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh, rgba=rgba,
                  contype=0, conaffinity=0, mass=0)


def build_spec(scene: str | Path | None = None, base_pose: BasePose | None = None,
               piece: str = "pawn") -> mujoco.MjSpec:
    """The robot, board and pawns. With a scene (see sim/scene.py), also its static env_* geoms; then the floor
    drops to the real floor and unused pawns wait there, under the arm base, instead of beside the board."""
    spec = load_spec(gravity_feedforward=True, grip_force=DEFAULT_GRIP_FORCE)
    park_z = 0.0
    if scene is not None:
        floor_z = add_scene(spec, scene, base_pose)["floor_z"]
        park_z = floor_z if floor_z is not None else 0.0
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10.0

    half = N_SQUARES * SQUARE / 2
    board = spec.worldbody.add_body(name="board", mocap=True, pos=[*BOARD_CENTRE, 0.0])
    board.add_geom(name="board_slab", type=mujoco.mjtGeom.mjGEOM_BOX,
                   size=[half + 0.006, half + 0.006, BOARD_THICKNESS / 2], pos=[0, 0, BOARD_THICKNESS / 2],
                   rgba=[0.25, 0.2, 0.15, 1])
    for rank in range(N_SQUARES):
        for file in range(N_SQUARES):
            dark = (rank + file) % 2 == 0
            board.add_geom(
                name=f"square_{square_name(file, rank)}", type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[SQUARE / 2, SQUARE / 2, 0.0002],
                pos=[(rank - (N_SQUARES - 1) / 2) * SQUARE, (file - (N_SQUARES - 1) / 2) * SQUARE,
                     BOARD_THICKNESS + 0.0002],
                rgba=[0.2, 0.35, 0.25, 1] if dark else [0.9, 0.88, 0.8, 1], contype=0, conaffinity=0)
    for i in range(N_PAWNS):
        park = [-0.3, -0.15 + 0.1 * i, PAWN_HEIGHT / 2] if scene is None else \
            [0.0, -0.15 + 0.1 * i, park_z + PAWN_HEIGHT / 2]
        pawn = spec.worldbody.add_body(name=f"pawn_{i}", pos=park)
        pawn.add_freejoint(name=f"pawn_{i}_joint")
        _add_piece(spec, pawn, i, piece, [0.85, 0.3, 0.1, 1] if i == 0 else [0.15, 0.15, 0.6, 1])
    return spec


class ChessEnv:
    """Implements the Env protocol in sim/env.py."""

    def __init__(self, *, render: bool = False, image_size: tuple[int, int] = (360, 640),
                 scene: str | Path | None = None, base_pose: BasePose | None = None, piece: str = "pawn"):
        """scene: a name under assets/scenes/ or a scene directory; None (default) is the bare table.
        base_pose: the arm base in the scene's room frame; None reads configs/room.json.
        piece: "pawn" (sim/pieces.py) or "cylinder"."""
        self.scene, self.piece = scene, piece
        self.model = build_spec(scene, base_pose, piece).compile()
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.substeps = int(round(DT / m.opt.timestep))
        self.max_steps = int(round(EPISODE_SECONDS / DT))
        self.qadr = np.array([m.jnt_qposadr[m.joint(j).id] for j in ARM_JOINTS])
        self.dadr = np.array([m.jnt_dofadr[m.joint(j).id] for j in ARM_JOINTS])
        self.finger_qadr = np.array([m.jnt_qposadr[m.joint(j).id] for j in FINGER_JOINTS])
        self.arm_act = np.array([m.actuator(a).id for a in ARM_ACTUATORS])
        self.grip_act = m.actuator(GRIPPER_ACTUATOR).id
        self.site = m.site(TCP_SITE).id
        self.board_mocap = int(m.body_mocapid[m.body("board").id])
        self.pawn_body = [m.body(f"pawn_{i}").id for i in range(N_PAWNS)]
        self.pawn_qadr = [int(m.jnt_qposadr[m.joint(f"pawn_{i}_joint").id]) for i in range(N_PAWNS)]
        self.pawn_dadr = [int(m.jnt_dofadr[m.joint(f"pawn_{i}_joint").id]) for i in range(N_PAWNS)]
        # Collision geoms of each pawn (one for a cylinder, a stack for a shaped piece).
        self.pawn_geoms = [{g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_contype[g]}
                           for b in self.pawn_body]
        self.pawn_geom = [m.geom(f"pawn_{i}_geom").id for i in range(N_PAWNS)]  # the first of each, by name
        self.finger_bodies = {m.body("left_finger_link").id, m.body("right_finger_link").id}
        self._parked = [m.body(f"pawn_{i}").pos.copy() for i in range(N_PAWNS)]

        limits = json.loads(LIMITS_FILE.read_text())
        self.max_delta = np.array(limits["velocity_max"]) * DT  # what each joint can physically do in one step
        self.q_min, self.q_max = np.array(limits["position_min"]), np.array(limits["position_max"])

        self._renderer = None
        self._render = render
        if render:
            h, w = image_size
            self._renderer = mujoco.Renderer(m, height=h, width=w)
            self._vopt = mujoco.MjvOption()
            self._vopt.sitegroup[:] = 0  # hide the TCP marker
        self._privileged = False
        self.task: Task | None = None

    # -- episode ---------------------------------------------------------------------------------------
    def _draw(self, task: Task, seed: int) -> None:
        r = stream(seed, task.name, "board")
        self.board_xy = BOARD_CENTRE + r.uniform(-BOARD_XY_JITTER, BOARD_XY_JITTER, 2)
        self.board_yaw = float(r.uniform(-BOARD_YAW_JITTER, BOARD_YAW_JITTER))

        r = stream(seed, task.name, "goal")
        squares = [(f, k) for f in range(N_SQUARES) for k in range(N_SQUARES)]
        self.from_sq = squares[int(r.integers(len(squares)))]
        others = [s for s in squares if s != self.from_sq]
        self.to_sq = others[int(r.integers(len(others)))]

        r = stream(seed, task.name, "distractors")
        gap = task.min_clear_squares

        def clear(s):
            return all(max(abs(s[0] - g[0]), abs(s[1] - g[1])) >= max(gap, 1) for g in (self.from_sq, self.to_sq))

        free = [s for s in squares if clear(s)]
        n = min(task.distractors, N_PAWNS - 1, len(free))
        picks = r.choice(len(free), size=n, replace=False) if n else []
        self.distractor_sq = [free[int(i)] for i in picks]

        r = stream(seed, task.name, "piece_offsets")
        self.offsets = r.uniform(-PIECE_XY_JITTER, PIECE_XY_JITTER, (N_PAWNS, 2))

    def reset(self, task: Task, seed: int, *, privileged: bool = False) -> Observation:
        m, d = self.model, self.data
        self.task, self.seed, self._privileged = task, int(seed), privileged
        self._draw(task, seed)
        mujoco.mj_resetData(m, d)
        d.qpos[self.qadr] = READY_Q
        d.mocap_pos[self.board_mocap] = [*self.board_xy, 0.0]
        d.mocap_quat[self.board_mocap] = [np.cos(self.board_yaw / 2), 0, 0, np.sin(self.board_yaw / 2)]

        z = BOARD_THICKNESS + PAWN_HEIGHT / 2 + 0.0005
        placed = [self.from_sq] + self.distractor_sq
        self.active = len(placed)
        for i in range(N_PAWNS):
            adr = self.pawn_qadr[i]
            if i < len(placed):
                xy = square_centre(*placed[i], self.board_xy, self.board_yaw) + self.offsets[i]
                d.qpos[adr:adr + 3] = [*xy, z]
            else:
                d.qpos[adr:adr + 3] = self._parked[i]
            d.qpos[adr + 3:adr + 7] = [1, 0, 0, 0]

        self.q_cmd = READY_Q.copy()
        self.g_cmd = 0.0
        self._apply_cmd()
        for _ in range(SETTLE_STEPS * self.substeps):
            mujoco.mj_step(m, d)

        self.step_count = 0
        self.hold = 0
        self.done = False
        self.start_xy = [d.xpos[b][:2].copy() for b in self.pawn_body]
        self.start_z = float(d.xpos[self.pawn_body[0]][2])
        self.max_rise = 0.0
        self.clamped_steps = 0
        self.instruction = (f"Move the pawn from {square_name(*self.from_sq)} to {square_name(*self.to_sq)}.")
        self.target_xy = square_centre(*self.to_sq, self.board_xy, self.board_yaw)
        return self._obs()

    def _apply_cmd(self) -> None:
        self.data.ctrl[self.arm_act] = self.q_cmd
        self.data.ctrl[self.grip_act] = -self.g_cmd * FINGER_TRAVEL

    def step(self, action: Action) -> StepResult:
        if self.task is None:
            raise RuntimeError("call reset() first")
        delta = np.asarray(action.joint_delta, dtype=np.float64).reshape(6)
        clamped = np.clip(delta, -self.max_delta, self.max_delta)
        target = np.clip(self.q_cmd + clamped, self.q_min, self.q_max)
        self.clamped_steps += int(not np.allclose(target, self.q_cmd + delta, atol=1e-9))
        self.q_cmd = target
        self.g_cmd = float(np.clip(action.gripper, 0.0, 1.0))
        self._apply_cmd()
        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)
        self.step_count += 1

        info = self.evaluate()
        self.hold = self.hold + 1 if info["goal_met"] else 0
        info["success"] = self.hold >= HOLD_STEPS
        self.done = info["success"] or self.step_count >= self.max_steps
        return StepResult(self._obs(), self.done, info)

    # -- state -----------------------------------------------------------------------------------------
    def _pawn(self, i: int) -> dict:
        d = self.data
        b = self.pawn_body[i]
        dadr = self.pawn_dadr[i]
        return {
            "pos": d.xpos[b].copy(),
            "upright_cos": float(d.xmat[b].reshape(3, 3)[2, 2]),
            "speed": float(np.linalg.norm(d.qvel[dadr:dadr + 3])),
        }

    def _finger_contact(self, i: int) -> bool:
        m, d = self.model, self.data
        geoms = self.pawn_geoms[i]
        for c in d.contact[:d.ncon]:
            if c.geom1 in geoms and m.geom_bodyid[c.geom2] in self.finger_bodies:
                return True
            if c.geom2 in geoms and m.geom_bodyid[c.geom1] in self.finger_bodies:
                return True
        return False

    def evaluate(self) -> dict:
        """Where the episode stands. Uses ground truth; never shown to a non-privileged policy."""
        p = self._pawn(0)
        error = float(np.linalg.norm(p["pos"][:2] - self.target_xy))
        rise = float(p["pos"][2] - self.start_z)
        self.max_rise = max(self.max_rise, rise)
        upright = p["upright_cos"] >= UPRIGHT_COS
        resting = p["speed"] < REST_SPEED and abs(rise) < 0.002
        touching = self._finger_contact(0)
        moved = [float(np.linalg.norm(self.data.xpos[self.pawn_body[i]][:2] - self.start_xy[i]))
                 for i in range(1, self.active)]
        distractors_ok = all(x <= DISTRACTOR_TOL for x in moved)
        return {
            "goal_met": bool(error <= POS_TOL and upright and resting and not touching and distractors_ok),
            "placement_error": error,
            "upright": bool(upright),
            "resting": bool(resting),
            "finger_contact": bool(touching),
            "distractors_ok": bool(distractors_ok),
            "max_distractor_shift": max(moved, default=0.0),
            "max_rise": self.max_rise,
            "env_clamped_steps": self.clamped_steps,
            "steps": self.step_count,
        }

    def truth(self) -> dict:
        return {
            "board_xy": self.board_xy.copy(),
            "board_yaw": self.board_yaw,
            "pawns": [{"xy": self.data.xpos[self.pawn_body[i]][:2].copy(),
                       "upright": self._pawn(i)["upright_cos"] >= UPRIGHT_COS} for i in range(self.active)],
        }

    def _obs(self) -> Observation:
        d = self.data
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, d.site_xmat[self.site])
        image = None
        if self._renderer is not None:
            self._renderer.update_scene(d, camera=CAMERA, scene_option=self._vopt)
            image = self._renderer.render().copy()
        return Observation(
            step=self.step_count,
            instruction=self.instruction,
            joint_pos=d.qpos[self.qadr].copy(),
            joint_vel=d.qvel[self.dadr].copy(),
            joint_cmd=self.q_cmd.copy(),
            gripper=float(np.clip(-d.qpos[self.finger_qadr[0]] / FINGER_TRAVEL, 0.0, 1.0)),
            gripper_cmd=self.g_cmd,
            ee_pos=d.site_xpos[self.site].copy(),
            ee_quat=quat,
            image=image,
            truth=self.truth() if self._privileged else None,
        )

    def state_hash(self) -> str:
        d = self.data
        h = hashlib.sha256()
        for a in (d.qpos, d.qvel, d.act, d.ctrl, d.mocap_pos, d.mocap_quat, np.array([d.time]), self.q_cmd,
                  np.array([self.g_cmd])):
            h.update(np.ascontiguousarray(a, dtype=np.float64).tobytes())
        return h.hexdigest()

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
