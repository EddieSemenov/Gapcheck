# Vaucanson RSR (repository vaucanson-rsr, package vaucanson)

Lines marked TBD are placeholders, not working commands.

## Purpose

Manipulation stack for a PAROL6 6-DOF desktop arm with the MSG gripper and its gripper-mounted camera: MuJoCo
simulation, an eval harness, perception, scripted and learned (VLA) policies compared side by side. Everything
is developed and measured in sim. Hardware trials are run by Eddie only.

First task family: 3D-printable tabletop tasks, starting with chess-piece pick and place. See PLAN.md.

## Sources and what may be copied

| Source | Where | Terms | Use |
|---|---|---|---|
| PAROL6 MuJoCo model, MSG gripper, `msg_camera` | `Source-Robotics/robot_descriptions` v2.19.1, `mujoco/parol6/` | CC BY 4.0 | Vendor into `assets/parol6/` with attribution |
| Eddie's Reality Check policy | `EddieSemenov/cre-a-team-policy` | Eddie's own (its `rc_sdk/`, `scripts/`, `examples/` are the organisers') | Port `policy/kin.py`, camera geometry, act-loop structure |
| Eddie's SmolVLA prep | `~/hackathons/aiengine-nov26` | Eddie's own | Port safety filter, adapter, fine-tune pipeline. Read-only |
| Other Reality Check teams' repositories and the organisers' engine, runner and SDK | not listed here | Mixed, several all rights reserved | Do not open or copy from any of them. Re-implement from the idea |
| Desk objects (lamp, mug, stapler, ...) | Hugging Face dataset `projectsim/simready-assets`, pinned commit | CC BY 4.0, credit "projectsim by Kaedim" | Convert with `scene/library.py` into `assets/library/projectsim/` with attribution. Raw downloads stay in `runs/asset_cache/` |
| PAROL6 Python API | `PCrnjak/PAROL6-python-API` @ 6f17f41 | GPL-3.0 | Called from `hardware/arm.py` only. Never vendored, never copied from, not in `requirements.txt`; installing it needs Eddie's yes (hard rule 3) |
| Plant | Poly Haven models (`polyhaven.com`) | CC0 | Convert with `scene/library.py` into `assets/library/polyhaven/`; credit given though not required |
| Rocket | `nasa/NASA-3D-Resources` on GitHub | Not copyrighted; credit NASA, no endorsement, insignia not free | Convert geometry only into `assets/library/nasa/`; never include the textures |

When in doubt about a source, re-implement from the idea and say where the idea came from.

## Layout

`perception/` and `scripts/` are planned and do not exist yet. Everything else does.

```
assets/parol6/        vendored MJCF and meshes (unmodified), LICENSE, ATTRIBUTION
assets/tasks/         printable part models, generated (pawn.stl from sim/pieces.py). Regenerate, never hand-edit
assets/library/       objects converted from asset libraries (visual meshes, collision hulls, attribution)
assets/scenes/        static surroundings (desk, walls) in a room frame; base pose and tape values in configs/room.json
configs/              limits, tasks, seed banks, actuator profiles, firmware joint map, room measurements
src/vaucanson/
  sim/                Env protocol, MuJoCo envs, model checks, rendering, seeded variation, imperfect-arm wrapper
  control/            safety filter, kinematics and IK, motion timing
  eval/               episode runner, metrics, seed banks, failure labels, policy test vectors
  calib/              fits from logged data (touch points). Reads logs only; never talks to the arm
  scene/              phone scan to scene converter, asset library converter
  perception/         pose estimation from the gripper camera
  policy/             Policy interface, scripted baseline, VLA wrappers, dataset recorder
hardware/             code that talks to the real arm. Written here, never run or imported by anything else.
                      All of it is unexecuted; see hardware/README.md
scripts/              thin CLI wrappers
tests/                fast tests, no GPU, no rendering unless marked
runs/                 results, checkpoints, datasets (git-ignored)
```

## Units and conventions

- SI everywhere: metres, kilograms, seconds, newtons, newton-metres. Angles in radians, in code, configs and logs.
  Convert degrees or motor steps only at an external boundary, in one named place.
- Joint order and names follow the MJCF: `base_joint`, `shoulder_joint`, `elbow_joint`, `wrist_1_joint`,
  `wrist_2_joint`, `wrist_3_joint`.
- Joint limits [rad], used by the env, the safety filter and IK (`configs/parol6_limits.json`): base ±1.7,
  shoulder −0.96..1.0, elbow −1.2589..1.8826, wrist_1 ±1.8407, wrist_2 ±1.5707, wrist_3 ±3.1. These are the MJCF
  ranges clamped to the firmware range. The MJCF itself is wider (shoulder −0.98, elbow −1.3..2.0, wrist_1 ±2.0,
  wrist_2 ±2.1, wrist_3 unlimited); `control/kinematics.py` intersects the two.
- The PAROL commander firmware uses different joint zeros and ranges than the MJCF. Sim code uses MJCF
  conventions only. The mapping numbers (sign, offset, firmware limits, standby) are data in
  `configs/firmware_joint_map.json`: firmware = sign * mjcf + offset, in radians. Code that applies them to the
  real arm lives in `hardware/` and nowhere else. `tests/test_firmware_map.py` fails if the sim limits ever go
  outside the firmware range again.
- Gripper: the MJCF actuator takes metres, 0 = open, −0.0525 = closed (52.5 mm travel per finger). Policies see
  a normalised value in [0, 1], 0 = open, 1 = closed; the conversion is in one place.
- Control runs at 20 Hz. An action is a joint delta for the six arm joints plus an absolute gripper target.
  Deltas add to the commanded target, not to the measured joints. Policies return chunks of 1 to 16 actions.
- Every policy sits behind `policy/base.py:Policy` and every environment behind `sim/env.py:Env`. The safety
  filter (`control/safety.py`, limits in `configs/parol6_limits.json`) runs in the eval runner between the two.
- The safety filter has an optional Cartesian keep-out against the static scene (`control/keepout.py`, settings
  under `keepout` in `configs/parol6_limits.json`). It is off by default; the scripted planner uses the same
  check when it is on.
- Only policies that declare `privileged = True` see ground truth (`Observation.truth`).
- The arm's own errors (hidden joint offsets, backlash, rounded readings, delay) are a wrapper around the env,
  `sim/actuators.py`, with profiles in `configs/actuator_profiles.json`. Off by default (`--actuators none`).
  Numbers marked GUESS there are placeholders until measured on the arm.
- `hardware/` may import `vaucanson`; never the other way round. `tests/test_hardware_boundary.py` checks it by
  reading source, without importing `hardware/`. Only `hardware/arm.py` may import the PAROL6 API.
- Logic for the real arm that can be tested without it lives in `src/` and takes an `Env` (`eval/live.py`, the
  loop; `policy/estimator.py:KnownBoardEstimator`). `hardware/` only adapts the arm to that protocol. Keep it
  that way: anything added to `hardware/` cannot be tested here.
- A policy that will run on the arm is built by `eval/run.py:make_policy` with the same arguments for recording
  test vectors, verifying them and the live run.
- Pieces are defined once, as a profile in `sim/pieces.py`. The sim's collision shape, its visual mesh and the
  printable STL all come from it; `tests/test_pieces.py` fails if the committed STL is not the generated one.
  The body origin of a piece is at mid-height whatever its shape.
- Seed bank `dev` is for tuning. Never run, inspect or tune on `heldout` except to produce a reported number.
- World frame: z up, origin at the arm base. Quaternions in MuJoCo order (w, x, y, z).
- Camera: `msg_camera` on `msg_gripper_link`, 1280x720, 51.5 degrees vertical FOV. Uncalibrated against the
  real camera. Images are HxWx3 uint8 RGB.
- Pose error is reported in millimetres and degrees for reading. Stored values stay in metres and radians.
- Model caveat: actuator gains, torque limits, link masses and inertias in the upstream model are estimates
  inherited from PAR6, not measured on a PAROL6. Three things are changed in our layer (`sim/model.py`), never
  in the vendored files: the missing base/shoulder contact exclusion, gravity feedforward on the arm, and a
  force-limited gripper (5 N; the real MSG is rated 31 to 76 N, the shipped servo gives about 0.6 N on a pawn).
- Joint velocity limits come from the PAROL commander and are provisional; the acceleration limit (2 rad/s^2)
  is a placeholder. Both live in `configs/parol6_limits.json`.

## Setup

Python 3.12 (system), `uv`, venv in `.venv`.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

Run everything through `.venv/bin/python`. Never use system Python or a global install.

Headless rendering: set `MUJOCO_GL=egl` for anything that renders.

```bash
export MUJOCO_GL=egl
```

This machine is WSL2 with an RTX 4080 (16 GB). EGL here is Mesa llvmpipe, i.e. software rendering on the CPU
(measured in M0: about 45 ms per `msg_camera` frame at either 1280x720 or 640x360). It works; it is slow for
large rendered datasets. Ask before switching backend.

Always build the model through `vaucanson.sim.model` (`load_spec`, `load_model`), never straight from the XML: it adds a
contact exclusion between `base_link` and `shoulder_link` that the shipped file is missing (see
`assets/parol6/VENDORED.md` and the M0 notes in PLAN.md).

## Commands

Working now:

```bash
.venv/bin/python -m pytest -q                                                                # fast tests, no rendering
MUJOCO_GL=egl PYTHONPATH=src .venv/bin/python -m vaucanson.sim.check_model                # M0
PYTHONPATH=src .venv/bin/python -m vaucanson.eval.run --policy scripted --bank dev --check # M1
PYTHONPATH=src .venv/bin/python -m vaucanson.eval.run --bank dev --sweep 0,2,3,4,5,10      # pose-noise sweep
MUJOCO_GL=egl PYTHONPATH=src .venv/bin/python -m vaucanson.sim.check_scene desk_v0        # S1
PYTHONPATH=src .venv/bin/python -m vaucanson.control.check_keepout                        # S3
PYTHONPATH=src .venv/bin/python -m vaucanson.scene.scan2sim <mesh> --name desk_scan --check # S2, needs a scan
PYTHONPATH=src .venv/bin/python -m vaucanson.scene.library <projectsim|polyhaven|nasa> <id> ... # fetch and convert library objects
PYTHONPATH=src .venv/bin/python -m vaucanson.calib.touch --synthetic                          # C1: calibration recovery check
PYTHONPATH=src .venv/bin/python -m vaucanson.calib.touch <touch_log.json>                     # C1: fit a real touch log
PYTHONPATH=src .venv/bin/python -m vaucanson.eval.run --bank dev --actuators guess_v0 --offset-sweep 0,0.5,1,2  # A1
PYTHONPATH=src .venv/bin/python -m vaucanson.eval.testvectors record --policy scripted --out runs/vectors/scripted.npz
PYTHONPATH=src .venv/bin/python -m vaucanson.eval.testvectors verify --policy scripted runs/vectors/scripted.npz
PYTHONPATH=src .venv/bin/python -m vaucanson.eval.run --policy scripted-blind --bank dev      # no perception
PYTHONPATH=src .venv/bin/python -m vaucanson.sim.pieces --stl assets/tasks/pawn.stl           # regenerate the printable pawn
```

Eddie only, on the arm (never run these as the agent; hard rule 1):

```bash
PYTHONPATH=src:. .venv/bin/python -m hardware.jog_check [--real]
PYTHONPATH=src:. .venv/bin/python -m hardware.touch_log [--real]
PYTHONPATH=src:. .venv/bin/python -m hardware.run_policy --from b2 --to d4 --vectors <file> [--board <fit>] [--real]
```

The package is not installed into the venv; run modules with `PYTHONPATH=src` (pytest sets it itself).

Placeholders:

```bash
PYTHONPATH=src .venv/bin/python -m vaucanson.perception.eval                              # TBD M2
PYTHONPATH=src .venv/bin/python -m vaucanson.eval.run --policy <name> --bank heldout      # TBD M3
PYTHONPATH=src .venv/bin/python -m vaucanson.policy.record --policy scripted --episodes N # TBD M5
PYTHONPATH=src .venv/bin/python -m vaucanson.policy.train <TBD>                           # TBD M5
```

Use at least 10 episodes per task before comparing two configurations. Compare on the same seeds.

## RAX lives in a separate repository

RAX (robot-agent-exploration/rax, Apache-2.0) lets a coding agent explore and control a robot through MCP tools.
It conflicts with hard rules 1 and 3, so it is never added to this repository. A RAX fork may read this
repository as data and through its public interfaces:

- `configs/parol6_limits.json`, `configs/firmware_joint_map.json`, `configs/room.json`, `assets/scenes/`.
- A RAX simulation backend may wrap `sim.chess.ChessEnv` through the `Env` protocol, with `dev` seeds only.
- RAX uses quaternions in `[x, y, z, w]` order; this repository uses `(w, x, y, z)`. Convert in the RAX backend.

Nothing in this repository imports RAX, and no change here may be made only to suit it.

## Hard rules

1. Never open serial ports and never command the real arm. Code that talks to hardware may be written, under
   `hardware/` only, but never run, never imported by sim, eval or test code, and never given a test that
   opens a port. Hardware trials are Eddie's alone.
2. Never read `~/parol6-sealed`. No listing, no grep, no find that descends into it, no reading files copied
   out of it. Exclude it explicitly from any home-directory search. (It does not exist yet; the rule holds
   from the moment it does.)
3. Never `pip install` (or `uv pip install`, `uv add`, `apt`, `conda`) without asking first. This includes
   model weights and paid cloud compute. Already approved: `mujoco`, `numpy`, `pytest` for M0; `trimesh`, `coacd` for S2 (2026-12-06); `usd-core` for library assets (2026-12-07).
4. Never edit `~/hackathons`. It is read-only reference. Port code by rewriting it here; never run commands
   there that write files.

If a task seems to need one of these, stop and ask.
