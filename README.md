# Vaucanson RSR

Real-to-sim-to-real (RSR) for low-cost robot arms: calibrate your arm, then measure how far the simulation can
be trusted. Named after Jacques de Vaucanson, the 18th-century engineer whose machines imitated real life.

Today it is a manipulation stack for the [PAROL6](https://github.com/Source-Robotics/PAROL6-Desktop-robot-arm) 6-DOF desktop arm with the
MSG gripper and its gripper camera: a MuJoCo simulation, an eval harness, a scripted pick-and-place baseline, and
(later) perception and learned policies measured against that baseline on the same seeds.

Everything here is developed and measured in simulation. The only code that can command the real arm is the
unexecuted bring-up draft in `hardware/`, which nothing else imports and only Eddie runs.

## Where this is going

The aim is an all-in-one real-to-sim-to-real platform for low-cost robot arms, built around the part that
usually gets skipped: calibrating your actual arm and measuring how far the simulation can be trusted.

One flow, five stages, each usable on its own:

| Stage | What it does | Built here or integrated |
|---|---|---|
| `calibrate` | Per-arm wizard: joint check against the sim, camera mount, backlash per joint, friction | Built here. Core |
| `scan` | Phone scan of the desk as the scene backdrop; small objects use known geometry | Integrated (scan apps) plus the converter here |
| `solve` | Get a controller for the task: scripted, an AI agent exploring in sim, or a learned policy | Integrated ([RAX fork](https://github.com/EddieSemenov/rax), LeRobot) |
| `evaluate` | The same controllers run in sim and on the real arm, trial by trial | Built here. Core |
| `report` | Whether sim ranks the controllers in the real order, and the gap per task, with confidence intervals | Built here. Core |

Build order: real chess trials on the PAROL6, the calibration wizard, the paired sim/real evaluation, then the
SO-101, then the scan, agent and cloud stages. This repository holds the PAROL6 simulation, eval harness and
scene pipeline. Nothing has run on the real arm yet; that is the next step (M4). `hardware/` holds a first
draft of the bring-up scripts, written without the arm and never executed.

![The simulated arm at the left end of the desk with the chess board in front of it, and a lamp, plant and model rocket on the shelf beside it](docs/images/desk_v0_overview.png)

*The `desk_v0` scene. The desk size is from the product listing; the arm position is a placeholder. The lamp, plant,
rocket and the loose items on the desk are stand-ins from asset libraries at placeholder positions. The wall
colour, the wood floor and the desk legs are for looks and are not measured.*

## Status

| Milestone | What it is | State |
|---|---|---|
| M0 | The vendored PAROL6 model loads and is stable | Done |
| M1 | Eval harness and scripted baseline | Done: 20/20 on the dev seeds, median placement error 0.5 mm |
| S1 | The desk as a static scene | Done, on placeholder measurements |
| S2 | Phone scan to scene | Converter written; only run on a synthetic room so far |
| S3 | Keep-out in the safety layer | Done, on the placeholder desk; off by default |
| M2 | Perception from the gripper camera | Not started. Target: about 3 mm position error |
| M3 | Closed loop on perception, held-out seeds | Not started |
| M4 | Hardware trials | Not started. Bring-up scripts and a trial runner drafted in `hardware/`, never executed. The loop the runner uses (`eval/live.py`) is tested in sim. A no-perception baseline (`scripted-blind`) scores 18/20 on the dev seeds. Run by Eddie only |
| C1 | Calibration from touch points: base pose, tip offset, joint offsets | Solver done on generated data (tip predicted to 0.4 mm median from 12 touches with 0.5 mm noise). No real log yet |
| A1 | The arm's own errors in sim: joint offsets, backlash, rounded readings, delay | Done on guessed numbers. Baseline holds 20/20 up to 1 degree of hidden joint offset, 10/20 at 2 degrees |
| M5 | Learned (VLA) policies side by side | Not started |
| S4, S5 | Camera realism, real-to-sim camera check | Waiting on M2 and on a real photo |
| R1 | RAX agent exploration in sim, in a separate repository | Backend done (`parol6_sim` in EddieSemenov/rax); first agent session next |
| R2 | RAX on the real arm | Not started. After M4 prep |

`PLAN.md` has the full plan, the pass criteria and the measured results for each finished milestone.

## How a control step flows

```text
Policy.act(observation)            policy/        returns 1 to 16 actions (joint deltas + gripper)
        |
        v
SafetyFilter(target)               control/       position, velocity and acceleration limits;
        |                                         optional keep-out: brake if the command, or the
        |                                         braking path from it, would come too close to the scene
        v
Env.step(action)                   sim/           MuJoCo, 20 Hz; returns the next observation
        |
        v
runner: success, placement error,  eval/          per episode, then Wilson 95% intervals per task
        clipped steps, failure label
```

Every policy sees the same `Observation` and goes through the same filter, so their numbers are comparable.
Only policies that declare `privileged = True` are given ground-truth poses.

## Setup

Python 3.12 and [`uv`](https://docs.astral.sh/uv/).

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

Run everything through `.venv/bin/python`. The package is not installed into the venv, so modules are run with
`PYTHONPATH=src` (pytest sets that itself). Anything that renders needs `MUJOCO_GL=egl` on a headless machine.

## Commands

```bash
# Fast tests: no GPU, no rendering
.venv/bin/python -m pytest -q

# M0: the robot model loads, holds still under gravity compensation, renders one camera frame
MUJOCO_GL=egl PYTHONPATH=src .venv/bin/python -m vaucanson.sim.check_model

# M1: scripted baseline on the dev seeds; --check applies the pass criteria and runs twice for determinism
PYTHONPATH=src .venv/bin/python -m vaucanson.eval.run --policy scripted --bank dev --check

# M1: how success falls as pose noise grows (mm, sigma per axis); this sets the perception target
PYTHONPATH=src .venv/bin/python -m vaucanson.eval.run --bank dev --sweep 0,2,3,4,5,10

# S1: the desk scene loads, the arm is clear of it, the baseline still works in it; writes runs/s1/*.png
MUJOCO_GL=egl PYTHONPATH=src .venv/bin/python -m vaucanson.sim.check_scene desk_v0

# S3: random commands never breach the keep-out; baseline with it off and on
PYTHONPATH=src .venv/bin/python -m vaucanson.control.check_keepout

# C1: can the calibration recover a hidden base pose, tip offset and joint offsets from noisy touch points?
PYTHONPATH=src .venv/bin/python -m vaucanson.calib.touch --synthetic

# A1: the baseline on an imperfect arm, and how success falls as hidden joint offsets grow (degrees)
PYTHONPATH=src .venv/bin/python -m vaucanson.eval.run --bank dev --actuators guess_v0 --offset-sweep 0,0.5,1,2

# Test vectors: record what a policy does on one episode, then check a loaded policy still does the same
PYTHONPATH=src .venv/bin/python -m vaucanson.eval.testvectors record --policy scripted --out runs/vectors/scripted.npz
PYTHONPATH=src .venv/bin/python -m vaucanson.eval.testvectors verify --policy scripted runs/vectors/scripted.npz

# The printable pawn, from the same profile the sim uses
PYTHONPATH=src .venv/bin/python -m vaucanson.sim.pieces --stl assets/tasks/pawn.stl

# S2: turn a phone scan (in metres) into a scene and check it against the tape values
PYTHONPATH=src .venv/bin/python -m vaucanson.scene.scan2sim <mesh> --name desk_scan --check
```

Each check prints `PASS` or `FAIL` per part and exits non-zero on failure. Results go to `runs/`, which is not
tracked by git.

## Layout

```text
assets/
  library/              objects converted from asset libraries: projectsim (CC BY 4.0), Poly Haven (CC0), NASA
  parol6/               PAROL6 + MSG gripper MuJoCo model, vendored unmodified (CC BY 4.0)
  scenes/desk_v0/       the desk as boxes and cylinders, in the room frame
  tasks/pawn.stl        the pawn to print (mm), generated by sim/pieces.py; the same shape the sim uses
configs/
  actuator_profiles.json  the arm's own errors for sim/actuators.py; `guess_v0` is placeholders
  parol6_limits.json    joint limits, and the keep-out settings (off by default)
  firmware_joint_map.json  MJCF to PAROL commander joint mapping and firmware limits (data only)
  room.json             desk measurements, arm base pose, and where each number came from
  seed_banks.json       dev seeds (free to tune on) and heldout seeds (reported numbers only)
  tasks.json            task definitions
src/vaucanson/
  sim/
    model.py            the one place the robot model is built; adds our fixes on top of the vendored file
    env.py              what every env and policy agree on: Action, Observation, Env
    chess.py            the pawn-on-a-board environment; takes an optional scene
    pieces.py           piece shapes from one profile: collision stack, visual mesh, printable STL
    scene.py            loads a scene and adds it to the model as static env_* geoms
    actuators.py        an imperfect arm around any env: joint offsets, backlash, rounded readings, delay
    check_model.py      M0 check
    check_scene.py      S1 check
  control/
    kinematics.py       forward kinematics and damped-least-squares IK
    motion.py           move timing inside the velocity and acceleration limits
    safety.py           the limiter between policy and env; optional keep-out
    keepout.py          is a commanded pose clear of the scene?
    check_keepout.py    S3 check
  policy/
    base.py             the Policy interface
    estimator.py        what a policy believes about the board and pawns: ground truth, or no perception at all
                        (board from calibration, pawn assumed on the named square)
    scripted.py         the baseline: look, plan, grasp, check the grasp, place
  eval/
    runner.py           runs episodes through the safety filter and summarises them
    run.py              command line for the runner
    testvectors.py      record a policy's inputs and outputs; verify a loaded policy reproduces them
    live.py             one episode against a live arm: verify vectors, keep time, stop on trouble, log
  calib/
    touch.py            C1: base pose, tip offset and joint offsets from touch points
  scene/
    scan2sim.py         S2: phone scan to scene
    library.py          fetches library objects and converts them to meshes and collision hulls
    textures.py         procedural textures (the wood floor)
hardware/               bring-up scripts for the real arm. A first draft, never executed. See hardware/README.md
tests/                  fast tests for all of the above (never for hardware/)
CLAUDE.md               conventions, sources and hard rules for working in this repo
PLAN.md                 milestones, pass criteria and results
```

## Conventions

- SI units and radians everywhere, in code, configs and logs.
- World frame: z up, origin at the arm base. Scenes are stored in a room frame (origin at the desk's front-left
  top corner) and moved into the world frame using the base pose in `configs/room.json`.
- Control runs at 20 Hz. An action is a joint delta for the six arm joints plus an absolute gripper target
  (0 = open, 1 = closed).
- Compare configurations on the same seeds, with at least 10 episodes per task. The `heldout` seeds are never
  used for tuning.

`CLAUDE.md` has the full list.

## What the simulation does not tell you

- Actuator gains, link masses and inertias in the upstream model are estimates, not measurements of a PAROL6.
- Velocity limits are taken from the PAROL commander and not confirmed on this arm; the acceleration limit is
  a placeholder.
- The simulated camera is not calibrated against the real one.
- The desk scene is not tape-measured yet (see Status).

## Hardware

Hardware trials are run by Eddie only. Code that talks to the real arm lives under `hardware/` and is never
imported or run by the simulation, eval or test code. What is there now is a first draft of the bring-up
scripts (joint check, touch-point logger, trial logger, gripper control, a chess trial runner), written from the PAROL6 API's source without the arm
and never executed. `hardware/README.md` has the bring-up order and the checklist.

## Sources

- Robot model: Source Robotics `robot_descriptions` v2.19.1, `mujoco/parol6/`, CC BY 4.0. See
  `assets/parol6/ATTRIBUTION.md` and `assets/parol6/VENDORED.md`.
- Desk objects (lamp, laptop, mug, headphones, stapler, pencil case): projectsim SimReady Assets by projectsim
  by Kaedim, CC BY 4.0, converted to STL. See `assets/library/projectsim/ATTRIBUTION.md`. They are stand-ins,
  not scans of the real objects.
- Plant: Potted Plant 02 by Rico Cilliers, Poly Haven, CC0. See `assets/library/polyhaven/ATTRIBUTION.md`.
- Rocket: Saturn V model courtesy of NASA (NASA 3D Resources); use does not imply NASA endorsement. Geometry
  only, no textures. See `assets/library/nasa/ATTRIBUTION.md`.
- PAROL6 Python API (`PCrnjak/PAROL6-python-API`, GPL-3.0): called from `hardware/arm.py`, not included here
  and not installed by `requirements.txt`.
- Two ideas are from Micah Zinnerman's talk "Sim to real on one desk" (NVIDIA Robotics Office Hours, December
  2026): fitting the scene from the arm's own recorded motion, and shipping test vectors with a policy. No
  code from it.
- Kinematics, safety filter and the structure of the scripted policy are ported from Eddie's own earlier work.

`CLAUDE.md` lists every source and what may and may not be copied from it.

## Licence

The code in this repository is under the MIT licence (see `LICENSE`).

Third-party assets keep their own terms. Two folders stay under CC BY 4.0:

- `assets/parol6/`: the PAROL6 MuJoCo model and meshes, vendored from Source Robotics' `robot_descriptions`.
  See `assets/parol6/LICENSE` and `assets/parol6/ATTRIBUTION.md`.
- `assets/library/projectsim/`: desk objects adapted from projectsim SimReady Assets (projectsim by Kaedim).
  See `assets/library/projectsim/LICENSE` and `assets/library/projectsim/ATTRIBUTION.md`.

Two more hold public-domain material: `assets/library/polyhaven/` (CC0) and `assets/library/nasa/` (not
copyrighted; credit NASA). Each has an `ATTRIBUTION.md`.
