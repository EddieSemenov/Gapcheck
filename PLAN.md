# Plan

Thresholds for M1 onward are proposals to be tuned as each milestone runs.

Each milestone ends in one command that passes or fails from a clean checkout with the venv set up.

## Starting point

- An official PAROL6 MuJoCo model exists (`Source-Robotics/robot_descriptions` v2.19.1, CC BY 4.0) with the MSG
  gripper and a gripper camera. M0 vendors and verifies it; no URDF conversion.
- No hackathon repo contains a simulator we can copy. The MuJoCo engine in the winners' repos is the
  organisers', with no licence. The env here is written fresh, following its structure.
- All three top teams and Eddie's own entry won with the same shape: perception, then a scripted planner with
  damped-least-squares IK, then chunked joint deltas through a safety clamp. Every learned policy tried during
  the event (SmolVLA, pi0.5, FLUX 3 Action) scored 0 or was dropped. That shape is the baseline; VLAs are a
  later comparison against it.

## Task family

Start with chess-piece pick and place on a small printed board: move a named piece from one square to another,
success when it stands upright within tolerance of the target square centre. It is printable, has many
variants (piece, squares, clutter), and gives a placement error in millimetres. Board and piece sizes are set
from the arm's reach and the gripper's 105 mm maximum opening during M1.

A lightsaber-style task (holding and swinging a printed hilt, tracking a target) is dynamic rather than
pick-and-place and comes after M3 as a second family.

## M0: PAROL6 MJCF loads and is stable (done 2026-12-02)

Result: `MUJOCO_GL=egl PYTHONPATH=src .venv/bin/python -m parol6_learn.sim.check_model` passes on MuJoCo 4.1.0.

- The shipped model has a permanent 9.3 mm collision between the base mesh and the shoulder mesh: its contact
  exclusion names `world`, but the mesh belongs to the fixed body `base_link`. The loader adds the missing
  exclusion at compile time; the vendored files are unchanged. Worth reporting upstream.
- Zero torque: stable, energy never rises. The arm sags slowly (shoulder up to 0.51 rad, elbow 0.29 rad in
  5 s) because of the model's heavy joint damping.
- Gravity compensation: zero drift over 5 s at 20 poses, with and without damping and friction. The same
  frictionless arm without compensation falls 1.6 rad, so the test is sensitive.
- Move and hold on the default position actuators: final error up to 0.011 rad at the shoulder and 0.005 rad
  at the elbow, a few millimetres at the gripper. M1 needs gravity feedforward or retuned gains, in our layer.
- Rendering works through EGL but in software (Mesa llvmpipe), about 45 ms per frame.
- Simulated `msg_camera` frames show the red TCP marker and a floor reflection of the arm; both must be turned
  off before perception work.

Work
- Vendor `mujoco/parol6/` (MSG, solid jaws) unmodified into `assets/parol6/` with licence and attribution.
- Model check script.

Runnable check: `.venv/bin/python -m parol6_learn.sim.check_model`
- Loads with no compiler warnings; 6 arm joints, 2 coupled finger joints, 7 actuators; joint ranges match the
  values in CLAUDE.md.
- Zero-torque test: actuation disabled, 5 s from the `home` and `parked` keyframes and 10 random in-limit
  poses. No NaN, no entries in `mjData.warning`, energy never increases. The upstream model has heavy joint
  damping (25 Nms/rad) and 1.5 Nm friction loss, so the arm is expected to sag slowly or hold, not fall freely;
  the test records how far each joint moves.
- Gravity-comp test: actuation disabled, `qfrc_bias` applied as joint torque, 5 s from 20 random in-limit
  poses. Joint drift below 1e-3 rad. Repeated with damping and friction loss zeroed in a copy of the model, so
  the result tests the compensation and not the friction.
- Position-hold test: default position actuators hold 20 random poses for 5 s; reports steady-state error,
  which shows how much the estimated gains sag under gravity.
- Renders one `msg_camera` frame with `MUJOCO_GL=egl` to `runs/m0/` and reports whether EGL was hardware or
  software.

## M1: eval harness runs on the PAROL6 MJCF with a scripted baseline (done 2026-12-02)

Result: `PYTHONPATH=src .venv/bin/python -m parol6_learn.eval.run --policy scripted --bank dev --check` passes.

- Scene: 6x6 board of 28 mm squares centred 0.21 m in front of the base (sized from a reach map: pointing
  straight down, the gripper covers a disc of about 0.31 m radius), cylinder pawn 14 mm x 40 mm, 8 g.
- Scripted baseline with ground-truth poses, dev bank: 20/20 episodes (95% interval 84 to 100%), median
  placement error 0.5 mm, median time 11 s, no safety-clipped steps, second run identical hash for hash.
- Pose-noise sweep (sigma per axis on pawn and board positions, redrawn at every look), 20 episodes each:
  0 mm 100%, 2 mm 100%, 3 mm 95%, 4 mm 85%, 5 mm 70%, 10 mm 25%. So perception needs to be good to
  about 3 mm; that is the M2 target.
- The shipped gripper servo squeezes a pawn with about 0.6 N and drops it in transit. The real MSG is rated 31
  to 76 N with force control, so the sim gripper is now a stiff servo capped at 5 N.
- Deviations from the plan below: forward kinematics and the Jacobian come from MuJoCo on a private copy of
  the robot model instead of an exported JSON chain (the IK algorithm is the one from `kin.py`); distractor
  pawns are kept at least two squares from the start and target squares, because the 24 mm thick jaws cannot
  reach between adjacent pawns; no skill yet for a pawn that has fallen over (reported as a plan failure).
- Not modelled: collisions between the arm and the scene during transit are not checked by the planner.

Work
- `Env` protocol: `reset(task, seed)`, `step(action)`, `state_hash()`. In-process, no HTTP.
- `Policy` interface: `load()`, `act(obs) -> chunk of up to 16 actions`. Observation: one camera image, joint
  positions and velocities, end-effector pose, gripper, instruction. Every policy, scripted or learned, sits
  behind this.
- Chess env: table, board, pieces; task as data; seeded variation with independent random streams (start
  poses, lighting, camera jitter); success test with a hold period.
- Kinematics and IK ported from `cre-a-team-policy/policy/kin.py` (chain exported from the PAROL6 MJCF),
  motion timing under per-step joint limits.
- Safety filter ported from `aiengine-nov26/safety.py` with PAROL6 limits from config.
- Scripted baseline using ground-truth piece poses: look, plan, grasp, check the grasp, place, re-plan on
  failure.
- Episode runner with named seed banks (`dev`, `heldout`), Wilson 95% intervals, a failure label per episode
  (IK, grasp, placement, timeout, limit), and a perception-noise option that perturbs the ground-truth poses.

Runnable check: `.venv/bin/python -m parol6_learn.eval.run --policy scripted --bank dev`
- Completes every task and seed, writes `runs/m1/eval_results.json`.
- A second run gives identical state hashes and results.
- Scripted baseline succeeds on at least 90% of episodes; safety-clipped steps below 5%.
- The noise sweep reports success rate at 0, 2, 5 and 10 mm of pose noise. This sets the M2 target.

## M2: perception on the gripper camera, reported as pose error

Work
- Data generator: renders `msg_camera` views with ground-truth poses and visibility from segmentation
  renders, at the look pose and at hover poses above pieces.
- Estimator, in two steps: a classical baseline (segmentation, then back-projecting pixels to the table plane
  using forward kinematics, as in `cre-a-team-policy/policy/perception.py`), then a small keypoint network if
  the baseline misses the target.
- Evaluation on held-out scenes with Hungarian matching.

Runnable check: `.venv/bin/python -m parol6_learn.perception.eval`
- Reports per piece: detection rate, position error (mm), yaw error (degrees), class accuracy, false
  positives; median, 90th percentile and maximum. Writes `runs/m2/pose_error.json`.
- Pass: median position error below the noise level at which M1's baseline keeps 90% success.

## M3: closed-loop placement success rate on held-out tasks in sim

Work
- Scripted policy runs on the M2 estimate instead of ground truth. No privileged state reaches the policy.
- Wrist-camera refinement before grasp and a placement check after release.

Runnable check: `.venv/bin/python -m parol6_learn.eval.run --policy scripted-vision --bank heldout`
- Success rate per task with a 95% Wilson interval, next to the privileged baseline on the same seeds, with
  failures split into perception, planning, grasp and placement.
- "Held-out" means seeds and task variants that were never used while tuning. Until `~/parol6-sealed` exists
  this is a seed bank in the repo that tuning runs are not allowed to touch. If Eddie later writes private
  tasks into `~/parol6-sealed`, Eddie runs this command on them and shares the numbers.

## M4: hardware trials, run by Eddie only

I do not open serial ports, command the arm, or run anything that does.

What I prepare
- `hardware/`: the MJCF-to-firmware joint mapping (zeros, signs, ranges, steps), a driver and a trial logger.
  Written and reviewed, never executed by me.
- Limits check: sim limits against the commander's limits, with every mismatch listed.
- Offline replay: a recorded or planned command stream is run through the safety filter and the sim first.
- A camera check that compares a real gripper-camera photo with the sim render at the same joint pose.
- Pre-trial checklist: speed scaling, clear workspace, e-stop within reach.

Runnable check (Eddie): N trials per task on the arm; `.venv/bin/python -m parol6_learn.eval.report <logs>`
prints sim versus real success rate and placement error.

## M5: VLA side-by-side in sim

Does not depend on M4.

Work
- Recorder: the scripted expert generates demonstrations in sim in LeRobot dataset format, with commands
  recorded after the safety filter.
- One wrapper per model behind the M1 `Policy` interface: SmolVLA first (fits the 16 GB GPU and the fine-tune
  pipeline is already written), then pi0 or pi0.5, OpenVLA, GR00T and FLUX 3 Action as compute allows.
- Same seeds, same episode budget, same camera for every model.

Runnable check: `.venv/bin/python -m parol6_learn.eval.run --policy <each> --bank heldout`
- One table: success rate with interval, placement error, time to finish, inference latency, training cost,
  for each model and for the scripted-vision policy.

Open
- The larger models will not fine-tune on a 16 GB card. They need rented GPUs, which is a cost decision for
  Eddie per model.
