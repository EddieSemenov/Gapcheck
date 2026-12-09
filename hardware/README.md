# hardware/

Code that talks to the real PAROL6. Run by Eddie only. Nothing in `src/` or `tests/` imports it, and
`tests/test_hardware_boundary.py` fails if that changes.

Every file here was written without the arm and has never been executed. Treat it as a first draft to correct
during bring-up, not as working code. All calls into the PAROL6 API are in `arm.py`, so that is the one file
to fix when the API behaves differently from how its source reads.

## What is here

| File | What it does | Moves the arm |
|---|---|---|
| `joint_map.py` | MJCF radians to and from the API's degrees, with limit checks, from `configs/firmware_joint_map.json` | No |
| `arm.py` | Connects to a running controller; reads joints; one slow, checked joint move at a time | Yes |
| `jog_check.py` | Moves each joint 5 degrees and back, and asks whether the real arm moved the way the sim says | Yes |
| `touch_log.py` | Records the reported joints while you hold the tip on known points, for `calib/touch.py` | No |
| `trial_log.py` | Logs reported joints and the last target at 20 Hz to `runs/trials/` | No |

## Before the first run

- The API is `PCrnjak/PAROL6-python-API` (commit 6f17f41 is the one the joint map was fitted against). It is
  GPL-3.0. This repo is MIT and only calls it; it is not in `requirements.txt`. Installing it is your call
  (hard rule 3), and worth a thought before you publish anything that bundles the two.
- Start the controller yourself (`parol6-server`) and give it the serial port. Nothing here opens a port.
- Every script defaults to the API's simulator. Rehearse each one there first. `--real` asks you to type a
  confirmation.

## Bring-up order

1. Rehearse `jog_check` in the simulator. This also shows whether `arm.py` matches the API at all.
2. `jog_check --real` from the standby pose. Pass: all six joints move the way the sim says. A fail means a
   sign or offset in `configs/firmware_joint_map.json` is wrong; fix the data, not the code.
3. Measure while the arm is still simple (wrap each in a `TrialLogger`):
   - Homing repeatability: home 10 times, touch the same point each time, note the spread per joint. This
     replaces `joint_offset_max` in `configs/actuator_profiles.json`.
   - Backlash: approach a dial gauge or a fixed edge from both directions per joint. Replaces `backlash`.
   - Delay: time from a command to the first reported motion. Replaces the two delay values.
   - Whether reported angles are step counts or encoder readings. The API source suggests step counts. If so,
     the logs show where the motors were told to be, and sag or a skipped step is invisible in them.
4. `touch_log --real`, at least 10 points, some with the wrist tilted. Then
   `python -m vaucanson.calib.touch <log>`. Pass, from PLAN.md: tool-tip error at 10 board points halves and
   is 3 mm or less at the median.
5. Only then the chess trials.

## Checklist for every session with `--real`

- Workspace clear, nothing within reach of the arm that is not part of the trial.
- Physical e-stop within reach and tested this session.
- Speed stays at the bring-up cap (20% in `arm.py`) until step 4 has passed.
- You are watching the arm, not the terminal, when you press Enter.

## Not written yet

- A 20 Hz runner that plays a policy through the safety filter on the arm. It waits for the jog check, and it
  must call `vaucanson.eval.testvectors.verify` on the policy and refuse to start on any difference.
- Gripper control (the API's MSG tool).
- The real-camera capture for S5.
