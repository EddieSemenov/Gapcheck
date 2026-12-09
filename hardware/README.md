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
| `real_env.py` | The arm behind the sim's `Env` protocol: streamed joint targets, MSG gripper, reported joints | Yes |
| `run_policy.py` | One chess trial: the blind scripted policy through the safety filter at 20 Hz, then your verdict | Yes |

The loop `run_policy.py` runs is `vaucanson.eval.live.run_live`. That part is tested, against the simulator:
it refuses a policy that does not reproduce its test vectors, and stops the arm on a tracking error, a bad
action, a late step, an exception or Ctrl-C.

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
5. Record test vectors in sim from the policy exactly as it will run (same `--board`, same `--speed-scale`),
   rehearse `run_policy` in the API's simulator, then `run_policy --real`. The commands are at the top of
   `run_policy.py`. It runs the blind policy: the board is where step 4 put it and the pawn is assumed to be
   on the centre of the start square. In sim that policy scores 18/20 on the dev bank with the board up to
   5 mm and 5 degrees from where it believes it is, so place the board and the pawn with care.
6. 50 trials on randomised squares is step 1 of the build order. Each trial is one line in
   `runs/trials/chess_trials.jsonl`, with your verdict and failure label.

Things `run_policy` will most likely trip on first, since none of it has met the arm:
- The speed fraction given with each streamed target (`SERVO_SPEED` in `arm.py`). If the arm lags the plan,
  the run stops with "tracking". Lower `--speed-scale` before raising anything.
- The jaw position the controller reports. The grasp check expects 0 = open to 1 = closed over the same
  travel as the sim (52.5 mm per jaw; the API's 150 mm rail variant is 51.4 mm). A different scale reads as
  "grasp failed" on a good grasp.
- Whether a status query every 50 ms is fast enough. Late steps are counted in the result.

## Checklist for every session with `--real`

- Workspace clear, nothing within reach of the arm that is not part of the trial.
- Physical e-stop within reach and tested this session.
- Speed stays at the bring-up cap (20% in `arm.py`) until step 4 has passed.
- You are watching the arm, not the terminal, when you press Enter.

## Not written yet

- Any perception. `run_policy` is blind. An overhead camera is the next thing to add (PLAN.md).
- The real-camera capture for S5.
- A report over `runs/trials/chess_trials.jsonl` (success rate with its interval, failures by label).
