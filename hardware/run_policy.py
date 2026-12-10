"""Run one chess trial on the arm: the blind scripted policy, through the safety filter, at 20 Hz.

"Blind" means no perception: the board is where the touch-point calibration put it and the pawn is assumed to
stand on the centre of the start square. Put it there carefully. This is the baseline for step 1 of the plan.

Before the first trial: jog check passed, touch-point fit written (runs/calib/touch_fit.json), and test vectors
recorded in sim from the policy built the same way:

    PYTHONPATH=src .venv/bin/python -m vaucanson.eval.testvectors record --policy scripted-blind \
        --board runs/calib/touch_fit.json --speed-scale 0.2 --out runs/vectors/blind.npz

Then, rehearsed in the API's simulator first, and with --real on the arm:

    PYTHONPATH=src:. .venv/bin/python -m hardware.run_policy --from b2 --to d4 \
        --board runs/calib/touch_fit.json --speed-scale 0.2 --vectors runs/vectors/blind.npz [--real]

The run refuses to start if the policy does not reproduce the vectors. Ctrl-C stops the arm. Afterwards you
say whether it worked and, if not, why; each trial is one line in runs/trials/chess_trials.jsonl.

Run by Eddie only. UNTESTED: written without the arm and never executed (hard rule 1). The loop it calls,
vaucanson.eval.live.run_live, is tested against the simulator.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from hardware.arm import ArmError, Parol6Arm
from hardware.joint_map import REPO
from hardware.real_env import RealArmEnv
from vaucanson.eval import testvectors
from vaucanson.eval.live import LiveRefused, run_live
from vaucanson.eval.run import make_policy
from vaucanson.sim.chess import EPISODE_SECONDS, READY_Q, parse_square
from vaucanson.sim.env import Task

FAILURES = ("perception", "grasp", "placement", "collision", "other")  # the labels PLAN.md asks for


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--from", dest="from_sq", required=True, help="square the pawn stands on, e.g. b2")
    ap.add_argument("--to", dest="to_sq", required=True)
    ap.add_argument("--board", default=None, help="touch-point fit; required with --real")
    ap.add_argument("--vectors", required=True, help="test vectors recorded from this policy configuration")
    ap.add_argument("--speed-scale", type=float, default=0.2)
    ap.add_argument("--variant", default="150mm", help="MSG rail variant in the API: 100mm, 150mm or 200mm")
    ap.add_argument("--real", action="store_true", help="move the real arm (default: the API's simulator)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5001)
    args = ap.parse_args()
    parse_square(args.from_sq), parse_square(args.to_sq)  # fail now on a square that is not on the board
    if args.real and args.board is None:
        ap.error("--real needs --board: without a calibration the arm does not know where the board is")
    if not 0.0 < args.speed_scale <= 0.5:
        ap.error("--speed-scale must be in (0, 0.5]")

    policy = make_policy("scripted-blind", 0.0, board=None if args.board is None else Path(args.board),
                         speed_scale=args.speed_scale)
    policy.load()
    problems = testvectors.verify(policy, Path(args.vectors))  # before anything moves; run_live checks again
    if problems:
        print("REFUSED: the policy does not reproduce its test vectors:", *problems[:5], sep="\n  ")
        return 1

    instruction = f"Move the pawn from {args.from_sq} to {args.to_sq}."
    stamp = time.strftime("%Y%m%d_%H%M%S")
    log = REPO / "runs" / "trials" / f"{stamp}_chess_{args.from_sq}_{args.to_sq}.jsonl"
    try:
        with Parol6Arm(args.host, args.port, real=args.real) as arm:
            arm.gripper_setup(args.variant)
            input("  The arm will move slowly to the ready pose above the board. Enter to go: ")
            arm.move_to(READY_Q, allow_large=True, timeout=60.0)
            arm.gripper(0.0)
            input(f"  Pawn on the centre of {args.from_sq}, hand on the e-stop. Enter to run '{instruction}': ")
            env = RealArmEnv(arm, instruction, max_seconds=2 * EPISODE_SECONDS / args.speed_scale)
            result = run_live(env, policy, Task("pawn_move"), 0, vectors=Path(args.vectors), log_path=log)
    except (ArmError, LiveRefused) as e:
        print(f"STOPPED before the trial: {e}")
        return 1

    print(f"\n{result.steps} steps; stopped: {result.stopped or 'no'} {result.detail}; "
          f"policy finished: {result.finished}; clipped {result.safety_clipped_steps}; late {result.late_steps}; "
          f"pauses {result.pauses}; worst tracking error {np.degrees(result.max_tracking_error):.2f} deg")
    success = input("  Pawn upright on the target square? y / n: ").strip().lower().startswith("y")
    failure = None
    if not success:
        while failure not in FAILURES:
            failure = input(f"  Why? {' / '.join(FAILURES)}: ").strip().lower()
    note = input("  Any note (Enter for none): ").strip()
    row = {"time": stamp, "real": args.real, "from": args.from_sq, "to": args.to_sq, "success": success,
           "failure": failure, "note": note, "speed_scale": args.speed_scale, "board": args.board,
           "vectors": args.vectors, **asdict(result)}
    trials = REPO / "runs" / "trials" / "chess_trials.jsonl"
    with trials.open("a") as f:
        f.write(json.dumps(row) + "\n")
    print(f"Logged to {trials} (steps in {log})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
