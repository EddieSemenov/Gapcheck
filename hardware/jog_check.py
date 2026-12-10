"""Bring-up check 1: does each joint move the way the simulation says it should?

For each joint in turn, from wherever the arm stands: the sim's forward kinematics says where the TCP should go
for a small positive move; you press Enter; the arm makes that move slowly and comes back; you say whether the
real arm moved the way the sim said. A wrong sign or offset in configs/firmware_joint_map.json shows up here
as a joint turning the wrong way, or the wrong joint turning.

Start from the commander's standby pose with the workspace clear.

    PYTHONPATH=src:. .venv/bin/python -m hardware.jog_check            # rehearsal in the API's simulator
    PYTHONPATH=src:. .venv/bin/python -m hardware.jog_check --real     # the arm

Results go to runs/bringup/. Run by Eddie only.

UNTESTED: written without the arm and never executed (hard rule 1).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from hardware.arm import ArmError, Parol6Arm
from hardware.joint_map import REPO
from vaucanson.control.kinematics import Kinematics

STEP = float(np.radians(5.0))


def describe(d: np.ndarray) -> str:
    """A TCP displacement in the arm's base frame, in words. x is forward from the base, y to its left, z up."""
    words = []
    for value, plus, minus in zip(d, ("forward", "left", "up"), ("back", "right", "down")):
        if abs(value) >= 0.002:
            words.append(f"{1000 * abs(value):.0f} mm {plus if value > 0 else minus}")
    return ", ".join(words) if words else "almost nowhere (the joint only turns the tool)"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--real", action="store_true", help="move the real arm (default: the API's simulator)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5001)
    ap.add_argument("--step-deg", type=float, default=np.degrees(STEP))
    args = ap.parse_args()
    step = float(np.radians(args.step_deg))
    kin = Kinematics(limits_file=None)
    results = []
    try:
        with Parol6Arm(args.host, args.port, real=args.real) as arm:
            start = arm.read_mean()
            print(f"Reported joints (MJCF rad): {np.round(start, 4)}")
            print(f"Standby in MJCF rad would be: {np.round(arm.map.standby_mjcf(), 4)}")
            for i, name in enumerate(arm.map.joints):
                target = start.copy()
                target[i] += step
                if arm.map.problems(target):
                    target[i] = start[i] - step  # no room on the plus side: test the minus side
                sign = "+" if target[i] > start[i] else "-"
                moved = kin.tcp(target)[0] - kin.tcp(start)[0]
                print(f"\n{name}: {sign}{np.degrees(step):.0f} deg. The sim says the TCP goes {describe(moved)}.")
                answer = input("  Enter to move, s to skip, q to quit: ").strip().lower()
                if answer == "q":
                    break
                if answer == "s":
                    results.append({"joint": name, "skipped": True})
                    continue
                after = arm.move_to(target)
                verdict = input("  Did the real arm move like that? y / n, then any note: ").strip()
                back = arm.move_to(start)
                results.append({
                    "joint": name, "commanded_delta": float(target[i] - start[i]),
                    "reported_delta": (after - start).tolist(), "sim_tcp_delta_m": moved.tolist(),
                    "matches_sim": verdict.lower().startswith("y"), "note": verdict,
                    "return_error": (back - start).tolist(),
                })
    except ArmError as e:
        print(f"STOPPED: {e}")
    out = REPO / "runs" / "bringup" / f"jog_check_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"real": args.real, "step_rad": step, "joints": results}, indent=2))
    bad = [r["joint"] for r in results if not r.get("skipped") and not r["matches_sim"]]
    done = [r for r in results if not r.get("skipped")]
    print(f"\nWrote {out}")
    if bad:
        print(f"JOG CHECK FAIL: {bad} did not move as the sim says. Fix configs/firmware_joint_map.json first.")
        return 1
    print("JOG CHECK PASS" if len(done) == 6 else f"JOG CHECK INCOMPLETE: {len(done)} of 6 joints checked")
    return 0 if len(done) == 6 else 1


if __name__ == "__main__":
    sys.exit(main())
