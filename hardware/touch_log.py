"""Bring-up check 2: record touch points for calib/touch.py.

This script never moves the arm. You bring the tool tip onto each point yourself (commander jog, slowly, jaws
closed so the tip is one point), then type the point's name here; it reads the reported joints and writes them
down. Afterwards:

    PYTHONPATH=src .venv/bin/python -m vaucanson.calib.touch runs/calib/touch_<time>.json

What to touch: at least 10 points whose positions you know. Board squares are the easy ones: type a square
name (a1 ... f6) and the point is that square's centre on the board surface. For anything else type
`name x y z` in metres in the same frame as the board (origin at the board centre on the surface it lies on,
x along the ranks away from the robot, y along the files, z up).

Tilt the wrist differently between touches (20 degrees or more off vertical on some) and spread the points over
the board. Straight-down touches alone cannot separate the tip length from the base height, and the fit will
say so.

    PYTHONPATH=src:. .venv/bin/python -m hardware.touch_log --real

Run by Eddie only. UNTESTED: written without the arm and never executed (hard rule 1). In particular it is not
known whether the controller lets this client read angles while the commander is jogging the arm.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

from hardware.arm import ArmError, Parol6Arm
from hardware.joint_map import REPO
from vaucanson.calib.touch import board_point


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--real", action="store_true", help="read the real arm (default: the API's simulator)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5001)
    ap.add_argument("--frame", default="board")
    args = ap.parse_args()
    touches = []
    out = REPO / "runs" / "calib" / f"touch_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        with Parol6Arm(args.host, args.port, real=args.real) as arm:
            print("Tip on a point, then type its name (a square, or `name x y z` in metres). Empty line to finish.")
            while True:
                line = input(f"[{len(touches)} recorded] point: ").split()
                if not line:
                    break
                name = line[0]
                try:
                    p = [float(v) for v in line[1:4]] if len(line) >= 4 else board_point(name).tolist()
                except ValueError as e:
                    print(f"  not recorded: {e}")
                    continue
                q = arm.read_mean()
                touches.append({"name": name, "p": p, "q": q.tolist()})
                # Saved after every point, so a crash loses nothing.
                out.write_text(json.dumps({"frame": args.frame, "units": "m, rad, MJCF joint convention",
                                           "real": args.real, "touches": touches}, indent=2))
                print(f"  recorded {name}: p = {p}, q = {[round(v, 4) for v in q.tolist()]}")
    except ArmError as e:
        print(f"STOPPED: {e}")
        return 1
    print(f"Wrote {len(touches)} touches to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
