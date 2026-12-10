"""Evaluate a policy on a seed bank.

    PYTHONPATH=src .venv/bin/python -m vaucanson.eval.run --policy scripted --bank dev --check

  --check     apply the M1 pass criteria (success rate, clipped steps, identical second run); exit 1 on failure
  --sweep     also run with pose noise added to the oracle estimate, e.g. --sweep 0,2,5,10 (mm, sigma per axis)
  --noise-mm  pose noise for the main run (default 0)
  --actuators     run on an imperfect arm: a profile from configs/actuator_profiles.json (default none)
  --offset-sweep  also run with hidden joint offsets of up to this many degrees per joint, e.g. 0,0.25,0.5,1

Results go to runs/m1/eval_results.json unless --out says otherwise.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from vaucanson.eval.runner import CLIP_WARN_FRACTION, run_eval
from vaucanson.policy.base import Policy
from vaucanson.policy.estimator import KnownBoardEstimator, OracleEstimator
from vaucanson.policy.scripted import ScriptedPolicy
from vaucanson.sim.actuators import ActuatorProfile, ImperfectArm
from vaucanson.sim.chess import ChessEnv, load_tasks
from vaucanson.sim.model import REPO

SEED_BANKS = REPO / "configs" / "seed_banks.json"
MIN_SUCCESS = 0.90


def make_policy(name: str, noise_mm: float, *, board: Path | None = None, speed_scale: float = 1.0) -> Policy:
    """board: a touch-point fit (runs/calib/touch_fit.json) saying where the real board is; only the blind
    policy uses it. Without it the blind policy believes the board is at its nominal place in the sim."""
    if name == "scripted":
        return ScriptedPolicy(OracleEstimator(noise_m=noise_mm / 1000.0), speed_scale=speed_scale)
    if name == "scripted-blind":  # no perception: known board, pawn on the named square's centre, one attempt
        est = KnownBoardEstimator() if board is None else KnownBoardEstimator.from_touch_fit(board)
        return ScriptedPolicy(est, name="scripted-blind", max_attempts=1, speed_scale=speed_scale,
                              table_z=est.table_z)
    raise SystemExit(f"unknown policy {name!r}; known: scripted, scripted-blind")


def evaluate(policy_name: str, noise_mm: float, tasks, seeds, verbose: bool,
             actuators: ActuatorProfile | None = None) -> dict:
    env = ChessEnv()
    if actuators is not None and not actuators.perfect:
        env = ImperfectArm(env, actuators)
    policy = make_policy(policy_name, noise_mm)
    policy.load()
    try:
        return run_eval(env, policy, tasks, seeds, verbose=verbose)
    finally:
        env.close()


def print_summary(title: str, summary: dict) -> None:
    print(f"\n{title}")
    for name, b in [*summary["tasks"].items(), ("ALL", summary["overall"])]:
        lo, hi = b["wilson95"]
        err = "   -  " if b["median_placement_error_mm"] is None else f"{b['median_placement_error_mm']:5.1f}"
        t = "   - " if b["median_time_s"] is None else f"{b['median_time_s']:5.1f}"
        print(f"  {name:<18} {b['successes']:>3}/{b['episodes']:<3} = {b['success_rate']:6.1%}  "
              f"95% CI [{lo:.0%}, {hi:.0%}]  median error {err} mm  median time {t} s  "
              f"clipped {b['safety_clipped_fraction']:.1%}  failures {b['failures'] or '-'}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--policy", default="scripted")
    ap.add_argument("--bank", default="dev", help="name in configs/seed_banks.json")
    ap.add_argument("--tasks", default="all", help="comma-separated task names, or 'all'")
    ap.add_argument("--noise-mm", type=float, default=0.0)
    ap.add_argument("--sweep", default=None, help="comma-separated noise levels in mm for an extra sweep")
    ap.add_argument("--actuators", default="none", help="profile in configs/actuator_profiles.json")
    ap.add_argument("--offset-sweep", default=None,
                    help="comma-separated hidden joint offsets in degrees for an extra sweep")
    ap.add_argument("--check", action="store_true", help="apply the M1 pass criteria")
    ap.add_argument("--out", default=str(REPO / "runs" / "m1" / "eval_results.json"))
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    banks = {k: v for k, v in json.loads(SEED_BANKS.read_text()).items() if not k.startswith("_")}
    if args.bank not in banks:
        raise SystemExit(f"unknown seed bank {args.bank!r}; known: {sorted(banks)}")
    seeds = banks[args.bank]
    all_tasks = load_tasks()
    tasks = all_tasks if args.tasks == "all" else [t for t in all_tasks if t.name in args.tasks.split(",")]
    if not tasks:
        raise SystemExit(f"no task matched {args.tasks!r}; known: {[t.name for t in all_tasks]}")
    if len(seeds) < 10:
        print(f"NOTE: {len(seeds)} seeds per task is a smoke test, not a basis for comparing configurations.")

    print(f"policy={args.policy} bank={args.bank} ({len(seeds)} seeds) tasks={[t.name for t in tasks]} "
          f"noise={args.noise_mm} mm actuators={args.actuators}")
    try:
        actuators = ActuatorProfile.load(args.actuators)
    except ValueError as e:
        raise SystemExit(str(e))
    summary = evaluate(args.policy, args.noise_mm, tasks, seeds, verbose=not args.quiet, actuators=actuators)
    print_summary("Results", summary)
    report = {"policy": args.policy, "bank": args.bank, "seeds": seeds, "noise_mm": args.noise_mm,
              "actuators": args.actuators, **summary}

    problems = []
    if args.check:
        again = evaluate(args.policy, args.noise_mm, tasks, seeds, verbose=False, actuators=actuators)
        first = [(e["task"], e["seed"], e["success"], e["steps"], e["final_state_hash"]) for e in summary["episodes"]]
        second = [(e["task"], e["seed"], e["success"], e["steps"], e["final_state_hash"]) for e in again["episodes"]]
        report["deterministic"] = first == second
        if first != second:
            problems.append(f"second run differs in {sum(a != b for a, b in zip(first, second))} episodes")
        o = summary["overall"]
        if o["success_rate"] < MIN_SUCCESS:
            problems.append(f"success rate {o['success_rate']:.1%} is below {MIN_SUCCESS:.0%}")
        if o["safety_clipped_fraction"] > CLIP_WARN_FRACTION:
            problems.append(f"safety filter clipped {o['safety_clipped_fraction']:.1%} of steps")

    if args.sweep:
        report["noise_sweep"] = {}
        print("\nPose-noise sweep (sigma per axis, added to the oracle's pawn and board positions)")
        for level in [float(x) for x in args.sweep.split(",")]:
            s = summary if level == args.noise_mm else evaluate(args.policy, level, tasks, seeds, verbose=False,
                                                                actuators=actuators)
            o = s["overall"]
            lo, hi = o["wilson95"]
            report["noise_sweep"][f"{level:g}"] = {k: o[k] for k in ("episodes", "successes", "success_rate",
                                                                      "wilson95", "failures",
                                                                      "median_placement_error_mm")}
            err = "  - " if o["median_placement_error_mm"] is None else f"{o['median_placement_error_mm']:.1f}"
            print(f"  {level:>4g} mm: {o['successes']:>3}/{o['episodes']:<3} = {o['success_rate']:6.1%}  "
                  f"95% CI [{lo:.0%}, {hi:.0%}]  median error {err} mm  failures {o['failures'] or '-'}")

    if args.offset_sweep:
        import numpy as np

        report["offset_sweep"] = {}
        print("\nJoint-offset sweep (hidden constant offset per joint, uniform in +- the value; nothing else imperfect)")
        for level in [float(x) for x in args.offset_sweep.split(",")]:
            o = evaluate(args.policy, args.noise_mm, tasks, seeds, verbose=False,
                         actuators=ActuatorProfile.offsets_only(np.radians(level)))["overall"]
            lo, hi = o["wilson95"]
            report["offset_sweep"][f"{level:g}"] = {k: o[k] for k in ("episodes", "successes", "success_rate",
                                                                       "wilson95", "failures",
                                                                       "median_placement_error_mm")}
            err = "  - " if o["median_placement_error_mm"] is None else f"{o['median_placement_error_mm']:.1f}"
            print(f"  {level:>4g} deg: {o['successes']:>3}/{o['episodes']:<3} = {o['success_rate']:6.1%}  "
                  f"95% CI [{lo:.0%}, {hi:.0%}]  median error {err} mm  failures {o['failures'] or '-'}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f"\nWrote {out}")
    if args.check:
        for p in problems:
            print(f"FAIL  {p}")
        print("M1 FAIL" if problems else "M1 PASS")
        return 1 if problems else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
