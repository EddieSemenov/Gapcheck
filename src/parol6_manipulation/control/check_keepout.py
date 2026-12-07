"""S3 check: the Cartesian keep-out keeps the arm off the scene without getting in the baseline's way.

    PYTHONPATH=src .venv/bin/python -m parol6_manipulation.control.check_keepout [--out runs/s3] [--no-eval]

Uses the "keepout" settings in configs/parol6_limits.json whether or not they are enabled there.
Checks (each prints PASS or FAIL; exit code 1 if any fails):
  commands   random joint targets through the safety filter: no command breaches the keep-out, the filter did
             have to step in, and the same targets without the keep-out do breach it
  contacts   the same kind of command stream stepped in the simulator with the scene: the arm never touches an
             env_* geom
  eval       scripted baseline on the dev bank in the scene, keep-out off and on (filter and planner), same
             seeds: success rate with it on lies inside the 95% Wilson interval of the run with it off, and the
             clipped-step fraction stays under the runner's warning level; both are reported

Metres, radians, seconds.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from parol6_manipulation.control.keepout import LIMITS_FILE, Keepout
from parol6_manipulation.control.safety import Limits, SafetyFilter
from parol6_manipulation.eval.runner import CLIP_WARN_FRACTION, run_eval
from parol6_manipulation.policy.estimator import OracleEstimator
from parol6_manipulation.policy.scripted import ScriptedPolicy
from parol6_manipulation.sim.chess import READY_Q, ChessEnv, load_tasks
from parol6_manipulation.sim.env import DT, Action, Task
from parol6_manipulation.sim.model import ARM_BODIES, REPO
from parol6_manipulation.sim.scene import PREFIX

SEEDS = (0, 1, 2, 3, 4)
STEPS = 2000  # control steps per seed (100 s)
RETARGET_EVERY = 40  # steps between new random targets
TOL = 1e-6


def targets(seed: int, lim: Limits, n: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    picks = rng.uniform(lim.pos_min, lim.pos_max, (n // RETARGET_EVERY + 1, 7))
    return np.repeat(picks, RETARGET_EVERY, axis=0)[:n]


def check_commands(keepout: Keepout) -> dict:
    lim = Limits.parol6()
    start = np.append(READY_Q, 0.0)
    problems, breaches, stops, unguarded, worst = [], 0, 0, 0, (np.inf, "", "")
    for seed in SEEDS:
        guarded, plain = SafetyFilter(dt=DT, keepout=keepout), SafetyFilter(dt=DT, keepout=None)
        guarded.reset(start)
        plain.reset(start)
        for i, target in enumerate(targets(seed, lim, STEPS)):
            cmd, _ = guarded(target)
            breaches += not keepout.clear(cmd)
            unguarded += not keepout.clear(plain(target)[0])
            if i % 5 == 0:
                worst = min(worst, keepout.clearance(cmd))
        stops += guarded.keepout_stops
    if breaches:
        problems.append(f"{breaches} commands breached the keep-out")
    if worst[0] < -TOL:
        problems.append(f"{worst[1]} came {-1000 * worst[0]:.1f} mm inside the minimum distance to {worst[2]}")
    if not stops or not unguarded:
        problems.append("the keep-out never had to act; the test shows nothing")
    n = len(SEEDS) * STEPS
    return {"problems": problems, "commands": n, "breaches": breaches, "keepout_stops": stops,
            "breaches_without_keepout": unguarded, "smallest_clearance_m": worst[0], "between": list(worst[1:])}


def check_contacts(keepout: Keepout, scene: str) -> dict:
    lim = Limits.parol6()
    env = ChessEnv(scene=scene)
    m, d = env.model, env.data
    arm = {g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name in ARM_BODIES}
    envg = {g for g in range(m.ngeom) if m.geom(g).name.startswith(PREFIX)}
    hits: dict[str, int] = {}
    try:
        for seed in SEEDS:
            obs = env.reset(Task("keepout_random"), seed)
            f = SafetyFilter(dt=DT, keepout=keepout)
            f.reset(np.append(obs.joint_cmd, obs.gripper_cmd))
            for target in targets(100 + seed, lim, STEPS):
                cmd, _ = f(target)
                env.done = False  # keep stepping past the episode's time limit
                obs = env.step(Action(cmd[:6] - obs.joint_cmd, float(cmd[6]))).obs
                for c in d.contact[:d.ncon]:
                    if (c.geom1 in arm and c.geom2 in envg) or (c.geom2 in arm and c.geom1 in envg):
                        a, e = (c.geom1, c.geom2) if c.geom1 in arm else (c.geom2, c.geom1)
                        key = f"{m.body(m.geom_bodyid[a]).name} / {m.geom(e).name}"
                        hits[key] = hits.get(key, 0) + 1
    finally:
        env.close()
    problems = [f"the arm touched the scene on {sum(hits.values())} steps: {hits}"] if hits else []
    return {"problems": problems, "steps": len(SEEDS) * STEPS, "contacts": hits}


def check_eval(keepout: Keepout, scene: str) -> dict:
    seeds = json.loads((REPO / "configs" / "seed_banks.json").read_text())["dev"]
    tasks = load_tasks()
    out, problems = {}, []
    for label, k in (("off", None), ("on", keepout)):
        env = ChessEnv(scene=scene)
        policy = ScriptedPolicy(OracleEstimator(), keepout=k)
        policy.load()
        safety = SafetyFilter(dt=DT, keepout=k)
        try:
            s = run_eval(env, policy, tasks, seeds, verbose=False, safety=safety)
        finally:
            env.close()
        o = s["overall"]
        steps = sum(e["steps"] for e in s["episodes"])
        out[label] = {**{key: o[key] for key in ("episodes", "successes", "success_rate", "wilson95", "failures",
                                                  "median_placement_error_mm", "median_time_s",
                                                  "safety_clipped_fraction")},
                      "steps": steps, "safety_clipped_steps": sum(e["safety_clipped_steps"] for e in s["episodes"]),
                      "keepout_stops": safety.keepout_stops, "last_breach": safety.last_breach}
    lo, hi = out["off"]["wilson95"]
    if not lo <= out["on"]["success_rate"] <= hi:
        problems.append(f"success rate with the keep-out {out['on']['success_rate']:.1%} is outside "
                        f"[{lo:.0%}, {hi:.0%}]")
    if out["on"]["safety_clipped_fraction"] > CLIP_WARN_FRACTION:
        problems.append(f"{out['on']['safety_clipped_fraction']:.1%} of steps clipped with the keep-out on")
    return {"problems": problems, **out}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(REPO / "runs" / "s3"))
    ap.add_argument("--no-eval", action="store_true", help="skip the two eval runs")
    args = ap.parse_args()

    scene = json.loads(LIMITS_FILE.read_text())["keepout"]["scene"]
    keepout = Keepout.from_config(force=True)
    checks = [("commands", lambda: check_commands(keepout)), ("contacts", lambda: check_contacts(keepout, scene))]
    if not args.no_eval:
        checks.append(("eval", lambda: check_eval(keepout, scene)))

    report, failed = {"scene": scene, "min_distance": keepout.margins}, False
    for name, fn in checks:
        r = fn()
        report[name] = r
        failed |= bool(r["problems"])
        print(f"{'FAIL' if r['problems'] else 'PASS'}  {name}")
        for p in r["problems"]:
            print(f"      {p}")
        if name == "commands":
            print(f"      {r['commands']} commands: {r['breaches']} breaches, keep-out braked on {r['keepout_stops']} "
                  f"steps; without it {r['breaches_without_keepout']} commands breach")
            print(f"      smallest clearance beyond the minimum distance: {1000 * r['smallest_clearance_m']:.1f} mm "
                  f"({r['between'][0]} to {r['between'][1]})")
        if name == "contacts":
            print(f"      {r['steps']} simulated steps, {sum(r['contacts'].values())} with arm-to-scene contact")
        if name == "eval":
            for label in ("off", "on"):
                b = r[label]
                print(f"      keep-out {label:<3}: {b['successes']}/{b['episodes']} = {b['success_rate']:.0%}  "
                      f"95% CI [{b['wilson95'][0]:.0%}, {b['wilson95'][1]:.0%}]  clipped {b['safety_clipped_steps']}"
                      f"/{b['steps']} steps ({b['safety_clipped_fraction']:.1%})  keep-out stops {b['keepout_stops']}"
                      f"  failures {b['failures'] or '-'}")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2))
    print(f"\nWrote {out_dir / 'report.json'}")
    print("S3 FAIL" if failed else "S3 PASS")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
