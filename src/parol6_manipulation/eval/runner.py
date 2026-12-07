"""Run episodes of a policy in an environment, through the safety filter, and summarise them.

The safety filter sits here, between the policy and the environment, so every policy is limited the same way
and the number of clipped steps is comparable across policies.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass

import numpy as np

from parol6_manipulation.control.safety import SafetyFilter
from parol6_manipulation.policy.base import Policy
from parol6_manipulation.sim.env import DT, MAX_CHUNK, Action, Env, Task

LIFT_MIN = 0.010  # m: the pawn rose at least this much at some point => it was grasped and lifted
CLIP_WARN_FRACTION = 0.05


@dataclass
class EpisodeResult:
    task: str
    seed: int
    success: bool
    failure: str | None  # None on success, else one of: plan, perception, grasp, placement, limit, timeout
    placement_error_mm: float
    steps: int
    time_s: float | None  # sim time to success
    safety_clipped_steps: int
    env_clamped_steps: int
    attempts: int
    policy_failure: str | None
    final_state_hash: str
    wall_s: float


def label_failure(info: dict, report: dict, clipped: int, steps: int) -> str:
    """Why an unsuccessful episode failed, most specific cause first."""
    reason = report.get("failure") or ""
    if reason.startswith("perception"):
        return "perception"
    if reason:
        return "plan"  # the policy gave up: no IK solution, or a situation it has no skill for
    if steps and clipped / steps > CLIP_WARN_FRACTION:
        return "limit"
    if info.get("max_rise", 0.0) < LIFT_MIN:
        return "grasp"  # the pawn never left the board
    if report.get("finished", True):
        return "placement"  # lifted, and the policy finished, but the pawn is not standing on the target
    return "timeout"


def run_episode(env: Env, policy: Policy, task: Task, seed: int, *, safety: SafetyFilter | None = None) -> EpisodeResult:
    """safety: the filter to use (it is reset here); None builds the default one from the limits file."""
    t0 = time.perf_counter()
    obs = env.reset(task, seed, privileged=policy.privileged)
    try:
        policy.reset(seed)
    except TypeError:
        policy.reset()
    safety = safety if safety is not None else SafetyFilter(dt=DT)
    safety.reset(np.append(obs.joint_cmd, obs.gripper_cmd))
    clipped, steps, info, done = 0, 0, {}, False
    while not done:
        chunk = policy.act(obs)
        if not 1 <= len(chunk) <= MAX_CHUNK:
            raise ValueError(f"{policy.name}.act() returned {len(chunk)} actions; allowed 1..{MAX_CHUNK}")
        cmd = np.append(obs.joint_cmd, obs.gripper_cmd)
        for action in chunk:
            target = np.append(cmd[:6] + np.asarray(action.joint_delta, dtype=np.float64), action.gripper)
            safe, modified = safety(target)
            clipped += int(modified)
            result = env.step(Action(safe[:6] - cmd[:6], float(safe[6])))
            obs, done, info = result.obs, result.done, result.info
            cmd = np.append(obs.joint_cmd, obs.gripper_cmd)
            steps += 1
            if done:
                break
    report = policy.report()
    success = bool(info.get("success", False))
    return EpisodeResult(
        task=task.name, seed=int(seed), success=success,
        failure=None if success else label_failure(info, report, clipped, steps),
        placement_error_mm=1000.0 * float(info.get("placement_error", float("nan"))),
        steps=steps, time_s=steps * DT if success else None,
        safety_clipped_steps=clipped, env_clamped_steps=int(info.get("env_clamped_steps", 0)),
        attempts=int(report.get("attempts", 0)), policy_failure=report.get("failure"),
        final_state_hash=env.state_hash(), wall_s=time.perf_counter() - t0,
    )


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a success rate."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def summarise(results: list[EpisodeResult]) -> dict:
    def block(rs: list[EpisodeResult]) -> dict:
        n, k = len(rs), sum(r.success for r in rs)
        lo, hi = wilson(k, n)
        steps = sum(r.steps for r in rs)
        failures: dict[str, int] = {}
        for r in rs:
            if r.failure:
                failures[r.failure] = failures.get(r.failure, 0) + 1
        ok = [r for r in rs if r.success]
        return {
            "episodes": n, "successes": k, "success_rate": k / n if n else float("nan"),
            "wilson95": [lo, hi], "failures": failures,
            "median_placement_error_mm": float(np.median([r.placement_error_mm for r in ok])) if ok else None,
            "max_placement_error_mm": float(np.max([r.placement_error_mm for r in ok])) if ok else None,
            "median_time_s": float(np.median([r.time_s for r in ok])) if ok else None,
            "safety_clipped_fraction": sum(r.safety_clipped_steps for r in rs) / steps if steps else 0.0,
            "env_clamped_steps": sum(r.env_clamped_steps for r in rs),
        }

    tasks = sorted({r.task for r in results})
    return {"overall": block(results), "tasks": {t: block([r for r in results if r.task == t]) for t in tasks},
            "episodes": [asdict(r) for r in results]}


def run_eval(env: Env, policy: Policy, tasks: list[Task], seeds: list[int], *, verbose: bool = True,
             safety: SafetyFilter | None = None) -> dict:
    results = []
    for task in tasks:
        for seed in seeds:
            r = run_episode(env, policy, task, seed, safety=safety)
            results.append(r)
            if verbose:
                t = f"{r.time_s:5.1f}s" if r.success else "   -  "
                print(f"  {task.name:<18} seed {seed:>5}: {'ok  ' if r.success else 'FAIL'} {t} "
                      f"err {r.placement_error_mm:6.1f} mm  attempts {r.attempts}  clipped {r.safety_clipped_steps:>3}"
                      f"  {r.failure or ''} {('(' + r.policy_failure + ')') if r.policy_failure else ''}")
    return summarise(results)
