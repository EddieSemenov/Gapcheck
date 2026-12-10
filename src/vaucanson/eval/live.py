"""Run one episode of a policy against a live arm, with the checks a live arm needs.

The loop is the one in eval/runner.py (policy, then the safety filter, then the environment) with four things
added: it refuses to start unless the policy reproduces its test vectors; it keeps real time at CONTROL_HZ; it
stops the arm when something looks wrong; and it logs every step.

It only needs an object with the Env protocol plus stop(). The real arm's is in hardware/ (and only Eddie runs
it); in tests the simulator stands in, so everything here is exercised without hardware.

Stops, each with env.stop() called before returning:
- "tracking": the reported joints are further than `tracking_tol` from the command for `tracking_steps` steps
  in a row (a stall, a collision, or a mapping that is wrong);
- "action": the policy returned something that is not finite;
- "overrun": inside a chunk, a control step started more than `overrun_s` late (the PAROL6 controller stops a
  stream by itself 0.25 s after the last target, so by then the arm is already braking);
- "operator": Ctrl-C;
- "error": the environment raised.

A slow act() between chunks is not a stop. The arm holds while the policy thinks, the schedule restarts from
there, and the result counts it under `pauses`.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

from vaucanson.control.safety import SafetyFilter
from vaucanson.eval import testvectors
from vaucanson.policy.base import Policy
from vaucanson.sim.env import DT, MAX_CHUNK, Action, Env, Observation, Task


class LiveEnv(Env, Protocol):
    def stop(self) -> None:
        """Cancel motion and hold position. Must be safe to call at any time, more than once."""
        ...


class Clock:
    """Real time. Tests pass a fake one."""

    def now(self) -> float:
        return time.monotonic()

    def sleep_until(self, t: float) -> None:
        delay = t - time.monotonic()
        if delay > 0:
            time.sleep(delay)


class LiveRefused(RuntimeError):
    """The episode was not started."""


@dataclass
class LiveResult:
    policy: str
    instruction: str
    steps: int
    stopped: str | None  # None: ran to the end; else tracking, action, overrun, operator, error
    detail: str
    finished: bool  # the policy said it was done
    safety_clipped_steps: int
    late_steps: int  # steps that started more than half a period late
    pauses: int  # times act() took longer than overrun_s; the arm waited
    max_tracking_error: float  # rad
    info: dict = field(default_factory=dict)  # the env's last step info (success, when the env can judge it)
    policy_report: dict = field(default_factory=dict)
    log: str | None = None


def _plain(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    return x


def run_live(env: LiveEnv, policy: Policy, task: Task, seed: int = 0, *, vectors: Path | None,
             allow_unverified: bool = False, safety: SafetyFilter | None = None, clock: Clock | None = None,
             log_path: Path | None = None, max_steps: int | None = None, tracking_tol: float = 0.15,
             tracking_steps: int = 10, overrun_s: float = 0.2) -> LiveResult:
    """One episode. `vectors`: a file from eval/testvectors.py recorded from this policy; the episode is
    refused if the loaded policy does not reproduce it. Passing None is refused too unless allow_unverified.
    The policy must not be privileged: there is no ground truth on a live arm."""
    if policy.privileged:
        raise LiveRefused(f"{policy.name} reads ground truth; a live arm has none")
    if vectors is None:
        if not allow_unverified:
            raise LiveRefused("no test vectors given; record them in sim first (eval/testvectors.py)")
    else:
        problems = testvectors.verify(policy, Path(vectors))
        if problems:
            raise LiveRefused("the policy does not reproduce its test vectors: " + "; ".join(problems[:3]))

    clock = clock if clock is not None else Clock()
    safety = safety if safety is not None else SafetyFilter(dt=DT)
    max_steps = int(max_steps if max_steps is not None else env.max_steps)
    log = None
    if log_path is not None:
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        log = Path(log_path).open("w")

    def write(row: dict) -> None:
        if log is not None:
            log.write(json.dumps(_plain(row)) + "\n")

    steps = clipped = late = off_track = pauses = 0
    worst = 0.0
    stopped, detail, info, finished = None, "", {}, False
    obs: Observation | None = None
    try:
        obs = env.reset(task, seed, privileged=False)
        testvectors._reset(policy, seed)
        safety.reset(np.append(obs.joint_cmd, obs.gripper_cmd))
        write({"event": "start", "policy": policy.name, "instruction": obs.instruction, "joint_pos": obs.joint_pos,
               "vectors": None if vectors is None else str(vectors), "wall_time": time.time()})
        tick = clock.now()
        done = False
        while not done and stopped is None and steps < max_steps:
            chunk = policy.act(obs)
            if not 1 <= len(chunk) <= MAX_CHUNK:
                stopped, detail = "action", f"{len(chunk)} actions in a chunk; allowed 1..{MAX_CHUNK}"
                break
            finished = bool(policy.report().get("finished", False))
            if clock.now() - tick > overrun_s:
                pauses += 1
                tick = clock.now()
            cmd = np.append(obs.joint_cmd, obs.gripper_cmd)
            for action in chunk:
                target = np.append(cmd[:6] + np.asarray(action.joint_delta, dtype=np.float64), action.gripper)
                if not np.isfinite(target).all():
                    stopped, detail = "action", "the policy returned a value that is not finite"
                    break
                started = clock.now()
                if started - tick > overrun_s:
                    stopped, detail = "overrun", f"a control step started {started - tick:.2f} s late"
                    break
                late += int(started - tick > DT / 2)
                clock.sleep_until(tick)
                tick = max(tick, started) + DT
                safe, modified = safety(target)
                clipped += int(modified)
                result = env.step(Action(safe[:6] - cmd[:6], float(safe[6])))
                obs, done, info = result.obs, result.done, result.info
                cmd = np.append(obs.joint_cmd, obs.gripper_cmd)
                steps += 1
                error = float(np.abs(obs.joint_pos - obs.joint_cmd).max())
                worst = max(worst, error)
                off_track = off_track + 1 if error > tracking_tol else 0
                write({"step": steps, "t": started, "joint_pos": obs.joint_pos, "joint_cmd": obs.joint_cmd,
                       "gripper": obs.gripper, "gripper_cmd": obs.gripper_cmd, "clipped": bool(modified)})
                if off_track >= tracking_steps:
                    stopped = "tracking"
                    detail = f"joints {np.degrees(error):.1f} deg from the command for {off_track} steps"
                if done or stopped is not None or steps >= max_steps:
                    break
            if finished:  # the chunk just run was the policy holding still after its last move
                break
    except KeyboardInterrupt:
        stopped, detail = "operator", "interrupted"
    except Exception as e:  # noqa: BLE001  the arm is stopped below whatever went wrong, then this is reported
        stopped, detail = "error", f"{type(e).__name__}: {e}"
    finally:
        if stopped is not None:
            try:
                env.stop()
            except Exception as e:  # noqa: BLE001
                detail += f" (and stop() failed: {e})"
        out = LiveResult(
            policy=policy.name, instruction="" if obs is None else obs.instruction, steps=steps, stopped=stopped,
            detail=detail, finished=finished, safety_clipped_steps=clipped, late_steps=late,
            pauses=pauses, max_tracking_error=worst, info=_plain(info), policy_report=_plain(policy.report()),
            log=None if log_path is None else str(log_path))
        write({"event": "end", **asdict(out)})
        if log is not None:
            log.close()
    return out
