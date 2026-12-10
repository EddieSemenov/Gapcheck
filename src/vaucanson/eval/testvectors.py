"""Test vectors for a policy: recorded observations with the actions the policy gave for them.

A policy that is copied to another machine, exported to another format, or loaded from the wrong checkpoint
can run without error and still be a different policy. Test vectors catch that: `record` runs one episode in
sim and stores every observation the policy was asked about together with the chunk it returned; `verify`
feeds the same observations to a freshly loaded policy, in the same order, and lists every difference. A
runner on the real arm should verify first and refuse to start on any difference.

Policies keep state between calls, so the vectors of one file are one episode and are replayed from reset().

    PYTHONPATH=src .venv/bin/python -m vaucanson.eval.testvectors record --policy scripted --out runs/vectors/scripted.npz
    PYTHONPATH=src .venv/bin/python -m vaucanson.eval.testvectors verify --policy scripted runs/vectors/scripted.npz

The idea of shipping test vectors beside an exported policy, with a runner that refuses to start when they do
not reproduce, is from Micah Zinnerman's "Sim to real on one desk" talk (December 2026). No code from it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from vaucanson.control.safety import SafetyFilter
from vaucanson.policy.base import Policy
from vaucanson.sim.env import DT, MAX_CHUNK, Action, Env, Observation, Task

FORMAT = 1
ARRAYS = ("joint_pos", "joint_vel", "joint_cmd", "ee_pos", "ee_quat")
SCALARS = ("step", "gripper", "gripper_cmd")


def _reset(policy: Policy, seed: int) -> None:
    try:
        policy.reset(seed)
    except TypeError:
        policy.reset()


def _plain(x):
    """Ground-truth dicts hold numpy arrays; make them JSON."""
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return {"__array__": x.tolist()}
    if isinstance(x, np.generic):
        return x.item()
    return x


def _arrays(x):
    if isinstance(x, dict):
        return np.array(x["__array__"]) if set(x) == {"__array__"} else {k: _arrays(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_arrays(v) for v in x]
    return x


def record(env: Env, policy: Policy, task: Task, seed: int, path: Path, *, max_calls: int = 64) -> int:
    """Run one episode the way eval/runner.py does and store each act() call. Returns the number stored."""
    obs = env.reset(task, seed, privileged=policy.privileged)
    _reset(policy, seed)
    safety = SafetyFilter(dt=DT)
    safety.reset(np.append(obs.joint_cmd, obs.gripper_cmd))
    seen: list[Observation] = []
    chunks: list[list[Action]] = []
    done = False
    while not done and len(seen) < max_calls:
        chunk = policy.act(obs)
        seen.append(obs)
        chunks.append(chunk)
        cmd = np.append(obs.joint_cmd, obs.gripper_cmd)
        for action in chunk:
            safe, _ = safety(np.append(cmd[:6] + np.asarray(action.joint_delta, dtype=np.float64), action.gripper))
            result = env.step(Action(safe[:6] - cmd[:6], float(safe[6])))
            obs, done = result.obs, result.done
            cmd = np.append(obs.joint_cmd, obs.gripper_cmd)
            if done:
                break

    n = len(seen)
    out: dict[str, np.ndarray] = {k: np.array([getattr(o, k) for o in seen], dtype=np.float64) for k in ARRAYS}
    out.update({k: np.array([getattr(o, k) for o in seen], dtype=np.float64) for k in SCALARS})
    out["truth"] = np.array([json.dumps(_plain(o.truth)) for o in seen])
    if seen[0].image is not None:
        out["image"] = np.array([o.image for o in seen], dtype=np.uint8)
    deltas = np.full((n, MAX_CHUNK, 6), np.nan)
    grips = np.full((n, MAX_CHUNK), np.nan)
    for i, chunk in enumerate(chunks):
        deltas[i, :len(chunk)] = [a.joint_delta for a in chunk]
        grips[i, :len(chunk)] = [a.gripper for a in chunk]
    out["chunk_len"] = np.array([len(c) for c in chunks])
    out["action_delta"], out["action_gripper"] = deltas, grips
    out["meta"] = np.array(json.dumps({"format": FORMAT, "policy": policy.name, "task": task.name,
                                       "seed": int(seed), "instruction": seen[0].instruction, "calls": n}))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **out)
    return n


def load(path: Path) -> tuple[dict, list[Observation], list[tuple[np.ndarray, np.ndarray]]]:
    """Meta, the recorded observations, and for each the expected (joint deltas (k, 6), gripper (k,))."""
    with np.load(Path(path), allow_pickle=False) as f:
        meta = json.loads(str(f["meta"]))
        if meta.get("format") != FORMAT:
            raise ValueError(f"{path}: test-vector format {meta.get('format')}, this code reads {FORMAT}")
        images = f["image"] if "image" in f.files else None
        observations, expected = [], []
        for i in range(meta["calls"]):
            truth = json.loads(str(f["truth"][i]))
            observations.append(Observation(
                step=int(f["step"][i]), instruction=meta["instruction"], joint_pos=f["joint_pos"][i],
                joint_vel=f["joint_vel"][i], joint_cmd=f["joint_cmd"][i], gripper=float(f["gripper"][i]),
                gripper_cmd=float(f["gripper_cmd"][i]), ee_pos=f["ee_pos"][i], ee_quat=f["ee_quat"][i],
                image=None if images is None else images[i], truth=_arrays(truth)))
            k = int(f["chunk_len"][i])
            expected.append((f["action_delta"][i, :k], f["action_gripper"][i, :k]))
    return meta, observations, expected


def verify(policy: Policy, path: Path, *, atol: float = 1e-6) -> list[str]:
    """Replay the vectors through a loaded policy. Returns the differences; empty means it reproduces."""
    meta, observations, expected = load(path)
    problems: list[str] = []
    if meta["policy"] != policy.name:
        problems.append(f"vectors were recorded from policy {meta['policy']!r}, this is {policy.name!r}")
    _reset(policy, meta["seed"])
    for i, (obs, (deltas, grips)) in enumerate(zip(observations, expected)):
        chunk = policy.act(obs)
        if len(chunk) != len(deltas):
            problems.append(f"call {i}: {len(chunk)} actions, expected {len(deltas)}")
            break  # the policy's state has diverged; later calls say nothing more
        d = np.abs(np.array([a.joint_delta for a in chunk]) - deltas).max()
        g = np.abs(np.array([a.gripper for a in chunk]) - grips).max()
        if d > atol or g > atol:
            problems.append(f"call {i}: joint deltas differ by up to {d:.3g} rad, gripper by {g:.3g} "
                            f"(tolerance {atol:g})")
    return problems


def main() -> int:
    from vaucanson.eval.run import make_policy
    from vaucanson.sim.chess import ChessEnv, load_tasks

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    rec = sub.add_parser("record", help="run one episode in sim and store the policy's inputs and outputs")
    rec.add_argument("--policy", default="scripted")
    rec.add_argument("--task", default="pawn_move")
    rec.add_argument("--seed", type=int, default=0, help="a dev seed; never a held-out one")
    rec.add_argument("--out", required=True)
    ver = sub.add_parser("verify", help="replay stored vectors through the policy; exit 1 on any difference")
    ver.add_argument("--policy", default="scripted")
    ver.add_argument("--atol", type=float, default=1e-6)
    for p in (rec, ver):  # the policy must be built the same way for record, verify and the live run
        p.add_argument("--board", default=None, help="touch-point fit for scripted-blind (default: nominal board)")
        p.add_argument("--speed-scale", type=float, default=1.0)
    ver.add_argument("vectors")
    args = ap.parse_args()

    policy = make_policy(args.policy, 0.0, board=None if args.board is None else Path(args.board),
                         speed_scale=args.speed_scale)
    policy.load()
    if args.command == "record":
        tasks = {t.name: t for t in load_tasks()}
        if args.task not in tasks:
            raise SystemExit(f"unknown task {args.task!r}; known: {sorted(tasks)}")
        env = ChessEnv()
        try:
            n = record(env, policy, tasks[args.task], args.seed, Path(args.out))
        finally:
            env.close()
        print(f"Wrote {n} calls of {policy.name} on {args.task} seed {args.seed} to {args.out}")
        return 0
    problems = verify(policy, Path(args.vectors), atol=args.atol)
    for p in problems:
        print(f"FAIL  {p}")
    print("VECTORS FAIL: do not run this policy" if problems else "VECTORS PASS")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
