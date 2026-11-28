"""Evaluation seeds stratified by start pose (Track D).

The engine picks each part's start pose (lying, standing, leaning, on_edge) and the task variant from the seed alone.
With 4 to 8 hashed seeds per task, the hard poses can be absent by chance: the dev seeds of 28 Nov had every part
lying on both public tasks, while judging failed on a leaning bolt. `stratified` draws the same hashed seed stream
but keeps, for every (variant, start poses of the goal parts) combination, the number of seeds its engine weight
calls for.
"""
from __future__ import annotations

import hashlib
import math
from itertools import product

# engine/rc_engine/tasks/tabletop.py, _POSE_STRIDE and _draw_pose (copied: the engine module imports mujoco, which the
# machine that launches the evaluator does not need). test_seeds.py checks this copy against the engine.
_POSE_STRIDE = tuple(math.sqrt(p) % 1.0 for p in (2, 3, 5, 7))


def draw_pose(weights: dict[str, float], seed: int, index: int) -> str:
    """Start pose of the task's `index`-th part for `seed`."""
    names = list(weights)
    if len(names) == 1:
        return names[0]
    u = (seed * _POSE_STRIDE[index % len(_POSE_STRIDE)] + 0.5) % 1.0
    total, edge = sum(weights.values()), 0.0
    for name in names:
        edge += weights[name] / total
        if u < edge:
            return name
    return names[-1]


def _scenes(task: dict) -> list[dict]:
    return task.get("variants") or [task]


def _goal_weights(scene: dict) -> list[tuple[int, dict[str, float]]]:
    """(part index, pose weights) of every goal part, in goal order."""
    index = {p["id"]: i for i, p in enumerate(scene["parts"])}
    out = []
    for g in scene["goals"]:
        pose = scene["parts"][index[g["part"]]]["spawn"].get("pose", "lying")
        out.append((index[g["part"]], {pose: 1.0} if isinstance(pose, str) else pose))
    return out


def signature(task: dict, seed: int) -> tuple:
    """(variant index, start pose of each goal part) the engine draws for this seed."""
    scenes = _scenes(task)
    v = seed % len(scenes)
    return (v, *(draw_pose(w, seed, i) for i, w in _goal_weights(scenes[v])))


def quotas(task: dict, reps: int) -> dict[tuple, int]:
    """Seeds wanted per signature: engine probability x reps, rounded by largest remainder."""
    scenes = _scenes(task)
    prob: dict[tuple, float] = {}
    for v, scene in enumerate(scenes):
        parts = _goal_weights(scene)
        for combo in product(*(w for _i, w in parts)):
            p = 1.0 / len(scenes)
            for (_i, w), pose in zip(parts, combo):
                p *= w[pose] / sum(w.values())
            prob[(v, *combo)] = p
    out = {sig: int(p * reps) for sig, p in prob.items()}
    rest = sorted(prob, key=lambda sig: (-(prob[sig] * reps - out[sig]), -prob[sig], sig))
    for sig in rest[:reps - sum(out.values())]:
        out[sig] += 1
    return {sig: n for sig, n in out.items() if n}


def hashed(salt: str, task_id: str, i: int) -> int:
    return int.from_bytes(hashlib.sha256(f"{salt}:{task_id}:{i}".encode()).digest()[:4], "big") & 0x7FFFFFFF


def stratified(salt: str, task_id: str, task: dict, reps: int) -> list[int]:
    """`reps` seeds from the hashed stream of (salt, task id), filling the signature quotas in stream order."""
    left = quotas(task, reps)
    picked: list[int] = []
    for i in range(100_000):
        if len(picked) == reps:
            return picked
        s = hashed(salt, task_id, i)
        sig = signature(task, s)
        if left.get(sig, 0) > 0 and s not in picked:
            left[sig] -= 1
            picked.append(s)
    raise RuntimeError(f"{task_id}: no seed found for start poses {left}")
