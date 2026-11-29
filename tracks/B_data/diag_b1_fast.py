"""Run the true-state bolt expert with the policy's safety patch and log actual engine steps."""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
import sys
from collections import Counter
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
from statistics import mean

if expert_dir := os.environ.get("RC_DIAG_EXPERT_DIR"):
    sys.path.insert(0, expert_dir)

import expert_lib as el
import experts
import skills
from rc_engine.tasks.tabletop import load_task_file

ROOT = Path(__file__).resolve().parents[2]
PACKS = (
    ROOT / "tracks/B_data/tasks_gen",
    ROOT / "tracks/D_eval/packs_hard/packs",
    ROOT / "tracks/D_eval/packs_sweep/packs",
)
TASKS = (
    "s_b16_standing", "s_b24_leaning", "c2_lean16", "c2_far16",
    "s_b30_leaning", "s_yaw180_b16", "s_yaw180_b30",
)


@contextmanager
def scope(ctl, label):
    ctl.scopes.append(label)
    try:
        yield
    finally:
        ctl.scopes.pop()


def instrument(module, name, label):
    original = getattr(module, name)

    @wraps(original)
    def measured(ctl, *args, **kwargs):
        if not isinstance(ctl, MeasuredCtl):
            return original(ctl, *args, **kwargs)
        with scope(ctl, label):
            return original(ctl, *args, **kwargs)

    setattr(module, name, measured)


def init_worker():
    os.environ.setdefault("RC_SAFETY_STOP", "enforce")
    from rcpolicy import twin

    if os.environ.get("RC_DIAG_TWIN") == "1":
        twin.Twin()
    else:
        install_safety = getattr(twin, "install_safety", None)
        (install_safety or twin._n)(el)
    for module, name, label in (
        (experts, "lay_down_leaning_bolt", "laydown"),
        (experts, "pick_bolt_tilted", "pick"),
        (experts, "pick_nut", "other"),
        (experts, "topple_nut", "other"),
        (experts, "place_nut", "other"),
        (experts, "pick_b1_side", "pick"),
        (skills, "run_transit", "transit"),
        (skills, "insert_bolt", "position"),
        (experts, "safe_retreat", "retreat"),
        (skills, "soft_release", "release"),
        (skills, "recentre_bolt", "recentre"),
        (el.Ctl, "settle", "settle"),
        (el.Ctl, "servo", "servo"),
        (el.Ctl, "joint_move", "joint"),
        (el.Ctl, "line", "line"),
    ):
        if module is skills and not hasattr(module, name):
            name = {"run_transit": "_x", "recentre_bolt": "_w"}[name]
        if hasattr(module, name):
            instrument(module, name, label)


class MeasuredCtl(el.Ctl):
    def __init__(self, env):
        super().__init__(env, on_step=self.count)
        self.scopes = []
        self.steps_by_phase = Counter()
        self.marker = ""
        self.actions = hashlib.sha256()

    def phase(self, name):
        super().phase(name)
        self.marker = name

    def count(self, when, value):
        if when == "pre":
            self.actions.update(repr((value.values, value.gripper)).encode())
            return
        scopes = self.scopes
        marker = self.marker
        if "other" in scopes:
            phase = "other goal"
        elif "settle" in scopes or "servo" in scopes:
            phase = "settle/servo"
        elif "recentre" in scopes:
            phase = "recentre"
        elif "laydown" in scopes:
            phase = "laydown detour"
        elif "pick" in scopes:
            if marker.startswith("close "):
                phase = "lift" if "line" in scopes else "grasp"
            else:
                phase = "approach" if marker.startswith("approach ") else "descend"
        elif "retreat" in scopes:
            phase = "retreat"
        elif "transit" in scopes:
            phase = "turn/joint move" if "joint" in scopes else "transit"
        elif "release" in scopes:
            phase = "release"
        elif "position" in scopes:
            if marker.startswith("release "):
                phase = "retreat" if "line" in scopes else "release"
            else:
                phase = next((prefix for prefix in ("insert", "seat contact")
                              if marker.startswith(prefix)), "pre-insert/straighten")
        elif marker.startswith(("press", "tap")):
            phase = "press/tap"
        elif marker.startswith("retry "):
            phase = "retry"
        else:
            phase = "settle/hold"
        self.steps_by_phase[phase] += 1


def final_measures(env, goal):
    measures = env.goal_measures(goal)
    return None if measures is None else [vars(m) for m in measures]


def run_batch(job):
    path, seeds = job
    env = el.TabletopEnv(load_task_file(path, default_visibility="public") if path.suffix else path.name)
    env.render = False
    rows = []
    for seed in seeds:
        env.reset(seed)
        ctl = MeasuredCtl(env)
        result = experts.run_expert(ctl)
        steps = result["steps"]
        if steps != sum(ctl.steps_by_phase.values()):
            raise RuntimeError(f"{path.stem}:{seed}: unaccounted engine steps")
        rows.append({
            "task": path.stem, "seed": seed, "success": result["success"], "steps": steps,
            "finish_precision": result["quality"],
            "final_precision": min(env.goal_quality(g)[0] for g in env.task.goals),
            "goal_measures": {g.part: final_measures(env, g) for g in env.task.goals},
            "peak_tcp_force_n": env.safety_peaks["tcp_force_n"],
            "protective_stop": env.protective_stop, "error": result["error"],
            "action_sha256": ctl.actions.hexdigest(),
            "phases": dict(ctl.steps_by_phase),
        })
    return rows


def summarize(tasks, rows):
    labels = sorted({p for r in rows for p in r["phases"]})
    print("Phase steps and finish precision are means over successes; final precision and peak TCP cover all seeds.")
    print("task | successes | steps | finish Q | final Q | max TCP (N) | " + " | ".join(labels))
    for task in tasks:
        group = [r for r in rows if r["task"] == task]
        ok = [r for r in group if r["success"]]
        speed = f"{mean(r['steps'] for r in ok):.1f}" if ok else "-"
        precision = f"{mean(r['finish_precision'] for r in ok):.4f}" if ok else "-"
        full = mean(r["final_precision"] for r in group)
        force = max(r["peak_tcp_force_n"] for r in group)
        budget = " | ".join(f"{mean(r['phases'].get(p, 0) for r in ok):.1f}" if ok else "-" for p in labels)
        print(f"{task} | {len(ok)}/{len(group)} | {speed} | {precision} | {full:.4f} | {force:.1f} | {budget}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", default=TASKS)
    parser.add_argument("--seeds", type=int, default=32, help="Number of seeds starting at zero")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if os.environ.get("RC_B1_FAST") == "1" and not expert_dir:
        parser.error("RC_B1_FAST=1 requires RC_DIAG_EXPERT_DIR pointing to a patched rcpolicy/bexpert")
    if args.seeds < 1 or args.workers < 1:
        parser.error("--seeds and --workers must be positive")
    extra = [Path(p) for p in os.environ.get("RC_EXTRA_PACKS", "").split(os.pathsep) if p]
    paths = []
    for task in args.tasks:
        path = next((p / f"{task}.json" for p in [*PACKS, *extra] if (p / f"{task}.json").is_file()), None)
        if path is None and task not in {"bolt_to_tray", "bolt_and_nut_to_fixture"}:
            print(f"warning: skipping task {task}; set RC_EXTRA_PACKS to its pack directory", file=sys.stderr)
            continue
        paths.append(path or Path(task))
    batches = [(path, range(start, min(start + 4, args.seeds)))
               for start in range(0, args.seeds, 4) for path in paths]
    rows = []
    if batches:
        with multiprocessing.get_context("spawn").Pool(args.workers, initializer=init_worker) as pool:
            for group in pool.imap_unordered(run_batch, batches):
                rows.extend(group)
    rows.sort(key=lambda r: (args.tasks.index(r["task"]), r["seed"]))
    args.out.write_text(json.dumps(rows, indent=2) + "\n")
    summarize([path.stem for path in paths], rows)


if __name__ == "__main__":
    main()
