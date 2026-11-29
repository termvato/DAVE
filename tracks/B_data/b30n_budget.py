"""Measure the three M30 bolt/nut packs on seeds 0–31. Run from the repo root.

Set PYTHONPATH to the contestant engine and the directory containing rcpolicy/twin.py.
Set MUJOCO_GL=egl and RC_SAFETY_STOP=enforce. Leave RCP_FCAP at its 0.52 m/s default.
Toggle RC_B30N_FAST between runs. JSON records go to stdout; the summary goes to stderr.
Pass --baseline BEFORE.json on the second run to include paired means over common finishes.
"""

import argparse
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

import expert_lib
import experts
from rc_engine.tasks.tabletop import TabletopEnv, load_task_file
from rcpolicy import twin


PACKS = (
    Path("tracks/D_eval/packs_dev/syn_bolt_nut_big.json"),
    Path("tracks/B_data/tasks_gen/g_b30n30_nf.json"),
    Path("tracks/D_eval/packs_hard/packs/hd_b30n36_nf.json"),
)


def play(scene):
    pack, seed = scene
    twin.install_safety(expert_lib)
    env = TabletopEnv(load_task_file(pack, default_visibility="public"))
    env.render = False
    env.reset(seed)
    ctl = expert_lib.Ctl(env)
    result = experts.run_expert(ctl)
    result.update(task=env.task.task_id, seed=seed, peaks=env.safety_peaks,
                  precision=mean(env.goal_quality(g)[0] for g in env.task.goals),
                  actions=len(ctl.log.phases),
                  stop=(getattr(ctl.last, "limits", None) or {}).get("protective_stop"))
    return result


def means(rows):
    return {k: round(mean(r[k] for r in rows), 6) if rows else None
            for k in ("steps", "precision", "quality")}


def summarize(rows, baseline):
    for task in dict.fromkeys(r["task"] for r in rows):
        bank = [r for r in rows if r["task"] == task]
        done = [r for r in bank if r["success"]]
        print(task, f"{len(done)}/{len(bank)}", means(done), "peak N",
              round(max(r["peaks"]["tcp_force_n"] for r in bank), 6), file=sys.stderr)
        phases = defaultdict(int)
        for r in done:
            marks = [(0, "initial"), *r["phases"], (r["steps"], "end")]
            for (start, name), (end, _) in zip(marks, marks[1:]):
                phases[name.split(" after:")[0]] += end - start
        print("phase steps", {k: round(v / len(done), 2) for k, v in sorted(phases.items())},
              file=sys.stderr)
        if baseline is not None:
            first = {r["seed"]: r for r in baseline if r["task"] == task and r["success"]}
            paired = [r for r in done if r["seed"] in first]
            print("paired", len(paired), means([first[r["seed"]] for r in paired]),
                  "->", means(paired), file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    baseline = json.loads(args.baseline.read_text()) if args.baseline else None
    scenes = [(p, seed) for p in PACKS for seed in range(32)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(play, scenes))
    json.dump(rows, sys.stdout)
    summarize(rows, baseline)


if __name__ == "__main__":
    main()
