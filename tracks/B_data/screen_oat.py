"""Evaluate one pruned eight-seed sweep arm, stopping on the first task regression."""
import argparse
import json
import multiprocessing as mp
import time
from collections import Counter, defaultdict
from pathlib import Path

import sweep_ab
from run_oat import KNOBS, POLICY, index, key, load, task_gate


def simulate(baseline, overrides, knobs, workers=8):
    tasks = defaultdict(dict)
    for k, row in index(baseline).items():
        tasks[k[0]][k] = row

    reused = {}
    jobs = []
    rows = {}
    for task, before in tasks.items():
        copies = {k: r for k, r in before.items() if overrides.keys().isdisjoint(r["knobs_read"])}
        seeds = [k[1] for k in before if k not in copies]
        if seeds:
            reused[task] = copies
            jobs.append((sweep_ab.ROOT / task, seeds))
        else:
            rows.update(copies)

    if jobs:
        sweep_ab._setup(POLICY, overrides, knobs)
    simulated = 0
    window = 2 * workers
    for offset in range(0, len(jobs), window):
        with mp.get_context("fork").Pool(workers) as pool:
            for results in pool.imap_unordered(sweep_ab._play, jobs[offset:offset + window]):
                task = results[0]["pack_file"]
                after = {**reused.pop(task), **{key(row): row for row in results}}
                _, failures = task_gate(task, tasks[task], after)
                simulated += len(results)
                rows.update(after)
                if failures:
                    reason, task = failures[0]
                    return rows, simulated, [task, reason]
    return rows, simulated, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("arm")
    parser.add_argument("overrides", type=json.loads)
    parser.add_argument("baseline", type=Path)
    args = parser.parse_args()
    start = time.perf_counter()
    knobs = load(KNOBS)
    rows, simulated, rejection = simulate(load(args.baseline), args.overrides, knobs)
    rows = [rows[k] for k in sorted(rows)]
    result = {"arm": args.arm, "overrides": args.overrides, "wall_s": time.perf_counter() - start,
              "best_enabled": False, "simulated": simulated, "rows": rows}
    if rejection is not None:
        result["early_reject"] = rejection
    else:
        counts = Counter(knob for row in rows for knob in row["knobs_read"])
        result.update(summary=sweep_ab._summarize(rows), read_counts={k: counts[k] for k in sorted(knobs)})
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
