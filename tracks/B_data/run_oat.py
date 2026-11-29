"""Resumable local sweep driver for issue #88.

Set RC_SWEEP_DIR to a work directory (default: ~/sweep) containing knobs.json
(knob defaults), tracked.json (a full flag-off sweep_ab.py baseline), and
pol/rcpolicy/twin.py (the safety wrapper). Leave RC_SWEEP_BEST unset. Use a
fresh directory when replaying from a different source revision.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import runpy
import statistics
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
HOME = Path(os.environ.get("RC_SWEEP_DIR", Path.home() / "sweep")).expanduser().resolve()
REPO = HERE.parents[1]
HARNESS = HERE / "sweep_ab.py"
SCREEN = HERE / "screen_oat.py"
TRACKED = HOME / "tracked.json"
KNOBS = HOME / "knobs.json"
POLICY = HOME / "pol"
ARMS = HOME / "arms"
PRECISION_EPS = 1e-9
FORCE_LIMIT = 135.0


def saving_direction(name):
    group = name.rpartition(".")[2]
    return 1 if (
        group in {"v_free", "v_near", "v", "w_bolt", "wmax", "part_settle_v", "lift_margin", "step"}
        or group.endswith(("_tol", "_w", "_step")) or group == "tol"
        or name in {"SK_ROTSTEP", "SK_TOPV"}
    ) else -1


def candidates(name, old):
    direction = saving_direction(name)
    short = name.rpartition(".")[2]
    cap = (0.52 if name == "P.v_free" else
           0.049 if short == "step" or short.endswith("_step") or name == "SK_ROTSTEP" else math.inf)
    if type(old) is int:
        small = max(1, math.floor(old * 0.25 + 0.5))
        large = max(small + 1, math.floor(old * 0.50 + 0.5))
        values = (old + direction * small, old + direction * large, old - direction * small)
        values = tuple(max(1, v) for v in values)
    else:
        moderate = old * (1 + direction * 0.25)
        aggressive = old * (1 + direction * 0.50)
        if direction == 1 and old < cap <= moderate:
            moderate = (old + cap) / 2
        values = (min(moderate, cap), min(aggressive, cap), min(old * (1 - direction * 0.25), cap))
        values = tuple(float(f"{v:.12g}") for v in values)
    return list(dict.fromkeys(v for v in values if v != old and 0 < v <= cap))


def load(path):
    return json.loads(path.read_text())


def write(path, data):
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(data, indent=2) + "\n")
    partial.replace(path)


def key(row):
    return row["pack_file"], row["seed"]


def select_baseline(doc, n, summarize):
    rows = [r for r in doc["rows"] if r["seed"] < n]
    counts = Counter(k for r in rows for k in r["knobs_read"])
    return {**doc, "rows": rows, "summary": summarize(rows), "simulated": len(rows),
            "read_counts": {k: counts[k] for k in doc["read_counts"]}}


def task_gate(task, before, after):
    if before.keys() != after.keys():
        raise ValueError("baseline and candidate do not cover identical task/seed pairs")
    a, b = before.values(), after.values()
    if any(r["precision"] is None for r in (*a, *b)):
        raise ValueError(f"missing goal precision: {task}")
    a_finishes, b_finishes = (sum(r["success"] for r in rs) for rs in (a, b))
    a_precision, b_precision = (statistics.mean(r["precision"] for r in rs) for rs in (a, b))
    a_peak, b_peak = (max(r["peak_tcp_force_n"] for r in rs) for rs in (a, b))
    saved = sum(r["steps"] - after[k]["steps"] for k, r in before.items()
                if r["success"] and after[k]["success"])
    metrics = {"steps_saved": saved, "finishes": [a_finishes, b_finishes],
               "precision": [a_precision, b_precision], "peak_force_n": [a_peak, b_peak]}
    failures = []
    if b_finishes < a_finishes:
        failures.append(("finishes", task))
    if b_precision < a_precision - PRECISION_EPS:
        failures.append(("precision", task))
    if b_peak > max(FORCE_LIMIT, a_peak) or any(
        row["peak_tcp_force_n"] <= FORCE_LIMIT < after[k]["peak_tcp_force_n"] for k, row in before.items()
    ):
        failures.append(("force", task))
    return metrics, failures


def gate(before, after):
    if before.keys() != after.keys():
        raise ValueError("baseline and candidate do not cover identical task/seed pairs")
    grouped = defaultdict(list)
    for k in before:
        grouped[k[0]].append(k)
    per_task = {}
    failures = []
    for task, keys in grouped.items():
        per_task[task], regressed = task_gate(task, {k: before[k] for k in keys}, {k: after[k] for k in keys})
        failures.extend(regressed)
    total = sum(row["steps_saved"] for row in per_task.values())
    if total <= 0:
        failures.append(("steps", "all"))
    return {"passed": not failures, "steps_saved": total, "failures": failures, "tasks": per_task}


def index(doc):
    rows = {key(r): r for r in doc["rows"]}
    if len(rows) != len(doc["rows"]):
        raise ValueError("duplicate task/seed pairs in arm output")
    return rows


def check_arm(stage, overrides, before, doc):
    if doc["overrides"] != overrides or doc["best_enabled"]:
        raise ValueError("arm output does not match overrides or flag")
    after = index(doc)
    if "early_reject" not in doc:
        return gate(before, after)
    task, reason = doc["early_reject"]
    if stage != "screen" or not after.keys() <= before.keys():
        raise ValueError("invalid early-rejection checkpoint")
    witness_before = {k: r for k, r in before.items() if k[0] == task}
    witness_after = {k: r for k, r in after.items() if k[0] == task}
    if not witness_before:
        raise ValueError("missing baseline task for early rejection")
    metrics, failures = task_gate(task, witness_before, witness_after)
    if (reason, task) not in failures:
        raise ValueError("early rejection does not match the failing task")
    return {"passed": False, "steps_saved": None, "failures": failures, "tasks": {task: metrics}}


def run_arm(stage, label, overrides, baseline_path, baseline, n):
    target = ARMS / stage / f"{label}.json"
    log_path = target.with_suffix(".log")
    ref_index = index(baseline)
    if target.is_file():
        doc = load(target)
        check = check_arm(stage, overrides, ref_index, doc)
        state = "resumed"
    else:
        if stage == "screen":
            partial = target.with_suffix(".screen-partial")
            args = [sys.executable, str(SCREEN), str(partial), label, json.dumps(overrides), str(baseline_path)]
        else:
            partial = target.with_suffix(".partial")
            args = [sys.executable, str(HARNESS), "--policy-dir", str(POLICY), "--knobs", str(KNOBS),
                    "--out", str(partial), "--arm", label, "--overrides", json.dumps(overrides),
                    "--baseline", str(baseline_path), "--seed-count", str(n), "--workers", "8"]
        with log_path.open("w") as log:
            subprocess.run(args, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, check=True)
        doc = load(partial)
        check = check_arm(stage, overrides, ref_index, doc)
        partial.replace(target)
        state = "new"
    if "early_reject" in doc:
        task, reason = doc["early_reject"]
        print(f"{stage}/{label} {state}: reject, early: {Path(task).stem} {reason}; "
              f"{doc['simulated']} simulated results collected in {doc['wall_s']:.1f} s", flush=True)
    else:
        fail = dict(Counter(kind for kind, _ in check["failures"]))
        print(f"{stage}/{label} {state}: {'PASS' if check['passed'] else 'reject'}, "
              f"{check['steps_saved']:+d} paired steps saved, {doc['simulated']} simulated in {doc['wall_s']:.1f} s; "
              f"fails={fail}", flush=True)
    return {"label": label, "overrides": overrides, "check": check, "file": str(target)}


def describe(doc):
    total = doc["summary"]["total"]
    return {"finishes": total["finishes"], "episodes": total["episodes"],
            "mean_success_steps": total["mean_success_steps"], "mean_precision": total["mean_precision"],
            "peak_tcp_force_n": total["peak_tcp_force_n"],
            "episodes_over_135_n": sum(r["peak_tcp_force_n"] > FORCE_LIMIT for r in doc["rows"])}


def identity(harness):
    files = [TRACKED, KNOBS, HARNESS, *[HARNESS.with_name(f"{n}.py") for n in ("experts", "skills", "expert_lib")],
             *sorted((POLICY / "rcpolicy").glob("*.py")),
             *[p for pack in harness["PACKS"] for p in sorted(pack.glob("*.json"))]]
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def run(plan_only):
    harness = runpy.run_path(str(HARNESS))
    baseline = load(TRACKED)
    knobs = load(KNOBS)
    if baseline["best_enabled"] or baseline["overrides"] or baseline["read_counts"].keys() != knobs.keys():
        raise ValueError("tracked baseline must be unmodified with RC_SWEEP_BEST off")
    screen = select_baseline(baseline, 8, harness["_summarize"])
    all_arms = []
    limited = {}
    for name, old in knobs.items():
        if not baseline["read_counts"][name]:
            continue
        group = candidates(name, old)
        if len(group) != 3:
            limited[name] = group
        for new in group:
            all_arms.append((f"{len(all_arms) + 1:03d}-{name}={new}", {name: new}))
    read_sims = sum(screen["read_counts"][next(iter(a))] for _, a in all_arms)
    print(f"Plan: {len(all_arms)} screen arms, {read_sims} total screened simulations, "
          f"{len(limited)} knobs bounded by caps or integer minima", flush=True)
    print(f"Bounded values: {json.dumps(limited, sort_keys=True)}", flush=True)
    if plan_only:
        return

    if "RC_SWEEP_BEST" in os.environ:
        raise ValueError("start the sweep with RC_SWEEP_BEST unset")
    for stage in ("screen", "full", "combined"):
        (ARMS / stage).mkdir(parents=True, exist_ok=True)
    manifest_path = ARMS / "manifest.json"
    current = {"inputs": identity(harness), "arms": all_arms, "limited": limited}
    current = json.loads(json.dumps(current))
    if manifest_path.is_file():
        manifest = load(manifest_path)
        if any(manifest[k] != v for k, v in current.items()):
            raise ValueError("plan or simulation inputs changed since the existing checkpoint")
    else:
        manifest = {**current, "started_at": time.time()}
        write(manifest_path, manifest)
    screen_path = ARMS / "baseline-0-7.json"
    write(screen_path, screen)

    all_screens = [run_arm("screen", label, overrides, screen_path, screen, 8) for label, overrides in all_arms]
    promote = [item for item in all_screens if item["check"]["passed"]]
    write(ARMS / "promoted.json", promote)
    print(f"Promoted {len(promote)} of {len(all_screens)} screen arms", flush=True)
    winners = {}
    for item in promote:
        full = run_arm("full", item["label"], item["overrides"], TRACKED, baseline, 32)
        knob = next(iter(full["overrides"]))
        if full["check"]["passed"] and (
            knob not in winners or full["check"]["steps_saved"] > winners[knob]["check"]["steps_saved"]
        ):
            winners[knob] = full
    ordered = sorted(winners.values(), key=lambda item: (-item["check"]["steps_saved"], item["label"]))
    write(ARMS / "keepers.json", ordered)
    print(f"Full stage kept {len(ordered)} knobs", flush=True)
    included = ordered
    final = None
    if ordered:
        overrides = {k: v for item in ordered for k, v in item["overrides"].items()}
        if len(ordered) == 1:
            final = ordered[0]
        else:
            joint = run_arm("combined", "all", overrides, TRACKED, baseline, 32)
            if joint["check"]["passed"]:
                final = joint
            else:
                included = [ordered[0]]
                final = ordered[0]
                for i, item in enumerate(ordered[1:], start=2):
                    trial = {**final["overrides"], **item["overrides"]}
                    joint = run_arm("combined", f"greedy-{i:03d}", trial, TRACKED, baseline, 32)
                    if joint["check"]["passed"]:
                        included.append(item)
                        final = joint
    combined = baseline if final is None else load(Path(final["file"]))
    elapsed = time.time() - manifest["started_at"]
    report = {"wall_s": elapsed, "screen_candidates": len(all_arms), "promoted": len(promote),
              "baseline": describe(baseline), "combined": describe(combined), "final": final,
              "included": included, "oat_keepers": ordered, "limited": limited}
    write(ARMS / "report.json", report)
    print(f"Done after {elapsed:.1f} s: {json.dumps(report['baseline'])} -> {json.dumps(report['combined'])}",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    if args.plan_only:
        run(True)
        return
    with (HOME / "sweep.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        write(HOME / "sweep.pid", os.getpid())
        run(False)


if __name__ == "__main__":
    main()
