"""Local, safety-enforced Track B expert sweeps; no rendering or policy server."""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import statistics as st
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ENGINE = ROOT / "reality-check-contestant-pack/reality-check-practice/engine"
PACKS = (
    ROOT / "tracks/B_data/tasks_gen",
    ROOT / "tracks/D_eval/packs_hard/packs",
    ROOT / "tracks/D_eval/packs_sweep/packs",
)
_READ = set()


def _setup(policy_dir, overrides, knobs):
    os.environ["RC_SAFETY_STOP"] = "enforce"
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("RC_EXTRA_PACKS", os.pathsep.join(map(str, PACKS)))
    sys.path[:0] = [str(ENGINE), str(policy_dir)]

    import expert_lib
    import experts
    import skills
    from rcpolicy import twin

    params = experts.P
    original_kn = expert_lib.kn
    for key, value in overrides.items():
        if key.startswith("P."):
            setattr(params, key[2:], value)
        else:
            expert_lib._KN_OVERRIDE[key] = value

    def record_kn(name, default):
        if name in knobs:
            _READ.add(name)
        return original_kn(name, default)

    class RecordingParams:
        def __getattr__(self, attr):
            key = f"P.{attr}"
            if key in knobs:
                _READ.add(key)
            return getattr(params, attr)

    proxy = RecordingParams()
    for module in (expert_lib, experts, skills):
        for attr, value in vars(module).copy().items():
            if value is original_kn:
                setattr(module, attr, record_kn)
            elif value is params:
                setattr(module, attr, proxy)
    twin.install_safety(expert_lib)


def _precision(env):
    from rc_engine.score import measurement_quality

    values = []
    for goal in env.task.goals:
        measures = env.goal_measures(goal)
        values.append(0.0 if measures is None else (
            st.mean(measurement_quality(m.err, m.tol) for m in measures) if measures else 1.0
        ))
    return st.mean(values) if values else None


def _play(job):
    from expert_lib import Ctl
    from experts import run_expert
    from rc_engine.tasks.tabletop import TabletopEnv, load_task_file

    path, seeds = job
    task = load_task_file(path, default_visibility="public")
    env = TabletopEnv(task)
    env.max_steps = 1200
    env.render = False
    rows = []
    try:
        for seed in seeds:
            t0 = time.perf_counter()
            _READ.clear()
            env.reset(seed)
            result = run_expert(Ctl(env, max_steps=1200))
            rows.append({
                "task": task.task_id, "pack_file": str(path.relative_to(ROOT)), "seed": seed,
                "success": result["success"], "steps": result["steps"], "quality": result["quality"],
                "precision": _precision(env), "peak_tcp_force_n": float(env.safety_peaks["tcp_force_n"]),
                "stop": env.protective_stop, "error": result["error"], "wall_s": time.perf_counter() - t0,
                "knobs_read": sorted(_READ),
            })
    finally:
        env.close()
    return rows


def _metrics(rows):
    steps = [r["steps"] for r in rows if r["success"]]
    precision = [r["precision"] for r in rows if r["precision"] is not None]
    return {
        "episodes": len(rows), "finishes": len(steps), "mean_success_steps": st.mean(steps) if steps else None,
        "mean_precision": st.mean(precision) if precision else None,
        "peak_tcp_force_n": max((r["peak_tcp_force_n"] for r in rows), default=None),
        "stops": sum(r["stop"] is not None for r in rows), "errors": sum(r["error"] is not None for r in rows),
    }


def _summarize(rows):
    tasks = defaultdict(list)
    for row in rows:
        tasks[row["pack_file"]].append(row)
    return {"total": _metrics(rows), "tasks": {task: _metrics(rs) for task, rs in sorted(tasks.items())}}


def _fmt(metrics):
    def show(key, digits):
        value = metrics[key]
        return "-" if value is None else f"{value:.{digits}f}"

    return (f"{metrics['finishes']}/{metrics['episodes']} finishes; "
            f"mean success steps {show('mean_success_steps', 2)}; mean precision {show('mean_precision', 8)}; "
            f"peak TCP force {show('peak_tcp_force_n', 3)} N; "
            f"{metrics['stops']} stops, {metrics['errors']} errors")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-dir", type=Path, required=True, help="parent of rcpolicy/twin.py")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arm", default="baseline")
    parser.add_argument("--knobs", type=Path, required=True, help="JSON object mapping knob names to defaults")
    parser.add_argument("--overrides", default="{}", help='JSON object, e.g. {"P.v_free": 0.48}')
    parser.add_argument("--baseline", type=Path, help="JSON run with identical pack files and seeds")
    parser.add_argument("--full-arm", action="store_true", help="rerun all episodes even when baseline reads are available")
    parser.add_argument("--tasks", nargs="+", help="file stems to run (default: all pack files)")
    parser.add_argument("--seed-count", type=int, default=32, choices=range(1, 33), metavar="1..32")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if not (args.policy_dir / "rcpolicy/twin.py").is_file():
        parser.error("--policy-dir must contain rcpolicy/twin.py")
    if args.workers < 1:
        parser.error("--workers must be positive")
    if any(not pack.is_dir() or not any(pack.glob("*.json")) for pack in PACKS):
        parser.error("all task pack directories must contain JSON files")
    knobs = json.loads(args.knobs.read_text())
    try:
        overrides = json.loads(args.overrides)
        if not isinstance(overrides, dict) or any(type(v) not in (int, float) for v in overrides.values()):
            raise ValueError("expected a JSON object with numeric values")
        for key, value in overrides.items():
            if key not in knobs:
                raise ValueError(f"unknown knob: {key}")
            if not math.isfinite(value) or (type(knobs[key]) is int and type(value) is not int):
                raise ValueError(f"invalid numeric value for {key}")
    except ValueError as exc:
        parser.error(f"--overrides: {exc}")
    paths = [path for pack in PACKS for path in sorted(pack.glob("*.json"))
             if args.tasks is None or path.stem in args.tasks]
    if not paths or set(args.tasks or ()) - {p.stem for p in paths}:
        parser.error("unknown task file stem in --tasks")

    seeds = list(range(args.seed_count))
    baseline = json.loads(args.baseline.read_text()) if args.baseline else None
    best_enabled = os.environ.get("RC_SWEEP_BEST") == "1"
    prune = bool(overrides) and not args.full_arm
    ref_rows = {}
    if baseline is not None:
        expected = {(str(path.relative_to(ROOT)), seed) for path in paths for seed in seeds}
        ref_rows = {(r["pack_file"], r["seed"]): r for r in baseline["rows"]}
        if set(ref_rows) != expected or len(baseline["rows"]) != len(expected):
            parser.error("--baseline must cover the same task files and seeds")
    if prune and (baseline is None or baseline["overrides"] or baseline.get("best_enabled") != best_enabled
                  or baseline.get("read_counts", {}).keys() != knobs.keys()
                  or any("knobs_read" not in row for row in ref_rows.values())):
        parser.error("pruning requires a tracked, unmodified --baseline with the same flag and knob list")

    t0 = time.perf_counter()
    jobs = []
    rows = []
    for path in paths:
        pack_file = str(path.relative_to(ROOT))
        selected = []
        for seed in seeds:
            row = ref_rows.get((pack_file, seed))
            if prune and overrides.keys().isdisjoint(row["knobs_read"]):
                rows.append(row)
            else:
                selected.append(seed)
        jobs.extend((path, selected[i:i + 8]) for i in range(0, len(selected), 8))
    reused = len(rows)
    total = len(paths) * len(seeds)
    print(f"{args.arm}: {len(paths)} task files, {total} episodes, {args.workers} workers "
          f"({total - reused} simulated, {reused} reused)", flush=True)
    _setup(args.policy_dir.resolve(), overrides, knobs)
    # Fresh workers bound MuJoCo's retained memory across task model loads.
    window = 2 * args.workers
    next_progress = 128
    for i in range(0, len(jobs), window):
        with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("fork")) as pool:
            futures = [pool.submit(_play, job) for job in jobs[i:i + window]]
            for future in as_completed(futures):
                rows.extend(future.result())
                if len(rows) - reused >= next_progress:
                    print(f"{args.arm}: {len(rows) - reused}/{total - reused} simulated episodes in "
                          f"{time.perf_counter() - t0:.1f} s", flush=True)
                    next_progress += 128
    rows.sort(key=lambda row: (row["pack_file"], row["seed"]))
    summary = _summarize(rows)
    counts = Counter(knob for row in rows for knob in row["knobs_read"])
    read_counts = {knob: counts[knob] for knob in sorted(knobs)}
    wall_s = time.perf_counter() - t0
    args.out.write_text(json.dumps({"arm": args.arm, "overrides": overrides, "wall_s": wall_s,
                                    "best_enabled": best_enabled, "simulated": total - reused,
                                    "read_counts": read_counts,
                                    "summary": summary, "rows": rows}, indent=2) + "\n")
    print(f"{args.arm} total ({wall_s:.2f} s): {_fmt(summary['total'])}")
    for task, metrics in summary["tasks"].items():
        before = _fmt(baseline["summary"]["tasks"][task]) + " -> " if baseline is not None else ""
        print(f"{task}: {before}{_fmt(metrics)}")


if __name__ == "__main__":
    main()
