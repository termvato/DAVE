"""Referee: score any policy on the same seed bank with the engine's own scorer (engine-v2), with intervals.

Two drivers, one report format:
  expert  in-process privileged expert (experts.py), parallel workers, no rendering (pixels do not change
          the expert or the score)
  http    any policy server that implements docs/api.md, driven by the organisers' own episode loop
          (rc_runner.practice, --judged settings) against an engine we start on its own port (default 8091)

Examples (from the repo root):
  env -u PYTHONPATH .venv/bin/python tracks/beta/referee.py expert --bank dev
  env -u PYTHONPATH .venv/bin/python tracks/beta/referee.py http --policy http://127.0.0.1:8080 --bank public
  env -u PYTHONPATH .venv/bin/python tracks/beta/referee.py show tracks/beta/referee_runs/<file>.json

Seed banks (seed_bank.json): every track scores on the same named bank so results compare.
Report per task: success k/n with a Wilson 95 % interval, mean points with a 95 % interval (t, normal approx),
mean steps and precision Q over successes, what limited Q, end reasons. "est_total" is the mean of the task
means (the public tasks have equal weight in the contest total).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PACK = ROOT / "reality-check-contestant-pack" / "reality-check-practice"
ENGINE_DIR = PACK / "engine"
RUNNER_DIR = PACK / "runner"
OUT_DIR = HERE / "referee_runs"
TASKS = ("bolt_to_tray", "bolt_and_nut_to_fixture")

sys.path.insert(0, str(HERE))


# ----------------------------------------------------------------------------- banks and stats

def load_bank(name: str) -> list[int]:
    banks = json.loads((HERE / "seed_bank.json").read_text())["banks"]
    if name in banks:
        spec = banks[name]
    else:
        spec = name  # allow a literal spec: "0-3" or "5,7,1000-1009"
    seeds: list[int] = []
    for part in str(spec).split(","):
        part = part.strip()
        if "-" in part:
            lo, hi = part.split("-")
            seeds.extend(range(int(lo), int(hi) + 1))
        elif part:
            seeds.append(int(part))
    return seeds


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def mean_ci(xs: list[float], z: float = 1.96) -> tuple[float, float, float]:
    if not xs:
        return (float("nan"),) * 3
    m = statistics.fmean(xs)
    if len(xs) < 2:
        return (m, m, m)
    h = z * statistics.stdev(xs) / math.sqrt(len(xs))
    return (m, m - h, m + h)


def summarize(rows: list[dict]) -> dict:
    out: dict = {"tasks": {}}
    for task in sorted({r["task"] for r in rows}):
        rs = [r for r in rows if r["task"] == task]
        n = len(rs)
        ok = [r for r in rs if r["success"]]
        k = len(ok)
        lo, hi = wilson(k, n)
        pts = [float(r["score"] or 0.0) for r in rs]
        m, mlo, mhi = mean_ci(pts)
        lim = {"tcp_force_n": 150.0, "momentum_kg_m_s": 25.0, "power_w": 300.0}
        over = {k: sum(1 for r in rs if (r.get("safety_peaks") or {}).get(k, 0) > v) for k, v in lim.items()}
        out["tasks"][task] = {
            "safety_over": over,
            "n": n, "success": k, "rate": k / n if n else 0.0, "wilson95": [round(lo, 3), round(hi, 3)],
            "points_mean": round(m, 2), "points_ci95": [round(mlo, 2), round(mhi, 2)],
            "steps_success_mean": round(statistics.fmean([r["steps"] for r in ok]), 1) if ok else None,
            "q_success_mean": round(statistics.fmean([r["quality"] or 0.0 for r in ok]), 3) if ok else None,
            "q_limits": dict(Counter(r.get("quality_limit") or "none" for r in ok).most_common(5)),
            "end_reasons": dict(Counter(r.get("end_reason") or "?" for r in rs)),
            "failed_seeds": [r["seed"] for r in rs if not r["success"]][:40],
        }
    means = [t["points_mean"] for t in out["tasks"].values()]
    out["est_total"] = round(statistics.fmean(means), 2) if means else None
    return out


def table(summary: dict) -> str:
    lines = ["| task | success | Wilson 95 % | points (95 % CI) | steps (succ.) | Q (succ.) | Q limited by | reps >150 N |",
             "|---|---|---|---|---|---|---|---|"]
    for task, t in summary["tasks"].items():
        lim = ", ".join(f"{k} {v}" for k, v in t["q_limits"].items())
        lines.append(f"| {task} | {t['success']}/{t['n']} | {t['wilson95'][0]:.2f}-{t['wilson95'][1]:.2f} | "
                     f"{t['points_mean']:.2f} ({t['points_ci95'][0]:.2f}-{t['points_ci95'][1]:.2f}) | "
                     f"{t['steps_success_mean']} | {t['q_success_mean']} | {lim} | "
                     f"{t.get('safety_over', {}).get('tcp_force_n', '?')} |")
    lines.append(f"\nest. public total (mean of task means): {summary['est_total']}")
    return "\n".join(lines)


def save(kind: str, label: str, bank: str, rows: list[dict], extra: dict) -> Path:
    OUT_DIR.mkdir(exist_ok=True)
    summary = summarize(rows)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    path = OUT_DIR / f"{stamp}_{kind}_{label}_{bank}.json".replace("/", "-")
    path.write_text(json.dumps({"kind": kind, "label": label, "bank": bank, "scorer": "engine-v2",
                                "summary": summary, "episodes": rows, **extra}, indent=1))
    return path


def log_run(kind: str, label: str, bank: str, summary: dict, path: Path, device: str) -> None:
    sys.path.insert(0, str(ROOT))
    import runlog  # noqa: PLC0415

    metrics = {}
    for task, t in summary["tasks"].items():
        short = "tray" if task == "bolt_to_tray" else "fix"
        metrics[f"{short}_success"] = f"{t['success']}/{t['n']}"
        metrics[f"{short}_points"] = t["points_mean"]
    metrics["est_total"] = summary["est_total"]
    rec = runlog.start(track="B", kind="eval", owner="agent-B", what=f"referee {kind} {label} on bank {bank}",
                       device=device, config={"bank": bank, "report": str(path.relative_to(ROOT))}, post=False)
    runlog.close(rec.run_id, "done", summary=f"referee {label} [{bank}]: " + ", ".join(
        f"{k}={v}" for k, v in metrics.items()), metrics=metrics)


# ----------------------------------------------------------------------------- expert driver

def _expert_worker(args: tuple) -> list[dict]:
    task, seeds, params = args
    os.environ.setdefault("MUJOCO_GL", "egl")
    from expert_lib import Ctl, TabletopEnv  # noqa: PLC0415
    import experts  # noqa: PLC0415
    import skills  # noqa: PLC0415
    skills.install()  # track beta: skills expert functions replace B's

    for k, v in (params or {}).items():
        if k not in ("task_pack", "clutter", "profile"):
            setattr(experts.P, k, v)
    import vary  # noqa: PLC0415
    clutter = bool((params or {}).get("clutter"))  # track beta: the "data" preset's clutter, a new env per episode
    options = {"profile": "eval"} if (params or {}).get("profile") == "wide" else None
    if options:
        vary.install_wide()
    vary.configure({k: v for k, v in vary.PRESETS["data"].items() if k.startswith("clutter")} if clutter else {})
    pack = (params or {}).get("task_pack")
    if pack and (Path(pack) / f"{task}.json").exists():
        from rc_engine.tasks.tabletop import load_task_file  # noqa: PLC0415
        task_def = load_task_file(Path(pack) / f"{task}.json", default_visibility="public")
    else:
        task_def = task
    env = None if clutter else TabletopEnv(task_def)
    rows = []
    for seed in seeds:
        if clutter:
            env = vary.make_env(task_def, seed)
        env.render = False
        env.reset(seed, options=options)
        ctl = Ctl(env)
        t0 = time.time()
        r = experts.run_expert(ctl)
        rows.append({"task": task, "seed": seed, "success": r["success"], "score": r["score"], "steps": r["steps"],
                     "protective_stop": env.protective_stop,  # track beta: SafetyBox / force stop, if any
                     "quality": r["quality"], "quality_limit": r["quality_limit"],
                     "end_reason": "done" if r["success"] else ("expert_error" if r["error"] else "step_limit"),
                     "error": r["error"], "wall_s": round(time.time() - t0, 2),
                     "safety_peaks": {k: round(float(v), 1) for k, v in env.safety_peaks.items()}})
    return rows


def run_expert(tasks: list[str], seeds: list[int], workers: int, params: dict | None = None) -> list[dict]:
    from multiprocessing import get_context  # noqa: PLC0415

    jobs = []
    for task in tasks:
        chunk = max(1, math.ceil(len(seeds) / workers))
        for i in range(0, len(seeds), chunk):
            jobs.append((task, seeds[i:i + chunk], params))
    with get_context("spawn").Pool(min(workers, len(jobs))) as pool:
        parts = pool.map(_expert_worker, jobs)
    rows = [r for p in parts for r in p]
    rows.sort(key=lambda r: (r["task"], r["seed"]))
    return rows


# ----------------------------------------------------------------------------- http driver

def engine_up(url: str) -> bool:
    import urllib.request  # noqa: PLC0415

    try:
        with urllib.request.urlopen(url + "/readyz", timeout=2) as resp:
            return bool(json.loads(resp.read()).get("ready"))
    except Exception:  # noqa: BLE001
        return False


def start_engine(port: int, task_pack: str | None = None) -> subprocess.Popen:
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["MUJOCO_GL"] = "egl"
    log = open(OUT_DIR / f"engine_{port}.log", "a")
    extra = ["--task-packs", str(Path(task_pack).resolve())] if task_pack else []
    proc = subprocess.Popen([str(ENGINE_DIR / ".venv" / "bin" / "python"), "-m", "rc_engine", "--port", str(port), *extra],
                            cwd=ENGINE_DIR, env=env, stdout=log, stderr=subprocess.STDOUT)
    url = f"http://127.0.0.1:{port}"
    for _ in range(240):
        if engine_up(url):
            return proc
        if proc.poll() is not None:
            raise RuntimeError(f"engine exited (see {log.name})")
        time.sleep(0.5)
    raise RuntimeError("engine did not become ready in 120 s")


def run_http(policy: str, engine: str, tasks: list[str], seeds: list[int], room: str | None,
             max_steps: int | None) -> tuple[list[dict], dict]:
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = f"{RUNNER_DIR}:{PACK / 'checks' / 'rc_checks'}"
    cmd = [sys.executable, "-m", "rc_runner.practice", "--engine", engine, "--policy", policy,
           "--tasks", ",".join(tasks), "--seeds", ",".join(map(str, seeds)), "--judged"]
    if room:
        cmd += ["--room", room]
    if max_steps:
        cmd += ["--max-steps", str(max_steps)]
    proc = subprocess.run(cmd, cwd=RUNNER_DIR, env=env, capture_output=True, text=True)
    sys.stderr.write(proc.stderr[-6000:])
    if proc.returncode != 0 or not proc.stdout.strip():
        raise RuntimeError(f"rc_runner.practice exited {proc.returncode}")
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    rows = [{k: e.get(k) for k in ("task", "seed", "success", "score", "steps", "quality", "quality_limit",
                                   "end_reason", "failure_code")} | {"act": e.get("act"), "clamps": e.get("clamps"),
                                                                     "safety_peaks": e.get("safety_peaks")}
            for e in out["episodes"]]
    return rows, {"runner_total": out.get("total"), "runner_breakdown": out.get("breakdown"),
                  "startup": out.get("startup")}


# ----------------------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("expert", "http"):
        p = sub.add_parser(name)
        p.add_argument("--tasks", default=",".join(TASKS))
        p.add_argument("--bank", default="dev", help="bank name in seed_bank.json, or a spec like 0-3,1000-1009")
        p.add_argument("--label", default=name)
        p.add_argument("--log", action="store_true", help="write a runlog.py record (track B)")
        p.add_argument("--device", default="RTX 4070 laptop")
        p.add_argument("--task-pack", default="", help="engine task-pack dir (e.g. tracks/beta/tasks_gen); "
                       "--tasks all = every task in it")
    sub.choices["expert"].add_argument("--workers", type=int, default=6)
    sub.choices["expert"].add_argument("--param", action="append", default=[],
                                       help="override experts.P field, e.g. --param v_free=1.5")
    h = sub.choices["http"]
    h.add_argument("--policy", required=True)
    h.add_argument("--engine", default="", help="engine URL; default: start one on --port")
    h.add_argument("--port", type=int, default=8091)
    h.add_argument("--room", default=None)
    h.add_argument("--max-steps", type=int, default=None)
    s = sub.add_parser("show")
    s.add_argument("path")
    args = ap.parse_args(argv)

    if args.cmd == "show":
        data = json.loads(Path(args.path).read_text())
        print(table(data["summary"]))
        return 0
    tasks = [t for t in args.tasks.split(",") if t]
    if args.task_pack and tasks == ["all"]:
        tasks = sorted(p.stem for p in Path(args.task_pack).glob("*.json"))
    seeds = load_bank(args.bank)
    t0 = time.time()
    if args.cmd == "expert":
        params = {"task_pack": str(Path(args.task_pack).resolve())} if args.task_pack else {}
        for kv in args.param:
            k, v = kv.split("=", 1)
            params[k] = int(v) if v.lstrip('-').isdigit() else float(v)
        rows = run_expert(tasks, seeds, args.workers, params)
        extra = {"params": params}
    else:
        OUT_DIR.mkdir(exist_ok=True)
        proc = None
        engine = args.engine
        if not engine:
            engine = f"http://127.0.0.1:{args.port}"
            if not engine_up(engine):
                proc = start_engine(args.port, args.task_pack or None)
        try:
            rows, extra = run_http(args.policy, engine, tasks, seeds, args.room, args.max_steps)
        finally:
            if proc is not None:
                proc.terminate()
                proc.wait(timeout=30)
        extra["policy"] = args.policy
    extra["wall_s"] = round(time.time() - t0, 1)
    path = save(args.cmd, args.label, args.bank, rows, extra)
    summary = summarize(rows)
    print(table(summary))
    print(f"\nreport: {path}  ({extra['wall_s']} s)")
    if args.log:
        log_run(args.cmd, args.label, args.bank, summary, path, args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
