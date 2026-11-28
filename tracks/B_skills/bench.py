"""Per-pairing benchmark for privileged-state skills (track B-skills).

Runs an expert in-process against the organisers' engine with true state, on task files (Track B's generated
pack or public tasks), >= 30 seeds per pairing, and reports success, points, steps, precision, max TCP force and
how many reps went over a UR12e safety limit. Mode "normal" (stop off, as judged) or "enforce"
(RC_SAFETY_STOP=enforce: the first step over a limit ends the rep).

  env -u PYTHONPATH <engine-venv-python> tracks/B_skills/bench.py --expert b --tasks 'g_b30_hole*' --seeds 30
  ... --expert skills --mode enforce
Expert "b" = tracks/B_data/experts.run_expert (unchanged); "skills" = tracks/B_skills/skills.run_expert
(B's expert with the skill functions swapped in).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
import sys
import time
from multiprocessing import get_context
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BDATA = ROOT / "tracks" / "B_data"
PUBLIC = {"bolt_to_tray", "bolt_and_nut_to_fixture"}


def _task_path(t: str) -> str:
    if t in PUBLIC:
        return t
    p = Path(t)
    if p.exists():
        return str(p)
    return str(BDATA / "tasks_gen" / f"{t}.json")


def work(args):
    task, seeds, expert, mode, env_over = args
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ["RC_SAFETY_STOP"] = "enforce" if mode == "enforce" else "measure"
    os.environ.update(env_over or {})
    sys.path.insert(0, str(BDATA))
    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(HERE / "logs" / "snap"))
    from expert_lib import Ctl
    if expert == "b":
        import experts as mod
    else:
        mod = __import__(expert)
    from rc_engine.tasks.tabletop import TabletopEnv, load_task_file
    if task in PUBLIC:
        env = TabletopEnv(task)
    else:
        env = TabletopEnv(load_task_file(Path(task), default_visibility="public"))
    env.render = False
    rows = []
    for s in seeds:
        t0 = time.time()
        env.reset(s)
        start = {}
        for g in env.task.goals:
            _p, R = env.part_pose(g.part)
            start[g.part] = round(float(R[2, 0] if env._parts[g.part].part.shape == "bolt" else R[2, 2]), 2)
        ctl = Ctl(env)
        track = {"first_over": None, "max_phase": None, "peak": 0.0}

        def on_step(kind, _x, ctl=ctl, env=env, track=track):
            if kind != "post":
                return
            f = env.safety_peaks.get("tcp_force_n", 0.0)
            if f > track["peak"]:
                ph = ctl.log.phases[-1][1] if ctl.log.phases else "start"
                track["peak"] = f
                track["max_phase"] = ph
                if f > 150 and track["first_over"] is None:
                    track["first_over"] = ph
        ctl.on_step = on_step
        r = mod.run_expert(ctl)
        ctl.force_phase = (track["first_over"], track["max_phase"])
        pk = dict(env.safety_peaks)
        over = pk.get("tcp_force_n", 0) > 150 or pk.get("power_w", 0) > 300 or pk.get("momentum_kg_m_s", 0) > 25
        fails = [p[1] for p in r["phases"] if "retry" in p[1]]
        rows.append({"seed": s, "success": r["success"], "score": r["score"], "steps": r["steps"],
                     "q": r["quality"], "limit": r["quality_limit"], "force": pk.get("tcp_force_n", 0.0),
                     "power": pk.get("power_w", 0.0), "momentum": pk.get("momentum_kg_m_s", 0.0), "over": over,
                     "stop": getattr(env, "protective_stop", None), "error": r["error"], "retries": fails[:4], "start": start,
                     "force_phase": getattr(ctl, "force_phase", None), "sec": round(time.time() - t0, 1)})
    return Path(task).stem, rows


def summarize(name: str, rows: list[dict]) -> dict:
    n = len(rows)
    ok = [r for r in rows if r["success"]]
    pts = [r["score"] for r in rows]
    return {"task": name, "n": n, "ok": len(ok), "rate": len(ok) / n if n else 0.0,
            "points": statistics.mean(pts) if pts else 0.0,
            "points_ci": 1.96 * statistics.stdev(pts) / n ** 0.5 if n > 1 else 0.0,
            "steps": statistics.mean([r["steps"] for r in ok]) if ok else None,
            "q": statistics.mean([r["q"] for r in ok]) if ok else None,
            "force_med": statistics.median([r["force"] for r in rows]) if rows else 0.0,
            "force_max": max([r["force"] for r in rows] or [0.0]),
            "over": sum(r["over"] for r in rows), "stops": sum(1 for r in rows if r["stop"])}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--expert", default="skills")
    ap.add_argument("--tasks", default="g_b30_hole")
    ap.add_argument("--seeds", default="30", help="count (from --seed0) or 'a-b'")
    ap.add_argument("--seed0", type=int, default=4000)
    ap.add_argument("--mode", default="normal", choices=["normal", "enforce"])
    ap.add_argument("--procs", type=int, default=10)
    ap.add_argument("--chunk", type=int, default=5)
    ap.add_argument("--env", default="", help="extra env K=V,K=V for the workers")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    if "-" in a.seeds:
        lo, hi = a.seeds.split("-")
        seeds = list(range(int(lo), int(hi) + 1))
    else:
        seeds = list(range(a.seed0, a.seed0 + int(a.seeds)))
    tasks = []
    for t in a.tasks.split(","):
        if t in PUBLIC:
            tasks.append(t)
        else:
            m = sorted(glob.glob(str(BDATA / "tasks_gen" / f"{t}.json"))) or [_task_path(t)]
            tasks.extend(m)
    env_over = dict(kv.split("=", 1) for kv in a.env.split(";" if ";" in a.env else ",") if kv)
    if a.expert != "b":  # freeze the skill module for this run (edits during a run must not leak into it)
        snapd = HERE / "logs" / "snap"
        snapd.mkdir(parents=True, exist_ok=True)
        snap = f"snap_{a.expert}_{time.strftime('%H%M%S')}_{os.getpid()}"
        (snapd / f"{snap}.py").write_text((HERE / f"{a.expert}.py").read_text())
        a.expert_label = a.expert
        a.expert = snap
    jobs = [(t, seeds[i:i + a.chunk], a.expert, a.mode, env_over) for t in tasks for i in range(0, len(seeds), a.chunk)]
    t0 = time.time()
    with get_context("spawn").Pool(a.procs) as pool:
        res = pool.map(work, jobs, chunksize=1)
    by: dict[str, list] = {}
    for name, rows in res:
        by.setdefault(name, []).extend(rows)
    out = {"expert": getattr(a, "expert_label", a.expert), "snapshot": a.expert, "mode": a.mode, "seeds": [seeds[0], seeds[-1]], "env": env_over,
           "summary": [summarize(k, v) for k, v in by.items()], "rows": by, "wall_s": round(time.time() - t0)}
    for s in out["summary"]:
        print(f"{s['task']:<22} {s['ok']:>3}/{s['n']}  pts {s['points']:6.1f} +-{s['points_ci']:4.1f}  "
              f"steps {s['steps'] and round(s['steps'])}  Q {s['q'] and round(s['q'], 2)}  "
              f"F med {s['force_med']:5.0f} max {s['force_max']:5.0f}  over {s['over']}  stops {s['stops']}")
    print(f"wall {out['wall_s']} s")
    logd = HERE / "logs"
    logd.mkdir(exist_ok=True)
    fn = logd / f"bench_{getattr(a, 'expert_label', a.expert)}_{a.mode}{('_' + a.tag) if a.tag else ''}_{time.strftime('%H%M%S')}.json"
    fn.write_text(json.dumps(out, indent=1, default=str))
    print(fn)


if __name__ == "__main__":
    main()
