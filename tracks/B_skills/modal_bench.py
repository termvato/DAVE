"""bench.py on Modal: one CPU container per task file (<= 4 containers at a time by default, so the evaluator
keeps capacity). Same rows/summary format as bench.py; the JSON lands in tracks/B_skills/logs/.

  cd tracks/B_skills
  env -u PYTHONPATH ../../.venv/bin/modal run modal_bench.py --expert skills --tasks 'g_b*' --seeds 30
  ... --expert b --mode enforce
"""
from __future__ import annotations

import glob
import json
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] if len(HERE.parents) > 1 else HERE
ENGINE_PKG = ROOT / "reality-check-contestant-pack" / "reality-check-practice" / "engine" / "rc_engine"
BDATA = ROOT / "tracks" / "B_data"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libegl1", "libgl1")
    .pip_install("mujoco==4.0.1", "numpy==2.4.6", "pillow==13.0.0")
    .env({"MUJOCO_GL": "egl", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(ENGINE_PKG, "/rc/reality-check-contestant-pack/reality-check-practice/engine/rc_engine",
                   ignore=["**/__pycache__"])
    .add_local_file(BDATA / "expert_lib.py", "/rc/tracks/B_data/expert_lib.py")
    .add_local_file(BDATA / "experts.py", "/rc/tracks/B_data/experts.py")
    .add_local_dir(BDATA / "tasks_gen", "/rc/tracks/B_data/tasks_gen")
    .add_local_dir(HERE, "/rc/tracks/B_skills", ignore=["logs", "**/__pycache__"])
)
app = modal.App("rc-b-skills-bench", image=image)


@app.function(cpu=8.0, memory=8192, timeout=3600, max_containers=4)
def run_task(task: str, seeds: list[int], expert: str, mode: str, env_over: dict, procs: int = 8) -> tuple:
    import sys
    from multiprocessing import get_context
    sys.path.insert(0, "/rc/tracks/B_skills")
    import bench
    chunk = max(1, len(seeds) // procs)
    jobs = [(task, seeds[i:i + chunk], expert, mode, env_over) for i in range(0, len(seeds), chunk)]
    with get_context("spawn").Pool(procs) as pool:
        res = pool.map(bench.work, jobs, chunksize=1)
    rows = [r for _n, rr in res for r in rr]
    return Path(task).stem, rows


@app.local_entrypoint()
def main(expert: str = "skills", tasks: str = "g_b30_hole", seeds: int = 30, seed0: int = 4000,
         mode: str = "normal", env: str = "", tag: str = ""):
    import sys
    sys.path.insert(0, str(HERE))
    import bench
    names = []
    for t in tasks.split(","):
        if t in bench.PUBLIC:
            names.append(t)
        else:
            names += [f"/rc/tracks/B_data/tasks_gen/{Path(f).name}"
                      for f in sorted(glob.glob(str(BDATA / "tasks_gen" / f"{t}.json")))]
    env_over = dict(kv.split("=", 1) for kv in env.split(",") if kv)
    sl = list(range(seed0, seed0 + seeds))
    t0 = time.time()
    by = {}
    for name, rows in run_task.starmap([(n, sl, expert, mode, env_over) for n in names]):
        by[name] = rows
    out = {"expert": expert, "mode": mode, "seeds": [sl[0], sl[-1]], "env": env_over, "where": "modal",
           "summary": [bench.summarize(k, v) for k, v in by.items()], "rows": by, "wall_s": round(time.time() - t0)}
    for s in out["summary"]:
        print(f"{s['task']:<26} {s['ok']:>3}/{s['n']}  pts {s['points']:6.1f} +-{s['points_ci']:4.1f}  "
              f"steps {s['steps'] and round(s['steps'])}  Q {s['q'] and round(s['q'], 2)}  "
              f"F med {s['force_med']:5.0f} max {s['force_max']:5.0f}  over {s['over']}  stops {s['stops']}")
    (HERE / "logs").mkdir(exist_ok=True)
    fn = HERE / "logs" / f"modal_{expert}_{mode}{('_' + tag) if tag else ''}_{time.strftime('%H%M%S')}.json"
    fn.write_text(json.dumps(out, indent=1, default=str))
    print(fn, f"wall {out['wall_s']} s")
