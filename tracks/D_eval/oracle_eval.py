"""Ceiling of the approach (track D): Track C's agent + twin + B's expert run in-process on the organisers' engine,
with ORACLE perception (true part poses, fixture pose and goals from the engine) or with the camera (C's segnet),
on the same tasks and seeds as dave_eval. CPU-only Modal containers (no GPU slots used).

The code is a snapshot taken before the run (C's working tree + B's expert files), passed as --csnap / --bsnap.
Modes: cam / oracle; expert: skills (B's experts.py with skills v4 installed) / noskills (RC_NO_SKILLS=1).
One container per (task, seed); each returns the episode result and that episode's policy log.

  modal run tracks/D_eval/oracle_eval.py --csnap DIR --bsnap DIR --set hard --modes oracle,cam --experts skills,noskills
Results: tracks/D_eval/results/oracle_<tag>.json
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] if len(HERE.parents) > 1 else HERE  # in the container the file sits in /root
ENGINE = ROOT / "reality-check-contestant-pack" / "reality-check-practice" / "engine"
CSNAP = os.environ.get("D_CSNAP", "")
BSNAP = os.environ.get("D_BSNAP", "")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libegl1", "libgl1", "libglvnd0", "libgles2", "libosmesa6")
    .pip_install("mujoco==4.0.1", "numpy==2.2.6", "pillow", "opencv-python-headless", "torch==2.8.0",
                 "torchvision==0.23.0", "safetensors")
    .env({"MUJOCO_GL": "osmesa", "PYOPENGL_PLATFORM": "osmesa", "PYTHONUNBUFFERED": "1", "RC_ENGINE_DIR": "/engine"})
    .add_local_dir(ENGINE / "rc_engine", "/engine/rc_engine", ignore=["**/__pycache__"])
    .add_local_dir(HERE / "packs_hard" / "packs", "/c/packs_hard")
    .add_local_dir(HERE / "packs_sweep" / "packs", "/c/packs_sweep")
    .add_local_dir(HERE / "packs_dev", "/c/packs_dev")
)
if CSNAP:
    image = (image.add_local_dir(f"{CSNAP}/rcpolicy", "/c/rcpolicy").add_local_dir(f"{CSNAP}/dev", "/c/dev")
             .add_local_dir(f"{CSNAP}/packs", "/c/packs"))
if BSNAP:
    image = image.add_local_dir(BSNAP, "/w/tracks/B_data")  # expert_lib finds the engine at parents[2]
image = image.add_local_dir(ENGINE / "rc_engine", "/w/reality-check-contestant-pack/reality-check-practice/engine/rc_engine",
                            ignore=["**/__pycache__"])
app = modal.App("rc-track-d-oracle", image=image)
cvol = modal.Volume.from_name("rc-trackc")


@app.function(cpu=8, memory=16384, timeout=2400, volumes={"/vol": cvol})
def eval_one(task: str, seed: int, mode: str, expert: str) -> dict:
    import subprocess
    os.chdir("/c")
    env = {**os.environ, "RC_EXTRA_PACKS": "/c/packs_hard:/c/packs_sweep", "RCP_SEG_DEVICE": "cpu",
           "RCP_TORCH_THREADS": "6"}
    if expert == "noskills":
        env["RC_NO_SKILLS"] = "1"
    args = [sys.executable, "dev/run.py", "--task", task, "--seeds", str(seed), "--twin", "--bdata", "/w/tracks/B_data",
            "--segnet", "/vol/segv1.safetensors"]
    if mode == "oracle":
        args.append("--oracle")
    t0 = time.time()
    r = subprocess.run(args, capture_output=True, text=True, timeout=2200, env=env)
    res = [json.loads(ln) for ln in r.stdout.splitlines() if ln.startswith("{")]
    log = [ln for ln in r.stdout.splitlines() if ln.startswith("[")]
    out = {"task": task, "seed": seed, "mode": mode, "expert": expert, "wall_s": round(time.time() - t0),
           "log": log[:60] + log[-300:] if len(log) > 360 else log}
    if res:
        out.update(res[-1])
    else:
        out["error"] = (r.stdout[-1500:] + "\n" + r.stderr[-2500:])
    return out


@app.local_entrypoint()
def main(set: str = "hard", modes: str = "oracle,cam", experts: str = "skills", reps: int = 4, tag: str = "",
         public: bool = True, tasks: str = ""):
    sys.path.insert(0, str(HERE))
    import dave_eval as de
    specs = {t: json.loads((de.PUBLIC_TASKS / f"{t}.json").read_text()) for t in de.PUBLIC}
    specs.update({t: spec for lst in de._load_set(set).values() for t, spec in lst})
    ts = []
    if public:
        ts += list(de.PUBLIC)
    if tasks:
        ts += tasks.split(",")
    else:
        for g, lst in de._load_set(set).items():
            ts += [t for t, _ in lst]
    jobs = []
    for t in ts:
        s, ev = de._seeds(set, t, reps, specs[t])
        for seed in s + ev:  # same seeds as dave_eval (the 'eval' profile one runs on the default profile here)
            for m in modes.split(","):
                for x in experts.split(","):
                    jobs.append((t, seed, m, x))
    print(f"{len(jobs)} episodes ({len(ts)} tasks x {reps} seeds x modes {modes} x experts {experts})")
    t0 = time.time()
    res = list(eval_one.starmap(jobs, return_exceptions=True))
    res = [r if isinstance(r, dict) else {"error": repr(r)[:500]} for r in res]
    tag = tag or f"{set}_{time.strftime('%H%M%S')}"
    out = HERE / "results" / f"oracle_{tag}.json"
    out.write_text(json.dumps({"set": set, "csnap": CSNAP, "bsnap": BSNAP, "jobs": len(jobs),
                               "minutes": round((time.time() - t0) / 60, 1), "results": res}, indent=1, default=str))
    by: dict = {}
    for j, r in zip(jobs, res):
        by.setdefault((j[2], j[3]), []).append((j[0], r))
    for (m, x), rows in sorted(by.items()):
        err = sum(1 for _, r in rows if "error" in r)
        sc = [r.get("score", 0.0) for _, r in rows if "error" not in r]
        k = sum(1 for _, r in rows if r.get("success"))
        print(f"{m:6s} {x:8s} n={len(rows)} success={k} mean={sum(sc) / max(1, len(sc)):.2f} errors={err}")
    print("saved", out)
