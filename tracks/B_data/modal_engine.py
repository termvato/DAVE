"""Track B on Modal: the organisers' rc_engine + our expert, fanned out over many containers.

  record   expert demos as LeRobot v3 shards (EGL rendering on a small GPU, several processes per container),
           written to the Modal volume `rc-sim-data`, then one CPU `aggregate` step merges them
  referee  in-process expert scoring on a seed bank (CPU only: the expert needs no pixels)
  bench    time one container to measure episodes/hour and cost per 1000 episodes per GPU type

Repo layout is mirrored under /rc in the image, so tracks/B_data code runs unchanged.

  cd tracks/B_data
  env -u PYTHONPATH ../../.venv/bin/modal run modal_engine.py::bench --gpu L4 --procs 4 --episodes 6
  env -u PYTHONPATH ../../.venv/bin/modal run modal_engine.py::record_main --task bolt_to_tray --episodes 500 \
      --containers 25 --procs 4 --name rc_sim_tray_v1
  env -u PYTHONPATH ../../.venv/bin/modal run modal_engine.py::referee_main --task bolt_and_nut_to_fixture --bank full
  modal volume get rc-sim-data rc_sim_tray_v1 ../../data/sim/     # download the merged dataset
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] if len(HERE.parents) > 1 else HERE  # in the container this file sits in /root
LEROBOT = Path.home() / "VatoLabs" / "lerobot"
ENGINE_PKG = ROOT / "reality-check-contestant-pack" / "reality-check-practice" / "engine" / "rc_engine"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "libegl1", "libgl1", "libglvnd0", "libgles2", "libosmesa6", "git", "build-essential")
    .add_local_dir(LEROBOT, "/lerobot", copy=True,
                   ignore=[".git", "**/__pycache__", "media", "docs", "tests", "outputs", "wandb"])
    .run_commands("cd /lerobot && pip install -e '.[dataset]'")
    .pip_install("mujoco==4.0.1", "pillow", "httpx==0.28.1")
    .env({"MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl", "RC_SIM_OUT": "/tmp/rc_out", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(ENGINE_PKG, "/rc/reality-check-contestant-pack/reality-check-practice/engine/rc_engine",
                   ignore=["**/__pycache__"])
    .add_local_dir(HERE, "/rc/tracks/B_data",
                   ignore=["logs", "referee_runs", "**/__pycache__", "*.log"])
)
app = modal.App("rc-track-b-engine", image=image)
vol = modal.Volume.from_name("rc-sim-data", create_if_missing=True)
VOL = "/vol"
GPU_PRICE = {"T4": 0.59, "L4": 0.80, "A10G": 1.10, "L40S": 1.95}  # $/h, Modal list prices (unverified, Nov 2026)
CPU_PRICE_CORE_H = 0.047  # $/physical core-h (unverified)


def _setup():
    import sys
    sys.path.insert(0, "/rc/tracks/B_data")
    os.chdir("/rc/tracks/B_data")


def _record_container(task: str, cidx: int, per_shard: int, procs: int, name: str, wide_frac: float,
                      rec_frac: float, seed_base: int) -> dict:
    _setup()
    import shutil
    from multiprocessing import get_context

    import recorder

    t0 = time.time()
    jobs = [(task, cidx * procs + j, per_shard, name, wide_frac, rec_frac, seed_base) for j in range(procs)]
    if procs == 1:
        stats = [recorder.run_shard(*jobs[0])]
    else:
        with get_context("spawn").Pool(procs) as pool:
            stats = pool.map(recorder._shard_entry, jobs)
    src = Path(os.environ["RC_SIM_OUT"]) / f"{name}_shards"
    dst = Path(VOL) / f"{name}_shards"
    dst.mkdir(parents=True, exist_ok=True)
    for d in src.iterdir():
        if (dst / d.name).exists():
            shutil.rmtree(dst / d.name)
        shutil.copytree(d, dst / d.name)
    vol.commit()
    wall = time.time() - t0
    return {"cidx": cidx, "wall_s": round(wall, 1), "saved": sum(s["saved"] for s in stats),
            "tried": sum(s["tried"] for s in stats), "frames": sum(s["frames"] for s in stats),
            "shards": [d.name for d in src.iterdir()]}


@app.function(gpu="L4", cpu=8.0, memory=16384, volumes={VOL: vol}, timeout=3 * 3600)
def record_l4(*a) -> dict:
    return _record_container(*a)


@app.function(gpu="T4", cpu=8.0, memory=16384, volumes={VOL: vol}, timeout=3 * 3600)
def record_t4(*a) -> dict:
    return _record_container(*a)


@app.function(gpu="A10G", cpu=8.0, memory=16384, volumes={VOL: vol}, timeout=3 * 3600)
def record_a10g(*a) -> dict:
    return _record_container(*a)


RECORDERS = {"L4": record_l4, "T4": record_t4, "A10G": record_a10g}


@app.function(cpu=8.0, memory=32768, volumes={VOL: vol}, timeout=3 * 3600)
def aggregate(name: str, shards: list[str]) -> dict:
    _setup()
    import shutil

    os.environ["RC_SIM_OUT"] = "/tmp/agg"
    import recorder

    vol.reload()
    local = Path("/tmp/agg") / f"{name}_shards"
    local.mkdir(parents=True, exist_ok=True)
    present = []
    for s in shards:
        p = Path(VOL) / f"{name}_shards" / s
        if (p / "meta" / "info.json").exists() and (p / "meta" / "rc_episodes.jsonl").exists():
            shutil.copytree(p, local / s)
            present.append(s)
    # recorder.merge expects s0..s{n-1}; rename to a dense range
    for i, s in enumerate(sorted(present, key=lambda x: int(x[1:]))):
        if s != f"s{i}":
            (local / s).rename(local / f"tmp_{i}")
    for i in range(len(present)):
        if (local / f"tmp_{i}").exists():
            (local / f"tmp_{i}").rename(local / f"s{i}")
    out = recorder.merge(name, len(present))
    dst = Path(VOL) / name
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(out, dst)
    vol.commit()
    info = json.loads((dst / "meta" / "info.json").read_text())
    return {"episodes": info["total_episodes"], "frames": info["total_frames"], "shards": len(present)}


@app.function(cpu=4.0, memory=8192, timeout=3600)
def referee_chunk(task: str, seeds: list[int], params: dict | None = None) -> list[dict]:
    _setup()
    import referee

    return referee._expert_worker((task, seeds, params or {}))


@app.local_entrypoint()
def bench(gpu: str = "L4", procs: int = 4, episodes: int = 6, task: str = "bolt_to_tray"):
    """One container: `procs` processes x `episodes` each. Prints episodes/hour and $/1000 episodes."""
    t0 = time.time()
    r = RECORDERS[gpu].remote(task, 900 + procs, episodes, procs, f"bench_{gpu}_{procs}", 0.7, 0.15, 7_000_000)
    wall_call = time.time() - t0
    eph = r["saved"] / r["wall_s"] * 3600
    cost_h = GPU_PRICE[gpu] + 8 * CPU_PRICE_CORE_H
    print(json.dumps(r))
    print(f"{gpu} procs={procs}: {r['saved']} eps in {r['wall_s']} s in-container ({wall_call:.0f} s incl. start) "
          f"-> {eph:.0f} eps/h/container, ~${cost_h / eph * 1000:.2f} per 1000 eps (est. ${cost_h:.2f}/h)")


@app.local_entrypoint()
def record_main(task: str = "bolt_to_tray", episodes: int = 500, containers: int = 25, procs: int = 4,
                name: str = "rc_sim_tray_v1", gpu: str = "L4", wide_frac: float = 0.7, rec_frac: float = 0.15,
                seed_base: int = 100_000):
    per_shard = math.ceil(episodes / (containers * procs))
    t0 = time.time()
    args = [(task, c, per_shard, procs, name, wide_frac, rec_frac, seed_base) for c in range(containers)]
    results = list(RECORDERS[gpu].starmap(args, return_exceptions=True))
    ok = [r for r in results if isinstance(r, dict)]
    bad = [str(r)[:200] for r in results if not isinstance(r, dict)]
    shards = sorted({s for r in ok for s in r["shards"]}, key=lambda x: int(x[1:]))
    gpu_s = sum(r["wall_s"] for r in ok)
    agg = aggregate.remote(name, shards)
    wall = time.time() - t0
    cost = gpu_s / 3600 * (GPU_PRICE[gpu] + 8 * CPU_PRICE_CORE_H)
    summary = {"name": name, "task": task, "saved": sum(r["saved"] for r in ok), "tried": sum(r["tried"] for r in ok),
               "frames": sum(r["frames"] for r in ok), "containers_ok": len(ok), "errors": bad, "aggregate": agg,
               "wall_s": round(wall, 1), "container_s": round(gpu_s, 1), "est_cost_usd": round(cost, 2),
               "eps_per_hour_wall": round(sum(r["saved"] for r in ok) / wall * 3600)}
    print(json.dumps(summary, indent=1))
    (HERE / "logs").mkdir(exist_ok=True)
    (HERE / "logs" / f"modal_record_{name}.json").write_text(json.dumps(summary, indent=1))


@app.local_entrypoint()
def referee_main(task: str = "bolt_and_nut_to_fixture", bank: str = "full", chunks: int = 20, label: str = "expert"):
    import sys
    sys.path.insert(0, str(HERE))
    import referee

    seeds = referee.load_bank(bank)
    tasks = task.split(",")
    jobs = [(t, seeds[i::chunks], None) for t in tasks for i in range(chunks) if seeds[i::chunks]]
    t0 = time.time()
    rows = [r for part in referee_chunk.starmap(jobs) for r in part]
    rows.sort(key=lambda r: (r["task"], r["seed"]))
    path = referee.save("expert-modal", label, bank, rows, {"wall_s": round(time.time() - t0, 1)})
    print(referee.table(referee.summarize(rows)))
    print(f"report: {path}")
