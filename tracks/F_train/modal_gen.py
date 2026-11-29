"""Track F (Aymeric): expert demos recorded on the `aymeric-roucher` Modal workspace, volume `rc-aym-data`.

Reuses track beta's recorder, expert and weighted task mix unchanged (tracks/beta). Differences from beta_modal.py:
A10G containers (L4 queues on this workspace), no converted clutter parts (the engine's own extra parts stay on),
seeds from 70,000,000 so no episode repeats Eren's.

NEEDS tracks/beta, which is only on branch track/beta-datagen (not on main yet): run from a checkout that has it.
Smoke run, 28 Nov 17:45 London: 93 demos saved of 118 tried, 28,631 frames, 382 s on one A10G container (8 processes).

  M=/Users/aymeric/Documents/Code/DAVE/ultisim/.venv/bin/modal
  $M run tracks/F_train/modal_gen.py::record_main --total 24 --name aym_smoke --containers 1
  $M run --detach tracks/F_train/modal_gen.py::record_main --total 5000 --name aym_mix_v1 --containers 6
  $M run tracks/F_train/modal_gen.py::aggregate_main --name aym_mix_v1
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] if len(HERE.parents) > 1 else HERE
BETA = ROOT / "tracks" / "beta"
ENGINE_PKG = ROOT / "reality-check-contestant-pack" / "reality-check-practice" / "engine" / "rc_engine"
RC = "/rc"
SEED_BASE = 70_000_000

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "libegl1", "libgl1", "libglvnd0", "libgles2", "libosmesa6")
    .pip_install("lerobot[dataset]==0.7.0", "mujoco==4.0.1", "pillow")
    .env({"MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl", "PYTHONUNBUFFERED": "1", "RC_SIM_OUT": "/tmp/aym_out"})
    .add_local_dir(ENGINE_PKG, f"{RC}/reality-check-contestant-pack/reality-check-practice/engine/rc_engine",
                   ignore=["**/__pycache__"])
    .add_local_dir(BETA, f"{RC}/tracks/beta", ignore=["referee_runs", "record_runs", "**/__pycache__", "*.log"])
)
app = modal.App("rc-aym-gen", image=image)
vol = modal.Volume.from_name("rc-aym-data", create_if_missing=True)


def _setup() -> None:
    import os
    import sys
    sys.path.insert(0, f"{RC}/tracks/beta")
    os.chdir(f"{RC}/tracks/beta")


@app.function(gpu="A10G", cpu=8.0, memory=32768, volumes={"/vol": vol}, timeout=6 * 3600)
def record_jobs(jobs: list[dict], procs: int, name: str, cidx: int) -> dict:
    """Run recorder shards with `procs` processes, merge them into one part, copy the part to the volume."""
    import os
    import shutil
    from multiprocessing import get_context

    _setup()
    import recorder

    t0 = time.time()
    with get_context("spawn").Pool(procs) as pool:
        stats = list(pool.imap_unordered(recorder._shard_entry, jobs))
    base = Path(os.environ["RC_SIM_OUT"]) / f"{name}_shards"
    roots = [base / f"s{j['shard']}" for j in jobs]
    roots = [r for r in roots if json.loads((r / "meta" / "rc_progress.json").read_text())["saved"] > 0]
    part = Path(os.environ["RC_SIM_OUT"]) / f"{name}_parts" / f"c{cidx}"
    if roots:
        recorder.merge(name, len(roots), roots=roots, out=part)
        dst = Path("/vol") / f"{name}_parts" / f"c{cidx}"
        if dst.exists():
            shutil.rmtree(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(part, dst)
        for r in roots:
            shutil.copy(r / "meta" / "rc_episodes.jsonl", dst / "meta" / f"rc_episodes_{r.name}.jsonl")
        vol.commit()
    return {"cidx": cidx, "wall_s": round(time.time() - t0, 1), "saved": sum(s["saved"] for s in stats),
            "tried": sum(s["tried"] for s in stats), "frames": sum(s["frames"] for s in stats),
            "per_shard": [{"task": s["task"], "saved": s["saved"], "tried": s["tried"]} for s in stats]}


@app.function(cpu=8.0, memory=32768, volumes={"/vol": vol}, timeout=3 * 3600)
def aggregate(name: str) -> dict:
    """Merge every container part of `name` into /vol/<name> (one LeRobot v3 dataset)."""
    _setup()
    import recorder

    vol.reload()
    parts = sorted(p for p in (Path("/vol") / f"{name}_parts").iterdir() if (p / "meta" / "info.json").exists())
    out = Path("/vol") / name
    recorder.merge(name, len(parts), roots=parts, out=out)
    info = json.loads((out / "meta" / "info.json").read_text())
    vol.commit()
    return {"parts": len(parts), "episodes": info["total_episodes"], "frames": info["total_frames"]}


@app.local_entrypoint()
def record_main(total: int = 24, name: str = "aym_smoke", containers: int = 1, procs: int = 8, per_shard: int = 10,
                wide_frac: float = 0.7, rec_frac: float = 0.15):
    """Record `total` successful demos split by track beta's mix.py weights over `containers` A10G containers."""
    import sys
    sys.path.insert(0, str(BETA))
    import mix

    held = {t for ts in json.loads((HERE / "holdout.json").read_text())["groups"].values() for t in ts}
    jobs, shard = [], 0
    for task, (n, f, _fam) in sorted(mix.allocation(total).items()):
        if task in held:  # kept out of training: scored with dave_eval.py --set holdout
            continue
        tf = None if f is None else f"{RC}/tracks/beta/{Path(f).parent.name}/{Path(f).name}"
        while n > 0:
            k = min(per_shard, n)
            jobs.append({"task": task, "shard": shard, "n_target": k, "name": name, "wide_frac": wide_frac,
                         "rec_frac": rec_frac, "seed_base": SEED_BASE, "task_file": tf, "clutter": False})
            shard, n = shard + 1, n - k
    groups = [jobs[i::containers] for i in range(containers)]  # interleaved: every container gets every family
    print(f"[aym] {name}: {sum(j['n_target'] for j in jobs)} demos, {len(jobs)} shards, {containers} containers",
          flush=True)
    t0 = time.time()
    out = list(record_jobs.starmap([(g, procs, name, i) for i, g in enumerate(groups)]))
    saved, tried = sum(o["saved"] for o in out), sum(o["tried"] for o in out)
    print(f"[aym] saved {saved} of {tried} tried, {sum(o['frames'] for o in out)} frames, {time.time() - t0:.0f} s")
    per_task: dict = {}
    for o in out:
        for s in o["per_shard"]:
            a = per_task.setdefault(s["task"], [0, 0])
            a[0] += s["saved"]
            a[1] += s["tried"]
    for t, (s_, tr) in sorted(per_task.items()):
        print(f"  {t:28s} {s_:5d} / {tr}")


@app.local_entrypoint()
def aggregate_main(name: str = "aym_smoke"):
    print(aggregate.remote(name))
