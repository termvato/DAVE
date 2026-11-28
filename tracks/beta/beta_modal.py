"""Track beta on Modal (Eren's workspace `erensckin`): the organisers' engine + our expert, fanned out over many
containers. Nothing of track beta runs heavy work on the laptop.

  referee  the privileged expert on many tasks x seeds (CPU only, no rendering): success, points, steps and every
           protective stop (SafetyBox plane / joint / speed), per task. Report lands in tracks/beta/referee_runs/.

  cd tracks/beta
  env -u PYTHONPATH ../../../DAVE/.venv/bin/modal run beta_modal.py::referee_main --tasks all --bank 50000000-50000099

Volume `beta-data` holds datasets (recording is added here later). Seeds from 50,000,000.
Built from tracks/B_data/modal_engine.py (main 02ef349) as a reference; this file is ours.
"""
from __future__ import annotations

import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] if len(HERE.parents) > 1 else HERE  # in the container this file sits in /root
ENGINE_PKG = ROOT / "reality-check-contestant-pack" / "reality-check-practice" / "engine" / "rc_engine"
PARTS = ROOT / "data" / "beta_parts"
RC = "/rc"  # repo layout mirrored here, so tracks/beta code runs unchanged

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libegl1", "libgl1", "libglvnd0", "libgles2", "libosmesa6")
    .pip_install("mujoco==4.0.1", "numpy", "pillow")
    .env({"MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(ENGINE_PKG, f"{RC}/reality-check-contestant-pack/reality-check-practice/engine/rc_engine",
                   ignore=["**/__pycache__"])
    .add_local_dir(PARTS, f"{RC}/data/beta_parts")
    .add_local_dir(HERE, f"{RC}/tracks/beta", ignore=["referee_runs", "**/__pycache__", "*.log"])
)
# Recording: the same plus LeRobot (as in the repo .venv) and ffmpeg; rendering on a small GPU (EGL).
rec_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "libegl1", "libgl1", "libglvnd0", "libgles2", "libosmesa6")
    .pip_install("lerobot[dataset]==0.7.0", "mujoco==4.0.1", "pillow")
    .env({"MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl", "PYTHONUNBUFFERED": "1", "RC_SIM_OUT": "/tmp/beta_out"})
    .add_local_dir(ENGINE_PKG, f"{RC}/reality-check-contestant-pack/reality-check-practice/engine/rc_engine",
                   ignore=["**/__pycache__"])
    .add_local_dir(PARTS, f"{RC}/data/beta_parts")
    .add_local_dir(HERE, f"{RC}/tracks/beta", ignore=["referee_runs", "**/__pycache__", "*.log"])
)
app = modal.App("beta-engine", image=image)
vol = modal.Volume.from_name("beta-data", create_if_missing=True)


def _setup() -> None:
    import os
    import sys
    sys.path.insert(0, f"{RC}/tracks/beta")
    os.chdir(f"{RC}/tracks/beta")


@app.function(cpu=2.0, memory=4096, timeout=3600)
def referee_chunk(task: str, seeds: list[int], params: dict | None = None) -> list[dict]:
    import os
    for kv in (params or {}).pop("env", "").split(","):  # e.g. "BETA_FLANGE_LEAD=0.05" (read at import)
        if "=" in kv:
            os.environ[kv.split("=", 1)[0]] = kv.split("=", 1)[1]
    _setup()
    import referee

    return referee._expert_worker((task, seeds, params or {}))


PACKS = ("tasks_gen", "tasks_beta", "tasks_pairs")  # B's coverage tasks, ours (gen_tasks_beta.py), pairs (gen_pairs.py)


def _pack_tasks(pack: str) -> list[str]:
    return sorted(p.stem for p in (HERE / pack).glob("*.json"))


def _all_tasks(which: str) -> list[str]:
    """"all" = 2 public + every pack; "gen" / "beta" = that pack only; else a comma list."""
    if which == "all":
        return ["bolt_and_nut_to_fixture", "bolt_to_tray"] + [t for p in PACKS for t in _pack_tasks(p)]
    if which in ("gen", "beta", "pairs"):
        return _pack_tasks(f"tasks_{which}")
    return which.split(",")


def _params(task: str) -> dict:
    for pack in PACKS:
        if (HERE / pack / f"{task}.json").exists():
            return {"task_pack": f"{RC}/tracks/beta/{pack}"}
    return {}


@app.local_entrypoint()
def referee_main(tasks: str = "all", bank: str = "50000000-50000019", chunk: int = 5, label: str = "beta_expert",
                 clutter: bool = False, wide: bool = False, env: str = ""):
    """Expert on `tasks` ("all", "gen", "beta" or a comma list) x the seeds of `bank`, `chunk` seeds per
    container call. Prints the per-task table and the protective stops, saves the JSON report."""
    import collections
    import sys
    sys.path.insert(0, str(HERE))
    import referee

    seeds = referee.load_bank(bank)
    names = _all_tasks(tasks)
    extra = {"clutter": clutter, "profile": "wide" if wide else "public", "env": env}
    jobs = [(t, seeds[i:i + chunk], {**_params(t), **extra}) for t in names for i in range(0, len(seeds), chunk)]
    print(f"[beta] {len(names)} tasks x {len(seeds)} seeds = {len(names) * len(seeds)} episodes, {len(jobs)} calls",
          flush=True)
    t0 = time.time()
    rows = [r for part in referee_chunk.starmap(jobs) for r in part]
    rows.sort(key=lambda r: (r["task"], r["seed"]))
    wall = round(time.time() - t0, 1)
    path = referee.save("expert-modal", label, bank, rows, {"wall_s": wall, "where": "modal erensckin beta-engine",
                                                            **extra})
    print(referee.table(referee.summarize(rows)))
    stops = collections.Counter((r["task"], (r.get("protective_stop") or {}).get("limit")) for r in rows
                                if r.get("protective_stop"))
    print(f"\nprotective stops: {sum(stops.values())} of {len(rows)} episodes")
    for (t, lim), n in stops.most_common(30):
        print(f"  {n:4d}  {t:28s} {lim}")
    print(f"\n{len(rows)} episodes in {wall} s; report: {path}")


# ----------------------------------------------------------------------------- recording (LeRobot v3 on beta-data)

def _record_jobs(jobs: list[dict], procs: int, name: str, cidx: int) -> dict:
    """Run recorder shard jobs with `procs` processes, merge them into one part in /tmp, copy it to the volume."""
    import json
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
    roots = [r for r in roots if (r / "meta" / "rc_progress.json").exists()
             and json.loads((r / "meta" / "rc_progress.json").read_text())["saved"] > 0]
    part = Path(os.environ["RC_SIM_OUT"]) / f"{name}_parts" / f"c{cidx}"
    if roots:
        recorder.merge(name, len(roots), roots=roots, out=part)
        dst = Path("/vol") / f"{name}_parts" / f"c{cidx}"
        if dst.exists():
            shutil.rmtree(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(part, dst)
        for r in roots:  # keep each shard's sidecar (seed, clutter plan, score) next to the part
            side = r / "meta" / "rc_episodes.jsonl"
            if side.exists():
                shutil.copy(side, dst / "meta" / f"rc_episodes_{r.name}.jsonl")
        vol.commit()
    return {"cidx": cidx, "wall_s": round(time.time() - t0, 1), "saved": sum(s["saved"] for s in stats),
            "tried": sum(s["tried"] for s in stats), "frames": sum(s["frames"] for s in stats),
            "per_shard": [{"task": s.get("task"), "saved": s["saved"], "tried": s["tried"]} for s in stats],
            "part": f"c{cidx}" if roots else None}


@app.function(image=rec_image, gpu=["L4", "A10G", "L40S", "T4"], cpu=8.0, memory=32768, volumes={"/vol": vol}, timeout=4 * 3600)
def record_jobs(jobs: list[dict], procs: int, name: str, cidx: int) -> dict:
    return _record_jobs(jobs, procs, name, cidx)


def _part_done(name: str, cidx: int) -> bool:
    """A part is complete once its shard sidecars are on the volume (they are copied after the dataset)."""
    meta = Path("/vol") / f"{name}_parts" / f"c{cidx}" / "meta"
    return meta.is_dir() and any(meta.glob("rc_episodes_s*.jsonl"))


@app.function(cpu=1.0, memory=2048, volumes={"/vol": vol}, timeout=24 * 3600)
def record_orchestrate(calls: list[tuple], name: str) -> dict:
    """Runs on Modal (not the laptop): fans the container calls out, skips parts already on the volume (so a
    stopped run resumes with the same seeds), writes the report to beta-data/record_runs/<name>.json."""
    import json
    todo = [c for c in calls if not _part_done(name, c[3])]
    print(f"[beta] {name}: {len(calls) - len(todo)} parts already done, {len(todo)} to record", flush=True)
    t0 = time.time()
    out = [o for o in record_jobs.starmap(todo, return_exceptions=True) if isinstance(o, dict)]
    saved, tried = sum(o["saved"] for o in out), sum(o["tried"] for o in out)
    print(f"[beta] saved {saved} of {tried} tried in {time.time() - t0:.0f} s ({len(out)} of {len(todo)} calls ok)",
          flush=True)
    per_task: dict = {}
    for o in out:
        for s_ in o["per_shard"]:
            a = per_task.setdefault(s_["task"], [0, 0])
            a[0] += s_["saved"]
            a[1] += s_["tried"]
    rep = {"name": name, "saved": saved, "tried": tried, "calls": len(calls), "skipped": len(calls) - len(todo),
           "ok": len(out), "wall_s": round(time.time() - t0, 1), "per_task": per_task, "containers": out}
    (Path("/vol") / "record_runs").mkdir(exist_ok=True)
    (Path("/vol") / "record_runs" / f"{name}.json").write_text(json.dumps(rep, indent=1))
    vol.commit()
    return {k: v for k, v in rep.items() if k != "containers"}


@app.local_entrypoint()
def record_main(total: int = 100, name: str = "eren_beta_smoke", per_shard: int = 5, procs: int = 6,
                shards_per_container: int = 6, wide_frac: float = 0.7, rec_frac: float = 0.15, clutter: bool = True,
                only: str = "", wait: bool = False, pair_frac: float = 0.0):
    """Record `total` successful demos split by mix.py's weights (or only the comma list `only`), `per_shard` per
    process, seeds from 50,000,000 (seed = 50,000,000 + shard x 1,000,000 + i).

    The fan-out runs in `record_orchestrate` on Modal. Launch with `modal run --detach ...` and the run survives
    the laptop closing; rerunning the same command resumes (finished parts are skipped). `--wait` blocks and
    prints the summary. Report: beta-data/record_runs/<name>.json."""
    import json
    import sys
    sys.path.insert(0, str(HERE))
    import mix

    n_pairs = int(round(total * pair_frac / 2))  # paired episodes (gen_pairs.py): 2 per pair, same seed
    alloc = mix.allocation(total - 2 * n_pairs)
    if only:
        alloc = {t: v for t, v in alloc.items() if t in only.split(",")}
    jobs, shard = [], 0
    for task, (n, f, _fam) in sorted(alloc.items()):
        tf = None if f is None else f"{RC}/tracks/beta/{Path(f).parent.name}/{Path(f).name}"
        while n > 0:
            k = min(per_shard, n)
            jobs.append({"task": task, "shard": shard, "n_target": k, "name": name, "wide_frac": wide_frac,
                         "rec_frac": rec_frac, "seed_base": 50_000_000, "task_file": tf, "clutter": clutter})
            shard, n = shard + 1, n - k
    scenes = sorted({p.stem[:-2] for p in (HERE / "tasks_pairs").glob("p_*_a.json")}) if n_pairs else []
    for k, scene in enumerate(scenes):  # pairs: per_shard episodes per process, rounded up to whole pairs
        n = n_pairs // len(scenes) + (1 if k < n_pairs % len(scenes) else 0)
        while n > 0:
            m = min(max(1, (per_shard + 1) // 2), n)
            jobs.append({"task": f"{scene}_a", "shard": shard, "n_target": 2 * m, "name": name,
                         "wide_frac": wide_frac, "rec_frac": rec_frac, "seed_base": 50_000_000,
                         "task_file": f"{RC}/tracks/beta/tasks_pairs/{scene}_a.json",
                         "pair_file": f"{RC}/tracks/beta/tasks_pairs/{scene}_b.json", "clutter": clutter})
            shard, n = shard + 1, n - m
    groups = [jobs[i:i + shards_per_container] for i in range(0, len(jobs), shards_per_container)]
    calls = [(g, min(procs, len(g)), name, i) for i, g in enumerate(groups)]
    print(f"[beta] {name}: {sum(j['n_target'] for j in jobs)} demos, {len(jobs)} shards, {len(groups)} containers",
          flush=True)
    if not wait:
        fc = record_orchestrate.spawn(calls, name)
        print(f"[beta] running on Modal as {fc.object_id}; report lands in beta-data/record_runs/{name}.json",
              flush=True)
        return
    rep = record_orchestrate.remote(calls, name)
    (HERE / "record_runs").mkdir(exist_ok=True)
    (HERE / "record_runs" / f"{name}.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != "per_task"}))
    for t, (s_, tr) in sorted(rep["per_task"].items()):
        print(f"  {t:28s} {s_:5d} / {tr}")


# ----------------------------------------------------------------------------- merge parts into one dataset

@app.function(image=rec_image, cpu=8.0, memory=32768, volumes={"/vol": vol}, timeout=12 * 3600)
def merge_parts(name: str) -> dict:
    """beta-data/<name>_parts/c* -> one LeRobot dataset beta-data/<name> (with the merged rc_episodes.jsonl)."""
    _setup()
    import recorder
    parts = sorted((Path("/vol") / f"{name}_parts").glob("c*"), key=lambda p: int(p.name[1:]))
    out = Path("/vol") / name
    t0 = time.time()
    recorder.merge(name, len(parts), roots=parts, out=out)
    vol.commit()
    import json
    info = json.loads((out / "meta" / "info.json").read_text())
    return {"parts": len(parts), "episodes": info["total_episodes"], "frames": info["total_frames"],
            "wall_s": round(time.time() - t0, 1)}


@app.local_entrypoint()
def merge_main(name: str = "eren_beta_10k"):
    """Launch with `modal run --detach beta_modal.py::merge_main --name ...`; result in the app logs."""
    fc = merge_parts.spawn(name)
    print(f"[beta] merging {name} on Modal as {fc.object_id}")


# ----------------------------------------------------------------------------- failure videos

@app.function(image=rec_image, gpu=["L4", "A10G", "L40S", "T4"], cpu=2.0, memory=8192, volumes={"/vol": vol},
              timeout=3600)
def failvid_one(task: str, seed: int, out: str) -> dict:
    _setup()
    import failvid
    tf = None
    for pack in PACKS:
        p = Path(f"{RC}/tracks/beta/{pack}/{task}.json")
        if p.exists():
            tf = str(p)
    r = failvid.record(task, seed, tf, f"/vol/{out}")
    vol.commit()
    return r


@app.local_entrypoint()
def failvid_main(report: str, tasks: str, per_task: int = 3, out: str = "failvids"):
    """Failed seeds of `tasks` (comma list) from a referee report (clutter + wide), `per_task` each, rendered to
    beta-data/<out>/<task>_<seed>.mp4 + .json."""
    import json
    rows = json.loads((HERE / "referee_runs" / report).read_text())["episodes"]
    calls = []
    for t in tasks.split(","):
        seeds = [r["seed"] for r in rows if r["task"] == t and not r["success"]][:per_task]
        calls += [(t, s, out) for s in seeds]
    print(f"[beta] {len(calls)} failure videos", flush=True)
    for r in failvid_one.starmap(calls, return_exceptions=True):
        print(r, flush=True)
