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
app = modal.App("beta-engine", image=image)
vol = modal.Volume.from_name("beta-data", create_if_missing=True)


def _setup() -> None:
    import os
    import sys
    sys.path.insert(0, f"{RC}/tracks/beta")
    os.chdir(f"{RC}/tracks/beta")


@app.function(cpu=2.0, memory=4096, timeout=3600)
def referee_chunk(task: str, seeds: list[int], params: dict | None = None) -> list[dict]:
    _setup()
    import referee

    return referee._expert_worker((task, seeds, params or {}))


PACKS = ("tasks_gen", "tasks_beta")  # B's coverage tasks, then ours (gen_tasks_beta.py)


def _pack_tasks(pack: str) -> list[str]:
    return sorted(p.stem for p in (HERE / pack).glob("*.json"))


def _all_tasks(which: str) -> list[str]:
    """"all" = 2 public + every pack; "gen" / "beta" = that pack only; else a comma list."""
    if which == "all":
        return ["bolt_and_nut_to_fixture", "bolt_to_tray"] + [t for p in PACKS for t in _pack_tasks(p)]
    if which in ("gen", "beta"):
        return _pack_tasks(f"tasks_{which}")
    return which.split(",")


def _params(task: str) -> dict:
    for pack in PACKS:
        if (HERE / pack / f"{task}.json").exists():
            return {"task_pack": f"{RC}/tracks/beta/{pack}"}
    return {}


@app.local_entrypoint()
def referee_main(tasks: str = "all", bank: str = "50000000-50000019", chunk: int = 5, label: str = "beta_expert"):
    """Expert on `tasks` ("all", "gen", "beta" or a comma list) x the seeds of `bank`, `chunk` seeds per
    container call. Prints the per-task table and the protective stops, saves the JSON report."""
    import collections
    import sys
    sys.path.insert(0, str(HERE))
    import referee

    seeds = referee.load_bank(bank)
    names = _all_tasks(tasks)
    jobs = [(t, seeds[i:i + chunk], _params(t)) for t in names for i in range(0, len(seeds), chunk)]
    print(f"[beta] {len(names)} tasks x {len(seeds)} seeds = {len(names) * len(seeds)} episodes, {len(jobs)} calls",
          flush=True)
    t0 = time.time()
    rows = [r for part in referee_chunk.starmap(jobs) for r in part]
    rows.sort(key=lambda r: (r["task"], r["seed"]))
    wall = round(time.time() - t0, 1)
    path = referee.save("expert-modal", label, bank, rows, {"wall_s": wall, "where": "modal erensckin beta-engine"})
    print(referee.table(referee.summarize(rows)))
    stops = collections.Counter((r["task"], (r.get("protective_stop") or {}).get("limit")) for r in rows
                                if r.get("protective_stop"))
    print(f"\nprotective stops: {sum(stops.values())} of {len(rows)} episodes")
    for (t, lim), n in stops.most_common(30):
        print(f"  {n:4d}  {t:28s} {lim}")
    print(f"\n{len(rows)} episodes in {wall} s; report: {path}")
