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
LEROBOT = Path(os.environ.get("DAVE_LEROBOT") or Path.home() / "VatoLabs" / "lerobot")  # DAVE_LEROBOT: another checkout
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
GPU_PRICE = {"T4": 0.59, "L4": 0.80, "A10G": 1.10, "L40S": 1.95, "T4big": 0.59}
CORES = {"T4big": 16}  # $/h, Modal list prices (unverified, Nov 2026)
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


def _record_jobs(jobs: list[dict], procs: int, name: str, cidx: int) -> dict:
    """Run shard jobs (recorder.run_shard kwargs) with `procs` processes, merge them into one part dataset
    in /tmp, copy that part to the volume (fewer, larger files for the final merge)."""
    _setup()
    import shutil
    from multiprocessing import get_context

    import recorder

    t0 = time.time()
    with get_context("spawn").Pool(procs) as pool:
        stats = list(pool.imap_unordered(recorder._shard_entry, jobs))
    base = Path(os.environ["RC_SIM_OUT"]) / f"{name}_shards"
    roots = [base / f"s{j['shard']}" for j in jobs if (base / f"s{j['shard']}" / "meta" / "rc_progress.json").exists()]
    roots = [r for r in roots if json.loads((r / "meta" / "rc_progress.json").read_text())["saved"] > 0]
    part = Path(os.environ["RC_SIM_OUT"]) / f"{name}_parts" / f"c{cidx}"
    if roots:
        recorder.merge(name, len(roots), roots=roots, out=part)
        dst = Path(VOL) / f"{name}_parts" / f"c{cidx}"
        if dst.exists():
            shutil.rmtree(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(part, dst)
        vol.commit()
    per_task: dict = {}
    for j, st in zip(jobs, stats):
        pass
    return {"cidx": cidx, "wall_s": round(time.time() - t0, 1), "saved": sum(s["saved"] for s in stats),
            "tried": sum(s["tried"] for s in stats), "frames": sum(s["frames"] for s in stats),
            "per_shard": [{"task": s.get("task"), "saved": s["saved"], "tried": s["tried"]} for s in stats],
            "part": f"c{cidx}" if roots else None}


@app.function(gpu="T4", cpu=16.0, memory=32768, volumes={VOL: vol}, timeout=3 * 3600)
def record_jobs_t4(jobs: list[dict], procs: int, name: str, cidx: int) -> dict:
    return _record_jobs(jobs, procs, name, cidx)


@app.function(gpu="A10G", cpu=16.0, memory=32768, volumes={VOL: vol}, timeout=3 * 3600)
def record_jobs_a10g(jobs: list[dict], procs: int, name: str, cidx: int) -> dict:
    return _record_jobs(jobs, procs, name, cidx)


@app.function(cpu=8.0, memory=32768, volumes={VOL: vol}, timeout=3 * 3600, ephemeral_disk=524288)
def merge_parts(name: str, parts: list[str]) -> dict:
    _setup()
    import shutil

    import recorder

    vol.reload()
    t0 = time.time()
    local = Path("/tmp/mp") / f"{name}_parts"
    local.mkdir(parents=True, exist_ok=True)
    for p in parts:
        shutil.copytree(Path(VOL) / f"{name}_parts" / p, local / p)
    t_copy = time.time() - t0
    out = recorder.merge(name, len(parts), roots=[local / p for p in parts], out=Path("/tmp/mp") / name)
    t_merge = time.time() - t0 - t_copy
    dst = Path(VOL) / name
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(out, dst)
    vol.commit()
    info = json.loads((dst / "meta" / "info.json").read_text())
    return {"episodes": info["total_episodes"], "frames": info["total_frames"], "copy_in_s": round(t_copy),
            "merge_s": round(t_merge), "total_s": round(time.time() - t0)}


ARMS = {  # wide_frac, rec_frac, jitter_frac, noise_frac, coverage
    "D0": dict(wide=0.0, rec=0.0, jitter=0.0, noise=0.0, coverage=False),
    "D1": dict(wide=0.0, rec=0.0, jitter=0.0, noise=0.0, coverage=True),
    "D2": dict(wide=0.7, rec=0.0, jitter=0.2, noise=0.0, coverage=True),
    "D3": dict(wide=0.7, rec=0.15, jitter=0.2, noise=0.0, coverage=True),
    "D4": dict(wide=0.7, rec=0.0, jitter=0.2, noise=0.5, coverage=True),
}


def arm_jobs(arm: str, episodes: int, per_shard: int, seed_base: int, name: str) -> list[dict]:
    """Shard jobs for one arm. Public tasks get 1/3 of the episodes (split evenly) with coverage, all without.
    Shard numbering (hence seeds) depends only on the task list, so D1-D4 replay the same seeds."""
    a = ARMS[arm]
    public = ["bolt_to_tray", "bolt_and_nut_to_fixture"]
    gen = sorted(p.stem for p in (HERE / "tasks_gen").glob("*.json")) if a["coverage"] else []
    want = {}
    if gen:
        for t in public:
            want[t] = round(episodes / 3 / len(public))
        for t in gen:
            want[t] = max(1, round(episodes * 2 / 3 / len(gen)))
    else:
        for t in public:
            want[t] = round(episodes / len(public))
    jobs, shard = [], 0
    for t, n in want.items():
        tf = None if t in public else f"/rc/tracks/B_data/tasks_gen/{t}.json"
        while n > 0:
            k = min(per_shard, n)
            jobs.append(dict(task=t, shard=shard, n_target=k, name=name, wide_frac=a["wide"], rec_frac=a["rec"],
                             seed_base=seed_base, jitter_frac=a["jitter"], noise_frac=a["noise"], task_file=tf,
                             max_tries_factor=2.5))
            n -= k
            shard += 1
    return jobs


@app.local_entrypoint()
def record_arm(arm: str = "D1", episodes: int = 1000, containers: int = 10, procs: int = 14, per_shard: int = 8,
               gpu: str = "T4", seed_base: int = 300_000, name: str = ""):
    name = name or f"rc_sim_{arm.lower()}_v1"
    jobs = arm_jobs(arm, episodes, per_shard, seed_base, name)
    groups = [jobs[i::containers] for i in range(containers)]
    fn = record_jobs_t4 if gpu == "T4" else record_jobs_a10g
    t0 = time.time()
    print(f"{arm}: {len(jobs)} shards over {containers} containers x {procs} procs -> {name}")
    results = list(fn.starmap([(g, procs, name, i) for i, g in enumerate(groups) if g], return_exceptions=True))
    ok = [r for r in results if isinstance(r, dict)]
    bad = [str(r)[:300] for r in results if not isinstance(r, dict)]
    t_rec = time.time() - t0
    parts = sorted([r["part"] for r in ok if r["part"]], key=lambda x: int(x[1:]))
    merged = merge_parts.remote(name, parts)
    wall = time.time() - t0
    cont_s = sum(r["wall_s"] for r in ok)
    cost = cont_s / 3600 * (GPU_PRICE[gpu] + 16 * CPU_PRICE_CORE_H) + merged["total_s"] / 3600 * 8 * CPU_PRICE_CORE_H
    per_task: dict = {}
    for r in ok:
        for s in r["per_shard"]:
            d = per_task.setdefault(s["task"], [0, 0])
            d[0] += s["saved"]
            d[1] += s["tried"]
    summary = {"arm": arm, "name": name, "params": ARMS[arm], "saved": sum(r["saved"] for r in ok),
               "tried": sum(r["tried"] for r in ok), "frames": sum(r["frames"] for r in ok), "merged": merged,
               "record_wall_s": round(t_rec), "wall_s": round(wall), "container_s": round(cont_s),
               "est_cost_usd": round(cost, 2), "eps_per_hour": round(sum(r["saved"] for r in ok) / t_rec * 3600),
               "yield_per_task": {k: f"{v[0]}/{v[1]}" for k, v in sorted(per_task.items())}, "errors": bad}
    print(json.dumps(summary, indent=1))
    (HERE / "logs").mkdir(exist_ok=True)
    (HERE / "logs" / f"arm_{name}.json").write_text(json.dumps(summary, indent=1))


@app.function(gpu="L4", cpu=8.0, memory=16384, volumes={VOL: vol}, timeout=3 * 3600)
def record_l4(*a) -> dict:
    return _record_container(*a)


@app.function(gpu="T4", cpu=8.0, memory=16384, volumes={VOL: vol}, timeout=3 * 3600)
def record_t4(*a) -> dict:
    return _record_container(*a)


@app.function(gpu="A10G", cpu=8.0, memory=16384, volumes={VOL: vol}, timeout=3 * 3600)
def record_a10g(*a) -> dict:
    return _record_container(*a)


@app.function(gpu="T4", cpu=16.0, memory=32768, volumes={VOL: vol}, timeout=3 * 3600)
def record_t4_big(*a) -> dict:
    """16 CPUs on one GPU: use with --procs 12-14 when GPU count, not CPU, is the limit."""
    return _record_container(*a)


RECORDERS = {"L4": record_l4, "T4": record_t4, "A10G": record_a10g, "T4big": record_t4_big}


@app.function(cpu=8.0, memory=32768, volumes={VOL: vol}, timeout=3 * 3600, ephemeral_disk=524288)
def aggregate(name: str, shards: list[str], out_name: str = "") -> dict:
    _setup()
    import shutil

    os.environ["RC_SIM_OUT"] = "/tmp/agg"
    import recorder

    vol.reload()
    local = Path("/tmp/agg") / f"{name}_shards"
    local.mkdir(parents=True, exist_ok=True)
    present = []
    t0 = time.time()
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
    print(f"[aggregate] copied {len(present)} shards in {time.time() - t0:.0f} s", flush=True)
    out = recorder.merge(name, len(present))
    print(f"[aggregate] merged at {time.time() - t0:.0f} s", flush=True)
    dst = Path(VOL) / (out_name or name)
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


# ----------------------------------------------------------------------------- policy referee (judged image)

JUDGED = "ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4"
PACK = ROOT / "reality-check-contestant-pack" / "reality-check-practice"
judged_ref = (
    modal.Image.from_registry(JUDGED).entrypoint([])
    .env({"MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl"})
    .add_local_dir(ENGINE_PKG, "/rcpack/engine/rc_engine", ignore=["**/__pycache__"])
    .add_local_dir(PACK / "runner" / "rc_runner", "/rcpack/runner/rc_runner", ignore=["**/__pycache__"])
    .add_local_dir(PACK / "checks" / "rc_checks" / "rc_checks", "/rcpack/checks/rc_checks",
                   ignore=["**/__pycache__"])
    .add_local_dir(HERE / "tasks_gen", "/rcpack/tasks_gen")
)
POLVOL = modal.Volume.from_name("rc-rehearsal", create_if_missing=True)  # Track A packages live here


def _wait_http(url: str, key: str | None, timeout: float) -> bool:
    import urllib.request
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                body = json.loads(r.read() or b"{}")
                if key is None or body.get(key):
                    return True
        except Exception:  # noqa: BLE001
            pass
        time.sleep(1)
    return False


def _referee_policy(repo: str, weights: str, tasks: str, seeds: str, max_steps: int = 0, safety: str = "") -> dict:
    """Engine + the policy (served by the judged image's own rc_runtime, offline, read-only /weights) +
    the organisers' rc_runner.practice loop, inside one container. repo / weights: paths on the rc-rehearsal
    volume (mounted at /vol), e.g. repo=/vol/repo/<name> (manifest.json + code), weights=/vol/package/<name>."""
    import shutil
    import subprocess
    import sys

    for d, src in (("/submission", repo), ("/weights", weights)):
        if os.path.exists(d):
            shutil.rmtree(d, ignore_errors=True)
        shutil.copytree(src, d)
    subprocess.run(["chmod", "-R", "a-w", "/weights"])
    os.makedirs("/scratch/tmp", exist_ok=True)
    base = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    eng_env = {**base, "PYTHONPATH": "/rcpack/engine", "MUJOCO_GL": "egl"}
    if safety:
        eng_env["RC_SAFETY_STOP"] = safety  # "enforce": first step over a UR12e limit ends the repetition
    pol_env = {**base, "RC_WEIGHTS_DIR": "/weights", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
               "TMPDIR": "/scratch/tmp", "PYTHONPATH": ""}
    packs = ["--task-packs", "/rcpack/tasks_gen"] if any(t.startswith("g_") for t in tasks.split(",")) else []
    eng = subprocess.Popen([sys.executable, "-m", "rc_engine", "--port", "8090", *packs], env=eng_env,
                           stdout=open("/tmp/engine.log", "w"), stderr=subprocess.STDOUT)
    pol = subprocess.Popen([sys.executable, "-m", "rc_runtime", "--submission", "/submission", "--port", "8080"],
                           env=pol_env, cwd="/scratch", stdout=open("/tmp/policy.log", "w"), stderr=subprocess.STDOUT)
    res: dict = {"tasks": tasks, "seeds": seeds}
    print(f"[referee] started engine and policy; seeds {seeds}", flush=True)
    try:
        if not _wait_http("http://127.0.0.1:8090/readyz", "ready", 600):
            print(open("/tmp/engine.log").read()[-3000:], flush=True)
            res["error"] = "engine not ready"
            return res
        cmd = [sys.executable, "-m", "rc_runner.practice", "--engine", "http://127.0.0.1:8090",
               "--policy", "http://127.0.0.1:8080", "--tasks", tasks, "--seeds", seeds, "--judged",
               "--ready-timeout", "1500"]
        if max_steps:
            cmd += ["--max-steps", str(max_steps)]
        run_env = {**base, "PYTHONPATH": "/rcpack/runner:/rcpack/checks"}
        print("[referee] engine ready; running", " ".join(cmd), flush=True)
        p = subprocess.run(cmd, env=run_env, capture_output=True, text=True)
        print("[referee] runner exit", p.returncode, "\n".join(p.stderr.splitlines()[-30:]), flush=True)
        res["stderr_tail"] = p.stderr.splitlines()[-40:]
        out = p.stdout.strip().splitlines()
        if p.returncode == 0 and out:
            rep = json.loads(out[-1])
            res["episodes"] = rep["episodes"]
            res["startup"] = rep.get("startup")
        else:
            res["error"] = f"runner exit {p.returncode}"
    finally:
        for proc in (pol, eng):
            proc.terminate()
        res["policy_log_tail"] = open("/tmp/policy.log").read().splitlines()[-30:]
    return res


@app.function(image=judged_ref, gpu="L40S", cpu=8.0, memory=65536, volumes={"/vol": POLVOL}, timeout=3 * 3600)
def referee_policy_l40s(repo: str, weights: str, tasks: str, seeds: str, max_steps: int = 0,
                        safety: str = "") -> dict:
    return _referee_policy(repo, weights, tasks, seeds, max_steps, safety)


@app.function(image=judged_ref, gpu="H100", cpu=8.0, memory=65536, volumes={"/vol": POLVOL}, timeout=3 * 3600)
def referee_policy_h100(repo: str, weights: str, tasks: str, seeds: str, max_steps: int = 0,
                        safety: str = "") -> dict:
    return _referee_policy(repo, weights, tasks, seeds, max_steps, safety)


@app.local_entrypoint()
def referee_policy_main(repo: str, weights: str, bank: str = "dev", tasks: str = "bolt_to_tray,bolt_and_nut_to_fixture",
                        containers: int = 10, gpu: str = "L40S", label: str = "policy", max_steps: int = 0,
                        safety: str = ""):
    """Score a policy on a seed bank, seeds split across containers (each: engine + policy + runner)."""
    import sys
    sys.path.insert(0, str(HERE))
    import referee

    seeds = referee.load_bank(bank)
    fn = referee_policy_l40s if gpu == "L40S" else referee_policy_h100
    chunks = [seeds[i::containers] for i in range(containers) if seeds[i::containers]]
    t0 = time.time()
    outs = list(fn.starmap([(repo, weights, tasks, ",".join(map(str, c)), max_steps, safety) for c in chunks],
                           return_exceptions=True))
    rows, errors = [], []
    for o in outs:
        if not isinstance(o, dict) or "episodes" not in o:
            errors.append(o if not isinstance(o, dict) else {k: o.get(k) for k in ("error", "stderr_tail",
                                                                                     "policy_log_tail")})
            continue
        for e in o["episodes"]:
            rows.append({k: e.get(k) for k in ("task", "seed", "success", "score", "steps", "quality",
                                               "quality_limit", "end_reason", "failure_code")}
                        | {"act": e.get("act"), "safety_peaks": e.get("safety_peaks"), "clamps": e.get("clamps")})
    wall = time.time() - t0
    path = referee.save("policy-modal", label, bank, rows, {"wall_s": round(wall, 1), "repo": repo,
                                                            "weights": weights, "errors": [str(e)[:2000] for e in errors]})
    if rows:
        print(referee.table(referee.summarize(rows)))
        lim = {"tcp_force_n": 150.0, "momentum_kg_m_s": 25.0, "power_w": 300.0}
        over = {k: sum(1 for r in rows if (r.get("safety_peaks") or {}).get(k, 0) > v) for k, v in lim.items()}
        print(f"reps over UR12e limits (of {len(rows)}): {over}; protective stops: "
              f"{sum(1 for r in rows if r.get('end_reason') == 'protective_stop')}")
    if errors:
        print("ERRORS:", json.dumps([str(e)[:1500] for e in errors], indent=1))
    print(f"report: {path}  wall {wall:.0f} s, containers {len(chunks)} x {gpu}")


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
    cost = gpu_s / 3600 * (GPU_PRICE[gpu] + CORES.get(gpu, 8) * CPU_PRICE_CORE_H)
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


@app.local_entrypoint()
def aggregate_main(name: str = "rc_sim_tray_v1", out_name: str = ""):
    """Merge every finalized shard of `name` already on the volume (into `out_name`, default `name`)."""
    entries = [e.path.split("/")[-1] for e in vol.listdir(f"{name}_shards")]
    shards = sorted([e for e in entries if e.startswith("s")], key=lambda x: int(x[1:]))
    print(f"{len(shards)} shards on the volume")
    print(aggregate.remote(name, shards, out_name or name))
