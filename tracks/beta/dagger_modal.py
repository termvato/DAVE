"""Track beta DAgger on Modal (workspace erensckin).

  check_main  the DAgger loop without a policy: beta = 1 must match the plain expert on the same seeds; beta = 0
              with a noisy copy of the expert's label as the "policy" shows the labels pull a perturbed arm
              back to success (if not, the labels are wrong). CPU only, no rendering (a real round renders: the
              policy needs the cameras).

  cd tracks/beta
  env -u PYTHONPATH ../../../DAVE/.venv/bin/modal run dagger_modal.py::check_main
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] if len(HERE.parents) > 1 else HERE
ENGINE_PKG = ROOT / "reality-check-contestant-pack" / "reality-check-practice" / "engine" / "rc_engine"
PARTS = ROOT / "data" / "beta_parts"
RC = "/rc"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libegl1", "libgl1", "libglvnd0", "libgles2", "libosmesa6")
    .pip_install("mujoco==4.0.1", "numpy", "pillow")
    .env({"MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(ENGINE_PKG, f"{RC}/reality-check-contestant-pack/reality-check-practice/engine/rc_engine",
                   ignore=["**/__pycache__"])
    .add_local_dir(PARTS, f"{RC}/data/beta_parts")
    .add_local_dir(HERE, f"{RC}/tracks/beta", ignore=["referee_runs", "record_runs", "**/__pycache__", "*.log"])
)
app = modal.App("beta-dagger", image=image)

CHECK_TASKS = ("g_b24_hole", "g_n30_pocket", "g_n30_tray", "g_b16n24", "t_w33_on_b30", "p_bn24_30_b")


def _setup() -> None:
    import os
    import sys
    sys.path.insert(0, f"{RC}/tracks/beta")
    sys.path.insert(0, f"{RC}/reality-check-contestant-pack/reality-check-practice/engine")
    os.chdir(f"{RC}/tracks/beta")


def _tdef(task: str):
    from rc_engine.tasks.tabletop import load_task_file
    f = next(iter(Path(f"{RC}/tracks/beta").glob(f"tasks_*/{task}.json")), None)
    return load_task_file(f, default_visibility="public") if f else task


VARIANTS = {  # name: (beta, noise, grip_flip); noise = stand-in policy = the expert's label + noise (rad)
    "b1": (1.0, 0.0, 0.0), "b0_n003": (0.0, 0.003, 0.0), "b0_n005": (0.0, 0.005, 0.0), "b0_n01": (0.0, 0.01, 0.0),
    "b0_n005_flip": (0.0, 0.005, 0.01), "b05_n01": (0.5, 0.01, 0.0)}


@app.function(cpu=1.0, memory=4096, timeout=3600)
def check_one(task: str, seed: int) -> dict:
    """Plain expert, then the DAgger loop driven by beta = 1 (the expert itself) and by noisy stand-in policies
    (beta = 0, labelled by the persistent expert), all on one seed with clutter, public profile."""
    _setup()
    import beta_clutter
    import dagger
    import skills
    import skills_resume
    from expert_lib import Ctl

    tdef = _tdef(task)
    skills.install()
    skills_resume.install()
    t = time.time()
    env, _ = beta_clutter.make_env(tdef, seed)
    env.render = False
    env.reset(seed)
    r = skills.run_expert(Ctl(env))
    out = {"task": task, "seed": seed, "plain": {"success": r["success"], "steps": r["steps"],
                                                  "s": round(time.time() - t, 1)}}
    for name, (beta, noise, flip) in VARIANTS.items():
        t = time.time()
        _f, _g, meta = dagger.run_episode(task, tdef, seed, beta, dagger.NoisyLabel(noise, flip, seed), render=False)
        out[name] = {"success": meta["success"], "steps": meta["engine_steps"], "restarts": meta["restarts"],
                     "stop": meta["protective_stop"], "s": round(time.time() - t, 1)}
    return out


@app.local_entrypoint()
def check_main(tasks: str = ",".join(CHECK_TASKS), n: int = 10, seed0: int = 60_000_000):
    jobs = [(t, seed0 + i) for t in tasks.split(",") for i in range(n)]
    print(f"[dagger] check: {len(jobs)} seeds x (plain + {len(VARIANTS)} variants)", flush=True)
    t0 = time.time()
    rows = list(check_one.starmap(jobs, return_exceptions=True))
    bad = [r for r in rows if not isinstance(r, dict)]
    rows = [r for r in rows if isinstance(r, dict)]
    cols = ["plain", *VARIANTS]
    print(f"{'task':16s} " + " ".join(f"{c:>12s}" for c in cols) + "   (successes; mean steps of successes)")
    for t in [*tasks.split(","), "ALL"]:
        rs = [r for r in rows if t in ("ALL", r["task"])]
        cells = []
        for c in cols:
            ok = [r[c] for r in rs if r[c]["success"]]
            st = sum(x["steps"] for x in ok) / max(1, len(ok))
            cells.append(f"{len(ok):3d}/{len(rs):<3d} {st:4.0f}")
        print(f"{t:16s} " + " ".join(f"{x:>12s}" for x in cells))
    rs = [r for r in rows]
    print("mean restarts: " + ", ".join(f"{c} {sum(r[c]['restarts'] for r in rs) / max(1, len(rs)):.1f}" for c in VARIANTS))
    print(f"errors: {len(bad)} {bad[:3]}")
    out = HERE / "referee_runs" / f"dagger_check_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.write_text(json.dumps({"variants": VARIANTS, "rows": rows, "errors": [str(b) for b in bad],
                               "wall_s": round(time.time() - t0)}, indent=1))
    print(f"{len(rows)} seeds in {time.time() - t0:.0f} s; {out}")


# ----------------------------------------------------------------------------- GPU: the policy in the loop

JUDGED = "ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4"
gpu_image = (  # the judged policy image (Alpha's code runs as in judging) + our engine and expert
    modal.Image.from_registry(JUDGED).entrypoint([])
    .env({"MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(ENGINE_PKG, f"{RC}/reality-check-contestant-pack/reality-check-practice/engine/rc_engine",
                   ignore=["**/__pycache__"])
    .add_local_dir(PARTS, f"{RC}/data/beta_parts")
    .add_local_dir(HERE, f"{RC}/tracks/beta", ignore=["referee_runs", "record_runs", "**/__pycache__", "*.log"])
)
TRACK_D = modal.Volume.from_name("rc-track-d")


@app.function(image=gpu_image, gpu="L4", timeout=900)
def probe() -> str:
    import importlib
    import subprocess
    out = []
    for m in ("torch", "lerobot", "mujoco", "av", "numpy", "PIL", "rc_sdk"):
        try:
            mod = importlib.import_module(m)
            out.append(f"{m} {getattr(mod, '__version__', '?')}")
        except Exception as exc:  # noqa: BLE001
            out.append(f"{m} MISSING {type(exc).__name__}: {exc}")
    out.append(subprocess.run("which ffmpeg python; python --version", shell=True, capture_output=True,
                              text=True).stdout)
    try:
        _setup()
        import mujoco
        m = mujoco.MjModel.from_xml_string("<mujoco><worldbody><geom size='1'/></worldbody></mujoco>")
        r = mujoco.Renderer(m, 64, 64)
        r.update_scene(mujoco.MjData(m))
        out.append(f"egl render ok {r.render().shape}")
    except Exception as exc:  # noqa: BLE001
        out.append(f"render FAILED {type(exc).__name__}: {exc}")
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: F401
        from lerobot.configs.video import RGBEncoderConfig  # noqa: F401
        out.append("lerobot dataset + RGBEncoderConfig ok")
    except Exception as exc:  # noqa: BLE001
        out.append(f"lerobot dataset FAILED {type(exc).__name__}: {exc}")
    return "\n".join(out)


@app.local_entrypoint()
def probe_main():
    print(probe.remote())


beta_vol = modal.Volume.from_name("beta-data")


@app.function(image=gpu_image, gpu=["L4", "A10G", "L40S"], cpu=4.0, memory=32768, timeout=4 * 3600,
              volumes={"/vol": beta_vol, "/trackd": TRACK_D.read_only()})
def round_part(jobs: list[tuple[str, int]], beta: float, name: str, cidx: int, build: str) -> dict:
    """One part of a DAgger round: Alpha's build `build` (rc-track-d:/builds/<build>) drives, the expert labels;
    episodes recorded to beta-data:/<name>_parts/c<cidx> (the same layout as eren_beta_v2_parts)."""
    import os
    import shutil
    _setup()
    os.environ["RC_SIM_OUT"] = "/tmp/dagger_out"
    import dagger

    files = {t: next(iter(Path(f"{RC}/tracks/beta").glob(f"tasks_*/{t}.json")), None) for t, _s in jobs}
    tasks = [(t, str(files[t]) if files[t] else "") for t, _s in jobs]
    seeds = [s for _t, s in jobs]
    stats = dagger.run_shard(tasks, seeds, beta, name, cidx, repo=f"/trackd/builds/{build}/repo",
                             weights=f"/trackd/builds/{build}/weights", out_root="/tmp/dagger_out")
    src = Path("/tmp/dagger_out") / f"{name}_shards" / f"s{cidx}"
    if stats["episodes"]:
        import recorder
        (src / "meta" / "rc_task_ids.json").write_text(json.dumps({str(v): k for k, v in recorder.TASK_IDS.items()}))
        shutil.copy(src / "meta" / "rc_episodes.jsonl", src / "meta" / f"rc_episodes_s{cidx}.jsonl")
        dst = Path("/vol") / f"{name}_parts" / f"c{cidx}"
        if dst.exists():
            shutil.rmtree(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, dst)
        beta_vol.commit()
    side = [json.loads(x) for x in (src / "meta" / "rc_episodes.jsonl").read_text().splitlines() if x.strip()] \
        if (src / "meta" / "rc_episodes.jsonl").exists() else []
    return {"cidx": cidx, **stats, "episodes_meta": side}


@app.local_entrypoint()
def round_main(tasks: str = "g_b24_hole,g_n30_pocket", n: int = 20, beta: float = 0.5, per_part: int = 2,
               name: str = "eren_dagger_test", build: str = "alpha_svla_sim_smoke_200", seed0: int = 61_000_000):
    """A DAgger round: `n` episodes per task, `per_part` episodes per GPU container."""
    if tasks == "all":  # the 2 public tasks + every pack task (tasks_gen, tasks_beta, tasks_pairs)
        names = ["bolt_and_nut_to_fixture", "bolt_to_tray"] + sorted(
            f.stem for pack in ("tasks_gen", "tasks_beta", "tasks_pairs") for f in (HERE / pack).glob("*.json"))
        tasks = ",".join(names)
    eps = [(t, seed0 + i) for t in tasks.split(",") for i in range(n)]
    calls = [(eps[i:i + per_part], beta, name, k, build) for k, i in enumerate(range(0, len(eps), per_part))]
    print(f"[dagger] round {name}: {len(eps)} episodes, beta {beta}, build {build}, {len(calls)} containers", flush=True)
    t0 = time.time()
    res = list(round_part.starmap(calls, return_exceptions=True))
    bad = [r for r in res if not isinstance(r, dict)]
    res = [r for r in res if isinstance(r, dict)]
    metas = [m for r in res for m in r["episodes_meta"]]
    for t in tasks.split(","):
        ms = [m for m in metas if m["task_id"] == t]
        print(f"{t:16s} episodes {len(ms):3d}  success {sum(m['success'] for m in ms):3d}  "
              f"frames {sum(m['frames'] for m in ms):6d}  policy share {sum(m['policy_frac'] for m in ms) / max(1, len(ms)):.2f}"
              f"  restarts {sum(m['restarts'] for m in ms) / max(1, len(ms)):.1f}"
              f"  stops {sum(1 for m in ms if m['protective_stop'])}")
    fr = sum(r["frames"] for r in res)
    print(f"label {sum(r['label_s'] for r in res):.0f} s, policy {sum(r['policy_s'] for r in res):.0f} s, "
          f"frames {fr}; errors {len(bad)} {[str(b)[:300] for b in bad[:3]]}")
    out = HERE / "record_runs" / f"{name}.json"
    out.write_text(json.dumps({"name": name, "beta": beta, "build": build, "parts": res, "errors": [str(b) for b in bad],
                               "wall_s": round(time.time() - t0)}, indent=1, default=str))
    print(f"{len(metas)} episodes in {time.time() - t0:.0f} s -> beta-data:/{name}_parts; {out}")
