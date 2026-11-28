"""Parameter sweep of Track C build 5 on Modal (one-at-a-time around the defaults, normal + RC_SAFETY_STOP=enforce).

  env -u PYTHONPATH .venv/bin/modal run tracks/D_eval/sweep_build5.py --configs all --out tracks/D_eval/results/sweep_b5.jsonl
  env -u PYTHONPATH .venv/bin/python tracks/D_eval/sweep_report.py tracks/D_eval/results/sweep_b5.jsonl
Each unit = (config, mode, task) with seeds 0-7 in one process; 6 units share one L4 container. Units already in
the output file are skipped (resume). Results stream to the JSONL as they finish.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import modal

ROOT = Path("/home/termvato/VatoLabs/reality-check-hack")
C = Path("/home/termvato/VatoLabs/rc-trackC/tracks/C_code_policy")
ENGINE = ROOT / "reality-check-contestant-pack/reality-check-practice/engine"

PUBLIC = ["bolt_to_tray", "bolt_and_nut_to_fixture"]
HARD = sorted(p.stem for p in (ROOT / "tracks/D_eval/packs_hard/packs").glob("*.json"))
GEN = ["g_b16_hole_d24", "g_b24n30_bf", "g_b30n36_nf", "g_b16_tray", "g_b24_in_bore30", "g_b30_hole_d16",
       "g_n24_in_m30", "g_n30_pocket_d36", "g_n36_pocket", "g_n24_tray", "g_w33_m16", "g_w33_on_b30",
       "g_b30_thru_w33", "g_b16n24_nf", "g_b24n36", "g_n30_in_m36"]
TASKS = PUBLIC + HARD + GEN

CONFIGS = {
    "default": {},
    "default_rep": {},
    "v_near_018": {"P.v_near": 0.18}, "v_near_035": {"P.v_near": 0.35},
    "v_contact_005": {"P.v_contact": 0.05}, "v_contact_012": {"P.v_contact": 0.12},
    "corner_tol_0015": {"P.corner_tol": 0.015}, "corner_tol_006": {"P.corner_tol": 0.06},
    "slow_zone_001": {"P.slow_zone": 0.01}, "slow_zone_0035": {"P.slow_zone": 0.035},
    "servo_pre_20": {"P.servo_max_pre": 20}, "servo_pre_60": {"P.servo_max_pre": 60},
    "sk_settle_4": {"env:SK_SETTLE": 4}, "sk_settle_20": {"env:SK_SETTLE": 20},
    "close_steps_5": {"P.close_steps": 5}, "close_steps_10": {"P.close_steps": 10},
    "live_1": {"env:RCP_LIVE": 1},
    "robust_off": {"agent.robust_k": 0}, "robust_6": {"agent.robust_k": 6},
    "refine_h_030": {"perc.refine_h": 0.30}, "refine_h_045": {"perc.refine_h": 0.45},
    "reseat_0": {"P.reseat": 0},
    "soft_release_6": {"env:SK_RELN": 6},
    "approach_h_004": {"P.approach_h": 0.04},
}

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libegl1", "libgl1", "libglvnd0", "libgles2", "libosmesa6")
    .pip_install("mujoco==4.0.1", "numpy==2.2.6", "pillow", "opencv-python-headless", "torch==2.8.0",
                 "torchvision==0.23.0", "safetensors")
    .env({"MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl", "PYTHONUNBUFFERED": "1", "RC_ENGINE_DIR": "/engine",
          "RC_EXTRA_PACKS": "/c/packs_b:/c/packs_hard", "RCP_SEG_DEVICE": "cuda", "RCP_TORCH_THREADS": "2"})
    .add_local_dir(ENGINE / "rc_engine", "/engine/rc_engine", ignore=["**/__pycache__"])
    .add_local_dir(C / "build/repo/rcpolicy", "/c/rcpolicy", ignore=["**/__pycache__", "vendor_engine", "bexpert"])
    .add_local_dir(C / "build/repo/rcpolicy/bexpert", "/rc/bdata", ignore=["**/__pycache__"])
    .add_local_file(C / "build/weights/segnet.safetensors", "/w/segnet.safetensors")
    .add_local_dir(C / "dev", "/c/dev", ignore=["**/__pycache__"])
    .add_local_dir(C / "packs", "/c/packs")
    .add_local_dir(ROOT / "tracks/B_data/tasks_gen", "/c/packs_b")
    .add_local_dir(ROOT / "tracks/D_eval/packs_hard/packs", "/c/packs_hard")
    .add_local_file(ROOT / "tracks/D_eval/sweep_worker.py", "/c/sweep_worker.py")
)
app = modal.App("dave-sweep-b5", image=image)


@app.function(gpu="L4", cpu=16, memory=49152, timeout=3600, max_containers=26)
@modal.concurrent(max_inputs=6)
def unit(cfg: str, mode: str, task: str, over: dict, seeds: str = "0-7") -> dict:
    envv = dict(os.environ)
    if mode == "enforce":
        envv["RC_SAFETY_STOP"] = "enforce"
    t0 = time.time()
    r = subprocess.run(["python", "/c/sweep_worker.py", "--task", task, "--seeds", seeds, "--over", json.dumps(over),
                        "--bdata", "/rc/bdata", "--segnet", "/w/segnet.safetensors"], cwd="/c", env=envv,
                       capture_output=True, text=True, timeout=2400)
    eps = [json.loads(l) for l in r.stdout.splitlines() if l.startswith("{")]
    return dict(cfg=cfg, mode=mode, task=task, eps=eps, s=round(time.time() - t0),
                err=(r.stderr[-1500:] if len(eps) < 8 else ""))


@app.local_entrypoint()
def main(configs: str = "all", modes: str = "normal,enforce", out: str = "tracks/D_eval/results/sweep_b5.jsonl",
         tasks: str = "", seeds: str = "0-7", extra: str = ""):
    cfgs = dict(CONFIGS)
    if extra:  # name=JSON;name=JSON  (combination runs)
        for item in extra.split(";"):
            n, j = item.split("=", 1)
            cfgs[n] = json.loads(j)
    names = list(cfgs) if configs == "all" else configs.split(",")
    tlist = tasks.split(",") if tasks else TASKS
    done = set()
    if os.path.exists(out):
        for l in open(out):
            d = json.loads(l)
            if len(d["eps"]) >= 8:
                done.add((d["cfg"], d["mode"], d["task"]))
    jobs = [(n, m, t, cfgs[n], seeds) for n in names for m in modes.split(",") for t in tlist
            if (n, m, t) not in done]
    print(f"{len(jobs)} units ({len(done)} done already)", flush=True)
    t0 = time.time()
    with open(out, "a") as f:
        for i, r in enumerate(unit.starmap(jobs, order_outputs=False, return_exceptions=True)):
            if isinstance(r, Exception):
                print("EXC", repr(r)[:300], flush=True)
                continue
            f.write(json.dumps(r) + "\n")
            f.flush()
            if r["err"]:
                print("ERR", r["cfg"], r["mode"], r["task"], r["err"][-600:], flush=True)
            if i % 25 == 0:
                print(f"{i + 1}/{len(jobs)} units, {(time.time() - t0) / 60:.1f} min", flush=True)
    print(f"done {(time.time() - t0) / 60:.1f} min", flush=True)
