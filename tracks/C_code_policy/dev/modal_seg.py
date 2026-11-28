"""Track C on Modal: render segmentation data (engine + EGL on small GPUs) and train the segmenter.

  cd tracks/C_code_policy
  env -u PYTHONPATH /home/termvato/VatoLabs/reality-check-hack/.venv/bin/modal run dev/modal_seg.py::gen --name segv2 --containers 20 --per 150
  env -u PYTHONPATH /home/termvato/VatoLabs/reality-check-hack/.venv/bin/modal run dev/modal_seg.py::train --name segv2 --minutes 25
  env -u PYTHONPATH /home/termvato/VatoLabs/reality-check-hack/.venv/bin/modal volume get rc-trackc segv2/segnet.safetensors data/
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent.parent
ENGINE = Path("/home/termvato/VatoLabs/reality-check-hack/reality-check-contestant-pack/reality-check-practice/engine")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libegl1", "libgl1", "libglvnd0", "libgles2", "libosmesa6")
    .pip_install("mujoco==4.0.1", "numpy==2.2.6", "pillow", "opencv-python-headless", "torch==2.8.0",
                 "torchvision==0.23.0", "safetensors")
    .env({"MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl", "PYTHONUNBUFFERED": "1", "RC_ENGINE_DIR": "/engine"})
    .add_local_dir(ENGINE / "rc_engine", "/engine/rc_engine", ignore=["**/__pycache__"])
    .add_local_dir(HERE / "rcpolicy", "/c/rcpolicy", ignore=["**/__pycache__"])
    .add_local_dir(HERE / "dev", "/c/dev", ignore=["**/__pycache__"])
    .add_local_dir(HERE / "packs", "/c/packs")
    .add_local_dir("/home/termvato/VatoLabs/reality-check-hack/tracks/B_data", "/bdata",
                   ignore=["logs", "referee_runs", "**/__pycache__", "*.log"])
)
app = modal.App("rc-track-c", image=image)
vol = modal.Volume.from_name("rc-trackc", create_if_missing=True)


@app.function(gpu="L4", cpu=8, memory=32768, timeout=3600, volumes={"/vol": vol})
def gen_one(name: str, cidx: int, per: int, procs: int = 4, seed0: int = 0) -> int:
    import subprocess
    os.chdir("/c")
    out = f"/vol/{name}/data"
    os.makedirs(out, exist_ok=True)
    t = time.time()
    r = subprocess.run(["python", "dev/gen_seg.py", "--workers", str(procs), "--per-worker", str(per // procs),
                        "--out", out, "--seed0", str(seed0 + 100000 * (cidx + 1))], capture_output=True, text=True)
    print(r.stdout[-2000:], r.stderr[-3000:])
    vol.commit()
    print("container", cidx, "s", round(time.time() - t))
    return r.returncode


@app.local_entrypoint()
def gen(name: str = "segv2", containers: int = 20, per: int = 160, procs: int = 4):
    t = time.time()
    rcs = list(gen_one.map([name] * containers, range(containers), [per] * containers, [procs] * containers))
    print("return codes", rcs, "minutes", round((time.time() - t) / 60, 1))


@app.function(gpu="H100", cpu=16, memory=131072, timeout=7200, volumes={"/vol": vol})
def train_remote(name: str, minutes: float, bs: int, init: str = "") -> str:
    import subprocess
    os.chdir("/c")
    vol.reload()
    args = ["python", "dev/train_seg.py", "--data", f"/vol/{name}/data", "--minutes", str(minutes),
            "--out", f"/vol/{name}/segnet.safetensors", "--bs", str(bs)]
    if init:
        args += ["--init", init]
    r = subprocess.run(args, capture_output=True, text=True)
    print(r.stdout[-6000:], r.stderr[-3000:])
    vol.commit()
    return r.stdout[-3000:]


@app.local_entrypoint()
def train(name: str = "segv2", minutes: float = 25, bs: int = 16):
    print(train_remote.remote(name, minutes, bs))


@app.function(gpu="L4", cpu=4, memory=16384, timeout=3600, volumes={"/vol": vol})
def eval_one(task: str, seeds: str, segnet: str, twin: bool = True) -> list:
    import json
    import subprocess
    os.chdir("/c")
    vol.reload()
    args = ["python", "dev/run.py", "--task", task, "--seeds", seeds, "--segnet", f"/vol/{segnet}", "--quiet",
            "--bdata", "/bdata"]
    if twin:
        args.append("--twin")
    r = subprocess.run(args, capture_output=True, text=True)
    out = [json.loads(l) for l in r.stdout.splitlines() if l.startswith("{")]
    if not out:
        print(r.stdout[-2000:], r.stderr[-3000:])
    return out


@app.local_entrypoint()
def evaluate(task: str = "bolt_and_nut_to_fixture", seeds: str = "1000-1047", segnet: str = "segv1.safetensors",
             per: int = 4, twin: bool = True, tag: str = ""):
    import json
    import numpy as np
    a, b = (int(x) for x in seeds.split("-"))
    chunks = [f"{i}-{min(b, i + per - 1)}" for i in range(a, b + 1, per)]
    t = time.time()
    res = [r for rs in eval_one.map([task] * len(chunks), chunks, [segnet] * len(chunks), [twin] * len(chunks))
           for r in rs]
    sc = [r["score"] for r in res]
    succ = sum(r["success"] for r in res)
    print(json.dumps(res))
    print(f"EVAL {tag} {task} n={len(sc)} success={succ}/{len(sc)} mean={np.mean(sc):.2f} "
          f"sem={np.std(sc) / max(1, len(sc)) ** 0.5:.2f} minutes={(time.time() - t) / 60:.1f}")
