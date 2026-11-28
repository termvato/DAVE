"""E1 on Modal: keypoint training data on CPU containers (OSMesa software rendering; no GPU cap used).

  cd tracks/C_code_policy
  env -u PYTHONPATH /home/termvato/VatoLabs/reality-check-hack/.venv/bin/modal run dev/modal_kp.py::gen --name kp2 --containers 16 --per 60
  env -u PYTHONPATH /home/termvato/VatoLabs/reality-check-hack/.venv/bin/modal volume get rc-e1 kp2 data/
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
    .pip_install("mujoco==4.0.1", "numpy==2.2.6", "pillow", "opencv-python-headless", "PyOpenGL")
    .pip_install("torch==2.8.0", "torchvision==0.23.0", "safetensors", extra_index_url="https://download.pytorch.org/whl/cpu")
    .env({"MUJOCO_GL": "osmesa", "PYOPENGL_PLATFORM": "osmesa", "PYTHONUNBUFFERED": "1", "RC_ENGINE_DIR": "/engine",
          "RC_EXTRA_PACKS": "/bdata/tasks_gen"})
    .add_local_dir(ENGINE / "rc_engine", "/engine/rc_engine", ignore=["**/__pycache__"])
    .add_local_dir(HERE / "rcpolicy", "/c/rcpolicy", ignore=["**/__pycache__"])
    .add_local_dir(HERE / "dev", "/c/dev", ignore=["**/__pycache__"])
    .add_local_dir(HERE / "packs", "/c/packs")
    .add_local_dir("/home/termvato/VatoLabs/reality-check-hack/tracks/B_data/tasks_gen", "/bdata/tasks_gen")
)
app = modal.App("rc-e1-kp", image=image)
vol = modal.Volume.from_name("rc-e1", create_if_missing=True)


@app.function(cpu=8, memory=16384, timeout=3600, volumes={"/vol": vol})
def gen_one(name: str, cidx: int, per: int, procs: int = 6, seed0: int = 1000000) -> str:
    import subprocess
    os.chdir("/c")
    out = f"/vol/{name}"
    os.makedirs(out, exist_ok=True)
    t = time.time()
    ps = [subprocess.Popen(["python", "dev/gen_kp.py", "--one", str(cidx * procs + w), "--per-worker", str(per),
                            "--out", out, "--seed0", str(seed0)]) for w in range(procs)]
    rcs = [p.wait() for p in ps]
    vol.commit()
    return f"container {cidx} rcs {rcs} s {round(time.time() - t)}"


@app.local_entrypoint()
def gen(name: str = "kp2", containers: int = 16, per: int = 60, procs: int = 6):
    for r in gen_one.map([name] * containers, range(containers), [per] * containers, [procs] * containers):
        print(r)


bank_image = image.add_local_dir("/home/termvato/VatoLabs/reality-check-hack/tracks/B_data", "/w/tracks/B_data",
                                 ignore=["logs", "referee_runs", "**/__pycache__", "*.log", "tasks_gen"])


@app.function(image=bank_image, cpu=4, memory=16384, timeout=3600, volumes={"/vol": vol})
def eval_one(task: str, seed: int, kp: str = "", segnet: str = "segnet_v1.safetensors") -> dict:
    import json
    import shutil
    import subprocess
    os.chdir("/c")
    if not os.path.exists("/w/tracks/B_data/tasks_gen"):
        shutil.copytree("/bdata/tasks_gen", "/w/tracks/B_data/tasks_gen")
    env = dict(os.environ)
    if kp:
        env["RC_KP"] = f"/vol/{kp.split('+')[0]}"
        if kp.endswith("+xy"):
            env["RC_KP_XY"] = "1"
    r = subprocess.run(["python", "dev/run.py", "--task", task, "--seeds", str(seed), "--segnet", f"/vol/{segnet}",
                        "--quiet", "--twin", "--bdata", "/w/tracks/B_data"], capture_output=True, text=True, env=env)
    out = [json.loads(l) for l in r.stdout.splitlines() if l.startswith("{")]
    if not out:
        print(r.stdout[-800:], r.stderr[-1500:])
        return {"task": task, "seed": seed, "error": (r.stdout[-800:] + r.stderr[-1500:])}
    print(json.dumps(out[0]))
    return dict(out[0], task=task, kp=kp)


BANK = ["g_b16n24", "g_b24n36", "g_b30n30", "g_b24_hole_d30", "g_b30_hole_d16", "g_n24_pocket_d36", "g_n36_pocket",
        "g_w33_m24", "g_w33_on_b30", "g_b30_thru_w33", "g_n30_tray", "g_b16n36_bf"]


@app.local_entrypoint()
def bank(kp: str = "kpnet_v1.safetensors", seeds: str = "0-3", tag: str = "", nobase: bool = False):
    import json
    a, b = (int(x) for x in seeds.split("-"))
    variants = ([] if nobase else [""]) + kp.split(",")
    jobs = [(t, s, k) for t in BANK for s in range(a, b + 1) for k in variants]
    res = list(eval_one.starmap(jobs))
    Path(f"data/bank_{tag or 'kp'}.json").write_text(json.dumps(res))
    for k in variants:
        rs = [r for r in res if r.get("kp", "") == k and "error" not in r]
        errs = sum(1 for r in res if "error" in r and r is not None)
        succ = sum(r["success"] for r in rs)
        sc = [r["score"] for r in rs]
        print(f"BANK {k or 'base'} n={len(rs)} success={succ}/{len(rs)} mean={sum(sc) / max(1, len(sc)):.2f}")
    print("errors", [r for r in res if "error" in r][:3])


gpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libegl1", "libgl1", "libglvnd0", "libgles2", "libosmesa6")
    .pip_install("mujoco==4.0.1", "numpy==2.2.6", "pillow", "opencv-python-headless", "torch==2.8.0",
                 "torchvision==0.23.0", "safetensors")
    .env({"MUJOCO_GL": "osmesa", "PYOPENGL_PLATFORM": "osmesa", "PYTHONUNBUFFERED": "1", "RC_ENGINE_DIR": "/engine"})
    .add_local_dir(ENGINE / "rc_engine", "/engine/rc_engine", ignore=["**/__pycache__"])
    .add_local_dir(HERE / "rcpolicy", "/c/rcpolicy", ignore=["**/__pycache__"])
    .add_local_dir(HERE / "dev", "/c/dev", ignore=["**/__pycache__"])
    .add_local_dir(HERE / "packs", "/c/packs")
)


@app.function(image=gpu_image, gpu="H100", cpu=16, memory=65536, timeout=3600, volumes={"/vol": vol})
def train_remote(data: str, minutes: float, bs: int, out: str, init: str) -> str:
    import subprocess
    os.chdir("/c")
    vol.reload()
    r = subprocess.run(["python", "dev/train_kp.py", "--data", f"/vol/{data}", "--minutes", str(minutes), "--bs", str(bs),
                        "--out", f"/vol/{out}", "--init", f"/vol/{init}", "--workers", "12", "--lr", "8e-4"],
                       capture_output=True, text=True)
    vol.commit()
    return r.stdout[-3000:] + r.stderr[-2000:]


@app.local_entrypoint()
def train(data: str = "kp2", minutes: float = 15, bs: int = 24, out: str = "kpnet_v2.safetensors",
          init: str = "kpnet_v1.safetensors"):
    print(train_remote.remote(data, minutes, bs, out, init))
