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
ENGINE = Path("/home/termvato/VatoLabs/rc-trackC/reality-check-contestant-pack/reality-check-practice/engine")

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
    .add_local_dir("/tmp/claude-1000/bsnap_b24", "/rc/tracks/bdata")
    .add_local_dir("/home/termvato/VatoLabs/reality-check-hack/tracks/B_data/tasks_gen", "/c/packs_b")
    .add_local_dir("/home/termvato/VatoLabs/reality-check-hack/tracks/D_eval/packs_hard/packs", "/c/packs_hard")
    .add_local_dir("/home/termvato/VatoLabs/reality-check-hack/tracks/D_eval/packs_sweep/packs", "/c/packs_sweep")
)
app = modal.App("rc-track-c", image=image)
vol = modal.Volume.from_name("rc-trackc", create_if_missing=True)


@app.function(cpu=8, memory=32768, timeout=3600, volumes={"/vol": vol})
def gen_one(name: str, cidx: int, per: int, procs: int = 4, seed0: int = 0) -> int:
    import subprocess
    os.chdir("/c")
    os.environ["MUJOCO_GL"] = "osmesa"
    os.environ["PYOPENGL_PLATFORM"] = "osmesa"
    if "side" in name:
        os.environ["SEG_SIDE"] = "1"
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


@app.function(cpu=8, memory=16384, timeout=3600, volumes={"/vol": vol})
def eval_one(task: str, seeds: str, segnet: str, twin: bool = True, enforce: bool = False, live: bool = False,
             extra: str = "") -> list:
    import json
    import subprocess
    os.chdir("/c")
    vol.reload()
    os.environ["RC_EXTRA_PACKS"] = "/c/packs_b:/c/packs_hard:/c/packs_sweep"
    os.environ["MUJOCO_GL"] = "osmesa"
    os.environ["PYOPENGL_PLATFORM"] = "osmesa"
    os.environ["RCP_SEG_DEVICE"] = "cpu"
    os.environ["RCP_TORCH_THREADS"] = "6"
    if enforce:
        os.environ["RC_SAFETY_STOP"] = "enforce"
    os.environ["RCP_LIVE"] = "1" if live else "0"
    for kv in extra.split(","):
        if "=" in kv:
            k_, v_ = kv.split("=", 1)
            os.environ[k_] = v_
    logs = os.environ.get("C2_LOG") == "1"
    args = ["python", "dev/run.py", "--task", task, "--seeds", seeds, "--segnet", f"/vol/{segnet}",
            "--bdata", "/rc/tracks/bdata"] + ([] if logs else ["--quiet"])
    if twin:
        args.append("--twin")
    t0 = time.time()
    r = subprocess.run(args, capture_output=True, text=True, timeout=1500)
    out, buf = [], []
    for l in r.stdout.splitlines():
        if l.startswith("{"):
            d = dict(json.loads(l), task=task)
            if logs:
                d["log"] = buf[-150:]
            out.append(d)
            buf = []
        else:
            # log lines carry an '@step' prefix: keep agent, perception and fixer lines
            l2 = l.split(" ", 1)[1] if l.startswith("@") and " " in l else l
            if l2.startswith(("[agent]", "[perc]", "[fix]")):
                buf.append((l.split(" ", 1)[0] + " " if l2 is not l else "") + l2[:300])
    print(task, seeds, "s", round(time.time() - t0), "n", len(out))
    if not out:
        print(r.stdout[-2000:], r.stderr[-3000:])
    return out


@app.local_entrypoint()
def evaluate(tasks: str = "bolt_and_nut_to_fixture", seeds: str = "0-3", segnet: str = "segv1.safetensors",
             per: int = 2, twin: bool = True, tag: str = "", enforce: bool = False, live: bool = False,
             extra: str = ""):
    import json
    import numpy as np
    a, b = (int(x) for x in seeds.split("-"))
    jobs = [(t, f"{i}-{min(b, i + per - 1)}") for t in tasks.split(",") for i in range(a, b + 1, per)]
    t0 = time.time()
    res = [r for rs in eval_one.starmap([(t, s, segnet, twin, enforce, live, extra) for t, s in jobs]) for r in rs]
    by = {}
    for r in res:
        by.setdefault(r["task"], []).append(r)
    for t, rs in sorted(by.items()):
        sc = [r["score"] for r in rs]
        print(f"TASK {t} n={len(sc)} success={sum(r['success'] for r in rs)}/{len(sc)} mean_score={np.mean(sc):.2f}")
    stops = {}
    for r in res:
        if r.get("stop"):
            stops[r["stop"]["limit"]] = stops.get(r["stop"]["limit"], 0) + 1
    print("PROTECTIVE STOPS by limit:", stops)
    sc = [r["score"] for r in res]
    print(f"EVAL {tag} n={len(sc)} success={sum(r['success'] for r in res)}/{len(sc)} mean={np.mean(sc):.2f} "
          f"minutes={(time.time() - t0) / 60:.1f}")
    with open(f"data/eval_{tag or 'x'}.json", "w") as f:
        json.dump(res, f)


@app.function(cpu=4, memory=8192, timeout=1800, volumes={"/vol": vol})
def calib_one(task: str, seeds: str, segnet: str, tint: bool) -> list:
    import json
    import subprocess
    os.chdir("/c")
    vol.reload()
    os.environ["RC_EXTRA_PACKS"] = "/c/packs_b:/c/packs_hard:/c/packs_sweep"
    os.environ["MUJOCO_GL"] = "osmesa"
    os.environ["PYOPENGL_PLATFORM"] = "osmesa"
    os.environ["RCP_SEG_DEVICE"] = "cpu"
    a, b = seeds.split("-")
    r = subprocess.run(["python", "dev/size_calib.py", task, a, b, f"/vol/{segnet}"] + (["tint"] if tint else []),
                       capture_output=True, text=True, timeout=1500)
    out = [dict(json.loads(l), seg=segnet, tint=tint) for l in r.stdout.splitlines() if l.startswith("{")]
    if not out:
        print(task, r.stderr[-2000:])
    return out


@app.local_entrypoint()
def calib(tasks: str, seeds: str = "0-7", segnets: str = "segv1.safetensors", per: int = 4, out: str = "calib"):
    import json
    a, b = (int(x) for x in seeds.split("-"))
    jobs = [(t, f"{i}-{min(b, i + per - 1)}", sg, tn) for t in tasks.split(",") for i in range(a, b + 1, per)
            for sg in segnets.split(",") for tn in (False, True)]
    res = [r for rs in calib_one.starmap(jobs) for r in rs]
    with open(f"data/{out}.jsonl", "w") as f:
        for r in res:
            f.write(json.dumps(r) + "\n")
    print("records", len(res))
