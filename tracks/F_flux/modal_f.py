"""Track F on Modal: FLUX 3 Action (DROID checkpoint) LoRA on our UR12e data.

Image: LeRobot 0.7.0 with torch 2.13 + cu130 and the matching NATTEN wheel, as LeRobot's flux3 doc prescribes
(the judged image has torch 2.14, for which NATTEN ships no compiled kernels, so its video VAE falls back to the
slow, memory-hungry flex backend; training encodes 45-frame clips and needs the compiled one).

Gated weights: black-forest-labs/flux-3-action-droid and -base. The HF token comes from the Modal secret `hf-write`
and stays inside Modal. Downloads are cached on the volume `rc-flux` (/vol/hf).

Run from the repo root:
  modal run tracks/F_flux/modal_f.py::probe                                   # image + GPU + gated access check
  modal run tracks/F_flux/modal_f.py::fetch --name rc-real-clean-v1           # dataset -> /vol/data/<name>
  modal run tracks/F_flux/modal_f.py::train --data rc-real-clean-v1 --run smoke --steps 40   # timing run
  modal run --detach tracks/F_flux/modal_f.py::train --data rc-real-clean-v1 --run r1 --steps 10000
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
VOL = modal.Volume.from_name("rc-flux", create_if_missing=True)
HF = modal.Secret.from_name("hf-write", required_keys=["HF_TOKEN"])
ORG = "DAVE-realityhack"
DROID = "black-forest-labs/flux-3-action-droid"
BASE = "black-forest-labs/flux-3-action-base"
RENAME = {"observation.images.wrist": "observation.images.wrist_image_left",
          "observation.images.left": "observation.images.exterior_image_1_left",
          "observation.images.right": "observation.images.exterior_image_2_left"}

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "ffmpeg")
    .run_commands(
        "pip install --index-url https://download.pytorch.org/whl/cu130 "
        "'torch==2.13.0+cu130' 'torchvision==0.28.0+cu130' 'numpy>=2.0,<2.3'",
        "pip install --index-url https://download.pytorch.org/whl/cpu 'torchcodec==0.13.0+cpu'",
        "pip install 'lerobot[training,flux3,peft,diffusion] @ git+https://github.com/huggingface/lerobot@v0.7.0' "
        "'torch==2.13.0+cu130' 'torchvision==0.28.0+cu130' 'torchcodec==0.13.0+cpu' "
        "--extra-index-url https://download.pytorch.org/whl/cu130 --extra-index-url https://download.pytorch.org/whl/cpu",
        "pip install 'natten==0.21.7+torch2130cu130' --find-links https://whl.natten.org",
    )
    .env({"HF_HOME": "/vol/hf", "TOKENIZERS_PARALLELISM": "false", "HF_HUB_ENABLE_HF_TRANSFER": "0",
          "PYTHONPATH": "/root/f"})
    .add_local_file(HERE / "flux_data.py", "/root/f/flux_data.py", copy=True)
    .add_local_file(HERE / "train_flux.py", "/root/f/train_flux.py", copy=True)
    .add_local_file(HERE / "lora.json", "/root/f/lora.json", copy=True)
)
app = modal.App("rc-f-flux")


def _run(cmd: list[str], log: Path | None = None, env: dict | None = None) -> tuple[int, list[str]]:
    """Run, echo, and keep the tail; append to a log file on the volume when given."""
    import os

    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         env={**os.environ, **(env or {})})
    tail: list[str] = []
    f = open(log, "a") if log else None
    for line in p.stdout:
        print(line, end="", flush=True)
        if f:
            f.write(line); f.flush()
        tail.append(line.rstrip())
        tail = tail[-400:]
    p.wait()
    if f:
        f.close()
    return p.returncode, tail


@app.function(image=image, volumes={"/vol": VOL}, secrets=[HF], gpu=["H100", "H200"], cpu=8, memory=65536,
              timeout=3600)
def probe_remote() -> dict:
    """Versions, which NATTEN backend this GPU gets, and whether the gated repos open with our token."""
    import torch

    res: dict = {"gpu": torch.cuda.get_device_name(0), "torch": str(torch.__version__),
                 "vram_GiB": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)}
    import lerobot
    import natten
    from natten import backends as nb

    res.update(lerobot=lerobot.__version__, natten=natten.__version__)
    for mod in ("peft", "accelerate", "diffusers", "torchcodec", "transformers"):
        try:
            res[mod] = __import__(mod).__version__
        except Exception as e:  # noqa: BLE001
            res[mod] = f"MISSING {e!r}"
    q = torch.randn(1, 4, 6, 8, 8, 64, device="cuda", dtype=torch.bfloat16)  # (B, heads, T, H, W, C) 3-D tokens
    for name in ("can_run_cutlass_blackwell_fna", "can_run_cutlass_hopper_fna", "can_run_cutlass_fna",
                 "can_run_flex_attention"):
        try:
            res[name] = bool(getattr(nb, name)(q, q, q))
        except Exception as e:  # noqa: BLE001
            res[name] = f"err {str(e)[:120]}"
    from huggingface_hub import hf_hub_download

    for repo, fn in ((DROID, "config.json"), (BASE, "config.json")):
        try:
            hf_hub_download(repo, fn)
            res[f"access:{repo}"] = "ok"
        except Exception as e:  # noqa: BLE001
            res[f"access:{repo}"] = f"DENIED {type(e).__name__}"
    VOL.commit()
    print("RESULT " + json.dumps(res), flush=True)
    return res


@app.local_entrypoint()
def probe():
    print(json.dumps(probe_remote.remote(), indent=1))


@app.function(image=image, volumes={"/vol": VOL}, secrets=[HF], cpu=8, memory=16384, timeout=3600)
def fetch_remote(name: str, revision: str = "v3.0", weights: bool = True) -> dict:
    """Dataset ORG/<name> -> /vol/data/<name>; with weights=True also the DROID root package and the base encoders."""
    from huggingface_hub import snapshot_download

    t0 = time.time()
    dst = f"/vol/data/{name}"
    snapshot_download(f"{ORG}/{name}" if "/" not in name else name, repo_type="dataset", revision=revision,
                      local_dir=dst, max_workers=8)
    info = json.loads(Path(dst, "meta/info.json").read_text())
    res = {"data": dst, "episodes": info.get("total_episodes"), "frames": info.get("total_frames"),
           "fps": info.get("fps"), "state": info["features"]["observation.state"]["shape"],
           "action": info["features"]["action"]["shape"],
           "cams": [k for k in info["features"] if k.startswith("observation.images.")]}
    if weights:
        try:
            snapshot_download(DROID, allow_patterns=["*.json", "model.safetensors", "LICENSE.md", "README.md"])
            cfg = json.loads(Path(snapshot_download(DROID, allow_patterns=["config.json"]), "config.json").read_text())
            rev = cfg["video_vae_id"].split("@")[1]
            snapshot_download(BASE, revision=rev, allow_patterns=["video_vae.safetensors", "text_encoder/*",
                                                                  "LICENSE.md", "config.json"])
            res["weights"] = f"ok (base revision {rev[:8]})"
        except Exception as e:  # noqa: BLE001
            res["weights"] = f"FAILED {type(e).__name__}: {str(e)[:200]}"
    VOL.commit()
    res["wall_s"] = round(time.time() - t0, 1)
    print("RESULT " + json.dumps(res), flush=True)
    return res


@app.local_entrypoint()
def fetch(name: str, revision: str = "v3.0", weights: bool = True):
    print(json.dumps(fetch_remote.remote(name, revision, weights), indent=1))


def _train_impl(data: str, run: str, steps: int, batch: int, accum: int, workers: int, save_freq: int,
                eval_split: float, n_gpus: int, extra: str) -> dict:
    import torch

    root = f"/vol/data/{data}"
    out = f"/vol/runs/{run}"
    if not Path(root, "meta/info.json").is_file():
        raise FileNotFoundError(f"{root} missing: run fetch --name {data} first")
    if Path(out).exists():
        raise FileExistsError(f"{out} exists: pick another --run name")
    Path("/vol/logs").mkdir(parents=True, exist_ok=True)
    log = Path(f"/vol/logs/{run}.log")
    base = [sys.executable, "/root/f/train_flux.py"] if n_gpus == 1 else \
        ["accelerate", "launch", f"--num_processes={n_gpus}", "--multi_gpu", "/root/f/train_flux.py"]
    cmd = base + [
        "--config_path=/root/f/lora.json", f"--policy.path={DROID}", "--policy.device=cuda",
        f"--dataset.repo_id=local/{data}", f"--dataset.root={root}", f"--dataset.eval_split={eval_split}",
        f"--rename_map={json.dumps(RENAME)}",
        f"--steps={steps}", f"--batch_size={batch}", f"--accelerator.gradient_accumulation.steps={accum}",
        f"--num_workers={workers}", f"--save_freq={save_freq}", f"--eval_steps={save_freq}",
        "--log_freq=" + ("4" if steps <= 200 else "20"),
        f"--output_dir={out}", f"--job_name={run}", "--wandb.enable=false",
    ] + [x for x in extra.split() if x]
    print("CMD", " ".join(cmd), flush=True)
    t0 = time.time()
    rc, tail = _run(cmd, log)
    VOL.commit()
    step_lines = [ln for ln in tail if "step:" in ln or "loss" in ln][-6:]
    res = {"run": run, "rc": rc, "data": data, "steps": steps, "batch": batch, "accum": accum, "n_gpus": n_gpus,
           "gpu": torch.cuda.get_device_name(0), "wall_s": round(time.time() - t0, 1), "out": out,
           "last_log": step_lines, "tail": tail[-25:] if rc else []}
    print("RESULT " + json.dumps(res), flush=True)
    return res


@app.function(image=image, volumes={"/vol": VOL}, secrets=[HF], gpu=["H100", "H200"], cpu=16, memory=131072,
              timeout=24 * 3600)
def train_1gpu(data: str, run: str, steps: int, batch: int, accum: int, workers: int, save_freq: int,
               eval_split: float, extra: str) -> dict:
    return _train_impl(data, run, steps, batch, accum, workers, save_freq, eval_split, 1, extra)


@app.function(image=image, volumes={"/vol": VOL}, secrets=[HF], gpu="H100:4", cpu=48, memory=262144,
              timeout=24 * 3600)
def train_4gpu(data: str, run: str, steps: int, batch: int, accum: int, workers: int, save_freq: int,
               eval_split: float, extra: str) -> dict:
    return _train_impl(data, run, steps, batch, accum, workers, save_freq, eval_split, 4, extra)


@app.local_entrypoint()
def train(data: str, run: str, steps: int = 40, batch: int = 2, accum: int = 4, workers: int = 8,
          save_freq: int = 500, eval_split: float = 0.2, gpus: int = 1, extra: str = ""):
    """steps counts microsteps (optimizer updates = steps / accum). gpus: 1 or 4."""
    fn = train_4gpu if gpus == 4 else train_1gpu
    res = fn.remote(data, run, steps, batch, accum, workers, save_freq, eval_split, extra)
    (HERE / "outputs").mkdir(exist_ok=True)
    (HERE / "outputs" / f"train_{run}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
