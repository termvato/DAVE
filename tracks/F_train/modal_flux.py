"""Track F: FLUX 3 Action (DROID checkpoint, LoRA) on our demos, on the `aymeric-roucher` Modal workspace.

Built from the public documentation only: LeRobot 0.7.0 `docs/source/flux3.mdx` (install lines, the LoRA recipe
`examples/flux3/lora.json`, single and multi-GPU launch) and Black Forest Labs' model card. LeRobot marks the DROID
LoRA path experimental and says a new robot properly needs a full fine-tune from the base model; this is the LoRA
route on the DROID checkpoint, with our 7 channels shown as DROID's 8 (flux_train.py).

Needs: gated access of the HF token to black-forest-labs/flux-3-action-droid AND -base (video VAE, text encoder).

  set -a; . .env; set +a
  modal run tracks/F_train/modal_flux.py::train --run flux_smoke --steps 20                      # 1 H100, timing
  modal run --detach tracks/F_train/modal_flux.py::train --run flux_cyan_v1 --gpus 4 --steps 14000 --batch 8
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).parent
VOL = modal.Volume.from_name("rc-aym-runs", create_if_missing=True)
HF = modal.Secret.from_local_environ(["HF_TOKEN"])
DROID = "black-forest-labs/flux-3-action-droid"
# our keys -> the DROID checkpoint's; the expert's intended target becomes the action label
RENAME = {"observation.images.wrist": "observation.images.wrist_image_left",
          "observation.images.left": "observation.images.exterior_image_1_left",
          "observation.images.right": "observation.images.exterior_image_2_left",
          "action.clean": "action", "action": "action.measured", "action.clean_is_pad": "action_is_pad"}
# goal views: the model has no input for them, and dropping them from the description saves decoding three videos.
# (Only video features can be dropped this way: the other columns are in the data files and must stay described.)
UNUSED = ("observation.images.goal_wrist", "observation.images.goal_left", "observation.images.goal_right")

image = (  # the install lines of LeRobot's flux3 doc (torch 2.13 + CUDA 13.0, compiled NATTEN wheel)
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "ffmpeg")
    .run_commands(
        "pip install --index-url https://download.pytorch.org/whl/cu130 "
        "'torch==2.13.0+cu130' 'torchvision==0.28.0+cu130' 'numpy>=2.0,<2.3'",
        "pip install --index-url https://download.pytorch.org/whl/cpu 'torchcodec==0.13.0+cpu'",
        "git clone --depth 1 --branch v0.7.0 https://github.com/huggingface/lerobot /lerobot",
        "cd /lerobot && pip install -e '.[training,flux3,peft,diffusion]' "
        "'torch==2.13.0+cu130' 'torchvision==0.28.0+cu130' 'torchcodec==0.13.0+cpu' "
        "--extra-index-url https://download.pytorch.org/whl/cu130 --extra-index-url https://download.pytorch.org/whl/cpu",
        "pip install 'natten==0.21.7+torch2130cu130' --find-links https://whl.natten.org",
    )
    .env({"HF_HOME": "/vol/hf", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_file(HERE / "flux_train.py", "/f/flux_train.py", copy=True)
)
# the contest wrapper on top, for checks of a package in THIS image: the judged image's NATTEN has no compiled
# library (HAS_LIBNATTEN False, no wheel for its torch 2.14.1), so FLUX's video encoder cannot run there as shipped.
STARTER = HERE.parent.parent / "reality-check-contestant-pack" / "reality-check-practice" / "starter"
check_image = (image.add_local_dir(STARTER / "rc_sdk", "/repo/rc_sdk", copy=True)
               .add_local_dir(HERE.parent / "A_model" / "policy", "/repo/policy", copy=True, ignore=["**/__pycache__"])
               .add_local_file(HERE / "openloop.py", "/f/openloop.py", copy=True))
app = modal.App("rc-aym-flux", image=image)


def _train(run: str, data: str, episodes: str, steps: int, batch: int, workers: int, gpus: int, extra: str,
           resume: bool = False) -> dict:
    t0 = time.time()
    root = Path("/tmp/data")
    shutil.copytree(f"/vol/data/{data}", root, dirs_exist_ok=True)
    info = json.loads((root / "meta" / "info.json").read_text())
    for key in UNUSED:  # not decoded, not offered to the policy
        info["features"].pop(key, None)
    (root / "meta" / "info.json").write_text(json.dumps(info, indent=1))
    picked = []
    if episodes:
        chosen = json.loads((root / "meta" / episodes).read_text())
        picked = [f"--dataset.episodes={json.dumps(chosen).replace(' ', '')}"]
    out = f"/vol/runs/{run}"
    head = [sys.executable] if gpus == 1 else ["accelerate", "launch", f"--num_processes={gpus}", "--multi_gpu"]
    cmd = [*head, "/f/flux_train.py", "--config_path=/lerobot/examples/flux3/lora.json", f"--policy.path={DROID}",
           "--policy.device=cuda", f"--dataset.repo_id=local/{data}", f"--dataset.root={root}", *picked,
           f"--rename_map={json.dumps(RENAME)}", f"--output_dir={out}", f"--job_name={run}", f"--steps={steps}",
           f"--batch_size={batch}", f"--num_workers={workers}", "--log_freq=20", *extra.split()]
    if resume:  # carry on from the run's latest checkpoint (weights, optimizer, EMA, step count); settings as saved
        last = max(q for q in Path(out, "checkpoints").iterdir() if q.name.isdigit())
        # the dataset may differ from the first leg (same format, e.g. the photoreal renders): its episode list
        # replaces the saved one
        keep = json.loads((root / "meta" / episodes).read_text()) if episodes else list(range(info["total_episodes"]))
        cmd = [*head, "/f/flux_train.py", f"--config_path={last}/pretrained_model/train_config.json", "--resume=true",
               f"--dataset.episodes={json.dumps(keep).replace(' ', '')}", f"--steps={steps}"]  # steps = the new end
    print("::", " ".join(cmd), flush=True)
    t1 = time.time()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    lines = []
    for ln in p.stdout:
        lines.append(ln.rstrip())
        if any(k in ln for k in ("step:", "Error", "Traceback", "loss", "OutOfMemory", "natten", "NATTEN")):
            print(ln, end="", flush=True)
    p.wait()
    summ = {"run": run, "out": out, "rc": p.returncode, "data": data, "episodes": episodes, "steps": steps,
            "batch": batch, "gpus": gpus, "prep_s": round(t1 - t0, 1), "train_wall_s": round(time.time() - t1, 1)}
    if p.returncode != 0:
        summ["tail"] = lines[-40:]
    Path(out).mkdir(parents=True, exist_ok=True)
    Path(f"{out}/train{'_resumed' if resume else ''}.log").write_text("\n".join(lines))
    Path(f"{out}/summary.json").write_text(json.dumps(summ, indent=1))
    VOL.commit()
    print(json.dumps(summ, indent=1))
    return summ


@app.function(volumes={"/vol": VOL}, gpu="H100", cpu=12, memory=65536, secrets=[HF],
              timeout=12 * 3600, ephemeral_disk=600 * 1024)
def flux_x1(run: str, data: str, episodes: str, steps: int, batch: int, workers: int, extra: str,
            resume: bool = False) -> dict:
    return _train(run, data, episodes, steps, batch, workers, 1, extra, resume)


@app.function(volumes={"/vol": VOL}, gpu="H100:4", cpu=48, memory=262144, secrets=[HF],
              timeout=12 * 3600, ephemeral_disk=600 * 1024)
def flux_x4(run: str, data: str, episodes: str, steps: int, batch: int, workers: int, extra: str,
            resume: bool = False) -> dict:
    return _train(run, data, episodes, steps, batch, workers, 4, extra, resume)


@app.function(volumes={"/vol": VOL}, gpu="H100:8", cpu=64, memory=262144, secrets=[HF],
              timeout=12 * 3600, ephemeral_disk=600 * 1024)
def flux_x8(run: str, data: str, episodes: str, steps: int, batch: int, workers: int, extra: str,
            resume: bool = False) -> dict:
    return _train(run, data, episodes, steps, batch, workers, 8, extra, resume)


TRAIN = {1: flux_x1, 4: flux_x4, 8: flux_x8}


@app.function(volumes={"/vol": VOL}, cpu=4, memory=16384, secrets=[HF], timeout=3600)
def package_flux(run: str, out: str, step: str = "last", ema: bool = True, n_exec: int = 8) -> dict:
    """Checkpoint -> /vol/package/<out>, everything FLUX needs offline under /weights: flux_adapter/ (our LoRA and
    heads, EMA weights by default), flux_droid/ (the complete DROID policy the adapter sits on), flux_base/ (the
    frozen video encoder and text encoder), dave_policy.json (settings of tracks/A_model/policy/dave_smolvla.py)."""
    from huggingface_hub import snapshot_download

    VOL.reload()
    dst = Path(f"/vol/package/{out}")
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(f"/vol/runs/{run}/checkpoints/{step}/pretrained_model{'_ema' if ema else ''}", dst / "flux_adapter")
    snapshot_download(DROID, local_dir=str(dst / "flux_droid"),  # not variants/ (49 GB of other weight files)
                      allow_patterns=["config.json", "model.safetensors", "policy_*", "LICENSE.md", "README.md"])
    cfg = json.loads((dst / "flux_adapter" / "config.json").read_text())
    body, _, rev = cfg["video_vae_id"].partition("@")
    repo, _, vae_file = body.partition(":")
    text_dir = cfg["text_encoder_id"].partition("@")[0].partition(":")[2]
    snapshot_download(repo, revision=rev or None, allow_patterns=[vae_file, f"{text_dir}/*"],
                      local_dir=str(dst / "flux_base"))
    for name in ("flux_adapter", "flux_droid"):
        path = dst / name / "config.json"
        doc = json.loads(path.read_text())
        doc["video_vae_id"] = f"/weights/flux_base/{vae_file}"
        doc["text_encoder_id"] = f"/weights/flux_base/{text_dir}"
        if name == "flux_adapter":
            doc["pretrained_path"] = "/weights/flux_droid"
        path.write_text(json.dumps(doc, indent=1))
    path = dst / "flux_adapter" / "adapter_config.json"
    doc = json.loads(path.read_text())
    doc["base_model_name_or_path"], doc["revision"] = "/weights/flux_droid", None
    path.write_text(json.dumps(doc, indent=1))
    for cache in dst.rglob(".cache"):
        shutil.rmtree(cache, ignore_errors=True)
    (dst / "dave_policy.json").write_text(json.dumps({"task_text": "instruction", "n_exec": n_exec,
                                                      "grip_in_scale": 1.0, "grip_thresh": -1.0}))
    VOL.commit()
    sizes = {d.name: round(sum(q.stat().st_size for q in d.rglob("*") if q.is_file()) / 1e9, 2)
             for d in dst.iterdir() if d.is_dir()}
    res = {"package": str(dst), "GB": sizes, "droid_vae_id_was": cfg["video_vae_id"]}
    print(json.dumps(res, indent=1))
    return res


@app.local_entrypoint()
def train(run: str, data: str = "eren_t1k", episodes: str = "cyan_episodes_ok.json", steps: int = 10000, batch: int = 2,
          workers: int = 8, gpus: int = 1, extra: str = "", resume: bool = False):
    """The documented budgets: 1 GPU = batch 2, 10,000 steps; 4 GPUs = batch 8, 14,000 steps (the recipe's own
    accumulation of 4 comes from lora.json)."""
    # spawn, not remote: the launch must not depend on this computer staying awake (a sleeping laptop drops the
    # connection, the local call fails and `modal run` then stops the app, detached or not: lost two runs that way)
    call = TRAIN[gpus].spawn(run, data, episodes, steps, batch, workers, extra, resume)
    print("spawned", call.object_id, "-> summary and checkpoints under /vol/runs/" + run)


@app.function(image=check_image, volumes={"/vol": VOL}, gpu=["A100-80GB", "H100", "L40S"], cpu=8, memory=65536,
              timeout=1800)
def openloop_flux(package: str, data: str = "eren_t1k", episode: int = 0, frames: str = "0,40,100") -> dict:
    """openloop.py on a FLUX package, in the training image (compiled NATTEN)."""
    import os

    VOL.reload()
    os.symlink(f"/vol/package/{package}", "/weights")
    env = {**os.environ, "RC_WEIGHTS_DIR": "/weights", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
           "HF_HOME": "/tmp/hf_empty"}
    r = subprocess.run([sys.executable, "/f/openloop.py", f"/vol/data/{data}", str(episode), frames], cwd="/tmp",
                       env=env, capture_output=True, text=True)
    lines = (r.stdout + r.stderr).splitlines()
    got = [ln for ln in lines if ln.startswith("RESULT ")]
    res = {"rc": r.returncode, "frames": json.loads(got[-1][7:]) if got else None,
           "dave_log": [ln for ln in lines if ln.startswith("[dave]")][:6], "tail": [] if got else lines[-25:]}
    print(json.dumps(res, indent=1))
    return res
