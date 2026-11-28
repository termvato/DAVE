"""Offline-load check in a CLEAN Modal container, as the scorer would load our public HF repo from /weights.

The container has no Hugging Face cache, HF_HUB_OFFLINE=1 and TRANSFORMERS_OFFLINE=1. Two variants:
  --mode gpu      A10G GPU (L4 never got scheduled on 27 Nov evening), offline env vars (what the brief asks; also times the first chunks on a GPU)
  --mode blocked  CPU only with block_network=True, so anything fetched at init (SmolVLM2 config/processor, ImageNet
                  ResNet weights from download.pytorch.org) fails loudly even if it ignores HF_HUB_OFFLINE.
(A GPU container with block_network=True never got scheduled in two tries on 27 Nov: 15 min with 0 tasks.)
The package folder from modal_train.py::package is copied to /weights, then: from_pretrained, processors, one
inference with dummy camera images, the instruction and the state.

Run (from the project folder):
  env -u PYTHONPATH .venv/bin/modal run modal_offline_check.py --package smolvla_r2 --mode gpu       # patched
  env -u PYTHONPATH .venv/bin/modal run modal_offline_check.py --package smolvla_r2 --mode blocked
  env -u PYTHONPATH .venv/bin/modal run modal_offline_check.py --package smolvla_r2_asis --mode blocked  # untouched
"""
import json
import time
from pathlib import Path

import modal

LEROBOT = Path.home() / "VatoLabs" / "lerobot"
VOL = modal.Volume.from_name("rc-rehearsal", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "ffmpeg")
    .add_local_dir(LEROBOT, "/lerobot", copy=True, ignore=[".git", "**/__pycache__", "media", "docs", "tests"])
    .run_commands("cd /lerobot && pip install -e '.[dataset,training,smolvla]'")
    .env({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HOME": "/tmp/empty_hf_home",
          "TORCH_HOME": "/tmp/empty_torch_home"})
)
app = modal.App("rc-rehearsal-offline", image=image)


def _offline_load(package: str, task: str = "grab target block"):
    import os
    import shutil
    import traceback

    import torch

    res = {"package": package, "hf_home_exists_before": Path(os.environ["HF_HOME"]).exists()}
    src = Path(f"/vol/package/{package}")
    if Path("/weights").exists():
        shutil.rmtree("/weights")
    shutil.copytree(src, "/weights")
    res["files"] = sorted(str(p.relative_to("/weights")) for p in Path("/weights").rglob("*") if p.is_file())
    cfg = json.loads(Path("/weights/config.json").read_text())
    res["type"] = cfg["type"]
    t = time.time()
    try:
        from lerobot.configs import FeatureType
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors

        cls = get_policy_class(cfg["type"])
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        res["device"] = torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"
        policy = cls.from_pretrained("/weights").to(dev).eval()
        res["load_policy_s"] = round(time.time() - t, 1)
        pre, post = make_pre_post_processors(policy.config, pretrained_path="/weights",
                                             preprocessor_overrides={"device_processor": {"device": dev}})
        res["load_total_s"] = round(time.time() - t, 1)
        batch = {}
        for k, f in policy.config.input_features.items():
            if f.type is FeatureType.VISUAL:
                batch[k] = torch.rand(1, *f.shape)
            else:
                batch[k] = torch.zeros(1, *f.shape)
        batch["task"] = [task]
        gk = "observation.images.goal"
        if gk in batch and cfg["type"] == "smolvla":
            batch[gk + "_padding_mask"] = torch.tensor([True])
        policy.reset()
        times = []
        for _ in range(4):
            policy.reset()
            t1 = time.time()
            with torch.inference_mode():
                act = post(policy.select_action(pre(dict(batch))))
            if dev == "cuda":
                torch.cuda.synchronize()
            times.append(round((time.time() - t1) * 1000, 1))
        res["action_shape"] = list(act.shape)
        res["action"] = [round(float(x), 4) for x in act.flatten()[:8]]
        res["first_chunk_ms"] = times
        res["ok"] = True
    except Exception as e:
        res["ok"] = False
        res["error"] = f"{type(e).__name__}: {str(e)[:600]}"
        res["traceback_tail"] = traceback.format_exc().splitlines()[-14:]
    print(json.dumps(res, indent=1))
    return res


@app.function(volumes={"/vol": VOL}, gpu="A10G", cpu=4, timeout=900)
def offline_load_gpu(package: str):
    return _offline_load(package)


@app.function(volumes={"/vol": VOL}, cpu=8, memory=16384, timeout=900, block_network=True)
def offline_load_blocked(package: str):
    return _offline_load(package)


@app.local_entrypoint()
def main(package: str, mode: str = "gpu", gpu: str = "A10G"):
    fn = offline_load_gpu.with_options(gpu=gpu) if mode == "gpu" else offline_load_blocked
    r = fn.remote(package)
    out = Path(__file__).parent / "outputs" / f"offline_{package}_{mode}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(r, indent=1))
