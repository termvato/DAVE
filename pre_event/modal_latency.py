"""Inference latency of public base models on a Modal H100 with 4 images (wrist, left, right, goal).

Rehearsal only: public base weights, no training, nothing kept. Dummy inputs (random images, fixed token ids).
Run: env -u PYTHONPATH .venv/bin/modal run modal_latency.py
"""
from pathlib import Path

import modal

LEROBOT = Path.home() / "VatoLabs" / "lerobot"
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "ffmpeg")
    .add_local_dir(LEROBOT, "/lerobot", copy=True, ignore=[".git", "**/__pycache__", "media", "docs", "tests"])
    .run_commands("cd /lerobot && pip install -e '.[smolvla,pi]'")
)
app = modal.App("rc-hack-latency", image=image)


def _time(policy, batch, n_warm=3, n=15):
    import time

    import torch

    for _ in range(n_warm):
        policy.reset()
        policy.predict_action_chunk(batch)
    torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        policy.reset()
        t0 = time.perf_counter()
        policy.predict_action_chunk(batch)
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000)
    ts.sort()
    return {"median_ms": round(ts[len(ts) // 2], 1), "min_ms": round(ts[0], 1), "max_ms": round(ts[-1], 1)}


def _features(cfg, h, w, cams):
    from lerobot.configs.types import FeatureType, PolicyFeature

    cfg.input_features = {f"observation.images.{c}": PolicyFeature(type=FeatureType.VISUAL, shape=(3, h, w)) for c in cams}
    cfg.input_features["observation.state"] = PolicyFeature(type=FeatureType.STATE, shape=(7,))
    cfg.output_features = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(7,))}


def _batch(cams, h, w, n_tok, dev):
    import torch

    b = {f"observation.images.{c}": torch.rand(1, 3, h, w, device=dev) for c in cams}
    b["observation.state"] = torch.zeros(1, 7, device=dev)
    b["observation.language.tokens"] = torch.randint(10, 1000, (1, n_tok), device=dev)
    b["observation.language.attention_mask"] = torch.ones(1, n_tok, dtype=torch.bool, device=dev)
    return b


@app.function(gpu="H100", timeout=1800)
def bench(which: str):
    import subprocess

    import torch

    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    cams = ["wrist", "left", "right", "goal"]
    h, w = 480, 640
    out = {"gpu": gpu, "model": which}
    if which == "smolvla":
        from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        cfg = SmolVLAConfig.from_pretrained("lerobot/smolvla_base")
        _features(cfg, h, w, cams)
        pol = SmolVLAPolicy.from_pretrained("lerobot/smolvla_base", config=cfg).to("cuda").eval()
        n_tok = cfg.tokenizer_max_length
        for steps in (10, 5):
            pol.config.num_steps = steps
            if hasattr(pol.model, "config"):
                pol.model.config.num_steps = steps
            for ncam in (3, 4):
                out[f"fp32_steps{steps}_cams{ncam}"] = _time(pol, _batch(cams[:ncam], h, w, n_tok, "cuda"))
    else:
        from lerobot.policies.pi05.configuration_pi05 import PI05Config
        from lerobot.policies.pi05.modeling_pi05 import PI05Policy

        cfg = PI05Config.from_pretrained("lerobot/pi05_base")
        _features(cfg, h, w, cams)
        cfg.dtype = "bfloat16" if isinstance(cfg.dtype, str) else torch.bfloat16
        pol = PI05Policy.from_pretrained("lerobot/pi05_base", config=cfg).to("cuda").eval()
        n_tok = cfg.tokenizer_max_length
        for steps in (10, 5):
            pol.config.num_inference_steps = steps
            for ncam in (3, 4):
                out[f"bf16_steps{steps}_cams{ncam}"] = _time(pol, _batch(cams[:ncam], h, w, n_tok, "cuda"))
    out["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    return out


@app.local_entrypoint()
def main():
    for r in bench.map(["smolvla", "pi05"], return_exceptions=True):
        print(r)
