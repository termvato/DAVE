"""pi0.5 full fine-tune SPEED benchmark on one H100 (rehearsal, 27 Nov 2026). No checkpoint is saved; nothing pushed.

Recipe from research_raw_20261127/02: fp32 master weights + bf16 autocast, full fine-tune, batch 32. Runs a few
hundred steps on the public UR12e dataset (3 cameras 480x640) and reports s/step, samples/s, peak GPU memory, for
gradient checkpointing on and off. The gated PaliGemma tokenizer is baked in from data/paligemma_tok (no HF token
goes to Modal).

  env -u PYTHONPATH .venv/bin/modal run modal_pi05_bench.py --steps 300
"""
import json
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import modal

HERE = Path(__file__).parent
LEROBOT = Path.home() / "VatoLabs" / "lerobot"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "ffmpeg")
    .add_local_dir(LEROBOT, "/lerobot", copy=True, ignore=[".git", "**/__pycache__", "media", "docs", "tests"])
    .run_commands("cd /lerobot && pip install -e '.[dataset,training,pi]'")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "0", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir(HERE / "data" / "paligemma_tok", "/paligemma_tok", copy=True, ignore=[".cache"])
)
app = modal.App("rc-pi05-bench", image=image)
DATASET = "frazier-z/ur12e_combined"


def _sampler(stop, out):
    mem, util = [], []
    while not stop.is_set():
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True).stdout.strip().split(",")
        try:
            mem.append(int(r[0])); util.append(int(r[1]))
        except (ValueError, IndexError):
            pass
        time.sleep(2)
    out["peak_mem_mib"] = max(mem or [0])
    busy = [u for u in util if u > 0]
    out["gpu_util_mean_pct"] = round(sum(busy) / max(1, len(busy)), 1)


@app.function(gpu="H100!", cpu=16, memory=98304, timeout=3600)
def bench(steps: int, batch: int, grad_ckpt: bool) -> dict:
    from huggingface_hub import snapshot_download

    t0 = time.time()
    # The dataset has no version tag, so lerobot refuses repo_id-only loading: download it, pass the folder.
    root = snapshot_download(DATASET, repo_type="dataset", local_dir="/tmp/data")
    # pi05_base's saved preprocessor names the gated tokenizer repo, and lerobot-train uses that saved name, not
    # --policy.text_tokenizer_name. Point it at the baked-in copy and train from the local folder.
    base = snapshot_download("lerobot/pi05_base", local_dir="/tmp/pi05_base")
    pp = Path(base) / "policy_preprocessor.json"
    cfg = json.loads(pp.read_text())
    for s in cfg["steps"]:
        if s["registry_name"] == "tokenizer_processor":
            s["config"]["tokenizer_name"] = "/paligemma_tok"
    pp.write_text(json.dumps(cfg, indent=2))
    dl_s = round(time.time() - t0, 1)
    cmd = [sys.executable, "-m", "lerobot.scripts.lerobot_train",
           "--dataset.repo_id=local/ur12e", f"--dataset.root={root}", "--policy.type=pi05", "--policy.pretrained_path=/tmp/pi05_base",
           "--policy.dtype=float32", "--accelerator.mixed_precision=bf16", "--policy.optimizer_fused=true",
           f"--policy.gradient_checkpointing={str(grad_ckpt).lower()}", "--policy.compile_model=false",
           "--policy.text_tokenizer_name=/paligemma_tok", "--policy.n_action_steps=10", "--policy.chunk_size=50",
           "--policy.optimizer_lr=2.5e-5", f"--batch_size={batch}", f"--steps={steps}", "--num_workers=12",
           "--log_freq=20", "--save_checkpoint=false", "--policy.push_to_hub=false", "--wandb.enable=false",
           f"--output_dir=/tmp/out_{int(grad_ckpt)}", "--seed=1000"]
    stop, g = threading.Event(), {}
    th = threading.Thread(target=_sampler, args=(stop, g), daemon=True)
    th.start()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    lines = []
    for ln in p.stdout:
        lines.append(ln.rstrip())
        if "step:" in ln or "Error" in ln:
            print(ln, end="", flush=True)
    p.wait()
    stop.set(); th.join()
    rows = []
    for ln in lines:
        m = re.search(r"step:(\S+) .*loss:(\S+) .*data_s:(\S+) .*updt_s:(\S+) .*step_s:(\S+) smp/s:(\S+)", ln)
        if m:
            rows.append(dict(zip(["step", "loss", "data_s", "updt_s", "step_s", "smp_s"], m.groups())))
    out = {"grad_ckpt": grad_ckpt, "batch": batch, "steps": steps, "rc": p.returncode,
           "container_s": round(time.time() - t0, 1), "download_s": dl_s, **g, "rows": rows}
    if rows:
        tail = rows[len(rows) // 2:]
        f = lambda k: round(sum(float(r[k]) for r in tail) / len(tail), 4)
        out.update({"steady_step_s": f("step_s"), "steady_updt_s": f("updt_s"), "steady_data_s": f("data_s"),
                    "steady_smp_s": f("smp_s"), "loss_first": rows[0]["loss"], "loss_last": rows[-1]["loss"]})
    if p.returncode != 0 or not rows:
        out["tail"] = lines[-60:]
    return out


@app.local_entrypoint()
def main(steps: int = 300, batch: int = 32):
    res = list(bench.starmap([(steps, batch, True), (steps, batch, False)], return_exceptions=True))
    Path(HERE / "outputs").mkdir(exist_ok=True)
    (HERE / "outputs" / f"pi05_bench_{time.strftime('%H%M%S')}.json").write_text(json.dumps(res, indent=1, default=str))
    for r in res:
        if isinstance(r, Exception):
            print("FAILED", repr(r)[:400]); continue
        print(json.dumps({k: v for k, v in r.items() if k not in ("rows", "tail")}))
        if "tail" in r:
            print("\n".join(r["tail"][-25:]))
