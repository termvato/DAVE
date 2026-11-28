"""Training pipeline on Modal: download -> data check + preflight -> loader benchmark -> train -> package.

Rehearsal 27 Nov 2026 on a public dataset; at the event only DATASET (repo id) and GOAL_SOURCE change.
All state lives on the Modal Volume `rc-rehearsal`: /vol/data/<name> (dataset), /vol/runs/<run> (checkpoints, logs),
/vol/package/<name> (folder laid out as the public HF repo would be).

Commands (run from the project folder; prefix every one with `env -u PYTHONPATH .venv/bin/`):
  modal run modal_train.py::download --repo frazier-z/ur12e_combined --name ur12e
  modal run modal_train.py::check --name ur12e                         # data_check.py + preflight.py stats, CPU
  modal run modal_train.py::loader_bench --name ur12e --workers 4,8,16  # samples/s of the dataloader alone, CPU
  modal run modal_train.py::train --name ur12e --run smolvla_r1 --policy smolvla --steps 1500 --batch 64 \
      --workers 16 --gpu H100
  modal run modal_train.py::train --name ur12e --run act_r1 --policy act --steps 2000 --batch 32 --workers 8 --gpu A10G
  modal run modal_train.py::package --run smolvla_r1 --out smolvla_r1
  modal run modal_offline_check.py --package smolvla_r1
  modal run modal_train.py::cleanup                                     # deletes runs/ and package/ (weights)
"""
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import modal

HERE = Path(__file__).parent
LEROBOT = Path.home() / "VatoLabs" / "lerobot"
VOL = modal.Volume.from_name("rc-rehearsal", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "ffmpeg")
    .add_local_dir(LEROBOT, "/lerobot", copy=True, ignore=[".git", "**/__pycache__", "media", "docs", "tests"])
    .run_commands("cd /lerobot && pip install -e '.[dataset,training,smolvla]'")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "0", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_file(HERE / "training_patches.py", "/rc/training_patches.py")
    .add_local_file(HERE / "preflight.py", "/rc/preflight.py")
    .add_local_file(HERE / "data_check.py", "/rc/data_check.py")
)
app = modal.App("rc-rehearsal-train", image=image)

# Event-day knobs ------------------------------------------------------------------------------------------------
GOAL_SOURCE = "observation.images.top"  # camera the goal image is taken from (ask organisers which view it is)
SMOLVLA_BASE = "lerobot/smolvla_base"
BACKBONE = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"


def _run(cmd, log_path=None, env=None):
    """Run a command, stream its output, keep the full log; return (returncode, lines)."""
    print("::", " ".join(cmd), flush=True)
    lines = []
    f = open(log_path, "w") if log_path else None
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         env={**os.environ, **(env or {})})
    for line in p.stdout:
        lines.append(line.rstrip())
        if f:
            f.write(line)
        if "step:" in line or not any(s in line for s in ("Warning", "warnings.warn", "Training:")):
            print(line, end="", flush=True)
    p.wait()
    if f:
        f.close()
    return p.returncode, lines


@app.function(volumes={"/vol": VOL}, cpu=4, timeout=1800)
def download(repo: str, name: str):
    from huggingface_hub import snapshot_download

    t = time.time()
    dst = f"/vol/data/{name}"
    snapshot_download(repo, repo_type="dataset", local_dir=dst)
    VOL.commit()
    size = sum(f.stat().st_size for f in Path(dst).rglob("*") if f.is_file())
    out = {"repo": repo, "name": name, "seconds": round(time.time() - t, 1), "GB": round(size / 1e9, 2)}
    print(out)
    return out


@app.function(volumes={"/vol": VOL}, cpu=4, timeout=900)
def check(name: str, repo_id: str = "local/dataset"):
    root = f"/vol/data/{name}"
    rc1, l1 = _run([sys.executable, "/rc/data_check.py", root, "--repo-id", repo_id])
    rc2, l2 = _run([sys.executable, "/rc/preflight.py", "--dataset", repo_id, "--dataset-root", root,
                    "--pretrained", SMOLVLA_BASE, "--norm", "MEAN_STD", "--n-action-steps", "10"])
    return {"data_check_rc": rc1, "preflight_rc": rc2}


@app.function(volumes={"/vol": VOL}, cpu=16, memory=32768, timeout=1800)
def loader_bench(name: str, workers: str = "4,8,16", batch: int = 64, n_batches: int = 20, local_copy: bool = True,
                 goal: bool = True):
    """Samples/s of the training DataLoader alone (SmolVLA deltas: 1 obs frame, 50 actions; 3 cams + goal)."""
    import shutil

    import torch

    sys.path.insert(0, "/rc")
    import training_patches as tp
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    root = f"/vol/data/{name}"
    if local_copy:
        t = time.time()
        shutil.copytree(root, "/tmp/data", dirs_exist_ok=True)
        print(f"copied dataset to local disk in {time.time() - t:.1f} s")
        root = "/tmp/data"
    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata

    fps = LeRobotDatasetMetadata("local/dataset", root=root).fps
    ds = LeRobotDataset("local/dataset", root=root, delta_timestamps={"action": [i / fps for i in range(50)]})
    if goal:
        ds = tp.add_goal_image(ds, GOAL_SOURCE)
    res = {"local_copy": local_copy, "goal": goal, "batch": batch, "cpus": os.cpu_count()}
    for w in [int(x) for x in workers.split(",")]:
        dl = torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=True, num_workers=w, prefetch_factor=4,
                                         persistent_workers=False, drop_last=True)
        it = iter(dl)
        next(it)  # worker start-up
        t = time.time()
        for _ in range(n_batches):
            next(it)
        dt = time.time() - t
        res[f"workers_{w}"] = {"samples_per_s": round(n_batches * batch / dt, 1), "s_per_batch": round(dt / n_batches, 3)}
        print(w, res[f"workers_{w}"], flush=True)
        del it, dl
    return res


def _gpu_sampler(stop, out):
    peak, utils = 0, []
    while not stop.is_set():
        try:
            r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True).stdout.strip().split(",")
            peak = max(peak, int(r[0]))
            utils.append(int(r[1]))
        except Exception:
            pass
        stop.wait(5)
    out["gpu_mem_peak_MiB"] = peak
    out["gpu_util_mean_pct"] = round(sum(utils) / max(1, len(utils)), 1)


def _train_impl(name, run, policy, steps, batch, workers, extra, local_copy):
    import shutil

    t0 = time.time()
    root = f"/vol/data/{name}"
    if local_copy:
        shutil.copytree(root, "/tmp/data", dirs_exist_ok=True)
        root = "/tmp/data"
    copy_s = time.time() - t0
    out_dir = f"/vol/runs/{run}"
    if Path(out_dir).exists():  # lerobot-train refuses an existing output dir (cost one H100 cold start, 27 Nov)
        out_dir += "_" + time.strftime("%H%M%S")
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                         text=True).stdout.strip()
    common = [f"--dataset.repo_id=local/{name}", f"--dataset.root={root}", f"--steps={steps}",
              f"--batch_size={batch}", f"--num_workers={workers}", f"--output_dir={out_dir}", f"--job_name={run}",
              "--log_freq=50", f"--save_freq={steps}", "--wandb.enable=false", "--policy.push_to_hub=false",
              "--seed=1000"]
    if policy == "smolvla":
        warm = max(50, steps // 20)
        cmd = [sys.executable, "/rc/training_patches.py", f"--rc.goal_source={GOAL_SOURCE}", "--rc.goal_drop_mode=mask",
               f"--policy.path={SMOLVLA_BASE}", "--policy.n_action_steps=10",
               f"--policy.scheduler_decay_steps={steps}", f"--policy.scheduler_warmup_steps={warm}"] + common
    elif policy == "act":
        cmd = [sys.executable, "/rc/training_patches.py", f"--rc.goal_source={GOAL_SOURCE}", "--rc.goal_drop_mode=zero",
               "--policy.type=act", "--policy.n_action_steps=10", "--policy.chunk_size=50"] + common
    else:
        raise ValueError(policy)
    cmd += [x for x in (extra or "").split() if x]
    stop, gstats = threading.Event(), {}
    th = threading.Thread(target=_gpu_sampler, args=(stop, gstats), daemon=True)
    th.start()
    Path(out_dir).parent.mkdir(parents=True, exist_ok=True)
    t1 = time.time()
    rc, lines = _run(cmd, log_path=f"/tmp/{run}.log")
    stop.set()
    th.join()
    wall = time.time() - t1
    rows = []
    for ln in lines:
        m = re.search(r"step:(\S+) smpl:\S+ ep:\S+ epch:\S+ loss:(\S+) .*data_s:(\S+) prep_s:(\S+) updt_s:(\S+) "
                      r"step_s:(\S+) smp/s:(\S+)", ln)
        if m:
            rows.append(dict(zip(["step", "loss", "data_s", "prep_s", "updt_s", "step_s", "smp_s"], m.groups())))
    first_step_t = next((i for i, ln in enumerate(lines) if "step:" in ln and "loss:" in ln), None)
    summary = {"run": run, "policy": policy, "gpu": gpu, "steps": steps, "batch": batch, "workers": workers,
               "rc": rc, "wall_s": round(wall, 1), "copy_s": round(copy_s, 1), "log_rows": rows[-40:], **gstats,
               "patch_log": [ln for ln in lines if "[rc]" in ln][:6]}
    if rows:
        tail = rows[len(rows) // 2:]  # steady state: second half
        f = lambda k: round(sum(float(r[k]) for r in tail) / len(tail), 4)
        summary.update({"steady_step_s": f("step_s"), "steady_data_s": f("data_s"), "steady_updt_s": f("updt_s"),
                        "steady_smp_s": f("smp_s"), "loss_first": rows[0]["loss"], "loss_last": rows[-1]["loss"]})
    if rc != 0:
        summary["tail"] = lines[-40:]
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    shutil.copy(f"/tmp/{run}.log", f"{out_dir}/train.log")
    Path(f"{out_dir}/summary.json").write_text(json.dumps(summary, indent=1))
    VOL.commit()
    print(json.dumps({k: v for k, v in summary.items() if k != "log_rows"}, indent=1))
    return summary


@app.function(volumes={"/vol": VOL}, gpu="H100!", cpu=16, memory=65536, timeout=3600)
def train_h100(name, run, policy, steps, batch, workers, extra="", local_copy=True):
    return _train_impl(name, run, policy, steps, batch, workers, extra, local_copy)


@app.function(volumes={"/vol": VOL}, gpu="A10G", cpu=8, memory=32768, timeout=3600)
def train_a10g(name, run, policy, steps, batch, workers, extra="", local_copy=True):
    return _train_impl(name, run, policy, steps, batch, workers, extra, local_copy)


@app.function(volumes={"/vol": VOL}, gpu="L4", cpu=8, memory=32768, timeout=3600)
def train_l4(name, run, policy, steps, batch, workers, extra="", local_copy=True):
    return _train_impl(name, run, policy, steps, batch, workers, extra, local_copy)


@app.local_entrypoint()
def train(name: str, run: str, policy: str = "smolvla", steps: int = 1500, batch: int = 64, workers: int = 16,
          gpu: str = "H100", extra: str = "", local_copy: bool = True):
    fn = {"H100": train_h100, "A10G": train_a10g, "L4": train_l4}[gpu]
    s = fn.remote(name, run, policy, steps, batch, workers, extra, local_copy)
    Path(HERE / "outputs").mkdir(exist_ok=True)
    (HERE / "outputs" / f"{run}_summary.json").write_text(json.dumps(s, indent=1))


@app.function(volumes={"/vol": VOL}, cpu=2, timeout=900)
def package(run: str, out: str, step: str = "last"):
    """Lay out the folder exactly as the public HF repo would hold it, plus an untouched copy for the A/B test.

    <out>/        model files at the root + smolvlm2/ (backbone config, processor, tokenizer; no weights)
                  config.json patched: vlm_model_name -> /weights/smolvlm2, load_vlm_weights -> false
    <out>_asis/   the checkpoint's pretrained_model folder unchanged (expected to need the network)
    """
    import shutil

    from huggingface_hub import snapshot_download

    src = Path(f"/vol/runs/{run}/checkpoints/{step}/pretrained_model")
    dst, asis = Path(f"/vol/package/{out}"), Path(f"/vol/package/{out}_asis")
    for d in (dst, asis):
        if d.exists():
            shutil.rmtree(d)
    shutil.copytree(src, asis)
    shutil.copytree(src, dst)
    (dst / "train_config.json").unlink(missing_ok=True)  # holds local paths; not needed to load
    cfg = json.loads((dst / "config.json").read_text())
    notes = {}
    if cfg.get("type") == "smolvla":
        snapshot_download(BACKBONE, local_dir=str(dst / "smolvlm2"),
                          allow_patterns=["*.json", "*.txt", "*.jinja"], ignore_patterns=["onnx/*"])
        notes["vlm_model_name"] = (cfg["vlm_model_name"], "/weights/smolvlm2")
        notes["load_vlm_weights"] = (cfg.get("load_vlm_weights"), False)
        cfg["vlm_model_name"], cfg["load_vlm_weights"] = "/weights/smolvlm2", False
    if cfg.get("type") == "act" and cfg.get("pretrained_backbone_weights"):
        notes["pretrained_backbone_weights"] = (cfg["pretrained_backbone_weights"], None)
        cfg["pretrained_backbone_weights"] = None  # torchvision would download ImageNet weights at init
    (dst / "config.json").write_text(json.dumps(cfg, indent=4))
    listing = {str(p.relative_to(dst)): p.stat().st_size for p in sorted(dst.rglob("*")) if p.is_file()}
    shutil.rmtree(dst / "smolvlm2" / ".cache", ignore_errors=True)
    listing = {k: v for k, v in listing.items() if not k.startswith("smolvlm2/.cache")}
    VOL.commit()
    res = {"package": str(dst), "config_changes": notes, "files": listing,
           "total_MB": round(sum(listing.values()) / 1e6, 1)}
    print(json.dumps(res, indent=1))
    return res


@app.function(volumes={"/vol": VOL}, cpu=1, timeout=600)
def ls(path: str = "/vol"):
    out = subprocess.run(["du", "-ah", "--max-depth=3", path], capture_output=True, text=True).stdout
    print(out)
    return out


@app.function(volumes={"/vol": VOL}, cpu=1, timeout=600)
def cleanup(data_too: bool = False):
    import shutil

    gone = []
    for d in ["/vol/runs", "/vol/package"] + (["/vol/data"] if data_too else []):
        if Path(d).exists():
            shutil.rmtree(d)
            gone.append(d)
    VOL.commit()
    print("deleted", gone)
    return gone
