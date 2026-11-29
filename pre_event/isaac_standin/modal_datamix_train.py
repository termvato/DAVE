"""Data-mix rehearsal, stage 3: train one ACT per arm on Modal, all arms in parallel (A10G, fp32).

Same dataset, same config, same number of gradient steps for every arm; arms differ only in `--dataset.episodes`.
Volume `rc-datamix` holds the dataset and the runs; delete it when done (`modal volume delete rc-datamix`).

  env -u PYTHONPATH .venv/bin/modal volume create rc-datamix
  env -u PYTHONPATH .venv/bin/modal volume put rc-datamix data/datamix/agg /data/agg
  env -u PYTHONPATH .venv/bin/modal run isaac_standin/modal_datamix_train.py --arms A1,A2,A3,A4,A5 --steps 20000
  # second seed for chosen arms:   ... --arms A1,A2 --seed 2
  # checkpoints come back to data/datamix/ckpt/<arm>_s<seed>/<step>/ (pretrained_model only)
"""
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LEROBOT = Path.home() / "VatoLabs" / "lerobot"
VOL = modal.Volume.from_name("rc-datamix", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "ffmpeg")
    .add_local_dir(LEROBOT, "/lerobot", copy=True, ignore=[".git", "**/__pycache__", "media", "docs", "tests"])
    .run_commands("cd /lerobot && pip install -e '.[dataset,training,smolvla]'")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "0", "TOKENIZERS_PARALLELISM": "false"})
)
app = modal.App("rc-datamix-train", image=image)


@app.function(volumes={"/vol": VOL}, gpu="A10G", cpu=8, memory=32768, timeout=3 * 3600)
def train_arm(arm: str, episodes: list, steps: int, batch: int, seed: int, workers: int = 8, keep: str = "",
              data: str = "agg", tag: str = ""):
    """keep: comma-separated steps whose weights are kept (learning curve); checkpoints are saved every 1000 steps
    and the others are deleted as training goes (container disk)."""
    import shutil
    import threading

    t0 = time.time()
    shutil.copytree(f"/vol/data/{data}", "/tmp/agg")
    copy_s = time.time() - t0
    run = f"{arm}{tag}_s{seed}"
    out_dir = f"/tmp/runs/{run}"
    cmd = ["lerobot-train", "--policy.type=act", "--dataset.repo_id=local/datamix", "--dataset.root=/tmp/agg",
           f"--dataset.episodes=[{','.join(str(e) for e in episodes)}]",
           "--policy.chunk_size=50", "--policy.n_action_steps=10", f"--batch_size={batch}", f"--steps={steps}",
           f"--num_workers={workers}", "--policy.push_to_hub=false", "--wandb.enable=false",
           f"--output_dir={out_dir}", f"--job_name={run}", "--save_freq=1000", "--log_freq=100",
           f"--seed={seed}"]
    keep_set = {int(x) for x in keep.split(",") if x} | {steps}
    stop = threading.Event()

    def pruner():  # drop checkpoints we do not keep, except the newest (LeRobot's `last` link points to it)
        while not stop.wait(20):
            cks = sorted(Path(out_dir, "checkpoints").glob("0*"))
            for ck in cks[:-1]:
                if int(ck.name) not in keep_set:
                    shutil.rmtree(ck, ignore_errors=True)
                elif (ck / "training_state").exists():
                    shutil.rmtree(ck / "training_state", ignore_errors=True)

    th = threading.Thread(target=pruner, daemon=True)
    th.start()
    t1 = time.time()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    rows, tail, elapsed = [], [], {}
    for line in p.stdout:
        if "step:" in line and "loss:" in line:
            m = re.search(r"step:(\S+) .*loss:(\S+) .*step_s:(\S+) smp/s:(\S+)", line)
            if m:
                rows.append(m.groups())
                st = m.group(1)
                st = int(float(st[:-1]) * 1000) if st.endswith("K") else int(st)
                elapsed[st] = round(time.time() - t1, 1)  # wall seconds since the trainer started, at this step
                print(arm, line.strip()[-160:], flush=True)
        tail = (tail + [line.rstrip()])[-30:]
    p.wait()
    stop.set()
    wall = time.time() - t1
    res = dict(arm=arm + tag, seed=seed, data=data, rc=p.returncode, steps=steps, batch=batch, n_episodes=len(episodes),
               copy_s=round(copy_s, 1), train_wall_s=round(wall, 1), gpu="A10G", elapsed_at_step=elapsed,
               kept=sorted(keep_set), log=rows[-12:])
    if p.returncode != 0:
        res["tail"] = tail
    # keep only the inference weights (pretrained_model) of each checkpoint on the volume
    dst = Path(f"/vol/runs/{run}")
    for ck in sorted(Path(out_dir, "checkpoints").glob("0*")):
        if int(ck.name) not in keep_set:
            continue
        shutil.copytree(ck / "pretrained_model", dst / ck.name, dirs_exist_ok=True)
    (dst / "summary.json").write_text(json.dumps(res, indent=1))
    VOL.commit()
    print(json.dumps({k: v for k, v in res.items() if k != "log"}), flush=True)
    return res


@app.local_entrypoint()
def main(arms: str = "A1,A2,A3,A4,A5", steps: int = 20000, batch: int = 16, seed: int = 1,
         arms_file: str = "data/datamix/arms.json", keep: str = "1000,2000,5000,10000,20000", data: str = "agg",
         tag: str = ""):
    spec = json.load(open(ROOT / arms_file))["arms"]
    names = arms.split(",")
    t = time.time()
    calls = {a: train_arm.spawn(a, spec[a]["episodes"], steps, batch, seed, 8, keep, data, tag) for a in names}
    results = {a: c.get() for a, c in calls.items()}
    wall = time.time() - t
    outd = ROOT / "data" / "datamix" / "ckpt"
    outd.mkdir(parents=True, exist_ok=True)
    for a, r in results.items():
        print(a, {k: v for k, v in r.items() if k != "log"})
        run = f"{a}{tag}_s{seed}"
        subprocess.run([sys.executable, "-m", "modal", "volume", "get", "--force", "rc-datamix", f"/runs/{run}",
                        str(outd)], check=False)
    summ = ROOT / "data" / "datamix" / "logs" / f"modal_train{tag}_s{seed}_{int(t)}.json"
    summ.write_text(json.dumps(dict(wall_s=round(wall, 1), results=results), indent=1))
    print(f"all arms done in {wall:.0f}s; summary {summ}")
