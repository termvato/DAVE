"""Track A on Modal: get the organisers' dataset onto the shared volume, train, package, check in the judged image.

Training reuses pre_event/modal_train.py (LeRobot 0.6.2 + training_patches.py: input features reset from the dataset,
so all 3 cameras at native size are used; idle-frame trimming). The judged image runs LeRobot 0.7.0, so every package
is load-checked inside the judged image itself (ghcr.io/lucasucal/rc-policy, v13 amd64 digest) before submission.

Run from the repo root, prefix `env -u PYTHONPATH .venv/bin/`:
  modal run tracks/A_model/modal_a.py::download                       # LeRobot part of w3joe/reality-check-dataset@v3.0
  modal run pre_event/modal_train.py::train --name rcreal --run smolvla_real_r1 --policy smolvla --steps 4000 \
      --batch 64 --workers 16 --gpu H100 --extra "--rc.goal_source=none"
  modal run tracks/A_model/modal_a.py::fetch --run smolvla_real_r1 --dst data/runs/smolvla_real_r1
"""
import subprocess
import time
from pathlib import Path

import modal

VOL = modal.Volume.from_name("rc-rehearsal", create_if_missing=True)
JUDGED = "ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4"
DATASET, REV = "w3joe/reality-check-dataset", "v3.0"

small = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub")
app = modal.App("rc-track-a")


@app.function(image=small, volumes={"/vol": VOL}, cpu=4, timeout=1800)
def download(name: str = "rcreal"):
    from huggingface_hub import snapshot_download

    t = time.time()
    dst = f"/vol/data/{name}"
    snapshot_download(DATASET, repo_type="dataset", revision=REV, local_dir=dst, max_workers=8,
                      allow_patterns=["meta/*", "meta/**", "data/**", "videos/**", "README.md"])
    VOL.commit()
    size = sum(f.stat().st_size for f in Path(dst).rglob("*") if f.is_file())
    out = {"dst": dst, "seconds": round(time.time() - t, 1), "GB": round(size / 1e9, 2)}
    print(out)
    return out


HERE = Path(__file__).parent
STARTER = HERE.parent.parent / "reality-check-contestant-pack" / "reality-check-practice" / "starter"
judged = (
    modal.Image.from_registry(JUDGED).entrypoint([])
    .add_local_dir(STARTER / "scripts", "/repo/scripts", copy=True)
    .add_local_dir(STARTER / "rc_sdk", "/repo/rc_sdk", copy=True)
    .add_local_file(HERE / "manifest.json", "/repo/manifest.json", copy=True)
    .add_local_dir(HERE / "policy", "/repo/policy", copy=True, ignore=["**/__pycache__"])
)
SIMVOL = modal.Volume.from_name("rc-sim-data", create_if_missing=True)  # Track B's datasets
PALI_TOK = HERE.parent.parent / "pre_event" / "data" / "paligemma_tok"
judged_train = (
    modal.Image.from_registry(JUDGED).entrypoint([])
    .env({"HF_HUB_OFFLINE": "0", "TRANSFORMERS_OFFLINE": "0", "HF_DATASETS_OFFLINE": "0",
          "TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir(HERE / "train07", "/a/train07", copy=True, ignore=["**/__pycache__"])
    .add_local_dir(PALI_TOK, "/paligemma_tok", copy=True, ignore=[".cache"])
)
BASES = {"smolvla": "lerobot/smolvla_base", "pi05": "lerobot/pi05_base"}
DROP = "action.target,action.delta,observation.task_id"


def _train07_impl(data: str, run: str, policy: str, steps: int, batch: int, workers: int, extra: str,
                  p_goal: float, p_text: float, aug: bool):
    """lerobot-train 0.7.0 inside the judged image. data: a dataset folder under /vol or /simvol."""
    import json
    import os
    import re
    import shutil
    import sys

    from huggingface_hub import snapshot_download

    t0 = time.time()
    root = "/tmp/data"
    shutil.copytree(data, root, dirs_exist_ok=True, ignore=shutil.ignore_patterns("tmp*"))
    base = snapshot_download(BASES[policy], local_dir=f"/tmp/{policy}_base")
    if policy == "pi05":  # saved preprocessor names the gated tokenizer repo: use the baked-in copy
        pp = Path(base) / "policy_preprocessor.json"
        cfg = json.loads(pp.read_text())
        for s in cfg["steps"]:
            if s.get("registry_name") == "tokenizer_processor":
                s["config"]["tokenizer_name"] = "/paligemma_tok"
        pp.write_text(json.dumps(cfg, indent=2))
    prep_s = time.time() - t0
    out = f"/vol/runs/{run}"
    if Path(out).exists():
        out += "_" + time.strftime("%H%M%S")
    cmd = [sys.executable, "/a/train07/train07.py", f"--dave.p_goal={p_goal}", f"--dave.p_text={p_text}",
           f"--dave.aug={str(aug).lower()}", f"--dave.drop_features={DROP}",
           f"--dataset.repo_id=local/{Path(data).name}", f"--dataset.root={root}",
           f"--policy.type={policy}", f"--policy.pretrained_path={base}", "--policy.push_to_hub=false",
           "--policy.n_action_steps=10", f"--steps={steps}", f"--batch_size={batch}", f"--num_workers={workers}",
           f"--output_dir={out}", f"--job_name={run}", "--log_freq=50", f"--save_freq={max(500, steps // 4)}",
           "--seed=1000"]
    if policy == "pi05":
        cmd += ["--policy.dtype=float32", "--accelerator.mixed_precision=bf16", "--policy.gradient_checkpointing=true",
                "--policy.compile_model=false", "--policy.text_tokenizer_name=/paligemma_tok"]
    cmd += [x for x in extra.split() if x]
    print("::", " ".join(cmd), flush=True)
    t1 = time.time()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    lines = []
    for ln in p.stdout:
        lines.append(ln.rstrip())
        if "step:" in ln or "[dave]" in ln or "Error" in ln or "Traceback" in ln or "features" in ln:
            print(ln, end="", flush=True)
    p.wait()
    rows = [m.groups() for ln in lines
            if (m := re.search(r"step:(\S+) .*loss:(\S+) .*step_s:(\S+)", ln))]
    summ = {"run": run, "out": out, "rc": p.returncode, "data": data, "policy": policy, "steps": steps,
            "batch": batch, "prep_s": round(prep_s, 1), "train_wall_s": round(time.time() - t1, 1),
            "loss_first": rows[0][1] if rows else None, "loss_last": rows[-1][1] if rows else None,
            "step_s_last": rows[-1][2] if rows else None}
    if p.returncode != 0:
        summ["tail"] = lines[-40:]
    Path(out).mkdir(parents=True, exist_ok=True)
    Path(f"{out}/train.log").write_text("\n".join(lines))
    Path(f"{out}/summary.json").write_text(json.dumps(summ, indent=1))
    VOL.commit()
    print(json.dumps(summ, indent=1))
    return summ


@app.function(image=judged_train, volumes={"/vol": VOL, "/simvol": SIMVOL}, gpu="H100!", cpu=16, memory=98304,
              timeout=6 * 3600)
def train07_h100(data: str, run: str, policy: str = "smolvla", steps: int = 200, batch: int = 64, workers: int = 12,
                 extra: str = "", p_goal: float = 0.2, p_text: float = 0.15, aug: bool = True):
    return _train07_impl(data, run, policy, steps, batch, workers, extra, p_goal, p_text, aug)


@app.local_entrypoint()
def train07(data: str, run: str, policy: str = "smolvla", steps: int = 200, batch: int = 64, workers: int = 12,
            extra: str = "", p_goal: float = 0.2, p_text: float = 0.15, aug: bool = True):
    import json

    r = train07_h100.remote(data, run, policy, steps, batch, workers, extra, p_goal, p_text, aug)
    (HERE / "outputs").mkdir(exist_ok=True)
    (HERE / "outputs" / f"{run}_summary.json").write_text(json.dumps(r, indent=1))


@app.function(image=judged_train, volumes={"/vol": VOL}, cpu=4, timeout=1800)
def package07(run: str, out: str, step: str = "last", task_text: str = "instruction", n_exec: int = 16,
              grip_in_scale: float = 1.0, grip_thresh: float = 0.5):
    """Checkpoint -> /vol/package/<out>, laid out as the public HF repo: model at the root, backbone config/tokenizer
    in smolvlm2/ (SmolVLA) or paligemma_tok/ (pi0.5), dave_policy.json with the policy's settings."""
    import json
    import shutil

    from huggingface_hub import snapshot_download

    src = Path(f"/vol/runs/{run}/checkpoints/{step}/pretrained_model")
    dst = Path(f"/vol/package/{out}")
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    (dst / "train_config.json").unlink(missing_ok=True)
    cfg = json.loads((dst / "config.json").read_text())
    if cfg["type"] == "smolvla":
        snapshot_download(cfg["vlm_model_name"], local_dir=str(dst / "smolvlm2"),
                          allow_patterns=["*.json", "*.txt", "*.jinja"], ignore_patterns=["onnx/*"])
        cfg["vlm_model_name"], cfg["load_vlm_weights"] = "/weights/smolvlm2", False
    if cfg["type"] == "pi05":
        shutil.copytree("/paligemma_tok", dst / "paligemma_tok")
        cfg["text_tokenizer_name"] = "/weights/paligemma_tok"
    cfg["compile_model"] = False
    (dst / "config.json").write_text(json.dumps(cfg, indent=4))
    for d in (dst / ".cache", dst / "smolvlm2" / ".cache"):
        shutil.rmtree(d, ignore_errors=True)
    (dst / "dave_policy.json").write_text(json.dumps({"task_text": task_text, "n_exec": n_exec,
                                                      "grip_in_scale": grip_in_scale, "grip_thresh": grip_thresh}))
    VOL.commit()
    files = {str(p.relative_to(dst)): p.stat().st_size for p in sorted(dst.rglob("*")) if p.is_file()}
    res = {"package": str(dst), "total_MB": round(sum(files.values()) / 1e6, 1), "files": files}
    print(json.dumps(res, indent=1))
    return res


def _judged_check(package: str, n_calls: int = 30):
    """Selftest + timed act() calls in the judged image, with the package copied to a read-only /weights."""
    import json
    import os
    import shutil
    import sys

    res = {"package": package}
    w = Path("/weights")
    if w.exists():
        shutil.rmtree(w)
    shutil.copytree(f"/vol/package/{package}", w)
    subprocess.run(["chmod", "-R", "a-w", str(w)])
    os.makedirs("/scratch/tmp", exist_ok=True)
    env = {**os.environ, "RC_WEIGHTS_DIR": "/weights", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
           "HF_HOME": "/scratch/hf_empty", "TMPDIR": "/scratch/tmp", "PYTHONPATH": ""}
    p = subprocess.run([sys.executable, "scripts/selftest.py", "--weights", "/weights"], cwd="/repo", env=env,
                       capture_output=True, text=True)
    res["selftest_rc"] = p.returncode
    res["selftest_tail"] = (p.stdout + p.stderr).splitlines()[-25:]
    code = f"""
import base64, json, time, sys
sys.path.append('/repo')
from policy.dave_smolvla import DaveSmolVLA
p = DaveSmolVLA(); t = time.time(); p.load(); load_s = time.time() - t
S = '/repo/scripts/sample_obs/'
b = lambda f: base64.b64encode(open(S + f, 'rb').read()).decode()
obs = {{'schema_version': 3, 'episode_id': 'e1', 'step': 0, 'task_id': 'bolt_to_tray',
       'instruction': 'Put the bolt in the tray.',
       'images': {{k: b(k + '.jpg') for k in ('wrist', 'left', 'right')}},
       'goal': {{k: b('goal-' + k + '.jpg') for k in ('wrist', 'left', 'right')}},
       'proprio': {{'joint_pos': [-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307],
                   'joint_vel': [0]*6, 'gripper': 0.9968, 'ee_pos': [0.5254, -0.0664, 0.3974],
                   'ee_quat': [-0.004, 0.0065, 0.99997, -0.001]}}}}
ms = []; out = None
for i in range({n_calls}):
    obs['step'] = i * 10; t = time.time(); out = p.act(dict(obs)); ms.append((time.time() - t) * 1000)
import torch
print('RESULT', json.dumps({{'load_s': round(load_s, 1), 'act_ms': [round(x, 1) for x in ms],
      'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
      'peak_gib': round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None,
      'first_action': out['actions'][0], 'n_actions': len(out['actions'])}}))
"""
    p = subprocess.run([sys.executable, "-c", code], cwd="/scratch", env=env, capture_output=True, text=True)
    lines = (p.stdout + p.stderr).splitlines()
    res["timing_rc"] = p.returncode
    r = [ln for ln in lines if ln.startswith("RESULT ")]
    if r:
        res["timing"] = json.loads(r[-1][7:])
        ms = sorted(res["timing"]["act_ms"][1:])
        res["act_ms_p50"], res["act_ms_max"] = ms[len(ms) // 2], ms[-1]
    else:
        res["timing_tail"] = lines[-30:]
    res["dave_log"] = [ln for ln in lines if ln.startswith("[dave]")][:12]
    print(json.dumps(res, indent=1))
    return res


@app.function(image=judged, volumes={"/vol": VOL}, gpu="RTX-PRO-6000", cpu=8, memory=65536, timeout=1800)
def check_rtx(package: str):
    return _judged_check(package)


@app.function(image=judged, volumes={"/vol": VOL}, gpu="H100", cpu=8, memory=65536, timeout=1800)
def check_h100(package: str):
    return _judged_check(package)


@app.function(image=judged, volumes={"/vol": VOL}, cpu=8, memory=32768, timeout=1800, block_network=True)
def check_blocked_cpu(package: str):
    return _judged_check(package, n_calls=3)


@app.local_entrypoint()
def judged_check(package: str, mode: str = "rtx"):
    import json

    fn = {"rtx": check_rtx, "h100": check_h100, "blocked": check_blocked_cpu}[mode]
    r = fn.remote(package)
    out = HERE / "outputs" / f"judged_{package}_{mode}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(r, indent=1))


@app.local_entrypoint()
def fetch(run: str, dst: str, step: str = "last"):
    """Copy a checkpoint's pretrained_model folder from the volume to the laptop."""
    Path(dst).mkdir(parents=True, exist_ok=True)
    src = f"runs/{run}/checkpoints/{step}/pretrained_model"
    subprocess.run(["modal", "volume", "get", "--force", "rc-rehearsal", src, dst], check=True)
