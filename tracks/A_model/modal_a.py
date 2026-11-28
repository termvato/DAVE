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
