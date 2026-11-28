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
DROP = "action.target,action.delta,action.clean,observation.task_id"


def _train07_impl(data: str, run: str, policy: str, steps: int, batch: int, workers: int, extra: str,
                  p_goal: float, p_text: float, aug: bool, action_key: str = "action.clean", relative: str = "off"):
    """lerobot-train 0.7.0 inside the judged image. data: a dataset folder under /vol or /simvol.

    action_key: which dataset column the policy learns as "action". Track B's "action.clean" is the expert's
    intended commanded target (before execution noise), so the policy predicts commanded targets and the server's
    deltas reproduce the expert's commands exactly; "action" is the next measured state (the real data's convention).
    """
    import json
    import os
    import re
    import shutil
    import sys

    from huggingface_hub import snapshot_download

    t0 = time.time()
    root = "/tmp/data"
    shutil.copytree(data, root, dirs_exist_ok=True, ignore=shutil.ignore_patterns("tmp*"))
    base = snapshot_download(BASES[policy], local_dir=f"/tmp/{policy}_base") if policy in BASES else None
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
    info = json.loads((Path(root) / "meta" / "info.json").read_text())
    drop = [x for x in DROP.split(",") if x in info["features"] and x != action_key]
    rename = []
    if action_key != "action":
        if action_key not in info["features"]:
            raise ValueError(f"{action_key} not in dataset features {list(info['features'])}")
        drop.append("action")  # the measured next state; the policy's action is action_key
        rename = [f"--rename_map={json.dumps({action_key: 'action', 'action': 'action.measured', action_key + '_is_pad': 'action_is_pad'})}"]
    cmd = [sys.executable, "/a/train07/train07.py", f"--dave.p_goal={p_goal}", f"--dave.p_text={p_text}",
           f"--dave.aug={str(aug).lower()}", f"--dave.drop_features={','.join(drop) or 'none'}", *rename,
           f"--dave.relative={relative}",
           f"--dataset.repo_id=local/{Path(data).name}", f"--dataset.root={root}",
           f"--policy.type={policy}", *([f"--policy.pretrained_path={base}"] if base else []),
           "--policy.push_to_hub=false",
           "--policy.n_action_steps=10", f"--steps={steps}", f"--batch_size={batch}", f"--num_workers={workers}",
           f"--output_dir={out}", f"--job_name={run}", "--log_freq=50", f"--save_freq={max(500, steps // 4)}",
           "--seed=1000"]
    if relative == "native":
        cmd += ["--policy.use_relative_actions=true"]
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


@app.function(image=judged_train, volumes={"/vol": VOL, "/simvol": SIMVOL}, gpu=["H100", "H200", "A100-80GB"],
              cpu=16, memory=98304,
              timeout=6 * 3600)
def train07_h100(data: str, run: str, policy: str = "smolvla", steps: int = 200, batch: int = 64, workers: int = 12,
                 extra: str = "", p_goal: float = 0.2, p_text: float = 0.15, aug: bool = True,
                 action_key: str = "action.clean", relative: str = "off"):
    return _train07_impl(data, run, policy, steps, batch, workers, extra, p_goal, p_text, aug, action_key, relative)


@app.local_entrypoint()
def train07(data: str, run: str, policy: str = "smolvla", steps: int = 200, batch: int = 64, workers: int = 12,
            extra: str = "", p_goal: float = 0.2, p_text: float = 0.15, aug: bool = True,
            action_key: str = "action.clean", relative: str = "off"):
    import json

    r = train07_h100.remote(data, run, policy, steps, batch, workers, extra, p_goal, p_text, aug, action_key,
                            relative)
    (HERE / "outputs").mkdir(exist_ok=True)
    (HERE / "outputs" / f"{run}_summary.json").write_text(json.dumps(r, indent=1))


@app.function(image=judged_train, volumes={"/vol": VOL, "/simvol": SIMVOL}, cpu=8, memory=32768, timeout=3 * 3600)
def merge07(srcs: str, out: str):
    """Merge LeRobot v3 datasets (comma-separated folders under /vol or /simvol, identical features) into
    /vol/data/<out> with LeRobot 0.7.0's aggregate_datasets. Example: --srcs /simvol/rc_sim_tray_v1,/simvol/rc_sim_fix_v1"""
    import json
    import shutil

    from lerobot.datasets.aggregate import aggregate_datasets

    SIMVOL.reload()
    roots = []
    for i, s in enumerate(x for x in srcs.split(",") if x):
        dst = Path(f"/tmp/src{i}")
        shutil.copytree(s, dst, ignore=shutil.ignore_patterns("tmp*"))
        roots.append(dst)
    agg = Path(f"/tmp/{out}")
    aggregate_datasets(repo_ids=[f"local/src{i}" for i in range(len(roots))], aggr_repo_id=f"local/{out}",
                       roots=roots, aggr_root=agg)
    final = Path(f"/vol/data/{out}")
    if final.exists():
        shutil.rmtree(final)
    shutil.copytree(agg, final)
    VOL.commit()
    info = json.loads((final / "meta" / "info.json").read_text())
    res = {"out": str(final), "episodes": info["total_episodes"], "frames": info["total_frames"],
           "tasks": info.get("total_tasks"), "features": list(info["features"])}
    print(json.dumps(res, indent=1))
    return res


@app.function(image=judged_train, volumes={"/vol": VOL}, cpu=4, timeout=1800)
def package07(run: str, out: str, step: str = "last", task_text: str = "instruction", n_exec: int = 16,
              grip_in_scale: float = 1.0, grip_thresh: float = 0.5, relative_manual: bool = False):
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
                                                      "grip_in_scale": grip_in_scale, "grip_thresh": grip_thresh,
                                                      "relative_manual": relative_manual}))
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


@app.function(image=judged, volumes={"/vol": VOL}, gpu=["H100", "L40S", "A100-80GB"], cpu=8, memory=65536, timeout=1800)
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
    subprocess.run([__import__("sys").executable, "-m", "modal", "volume", "get", "--force", "rc-rehearsal", src, dst], check=True)


# ---------------------------------------------------------------------------------------------------- scoring
PACK = HERE.parent.parent / "reality-check-contestant-pack" / "reality-check-practice"
judged_score = (
    modal.Image.from_registry(JUDGED).entrypoint([])
    .add_local_dir(PACK / "engine" / "rc_engine", "/pk/engine/rc_engine", copy=True, ignore=["**/__pycache__"])
    .add_local_dir(PACK / "runner" / "rc_runner", "/pk/runner/rc_runner", copy=True, ignore=["**/__pycache__"])
    .add_local_dir(PACK / "checks" / "rc_checks" / "rc_checks", "/pk/checks/rc_checks", copy=True,
                   ignore=["**/__pycache__"])
    .add_local_dir(STARTER / "rc_sdk", "/repo/rc_sdk", copy=True)
    .add_local_file(HERE / "manifest.json", "/repo/manifest.json", copy=True)
    .add_local_dir(HERE / "policy", "/repo/policy", copy=True, ignore=["**/__pycache__"])
)


def _score_impl(package: str, task: str, seeds: str, n_exec: int, safety: bool, packs: str = "",
                code: str = "") -> dict:
    """Engine + our policy server + the organisers' runner (--judged) in one judged-image container."""
    import json
    import os
    import shutil
    import sys
    import urllib.request

    t0 = time.time()
    VOL.reload()
    w = Path("/weights")
    if w.exists():
        shutil.rmtree(w)
    shutil.copytree(f"/vol/package/{package}", w)
    base = {**os.environ, "PYTHONPATH": "", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    eng_env = {**base, "MUJOCO_GL": "egl", "PYTHONPATH": "/pk/engine"}
    if safety:
        eng_env["RC_SAFETY_STOP"] = "enforce"
    eng_args = ["--task-packs", packs] if packs else []
    eng = subprocess.Popen([sys.executable, "-m", "rc_engine", "--port", "8090", *eng_args], cwd="/pk/engine", env=eng_env,
                           stdout=open("/tmp/engine.log", "w"), stderr=subprocess.STDOUT)
    pol_env = {**base, "RC_WEIGHTS_DIR": "/weights", "PYTHONPATH": "/repo/rc_sdk:/repo"}
    if n_exec:
        pol_env["DAVE_N_EXEC_FORCE"] = str(n_exec)
    if code:  # any team build, served by the image's own rc_runtime loader as in judging
        sub = Path("/sub")
        if sub.exists():
            shutil.rmtree(sub)
        shutil.copytree(f"/vol/code/{code}", sub)
        pol_env["PYTHONPATH"] = ""
        pol = subprocess.Popen([sys.executable, "-m", "rc_runtime", "--submission", str(sub), "--port", "8080",
                                "--host", "0.0.0.0"], cwd=str(sub), env=pol_env, stdout=open("/tmp/policy.log", "w"),
                               stderr=subprocess.STDOUT)
    else:
        pol = subprocess.Popen([sys.executable, "-m", "rc_sdk", "--manifest", "manifest.json", "--port", "8080"],
                               cwd="/repo", env=pol_env, stdout=open("/tmp/policy.log", "w"),
                               stderr=subprocess.STDOUT)

    def ready(url, key):
        try:
            return key in urllib.request.urlopen(url, timeout=3).read().decode()
        except Exception:  # noqa: BLE001
            return False

    while not (ready("http://127.0.0.1:8080/readyz", '"ready": true') and ready("http://127.0.0.1:8090/tasks", "tasks")):
        if pol.poll() is not None or eng.poll() is not None or time.time() - t0 > 1200:
            return {"package": package, "task": task, "seeds": seeds, "error": "startup failed",
                    "policy_log": Path("/tmp/policy.log").read_text()[-3000:],
                    "engine_log": Path("/tmp/engine.log").read_text()[-3000:]}
        time.sleep(2)
    load_s = time.time() - t0
    r = subprocess.run([sys.executable, "-m", "rc_runner.practice", "--engine", "http://127.0.0.1:8090",
                        "--policy", "http://127.0.0.1:8080", "--tasks", task, "--seeds", seeds, "--judged"],
                       cwd="/pk/runner", env={**base, "PYTHONPATH": "/pk/runner:/pk/checks"},
                       capture_output=True, text=True)
    pol.terminate()
    eng.terminate()
    js = [ln for ln in r.stdout.splitlines() if ln.startswith("{")]
    out = {"package": package, "task": task, "seeds": seeds, "n_exec": n_exec, "safety": safety,
           "load_s": round(load_s, 1), "wall_s": round(time.time() - t0, 1)}
    if js:
        res = json.loads(js[-1])
        out["episodes"] = res.get("episodes", [])
        out["total"] = res.get("total")
    else:
        out["error"] = "no result"
        out["runner_tail"] = (r.stdout + r.stderr)[-3000:]
    out["table"] = [ln for ln in r.stdout.splitlines() if ln.startswith("  ")][:20]
    plog = Path("/tmp/policy.log").read_text().splitlines()
    out["policy_log"] = ([ln for ln in plog if "[dave]" in ln][:6] if not code
                         else [ln for ln in plog if "/act" not in ln and "readyz" not in ln][-12:])
    return out


@app.function(image=judged_score, volumes={"/vol": VOL, "/simvol": SIMVOL}, gpu=["L40S", "A10G", "L4", "A100-40GB"],
              cpu=8, memory=32768, timeout=3600)
def score_one(package: str, task: str, seeds: str, n_exec: int = 0, safety: bool = False, packs: str = "",
              code: str = "") -> dict:
    return _score_impl(package, task, seeds, n_exec, safety, packs, code)


@app.local_entrypoint()
def score(package: str, bank: str = "smoke", tasks: str = "bolt_to_tray,bolt_and_nut_to_fixture", n_exec: int = 0,
          safety: bool = False, per_container: int = 2, label: str = "", packs: str = "", code: str = ""):
    _score_local(package, bank, tasks, n_exec, safety, per_container, label, packs, code)


def _score_local(package: str, bank: str = "smoke", tasks: str = "bolt_to_tray,bolt_and_nut_to_fixture",
                 n_exec: int = 0, safety: bool = False, per_container: int = 2, label: str = "", packs: str = "",
                 code: str = ""):
    """Score a package on a seed bank (tracks/B_data/seed_bank.json name or spec), fanned out over containers."""
    import json
    import math
    import statistics

    banks = json.loads((HERE.parent / "B_data" / "seed_bank.json").read_text())["banks"]
    spec = banks.get(bank, bank)
    seeds = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        seeds += list(range(int(a), int(b or a) + 1))
    jobs = [(package, t, ",".join(str(s) for s in seeds[i:i + per_container]), n_exec, safety, packs, code)
            for t in tasks.split(",") for i in range(0, len(seeds), per_container)]
    res = list(score_one.starmap(jobs, return_exceptions=True))
    eps, errors = [], []
    for r in res:
        if isinstance(r, Exception) or "error" in r:
            errors.append(str(r)[:600] if isinstance(r, Exception) else {k: r[k] for k in r if k != "episodes"})
            continue
        eps += r["episodes"]
    summary = {"package": package, "code": code, "bank": bank, "n_exec": n_exec, "safety": safety,
               "errors": len(errors)}
    for t in tasks.split(","):
        e = [x for x in eps if x["task"] == t]
        if not e:
            continue
        pts = [x["score"] for x in e]
        k = sum(1 for x in e if x["success"])
        n = len(e)
        z = 1.96
        c = (k + z * z / 2) / (n + z * z)
        h = z * math.sqrt(k * (n - k) / n + z * z / 4) / (n + z * z)
        n_place = 2 if t == "bolt_and_nut_to_fixture" else 1  # placements per task (public ids; packs: assume 1)
        summary[t] = {"n": n, "success": k, "wilson95": [round(c - h, 3), round(c + h, 3)],
                      "mean_points": round(statistics.mean(pts), 2),
                      "placed_any": sum(1 for x in e if x["success"] or x["score"] >= 15 / n_place - 1e-6),
                      "progress": sum(1 for x in e if x["score"] > 0),
                      "mean_steps_success": round(statistics.mean([x["steps"] for x in e if x["success"]]), 1)
                      if k else None,
                      "act_p50_ms": round(statistics.median(x["act"]["p50_ms"] for x in e), 1),
                      "end_reasons": {r: sum(1 for x in e if x.get("end_reason") == r)
                                      for r in {x.get("end_reason") for x in e}}}
    means = [summary[t]["mean_points"] for t in tasks.split(",") if t in summary]
    summary["est_public_mean"] = round(sum(means) / len(means), 2) if means else None
    name = label or f"{package}_{bank}_n{n_exec}{'_safe' if safety else ''}"
    (HERE / "outputs").mkdir(exist_ok=True)
    (HERE / "outputs" / f"score_{name}.json").write_text(json.dumps({"summary": summary, "episodes": eps,
                                                                    "errors": errors}, indent=1))
    print(json.dumps(summary, indent=1))
    if errors:
        print("ERRORS", json.dumps(errors[:3], indent=1)[:3000])


# ---------------------------------------------------------------------------------------------------- real -> sim format
judged_conv = judged_train.add_local_file(HERE.parent / "B_data" / "recorder.py", "/b/tracks/B_data/recorder.py", copy=True)
REAL_GRIP_OPEN = 0.8  # real arm: "open" reads and is commanded as 0.8; sim: 1.0


@app.function(image=judged_conv, volumes={"/vol": VOL}, cpu=8, memory=32768, timeout=3 * 3600)
def convert_real_shard(shard: int, n_shards: int, src: str = "/vol/data/rcreal", name: str = "rcreal_simfmt"):
    """Organisers' real episodes in Track B's feature set, so they merge with sim data:
    goal_{wrist,left,right} = the episode's last frame of each camera; gripper (state and command) rescaled so real
    "open" (0.8) = 1.0; action.clean = action.target = the real next measured joints + gripper command (the real
    data has no commanded targets); action.delta = action.clean - state; observation.task_id: tray 0, fixture 1;
    task = the real task string. Episodes shard::n_shards (every n_shards-th episode)."""
    import json
    import shutil
    import sys

    import numpy as np
    import torch

    sys.path.insert(0, "/b/tracks/B_data")
    import recorder
    from lerobot.configs.video import RGBEncoderConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    t0 = time.time()
    shutil.copytree(src, "/tmp/real", dirs_exist_ok=True)
    real = LeRobotDataset("local/rcreal", root="/tmp/real")
    root = Path(f"/tmp/out/s{shard}")
    enc = RGBEncoderConfig(vcodec="h264", pix_fmt="yuv420p", g=2, crf=18, preset="veryfast")
    ds = LeRobotDataset.create(repo_id=f"local/{name}_s{shard}", fps=20, features=recorder.features(), root=root,
                               robot_type="ur12e_robotiq_2f140", use_videos=True, rgb_encoder=enc)
    eps = real.meta.episodes
    n_eps = real.meta.total_episodes
    mine = [e for e in range(n_eps) if e % n_shards == shard]
    cams = ("wrist", "left", "right")

    def hwc(t):
        a = t.numpy() if isinstance(t, torch.Tensor) else np.asarray(t)
        if a.dtype != np.uint8:
            a = (a * 255).round().clip(0, 255).astype(np.uint8)
        return np.ascontiguousarray(a.transpose(1, 2, 0))

    n_frames = 0
    for e in mine:
        lo, hi = int(eps[e]["dataset_from_index"]), int(eps[e]["dataset_to_index"])
        last = real[hi - 1]
        goal = {c: hwc(last[f"observation.images.{c}"]) for c in cams}
        for i in range(lo, hi):
            it = real[i]
            st = it["observation.state"].numpy().astype(np.float32).copy()
            ac = it["action"].numpy().astype(np.float32).copy()
            st[6] = min(1.0, st[6] / REAL_GRIP_OPEN)
            ac[6] = min(1.0, ac[6] / REAL_GRIP_OPEN)
            task = it["task"]
            frame = {"observation.state": st, "observation.velocity": it["observation.velocity"].numpy().astype(np.float32),
                     "action": ac, "next.done": np.array([i == hi - 1]), "action.target": ac,
                     "action.delta": np.concatenate([ac[:6] - st[:6], ac[6:]]).astype(np.float32),
                     "action.clean": ac,
                     "observation.task_id": np.array([0 if "tray" in task else 1], dtype=np.int64), "task": task}
            for c in cams:
                frame[f"observation.images.{c}"] = hwc(it[f"observation.images.{c}"])
                frame[f"observation.images.goal_{c}"] = goal[c]
            ds.add_frame(frame)
            n_frames += 1
        ds.save_episode()
    ds.finalize()
    feats = set(json.loads((root / "meta" / "info.json").read_text())["features"])
    want = set(recorder.features())
    dst = Path(f"/vol/data/{name}_shards/s{shard}")
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(root, dst)
    VOL.commit()
    res = {"shard": shard, "episodes": len(mine), "frames": n_frames, "s": round(time.time() - t0),
           "missing_features": sorted(want - feats)}
    print(res)
    return res


@app.local_entrypoint()
def convert_real(n_shards: int = 6):
    res = list(convert_real_shard.starmap([(s, n_shards) for s in range(n_shards)], return_exceptions=True))
    for r in res:
        print(r if not isinstance(r, Exception) else f"FAILED {r!r}"[:800])


@app.local_entrypoint()
def compare(a: str, b: str):
    """Paired comparison of two score files (outputs/score_<label>.json) on the same tasks and seeds: success
    tables, McNemar exact two-sided p on discordant pairs, mean point difference."""
    import json
    from math import comb

    def load(x):
        d = json.loads((HERE / "outputs" / f"score_{x}.json").read_text())
        return {(e["task"], e["seed"]): e for e in d["episodes"]}

    A, B = load(a), load(b)
    keys = sorted(set(A) & set(B))
    for t in sorted({k[0] for k in keys}):
        ks = [k for k in keys if k[0] == t]
        ab = sum(1 for k in ks if A[k]["success"] and not B[k]["success"])
        ba = sum(1 for k in ks if B[k]["success"] and not A[k]["success"])
        n = ab + ba
        p = min(1.0, 2 * sum(comb(n, i) for i in range(0, min(ab, ba) + 1)) / 2 ** n) if n else 1.0
        dpts = sum(A[k]["score"] - B[k]["score"] for k in ks) / len(ks)
        print(json.dumps({"task": t, "pairs": len(ks), "A_succ": sum(A[k]["success"] for k in ks),
                          "B_succ": sum(B[k]["success"] for k in ks), "A_only": ab, "B_only": ba,
                          "mcnemar_p": round(p, 4), "mean_points_A_minus_B": round(dpts, 2)}))


@app.local_entrypoint()
def curve(run: str, ckpts: str, bank: str = "dev", tasks: str = "bolt_to_tray,bolt_and_nut_to_fixture",
          task_text: str = "instruction", relative_manual: bool = False, packs: str = "", post: bool = True):
    """Package and score several checkpoints of one run (e.g. --ckpts 001500,003000) on the same bank, in parallel.
    Writes outputs/score_<run>_<ckpt>_<bank>.json via `score`'s format and posts one line per checkpoint."""
    import json
    import subprocess as sp

    names = []
    for c in [x for x in ckpts.split(",") if x]:
        out = f"{run}_{c}"
        package07.remote(run, out, step=c, task_text=task_text, relative_manual=relative_manual)
        names.append(out)
    for out in names:
        label = f"{out}_{bank}"
        _score_local(out, bank=bank, tasks=tasks, label=label, packs=packs)
        summ = json.loads((HERE / "outputs" / f"score_{label}.json").read_text())["summary"]
        parts = [f"{t}: {summ[t]['success']}/{summ[t]['n']} succ, {summ[t]['mean_points']} pts, "
                 f"placed {summ[t]['placed_any']}, progress {summ[t]['progress']}"
                 for t in tasks.split(",") if t in summ]
        msg = f"Track A {out} on bank {bank}: " + "; ".join(parts) + f"; est public mean {summ['est_public_mean']}"
        print(msg)
        if post:
            sp.run([__import__("sys").executable, str(HERE.parent.parent / "notifier.py"), msg, "--status", "info", "--who", "agent-A"],
                   env={k: v for k, v in __import__("os").environ.items() if k != "PYTHONPATH"})


# ---------------------------------------------------------------------------------------------------- any team build
def _check_code_impl(code: str, package: str, n_calls: int = 30) -> dict:
    """Judged-image check of ANY build: code from /vol/code/<code> (starter layout, manifest.json at its root),
    weights from /vol/package/<package> (read-only /weights). Runs the starter selftest, then serves the build with
    the image's own rc_runtime loader (as judging does) and times n_calls POST /act with the sample observation."""
    import base64
    import json
    import os
    import shutil
    import sys
    import urllib.request

    VOL.reload()
    res = {"code": code, "package": package}
    sub, w = Path("/sub"), Path("/weights")
    for d in (sub, w):
        if d.exists():
            shutil.rmtree(d)
    shutil.copytree(f"/vol/code/{code}", sub)
    if package:
        shutil.copytree(f"/vol/package/{package}", w)
    else:
        w.mkdir()
    subprocess.run(["chmod", "-R", "a-w", str(w)])
    if not (sub / "scripts" / "selftest.py").exists():
        shutil.copytree("/repo/scripts", sub / "scripts", dirs_exist_ok=True)
    os.makedirs("/scratch/tmp", exist_ok=True)
    env = {**os.environ, "RC_WEIGHTS_DIR": "/weights", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
           "HF_HOME": "/scratch/hf_empty", "TMPDIR": "/scratch/tmp", "PYTHONPATH": ""}
    p = subprocess.run([sys.executable, "scripts/selftest.py", "--weights", "/weights"], cwd=sub, env=env,
                       capture_output=True, text=True)
    res["selftest_rc"] = p.returncode
    res["selftest_tail"] = (p.stdout + p.stderr).splitlines()[-20:]
    t0 = time.time()
    srv = subprocess.Popen([sys.executable, "-m", "rc_runtime", "--submission", str(sub), "--port", "8080",
                            "--host", "0.0.0.0"], cwd=str(sub), env=env, stdout=open("/tmp/srv.log", "w"),
                           stderr=subprocess.STDOUT)
    ready = False
    while time.time() - t0 < 1800 and srv.poll() is None:
        try:
            ready = '"ready": true' in urllib.request.urlopen("http://127.0.0.1:8080/readyz", timeout=3).read().decode()
        except Exception:  # noqa: BLE001
            pass
        if ready:
            break
        time.sleep(1)
    res["load_s"] = round(time.time() - t0, 1)
    res["ready"] = ready
    if ready:
        S = "/repo/scripts/sample_obs/"
        b = lambda f: base64.b64encode(open(S + f, "rb").read()).decode()  # noqa: E731
        obs = {"schema_version": 3, "episode_id": "chk1", "step": 0, "task_id": "bolt_to_tray",
               "instruction": "Put the bolt in the tray.",
               "images": {k: b(k + ".jpg") for k in ("wrist", "left", "right")},
               "goal": {k: b("goal-" + k + ".jpg") for k in ("wrist", "left", "right")},
               "proprio": {"joint_pos": [-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307],
                           "joint_vel": [0.0] * 6, "gripper": 0.9968, "ee_pos": [0.5254, -0.0664, 0.3974],
                           "ee_quat": [-0.004, 0.0065, 0.99997, -0.001]}}
        ms, n_act, last = [], [], None
        for i in range(n_calls):
            obs["step"] = i * 16
            req = urllib.request.Request("http://127.0.0.1:8080/act", data=json.dumps(obs).encode(),
                                         headers={"Content-Type": "application/json"})
            t = time.time()
            try:
                last = json.loads(urllib.request.urlopen(req, timeout=30).read())
            except Exception as e:  # noqa: BLE001
                last = {"error": repr(e)[:300]}
            ms.append((time.time() - t) * 1000)
            a = last.get("action", {}) if isinstance(last, dict) else {}
            n_act.append(len(a.get("actions", [])) if a.get("type") == "action_chunk" else 1)
        s = sorted(ms[1:]) or ms
        res.update({"act_ms_first": round(ms[0], 1), "act_ms_p50": round(s[len(s) // 2], 1),
                    "act_ms_max": round(s[-1], 1), "actions_per_call": n_act[-1], "last_response": str(last)[:300]})
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used", "--format=csv,noheader"],
                                 capture_output=True, text=True).stdout.strip()
            res["gpu_mem"] = out
        except Exception:  # noqa: BLE001
            pass
    srv.terminate()
    res["server_log_tail"] = Path("/tmp/srv.log").read_text().splitlines()[-15:]
    print(json.dumps(res, indent=1))
    return res


@app.function(image=judged, volumes={"/vol": VOL}, gpu="RTX-PRO-6000", cpu=8, memory=65536, timeout=3600)
def check_code_rtx(code: str, package: str = ""):
    return _check_code_impl(code, package)


@app.function(image=judged, volumes={"/vol": VOL}, gpu=["H100", "L40S", "A100-80GB"], cpu=8, memory=65536,
              timeout=3600)
def check_code_gpu(code: str, package: str = ""):
    return _check_code_impl(code, package)


@app.local_entrypoint()
def check_build(code_dir: str, weights_dir: str = "", name: str = "", mode: str = "rtx"):
    """Upload a local build (code folder + optional weights folder) to the volume and check it in the judged image.
      modal run tracks/A_model/modal_a.py::check_build --code-dir PATH --weights-dir PATH [--mode rtx|gpu]"""
    import json

    name = name or Path(code_dir).resolve().name
    subprocess.run([__import__("sys").executable, "-m", "modal", "volume", "rm", "-r", "rc-rehearsal", f"code/{name}"], capture_output=True)
    subprocess.run([__import__("sys").executable, "-m", "modal", "volume", "put", "-f", "rc-rehearsal", code_dir, f"code/{name}"], check=True)
    pkg = ""
    if weights_dir:
        pkg = f"build_{name}"
        subprocess.run([__import__("sys").executable, "-m", "modal", "volume", "rm", "-r", "rc-rehearsal", f"package/{pkg}"], capture_output=True)
        subprocess.run([__import__("sys").executable, "-m", "modal", "volume", "put", "-f", "rc-rehearsal", weights_dir, f"package/{pkg}"], check=True)
    fn = check_code_rtx if mode == "rtx" else check_code_gpu
    r = fn.remote(name, pkg)
    (HERE / "outputs").mkdir(exist_ok=True)
    (HERE / "outputs" / f"build_{name}_{mode}.json").write_text(json.dumps(r, indent=1))
    print(json.dumps({k: r.get(k) for k in ("selftest_rc", "ready", "load_s", "act_ms_first", "act_ms_p50",
                                            "act_ms_max", "actions_per_call", "gpu_mem")}, indent=1))
