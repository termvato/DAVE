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
STARTER = HERE.parent.parent / "reality-check-contestant-pack" / "reality-check-practice" / "starter"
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
          "PYTHONPATH": "/root/f:/root/f/repo:/root/f/repo/rc_sdk"})
    .add_local_file(HERE / "flux_data.py", "/root/f/flux_data.py", copy=True)
    .add_local_file(HERE / "train_flux.py", "/root/f/train_flux.py", copy=True)
    .add_local_file(HERE / "lora.json", "/root/f/lora.json", copy=True)
    .add_local_file(HERE / "full.json", "/root/f/full.json", copy=True)
    .add_local_file(HERE / "manifest.json", "/root/f/repo/manifest.json", copy=True)
    .add_local_dir(HERE / "policy", "/root/f/repo/policy", copy=True, ignore=["**/__pycache__"])
    .add_local_dir(STARTER / "rc_sdk", "/root/f/repo/rc_sdk", copy=True, ignore=["**/__pycache__"])
)
SIMVOL = modal.Volume.from_name("rc-sim-data", create_if_missing=True)  # Track B sim datasets (this workspace)
VOL_D = modal.Volume.from_name("rc-track-d", create_if_missing=True)  # Track D evaluator's builds live here
app = modal.App("rc-f-flux")


SUPERSEDED = {
    "f7-full-sim-warm8", "f6b-full-sim-bfl-abs", "f8-full-sim-warm4",  # trained on the measured-state labels
    # withdrawn 29 Nov 00:45 London (issue #39: the lead asked to stop FLUX; only g4 on one B200 keeps running
    # pending his answer)
    "g1-cmd-warm8", "g2-cmd-warm4", "g3-cmd-abs8", "g5-cmd-warm-2h200", "g6-cmd-warm-b200x4", "g7-cmd-warm-b200x2",
}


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
                eval_split: float, n_gpus: int, extra: str, rel_k: str = "", full: bool = False,
                resume_step: str = "", init_path: str = "", action_key: str = "") -> dict:
    """action_key: dataset column used as the action label ("action.clean" = the sim expert's commanded targets;
    default "action" = next measured state, the real data's only column).
    resume_step: continue THIS run from /vol/runs/<run>/checkpoints/<resume_step> (weights, optimizer, schedule;
    same GPU count as the original run). init_path: start a NEW run from another policy folder instead of the DROID
    checkpoint (weights only; fresh optimizer and schedule)."""
    import torch

    # Queued calls of a deployed function cannot be cancelled (FunctionCall.cancel() left them pending, 28 Nov).
    # Superseded runs are listed here so that, when a container finally picks one up, it returns at once and the
    # container goes on to the next queued job.
    if run in SUPERSEDED:
        print(f"RESULT {json.dumps({'run': run, 'skipped': 'superseded'})}", flush=True)
        return {"run": run, "skipped": "superseded"}

    root = data if data.startswith("/") else f"/vol/data/{data}"  # /simvol/<name>: Track B sim sets
    data = Path(root).name
    out = f"/vol/runs/{run}"
    if not Path(root, "meta/info.json").is_file():
        raise FileNotFoundError(f"{root} missing: run fetch --name {data} first")
    if resume_step:
        ck = Path(out, "checkpoints", resume_step, "pretrained_model", "train_config.json")
        if not ck.is_file():
            raise FileNotFoundError(f"{ck} missing: cannot resume {run} from {resume_step}")
    elif Path(out).exists():
        raise FileExistsError(f"{out} exists: pick another --run name")
    if init_path and not Path(init_path, "model.safetensors").is_file():
        raise FileNotFoundError(f"{init_path}/model.safetensors missing")
    Path("/vol/logs").mkdir(parents=True, exist_ok=True)
    log = Path(f"/vol/logs/{run}.log")
    base = [sys.executable, "/root/f/train_flux.py"] if n_gpus == 1 else \
        ["accelerate", "launch", f"--num_processes={n_gpus}", "--multi_gpu", "/root/f/train_flux.py"]
    shard = []
    if full and n_gpus > 1:  # FSDP2: weights, gradients and optimizer state are split across the GPUs
        base = ["torchrun", f"--nproc-per-node={n_gpus}", "/root/f/train_flux.py"]
        shard = [f"--parallelism.dp_shard={n_gpus}"]
    if resume_step:  # LeRobot restores weights, optimizer, scheduler, RNG and the step count from the checkpoint
        cmd = base + [f"--config_path={ck}", "--resume=true"]
        print("CMD", " ".join(cmd), flush=True)
        t0 = time.time()
        rc, tail = _run(cmd, log, env={"FLUX_REL_K": rel_k, "FLUX_ACTION_KEY": action_key or "action"})
        VOL.commit()
        res = {"run": run, "rc": rc, "resumed_from": resume_step, "n_gpus": n_gpus,
               "gpu": torch.cuda.get_device_name(0), "wall_s": round(time.time() - t0, 1),
               "tail": tail[-25:] if rc else []}
        print("RESULT " + json.dumps(res), flush=True)
        return res
    cmd = base + shard + [
        f"--config_path=/root/f/{'full' if full else 'lora'}.json", f"--policy.path={init_path or DROID}",
        "--policy.device=cuda",
        f"--dataset.repo_id=local/{data}", f"--dataset.root={root}", f"--dataset.eval_split={eval_split}",
        f"--rename_map={json.dumps({**RENAME, **({action_key: 'action'} if action_key not in ('', 'action') else {})})}",
        f"--steps={steps}", f"--batch_size={batch}", f"--accelerator.gradient_accumulation.steps={accum}",
        f"--num_workers={workers}", f"--save_freq={save_freq}",
        f"--eval_steps={save_freq if eval_split > 0 else 0}", "--max_eval_samples=64",
        "--log_freq=" + ("4" if steps <= 200 else "20"),
        f"--output_dir={out}", f"--job_name={run}",
    ] + [x for x in extra.split() if x]
    print("CMD", " ".join(cmd), flush=True)
    t0 = time.time()
    rc, tail = _run(cmd, log, env={"FLUX_REL_K": rel_k, "FLUX_ACTION_KEY": action_key or "action"})
    Path(out).mkdir(parents=True, exist_ok=True)
    Path(out, "flux_rel_k.json").write_text(json.dumps([float(x) for x in rel_k.split(",") if x]))
    VOL.commit()
    step_lines = [ln for ln in tail if "step:" in ln or "loss" in ln][-6:]
    res = {"run": run, "rc": rc, "data": data, "steps": steps, "batch": batch, "accum": accum, "n_gpus": n_gpus,
           "full": full,
           "gpu": torch.cuda.get_device_name(0), "wall_s": round(time.time() - t0, 1), "out": out,
           "last_log": step_lines, "tail": tail[-25:] if rc else []}
    print("RESULT " + json.dumps(res), flush=True)
    return res


@app.function(image=image, volumes={"/vol": VOL, "/simvol": SIMVOL}, secrets=[HF], gpu=["H100", "H200"], cpu=16, memory=131072,
              timeout=24 * 3600)
def train_1gpu(data: str, run: str, steps: int, batch: int, accum: int, workers: int, save_freq: int,
               eval_split: float, extra: str, rel_k: str = "") -> dict:
    return _train_impl(data, run, steps, batch, accum, workers, save_freq, eval_split, 1, extra, rel_k)


@app.function(image=image, volumes={"/vol": VOL, "/simvol": SIMVOL}, secrets=[HF], gpu=["H100:4", "H200:4", "A100-80GB:4"], cpu=32, memory=196608,
              timeout=24 * 3600)
def train_4gpu(data: str, run: str, steps: int, batch: int, accum: int, workers: int, save_freq: int,
               eval_split: float, extra: str, rel_k: str = "") -> dict:
    return _train_impl(data, run, steps, batch, accum, workers, save_freq, eval_split, 4, extra, rel_k)


@app.local_entrypoint()
def train(data: str, run: str, steps: int = 40, batch: int = 2, accum: int = 4, workers: int = 8,
          save_freq: int = 500, eval_split: float = 0.2, gpus: int = 1, extra: str = "", rel_k: str = ""):
    """steps counts microsteps (optimizer updates = steps / accum). gpus: 1 or 4.
    rel_k: "k1,..,k6" from rel_stats = train on relative, scaled joint actions (see flux_data.py)."""
    fn = train_4gpu if gpus == 4 else train_1gpu
    res = fn.remote(data, run, steps, batch, accum, workers, save_freq, eval_split, extra, rel_k)
    (HERE / "outputs").mkdir(exist_ok=True)
    (HERE / "outputs" / f"train_{run}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


# ---------------------------------------------------------------------------------------------- package + checks
@app.function(image=image, volumes={"/vol": VOL, "/vold": VOL_D}, secrets=[HF], cpu=8, memory=131072, timeout=3600)
def package_remote(run: str, step: str, build: str, ema: bool, settings: dict) -> dict:
    """Checkpoint -> an evaluator build on the rc-track-d volume: builds/<build>/{repo,weights}.
    weights/ is laid out as the public HF repo would be (see policy/dave_flux.py). run="" packages the plain DROID
    checkpoint (no adapter)."""
    import shutil

    from huggingface_hub import snapshot_download

    t0 = time.time()
    dst = Path(f"/vold/builds/{build}")
    shutil.rmtree(dst, ignore_errors=True)
    w = dst / "weights"
    (w / "base").mkdir(parents=True)
    droid = Path(snapshot_download(DROID, allow_patterns=["*.json", "model.safetensors", "LICENSE.md", "README.md"]))
    rev = json.loads((droid / "config.json").read_text())["video_vae_id"].split("@")[1]
    base = Path(snapshot_download(BASE, revision=rev, allow_patterns=["video_vae.safetensors", "text_encoder/*",
                                                                      "LICENSE.md"]))
    (w / "droid").mkdir()
    for f in ("config.json", "model.safetensors", "LICENSE.md", "README.md"):
        shutil.copyfile(droid / f, w / "droid" / f)
    shutil.copyfile(base / "video_vae.safetensors", w / "base" / "video_vae.safetensors")
    shutil.copytree(base / "text_encoder", w / "base" / "text_encoder")
    res: dict = {"build": build, "base_revision": rev}
    if run:
        ck = Path(f"/vol/runs/{run}/checkpoints")
        steps = sorted(p.name for p in ck.iterdir() if p.is_dir())
        res["checkpoints"] = steps
        name = step if step in steps else next((x for x in steps if x.lstrip("0") == step.lstrip("0")), None)
        if name is None:
            raise FileNotFoundError(f"step {step} not among {steps}")
        src = ck / name / ("pretrained_model_ema" if ema else "pretrained_model")
        if not src.is_dir():
            raise FileNotFoundError(f"{src} missing; have {[p.name for p in (ck / name).iterdir()]}")
        if (src / "adapter_config.json").is_file():  # LoRA checkpoint: adapter next to the DROID base
            shutil.copytree(src, w / "adapter")
            res["adapter"] = {"from": str(src), "files": {p.name: round(p.stat().st_size / 1e6, 1)
                                                          for p in (w / "adapter").iterdir() if p.is_file()}}
        else:  # full fine-tune: the checkpoint IS the policy; it replaces the DROID weights (stored as bf16)
            import torch
            from safetensors.torch import load_file, save_file

            sd = load_file(str(src / "model.safetensors"))
            save_file({k: (v.to(torch.bfloat16) if v.is_floating_point() else v) for k, v in sd.items()},
                      str(w / "droid" / "model.safetensors"))
            shutil.copyfile(src / "config.json", w / "droid" / "config.json")
            res["full"] = {"from": str(src), "tensors": len(sd),
                           "GB_bf16": round((w / "droid" / "model.safetensors").stat().st_size / 1e9, 1)}
    (w / "dave_flux.json").write_text(json.dumps(settings, indent=1))
    shutil.copytree("/root/f/repo", dst / "repo")
    VOL_D.commit()
    res["GB"] = round(sum(p.stat().st_size for p in w.rglob("*") if p.is_file()) / 1e9, 1)
    res["wall_s"] = round(time.time() - t0, 1)
    print("RESULT " + json.dumps(res), flush=True)
    return res


@app.local_entrypoint()
def package(build: str, run: str = "", step: str = "last", ema: bool = True, steps: int = 2, guidance: float = 4.0,
            n_exec: int = 16, grip_thresh: float = 0.5, smooth_deg: int = 3, max_step_norm: float = 0.02,
            rel_k: str = "", n_seeds: int = 1, temporal_w: float = 0.0):
    st = {"n_seeds": n_seeds, "temporal_w": temporal_w, "steps": steps, "guidance": guidance, "guidance_action": 1.0, "n_exec": n_exec,
          "grip_thresh": grip_thresh, "vae_single": True, "merge": True, "smooth_deg": smooth_deg,
          "max_step_norm": max_step_norm, "rel_k": [float(x) for x in rel_k.split(",") if x] or None}
    print(json.dumps(package_remote.remote(run, step, build, ema, st), indent=1))


@app.function(image=image, volumes={"/vol": VOL, "/vold": VOL_D, "/simvol": SIMVOL}, gpu=["H100", "H200", "A100-80GB", "L40S", "B200"], cpu=8,
              memory=65536, timeout=3600)
def infer_test_remote(build: str, data: str, n: int, seed: int) -> dict:
    """Open-loop check of a packaged build on dataset frames, through the same code the judged policy runs
    (policy/dave_flux.py build_policy + predict). Reports, per sampler setting: joint error against the recorded
    next 32 actions, the 'hold still' baseline, gripper agreement, time per call; and how far the single-frame VAE
    shortcut moves the actions away from the reference encode (this GPU has the compiled backend, so both run)."""
    import random

    import numpy as np
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    from policy import dave_flux as df

    w = Path(f"/vold/builds/{build}/weights")
    st = {**df.DEFAULTS, **json.loads((w / "dave_flux.json").read_text()), "vae_single": False}
    t0 = time.time()
    policy = df.build_policy(w, st)
    res: dict = {"build": build, "gpu": torch.cuda.get_device_name(0), "load_s": round(time.time() - t0, 1),
                 "has_adapter": (w / "adapter").is_dir()}
    root = data if data.startswith("/") else f"/vol/data/{data}"
    ds = LeRobotDataset(f"local/{Path(root).name}", root=root,
                        delta_timestamps={"action": [i / 20 for i in range(32)]})
    ep = np.asarray(ds.hf_dataset["episode_index"])
    ok = [i for i in range(len(ep) - 32) if ep[i] == ep[i + 31]]
    random.seed(seed)
    idx = random.sample(ok, n)
    samples = []
    for i in idx:
        it = ds[i]
        imgs = {v: (it[f"observation.images.{v}"].clamp(0, 1) * 255).round().byte().permute(1, 2, 0).numpy()
                for v in df.CAMS}
        s = it["observation.state"].float().numpy().reshape(-1)
        samples.append((imgs, s, it["action"].float().numpy(), it["task"]))
    vae = policy.frozen.video_vae
    enc_ref, enc_one = type(vae).encode.__get__(vae), vae.encode_task  # uncached originals
    variants = [("ref_4step_cfg4", enc_ref, 4, 4.0), ("single_4step_cfg4", enc_one, 4, 4.0),
                ("single_2step_cfg4", enc_one, 2, 4.0), ("single_4step_nocfg", enc_one, 4, 1.0),
                ("single_1step_nocfg", enc_one, 1, 1.0)]
    variants = [(n_, e_, s_, g_, 1) for n_, e_, s_, g_ in variants]
    variants += [("single_1step_nocfg_avg4", enc_one, 1, 1.0, 4), ("single_2step_cfg4_avg2", enc_one, 2, 4.0, 2),
                 ("single_2step_nocfg_avg4", enc_one, 2, 1.0, 4)]
    preds = {}
    for name, enc, steps, g, nseed in variants:
        vae.encode = enc
        policy.config.num_inference_steps, policy.config.guidance_scale = steps, g
        out, ms = [], []
        for imgs, s, gt, task in samples:
            torch.cuda.synchronize(); a = time.time()
            out.append(np.mean([df.predict(policy, imgs, s[:6], float(s[6]), task, seed=k, rel_k=st.get("rel_k"))
                                for k in range(nseed)], 0))
            torch.cuda.synchronize(); ms.append((time.time() - a) * 1000)
        P = np.stack(out)
        G = np.stack([x[2] for x in samples])
        S = np.stack([x[1] for x in samples])
        err = np.abs(P[:, :, :6] - G[:, :, :6])
        hold = np.abs(S[:, None, :6] - G[:, :, :6])
        # anchored: keep the predicted motion, drop the absolute offset (chunk shifted so its first action sits on
        # the first recorded action's place holder = measured joints; tests whether the jitter is a per-chunk offset)
        anc = np.abs(P[:, :, :6] - P[:, :1, :6] + S[:, None, :6] - G[:, :, :6])
        sm = {}
        for deg in (2, 3, 5):
            Q = np.stack([df.smooth_chunk(P[i], S[i], deg) for i in range(len(P))])
            e = np.abs(Q[:, :, :6] - G[:, :, :6])
            sm[f"deg{deg}"] = {f"h{h}": round(float(e[:, :h].mean()), 4) for h in (8, 16, 32)}
            sm[f"deg{deg}"]["step"] = round(float(np.abs(np.diff(Q[:, :16, :6], axis=1)).mean()), 4)
        preds[name] = P
        res[name] = {
            "smoothed_mae_rad": sm,
            "anchored_mae_rad": {f"h{h}": round(float(anc[:, :h].mean()), 4) for h in (1, 8, 16, 32)},
            "step_jitter_rad": round(float(np.abs(np.diff(P[:, :16, :6], axis=1)).mean()), 4),
            "gt_step_rad": round(float(np.abs(np.diff(G[:, :16, :6], axis=1)).mean()), 4),
            "joint_mae_rad": {f"h{h}": round(float(err[:, :h].mean()), 4) for h in (1, 8, 16, 32)},
            "hold_mae_rad": {f"h{h}": round(float(hold[:, :h].mean()), 4) for h in (1, 8, 16, 32)},
            "per_joint_mae_h8": [round(float(x), 3) for x in err[:, :8].mean((0, 1))],
            "grip_agree": round(float(((P[:, :16, 6] > 0.5) == (G[:, :16, 6] > 0.5)).mean()), 3),
            "grip_pred_range": [round(float(P[:, :, 6].min()), 2), round(float(P[:, :, 6].max()), 2)],
            "ms_median": round(float(np.median(ms[1:])), 0), "finite": bool(np.isfinite(P).all()),
        }
        print(name, res[name], flush=True)
    d = np.abs(preds["ref_4step_cfg4"][:, :16, :6] - preds["single_4step_cfg4"][:, :16, :6])
    res["vae_single_vs_ref_joint_diff_rad"] = {"mean": round(float(d.mean()), 4), "max": round(float(d.max()), 4)}
    res["peak_GiB"] = round(torch.cuda.max_memory_allocated() / 2**30, 1)
    print("RESULT " + json.dumps(res), flush=True)
    return res


@app.local_entrypoint()
def infer_test(build: str, data: str = "rc-real-clean-v1", n: int = 24, seed: int = 0):
    res = infer_test_remote.remote(build, data, n, seed)
    (HERE / "outputs").mkdir(exist_ok=True)
    (HERE / "outputs" / f"infer_{build}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


# ---------------------------------------------------------------------------------------------- merge datasets
@app.function(image=image, volumes={"/vol": VOL}, secrets=[HF], cpu=8, memory=32768, timeout=3 * 3600)
def merge_remote(names: list[str], out: str, revision: str) -> dict:
    """Fetch any missing ORG/<name> datasets, then merge them (identical features) into /vol/data/<out> with
    LeRobot 0.7.0's aggregate_datasets."""
    import shutil

    from huggingface_hub import snapshot_download
    from lerobot.datasets.aggregate import aggregate_datasets

    t0 = time.time()
    roots = []
    for i, n in enumerate(names):
        src = Path(f"/vol/data/{n}")
        if not (src / "meta/info.json").is_file():
            snapshot_download(f"{ORG}/{n}", repo_type="dataset", revision=revision, local_dir=str(src), max_workers=8)
        dst = Path(f"/tmp/src{i}")
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns("tmp*", ".cache"))
        roots.append(dst)
    VOL.commit()
    agg = Path(f"/tmp/{out}")
    aggregate_datasets(repo_ids=[f"local/src{i}" for i in range(len(roots))], aggr_repo_id=f"local/{out}",
                       roots=roots, aggr_root=agg)
    final = Path(f"/vol/data/{out}")
    if final.exists():
        shutil.rmtree(final)
    shutil.copytree(agg, final)
    VOL.commit()
    info = json.loads((final / "meta" / "info.json").read_text())
    res = {"out": str(final), "sources": names, "episodes": info["total_episodes"], "frames": info["total_frames"],
           "tasks": info.get("total_tasks"), "wall_s": round(time.time() - t0, 1)}
    print("RESULT " + json.dumps(res), flush=True)
    return res


@app.local_entrypoint()
def merge(names: str, out: str, revision: str = "v3.0"):
    print(json.dumps(merge_remote.remote([n for n in names.split(",") if n], out, revision), indent=1))


# ---------------------------------------------------------------------------------------------- relative scale
@app.function(image=image, volumes={"/vol": VOL, "/simvol": SIMVOL}, cpu=8, memory=32768, timeout=1800)
def rel_stats_remote(data: str, horizon: int = 32, key: str = "action") -> dict:
    """Per joint: quantiles of |action[t+i] - state[t]| for i < horizon, and k = 3 / q99 (the train --rel-k value)."""
    import glob

    import numpy as np
    import pandas as pd

    root = data if data.startswith("/") else f"/vol/data/{data}"
    df = pd.concat([pd.read_parquet(f, columns=["observation.state", key, "episode_index"])
                    for f in sorted(glob.glob(f"{root}/data/*/*.parquet"))])
    rel = []
    for _, g in df.groupby("episode_index", sort=False):
        S = np.stack(g["observation.state"].to_numpy())[:, :6]
        A = np.stack(g[key].to_numpy())[:, :6]
        n = len(S)
        for i in range(0, horizon, 4):
            if n > i:
                rel.append(np.abs(A[i:] - S[: n - i]))
    R = np.concatenate(rel)
    q = {f"q{p}": np.quantile(R, p / 100, axis=0).round(4).tolist() for p in (50, 90, 99)}
    q99 = np.maximum(np.quantile(R, 0.99, axis=0), 1e-3)
    k = (3.0 / q99).round(2).tolist()
    G = np.stack(df[key].to_numpy())[:, 6]
    res = {"data": root, "key": key, "frames": int(len(df)), **q, "max": R.max(0).round(3).tolist(), "k": k,
           "gripper_hist_pct_0_to_1_by_0.1": (np.histogram(G, np.linspace(0, 1.0001, 11))[0] / len(G) * 100).round(1).tolist(),
           "rel_k": ",".join(str(x) for x in k)}
    print("RESULT " + json.dumps(res), flush=True)
    return res


@app.local_entrypoint()
def rel_stats(data: str, key: str = "action"):
    print(json.dumps(rel_stats_remote.remote(data, 32, key), indent=1))


# ---------------------------------------------------------------------------------------------- full fine-tune
# No LoRA: every trunk weight trains (lerobot-train without a peft section), fp32 master weights with bf16 compute,
# as in BFL's standalone recipe (flux-action configs/droid/train.json). Optimizer state for 7B weights needs an H200.
@app.function(image=image, volumes={"/vol": VOL, "/simvol": SIMVOL}, secrets=[HF], gpu="H200", cpu=16, memory=196608,
              timeout=24 * 3600)
def train_full_1(data: str, run: str, steps: int, batch: int, accum: int, workers: int, save_freq: int,
                 extra: str, rel_k: str, resume_step: str = "", init_path: str = "",
                 action_key: str = "") -> dict:
    return _train_impl(data, run, steps, batch, accum, workers, save_freq, 0.0, 1, extra, rel_k, full=True,
                       resume_step=resume_step, init_path=init_path, action_key=action_key)


@app.function(image=image, volumes={"/vol": VOL, "/simvol": SIMVOL}, secrets=[HF], gpu=["H200:8", "H100:8", "A100-80GB:8"], cpu=64,
              memory=393216, timeout=24 * 3600)
def train_full_8(data: str, run: str, steps: int, batch: int, accum: int, workers: int, save_freq: int,
                 extra: str, rel_k: str, resume_step: str = "", init_path: str = "",
                 action_key: str = "") -> dict:
    return _train_impl(data, run, steps, batch, accum, workers, save_freq, 0.0, 8, extra, rel_k, full=True,
                       resume_step=resume_step, init_path=init_path, action_key=action_key)


@app.function(image=image, volumes={"/vol": VOL, "/simvol": SIMVOL}, secrets=[HF], gpu="H200:2", cpu=24,
              memory=262144, timeout=24 * 3600)
def train_full_2(data: str, run: str, steps: int, batch: int, accum: int, workers: int, save_freq: int,
                 extra: str, rel_k: str, resume_step: str = "", init_path: str = "",
                 action_key: str = "") -> dict:
    return _train_impl(data, run, steps, batch, accum, workers, save_freq, 0.0, 2, extra, rel_k, full=True,
                       resume_step=resume_step, init_path=init_path, action_key=action_key)


# One B200 (183 GB) holds the whole full fine-tune unsharded; it was the only shape Modal scheduled within four
# minutes on Saturday night (modal_gpu_probe.py).
@app.function(image=image, volumes={"/vol": VOL, "/simvol": SIMVOL}, secrets=[HF], gpu="B200", cpu=16, memory=131072,
              timeout=24 * 3600)
def train_full_b200(data: str, run: str, steps: int, batch: int, accum: int, workers: int, save_freq: int,
                    extra: str, rel_k: str, resume_step: str = "", init_path: str = "",
                    action_key: str = "") -> dict:
    return _train_impl(data, run, steps, batch, accum, workers, save_freq, 0.0, 1, extra, rel_k, full=True,
                       resume_step=resume_step, init_path=init_path, action_key=action_key)


@app.function(image=image, volumes={"/vol": VOL, "/simvol": SIMVOL}, secrets=[HF], gpu=["H200:4", "H100:4", "A100-80GB:4"], cpu=40,
              memory=262144, timeout=24 * 3600)
def train_full_4(data: str, run: str, steps: int, batch: int, accum: int, workers: int, save_freq: int,
                 extra: str, rel_k: str, resume_step: str = "", init_path: str = "",
                 action_key: str = "") -> dict:
    return _train_impl(data, run, steps, batch, accum, workers, save_freq, 0.0, 4, extra, rel_k, full=True,
                       resume_step=resume_step, init_path=init_path, action_key=action_key)


# B200 groups: on the night of 28-29 Nov single B200s were the only GPUs Modal scheduled quickly.
@app.function(image=image, volumes={"/vol": VOL, "/simvol": SIMVOL}, secrets=[HF], gpu="B200:2", cpu=24,
              memory=196608, timeout=24 * 3600)
def train_full_b200x2(data: str, run: str, steps: int, batch: int, accum: int, workers: int, save_freq: int,
                      extra: str, rel_k: str, resume_step: str = "", init_path: str = "",
                      action_key: str = "") -> dict:
    return _train_impl(data, run, steps, batch, accum, workers, save_freq, 0.0, 2, extra, rel_k, full=True,
                       resume_step=resume_step, init_path=init_path, action_key=action_key)


@app.function(image=image, volumes={"/vol": VOL, "/simvol": SIMVOL}, secrets=[HF], gpu="B200:4", cpu=40,
              memory=262144, timeout=24 * 3600)
def train_full_b200x4(data: str, run: str, steps: int, batch: int, accum: int, workers: int, save_freq: int,
                      extra: str, rel_k: str, resume_step: str = "", init_path: str = "",
                      action_key: str = "") -> dict:
    return _train_impl(data, run, steps, batch, accum, workers, save_freq, 0.0, 4, extra, rel_k, full=True,
                       resume_step=resume_step, init_path=init_path, action_key=action_key)


@app.local_entrypoint()
def train_full(data: str, run: str, steps: int = 24, batch: int = 4, accum: int = 1, workers: int = 6,
               save_freq: int = 1000, gpus: int = 1, extra: str = "", rel_k: str = "", b200: bool = False):
    fn = train_full_b200 if b200 else {8: train_full_8, 4: train_full_4, 2: train_full_2}.get(gpus, train_full_1)
    res = fn.remote(data, run, steps, batch, accum, workers, save_freq, extra, rel_k)
    (HERE / "outputs").mkdir(exist_ok=True)
    (HERE / "outputs" / f"train_{run}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


# ---------------------------------------------------------------------------------------------- update a build's code
@app.function(image=image, volumes={"/vold": VOL_D}, cpu=2, memory=4096, timeout=600)
def recode_remote(build: str, settings: dict) -> dict:
    """Replace the policy code (and merge settings into dave_flux.json) of an existing build, leaving its 26 GB of
    weights where they are: for wrapper changes that need no new checkpoint."""
    import shutil

    dst = Path(f"/vold/builds/{build}")
    if not (dst / "weights" / "dave_flux.json").is_file():
        raise FileNotFoundError(f"{dst} is not a packaged FLUX build")
    shutil.rmtree(dst / "repo", ignore_errors=True)
    shutil.copytree("/root/f/repo", dst / "repo")
    st = json.loads((dst / "weights" / "dave_flux.json").read_text())
    st.pop("max_step_norm", None)
    st.update(settings)
    (dst / "weights" / "dave_flux.json").write_text(json.dumps(st, indent=1))
    VOL_D.commit()
    print("RESULT " + json.dumps({"build": build, "settings": st}), flush=True)
    return {"build": build, "settings": st}


@app.local_entrypoint()
def recode(build: str, settings: str = "{}"):
    print(json.dumps(recode_remote.remote(build, json.loads(settings)), indent=1))


# ---------------------------------------------------------------------------------------------- gripper statistics
@app.function(image=image, volumes={"/vol": VOL, "/simvol": SIMVOL}, cpu=8, memory=32768, timeout=1800)
def grip_stats_remote(data: str) -> dict:
    """How the dataset uses the gripper channel (last column, OPEN fraction): histogram of commanded and measured
    values, and how early in an episode the command first leaves 'fully open'."""
    import glob

    import numpy as np
    import pandas as pd

    root = data if data.startswith("/") else f"/vol/data/{data}"
    df = pd.concat([pd.read_parquet(f, columns=["observation.state", "action", "episode_index", "frame_index"])
                    for f in sorted(glob.glob(f"{root}/data/*/*.parquet"))])
    A = np.stack(df["action"].to_numpy())[:, 6]
    S = np.stack(df["observation.state"].to_numpy())[:, 6]
    edges = [0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.98, 1.01]
    first = []
    for _, g in df.groupby("episode_index", sort=False):
        a = np.stack(g["action"].to_numpy())[:, 6]
        idx = np.nonzero(a < 0.95)[0]
        first.append(int(idx[0]) if len(idx) else -1)
    first = np.array(first)
    res = {"data": root, "frames": int(len(df)), "edges": edges,
           "action_hist_pct": (np.histogram(A, edges)[0] / len(A) * 100).round(1).tolist(),
           "state_hist_pct": (np.histogram(S, edges)[0] / len(S) * 100).round(1).tolist(),
           "action_min_max": [round(float(A.min()), 3), round(float(A.max()), 3)],
           "state_min_max": [round(float(S.min()), 3), round(float(S.max()), 3)],
           "first_step_command_below_0.95": {"median": float(np.median(first[first >= 0])),
                                             "p10": float(np.quantile(first[first >= 0], 0.1)),
                                             "p90": float(np.quantile(first[first >= 0], 0.9)),
                                             "never": int((first < 0).sum()), "episodes": int(len(first))},
           "common_action_values": [[round(float(v), 2), int(c)] for v, c in
                                    sorted(zip(*np.unique(A.round(2), return_counts=True)), key=lambda x: -x[1])[:14]]}
    print("RESULT " + json.dumps(res), flush=True)
    return res


@app.local_entrypoint()
def grip_stats(data: str):
    print(json.dumps(grip_stats_remote.remote(data), indent=1))
