"""Track F (Aymeric): Track A's modal_a.py for the `aymeric-roucher` Modal workspace (volumes rc-aym-runs and
rc-aym-data, PaliGemma tokenizer fetched with HF_TOKEN). NOT RUN YET. Below: Track A's original header.

Track A on Modal: get the organisers' dataset onto the shared volume, train, package, check in the judged image.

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

VOL = modal.Volume.from_name("rc-aym-runs", create_if_missing=True)
JUDGED = "ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4"
DATASET, REV = "w3joe/reality-check-dataset", "v3.0"

small = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub")
app = modal.App("rc-aym-train")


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
A = HERE.parent / "A_model"  # train07 wrapper, policy class and manifest are Track A's, unchanged
HF = modal.Secret.from_local_environ(["HF_TOKEN"])
STARTER = HERE.parent.parent / "reality-check-contestant-pack" / "reality-check-practice" / "starter"
judged = (
    modal.Image.from_registry(JUDGED).entrypoint([])
    .add_local_dir(STARTER / "scripts", "/repo/scripts", copy=True)
    .add_local_dir(STARTER / "rc_sdk", "/repo/rc_sdk", copy=True)
    .add_local_file(A / "manifest.json", "/repo/manifest.json", copy=True)
    .add_local_dir(A / "policy", "/repo/policy", copy=True, ignore=["**/__pycache__"])
    .add_local_file(HERE / "openloop.py", "/f/openloop.py", copy=True)
)
SIMVOL = modal.Volume.from_name("rc-aym-data", create_if_missing=True)  # modal_gen.py datasets
judged_train = (
    modal.Image.from_registry(JUDGED).entrypoint([])
    .env({"HF_HUB_OFFLINE": "0", "TRANSFORMERS_OFFLINE": "0", "HF_DATASETS_OFFLINE": "0",
          "TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir(A / "train07", "/a/train07", copy=True, ignore=["**/__pycache__"])
)
BASES = {"smolvla": "lerobot/smolvla_base", "pi05": "lerobot/pi05_base"}
DROP = "action.target,action.delta,action.clean,observation.task_id"


def _train07_impl(data: str, run: str, policy: str, steps: int, batch: int, workers: int, extra: str,
                  p_goal: float, p_text: float, aug: bool, action_key: str = "action.clean", relative: str = "off",
                  gpus: int = 1, episodes: str = "", no_goal: bool = False, init: str = ""):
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
    if no_goal:  # goal views out of the dataset description too, so their three videos are not decoded
        desc = Path(root) / "meta" / "info.json"
        doc = json.loads(desc.read_text())
        doc["features"] = {k: v for k, v in doc["features"].items() if not k.startswith("observation.images.goal_")}
        desc.write_text(json.dumps(doc, indent=1))
    base = snapshot_download(BASES[policy], local_dir=f"/tmp/{policy}_base") if policy in BASES else None
    if policy == "pi05":  # saved preprocessor names the gated tokenizer repo: use a local copy
        snapshot_download("google/paligemma-3b-pt-224", local_dir="/paligemma_tok",
                          allow_patterns=["tokenizer*", "special_tokens_map.json", "added_tokens.json"])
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
    if init:  # continue from one of our checkpoints (a pretrained_model folder on the volume)
        shutil.copytree(init, "/tmp/init", dirs_exist_ok=True)
        base = "/tmp/init"
    info = json.loads((Path(root) / "meta" / "info.json").read_text())
    drop = [x for x in DROP.split(",") if x in info["features"] and x != action_key]
    rename = []
    if action_key != "action":
        if action_key not in info["features"]:
            raise ValueError(f"{action_key} not in dataset features {list(info['features'])}")
        drop.append("action")  # the measured next state; the policy's action is action_key
        rename = [f"--rename_map={json.dumps({action_key: 'action', 'action': 'action.measured', action_key + '_is_pad': 'action_is_pad'})}"]
    # several GPUs: LeRobot 0.7.0's documented launch is torchrun (plain torchrun = one full replica per GPU);
    # `batch` is per GPU, so a step sees batch x gpus samples
    head = [sys.executable] if gpus == 1 else ["torchrun", f"--nproc-per-node={gpus}"]
    picked = [f"--dataset.episodes={json.dumps(json.loads(Path(episodes).read_text())).replace(' ', '')}"] if episodes else []
    if no_goal:  # without goal pictures the instruction is the only task signal: never blank it
        p_goal = p_text = 0.0
    cmd = [*head, "/a/train07/train07.py", f"--dave.p_goal={p_goal}", f"--dave.p_text={p_text}",
           f"--dave.aug={str(aug).lower()}", f"--dave.drop_features={','.join(drop) or 'none'}", *rename,
           f"--dave.relative={relative}",
           f"--dataset.repo_id=local/{Path(data).name}", f"--dataset.root={root}", *picked,
           f"--policy.type={policy}", *([f"--policy.pretrained_path={base}"] if base else []),
           "--policy.push_to_hub=false",
           "--policy.n_action_steps=10", f"--steps={steps}", f"--batch_size={batch}", f"--num_workers={workers}",
           f"--output_dir={out}", f"--job_name={run}", "--log_freq=50", f"--save_freq={max(500, steps // 4)}",
           "--seed=1000"]
    if relative == "native":
        cmd += ["--policy.use_relative_actions=true"]
    if policy == "pi05":
        # bfloat16 weights (vision path stays float32 inside LeRobot): with float32, the 4.1 billion weights plus
        # their gradients and the two Adam buffers take 66 of the card's 80 GB and the run dies in the optimizer.
        cmd += ["--policy.dtype=bfloat16", "--accelerator.mixed_precision=bf16", "--policy.gradient_checkpointing=true",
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
            "batch": batch, "gpus": gpus, "prep_s": round(prep_s, 1), "train_wall_s": round(time.time() - t1, 1),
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
              cpu=16, memory=98304, secrets=[HF],
              timeout=12 * 3600)
def train07_h100(data: str, run: str, policy: str = "smolvla", steps: int = 200, batch: int = 64, workers: int = 12,
                 extra: str = "", p_goal: float = 0.2, p_text: float = 0.15, aug: bool = True,
                 action_key: str = "action.clean", relative: str = "off", episodes: str = "", no_goal: bool = False,
                 init: str = ""):
    return _train07_impl(data, run, policy, steps, batch, workers, extra, p_goal, p_text, aug, action_key, relative,
                         1, episodes, no_goal, init)


@app.function(image=judged_train, volumes={"/vol": VOL, "/simvol": SIMVOL}, gpu="H100:2", cpu=24,
              memory=131072, secrets=[HF], timeout=12 * 3600)
def train07_x2(data: str, run: str, policy: str, steps: int, batch: int, workers: int, extra: str, p_goal: float,
               p_text: float, aug: bool, action_key: str, relative: str, episodes: str, no_goal: bool,
               init: str = ""):
    return _train07_impl(data, run, policy, steps, batch, workers, extra, p_goal, p_text, aug, action_key, relative,
                         2, episodes, no_goal, init)


@app.function(image=judged_train, volumes={"/vol": VOL, "/simvol": SIMVOL}, gpu="H100:4", cpu=48,
              memory=262144, secrets=[HF], timeout=12 * 3600)
def train07_x4(data: str, run: str, policy: str, steps: int, batch: int, workers: int, extra: str, p_goal: float,
               p_text: float, aug: bool, action_key: str, relative: str, episodes: str, no_goal: bool,
               init: str = ""):
    return _train07_impl(data, run, policy, steps, batch, workers, extra, p_goal, p_text, aug, action_key, relative,
                         4, episodes, no_goal, init)


@app.function(image=judged_train, volumes={"/vol": VOL, "/simvol": SIMVOL}, gpu="H100:8", cpu=64,
              memory=262144, secrets=[HF], timeout=12 * 3600)
def train07_x8(data: str, run: str, policy: str, steps: int, batch: int, workers: int, extra: str, p_goal: float,
               p_text: float, aug: bool, action_key: str, relative: str, episodes: str, no_goal: bool,
               init: str = ""):
    return _train07_impl(data, run, policy, steps, batch, workers, extra, p_goal, p_text, aug, action_key, relative,
                         8, episodes, no_goal, init)


MULTI = {2: train07_x2, 4: train07_x4, 8: train07_x8}  # H100s in one container (Modal allows at most 8)


@app.local_entrypoint()
def train07(data: str, run: str, policy: str = "smolvla", steps: int = 200, batch: int = 64, workers: int = 12,
            extra: str = "", p_goal: float = 0.2, p_text: float = 0.15, aug: bool = True,
            action_key: str = "action.clean", relative: str = "off", gpus: int = 1, episodes: str = "",
            no_goal: bool = False, init: str = "", spawn: bool = False):
    import json

    fn = train07_h100 if gpus == 1 else MULTI[gpus]
    if spawn:  # do not wait: the run must survive this computer going to sleep (see modal_flux.py)
        call = fn.spawn(data, run, policy, steps, batch, workers, extra, p_goal, p_text, aug, action_key, relative,
                        episodes, no_goal, init)
        print("spawned", call.object_id, "-> summary and checkpoints under /vol/runs/" + run)
        return
    r = fn.remote(data, run, policy, steps, batch, workers, extra, p_goal, p_text, aug, action_key, relative,
                  episodes, no_goal, init)
    (HERE / "outputs").mkdir(exist_ok=True)
    (HERE / "outputs" / f"{run}_summary.json").write_text(json.dumps(r, indent=1))


@app.function(image=judged_train, volumes={"/vol": VOL}, cpu=16, memory=65536, secrets=[HF], timeout=4 * 3600,
              ephemeral_disk=600 * 1024)
def fetch_parts(repo: str = "DAVE-realityhack/eren-beta-sim-t1k", out: str = "eren_t1k"):
    """A track beta dataset from Hugging Face (folders c0, c1, ...: one LeRobot dataset each) merged into
    /vol/data/<out>, with its sidecar on global episode indices and meta/cyan_episodes.json: the episodes whose
    fixture keeps the real print's colour (pass it to train07 --episodes)."""
    import json

    from huggingface_hub import snapshot_download
    from lerobot.datasets.aggregate import aggregate_datasets
    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata

    t0 = time.time()
    snapshot_download(repo, repo_type="dataset", local_dir="/tmp/src", max_workers=16)
    parts = sorted((q for q in Path("/tmp/src").glob("c*") if (q / "meta" / "info.json").exists()),
                   key=lambda q: int(q.name[1:]))
    final = Path(f"/vol/data/{out}")
    aggregate_datasets(repo_ids=[f"local/{q.name}" for q in parts], aggr_repo_id=f"local/{out}", roots=parts,
                       aggr_root=final)
    rows, base = [], 0
    for q in parts:
        recs = [json.loads(x) for x in (q / "meta" / "rc_episodes.jsonl").read_text().splitlines() if x.strip()]
        for r in recs:
            rows.append({**r, "episode_index": r["episode_index"] + base, "part": q.name})
        base += len(recs)
    lengths = [int(n) for n in LeRobotDatasetMetadata(f"local/{out}", root=final).episodes["length"]]
    if lengths != [r["frames"] for r in rows]:  # the sidecar must describe the merged episodes one for one
        raise RuntimeError(f"sidecar and merged dataset disagree: {len(lengths)} episodes vs {len(rows)} sidecar rows")
    (final / "meta" / "rc_episodes.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    cyan = [r["episode_index"] for r in rows if (r.get("clutter_plan") or {}).get("jig_rgb") is None]
    (final / "meta" / "cyan_episodes.json").write_text(json.dumps(cyan))
    VOL.commit()
    res = {"out": str(final), "episodes": len(rows), "frames": sum(lengths), "cyan_episodes": len(cyan),
           "cyan_frames": sum(lengths[i] for i in cyan), "seconds": round(time.time() - t0)}
    print(json.dumps(res))
    return res


@app.function(image=judged_train, volumes={"/vol": VOL}, cpu=16, memory=32768, timeout=3600)
def scan_videos(data: str = "eren_t1k") -> dict:
    """Find episodes with a frame the data loader cannot decode. LeRobot 0.7.0 asks the decoder for frame
    round(timestamp x the file's AVERAGE frame rate); when a file's average rate is a hair above the nominal one,
    the last frames of its last episode map past the end ("Invalid frame index=N ... must be less than N") and the
    run dies. Writes meta/short_videos.json {camera: [episodes]} and meta/cyan_ok_episodes.json (cyan fixture AND
    every frame of the three live cameras decodable)."""
    import json

    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
    from torchcodec.decoders import VideoDecoder

    root = Path(f"/vol/data/{data}")
    meta = LeRobotDatasetMetadata(f"local/{data}", root=root)
    frames: dict[str, tuple[int, float]] = {}
    short: dict[str, list[int]] = {}
    missing = 0
    for key in meta.video_keys:
        ends = meta.episodes[f"videos/{key}/to_timestamp"]
        for ep, end in enumerate(ends):
            path = str(root / meta.get_video_file_path(ep, key))
            if path not in frames:
                md = VideoDecoder(path).metadata
                frames[path] = (md.num_frames, md.average_fps)
            n, rate = frames[path]
            lack = round((end - 1.0 / meta.fps) * rate) - (n - 1)  # the episode's last frame, as the loader indexes it
            if lack > 0:
                short.setdefault(key, []).append(ep)
                missing = max(missing, lack)
    live = {e for k, v in short.items() if "goal" not in k for e in v}
    cyan = json.loads((root / "meta" / "cyan_episodes.json").read_text())
    ok = [e for e in cyan if e not in live]
    (root / "meta" / "short_videos.json").write_text(json.dumps(short))
    (root / "meta" / "cyan_ok_episodes.json").write_text(json.dumps(ok))
    VOL.commit()
    rates = sorted(r for _n, r in frames.values())
    res = {"video_files": len(frames), "average_rate_min_max": [rates[0], rates[-1]],
           "short_episodes_per_camera": {k: len(v) for k, v in short.items()},
           "most_frames_missing": missing, "cyan": len(cyan), "cyan_ok": len(ok)}
    print(json.dumps(res))
    return res


@app.function(image=judged_train, volumes={"/vol": VOL}, cpu=16, memory=32768, timeout=3600)
def probe_loader(data: str = "eren_t1k", episodes: str = "cyan_episodes.json", n: int = 3000) -> dict:
    """Read n random samples the way training does (episode subset, 50-step action window) and report every sample
    that fails to load: which episode, which frame of it, how long the episode is."""
    import json
    import random

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    root = Path(f"/vol/data/{data}")
    chosen = json.loads((root / "meta" / episodes).read_text()) if episodes else None
    ds = LeRobotDataset(f"local/{data}", root=root, episodes=chosen,
                        delta_timestamps={"action.clean": [i / 20 for i in range(50)]})
    lengths = [int(x) for x in ds.meta.episodes["length"]]
    rng = random.Random(0)
    fails, first = [], None
    frames = [int(x) for x in ds.hf_dataset["frame_index"]]
    eps = [int(x) for x in ds.hf_dataset["episode_index"]]
    ends = [k for k in range(len(ds)) if frames[k] >= lengths[eps[k]] - 2 or frames[k] == 0]  # every episode's edges
    for k in ends + rng.sample(range(len(ds)), min(n, len(ds))):
        row = ds.hf_dataset[k]
        ep, frame = int(row["episode_index"]), int(row["frame_index"])
        try:
            ds[k]
        except Exception as e:  # noqa: BLE001 - a probe: every failure is recorded and reported
            fails.append({"row": k, "episode": ep, "frame": frame, "length": lengths[ep], "error": repr(e)[:160]})
    bad = {f["episode"] for f in fails}  # the same list without the episodes that have an unreadable frame
    keep = [e for e in (chosen or range(ds.meta.total_episodes)) if e not in bad]
    (root / "meta" / (episodes.replace(".json", "_ok.json") if episodes else "all_episodes_ok.json")).write_text(json.dumps(keep))
    VOL.commit()
    res = {"rows": len(ds), "episodes": ds.num_episodes, "tried": len(ends) + min(n, len(ds)), "failed": len(fails),
           "fails": fails[:12], "from_end": sorted({f["length"] - 1 - f["frame"] for f in fails})[:12]}
    print(json.dumps(res))
    return res


@app.function(image=judged_train, volumes={"/vol": VOL}, cpu=16, memory=32768, secrets=[HF], timeout=4 * 3600)
def push_dataset(data: str, repo: str) -> dict:
    """A LeRobot dataset of the volume (/vol/data/<data>) to a PRIVATE Hugging Face dataset repository, as it is
    (meta/, data/, videos/ at the root), with a short card so the Hub shows it as a LeRobot dataset."""
    import json

    from huggingface_hub import HfApi

    root = Path(f"/vol/data/{data}")
    info = json.loads((root / "meta" / "info.json").read_text())
    api = HfApi()
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    card = ("---\nlicense: other\ntask_categories:\n- robotics\ntags:\n- LeRobot\nconfigs:\n- config_name: default\n"
            "  data_files: data/*/*.parquet\n---\n\n"
            f"# {data}\n\nReality Check (UR12e + Robotiq 2F-140) expert episodes recorded in the simulator, with the "
            "three cameras and the three goal views drawn by our photoreal renderer.\n\n"
            f"- episodes: {info['total_episodes']}, frames: {info['total_frames']}, tasks: {info.get('total_tasks')}, "
            f"{info['fps']} Hz, LeRobot {info.get('codebase_version')}\n"
            "- `action.clean` is the expert's intended joint target; `meta/photoreal_episodes.jsonl` holds each "
            "episode's rendering settings (hour, cloud, lights, camera jitter, exposure).\n")
    api.upload_file(path_or_fileobj=card.encode(), path_in_repo="README.md", repo_id=repo, repo_type="dataset")
    api.upload_large_folder(repo_id=repo, repo_type="dataset", folder_path=str(root), num_workers=12)
    files = api.list_repo_files(repo, repo_type="dataset")
    res = {"repo": repo, "files": len(files), "videos": sum(f.endswith(".mp4") for f in files)}
    print(json.dumps(res))
    return res


@app.local_entrypoint()
def push(data: str, repo: str):
    call = push_dataset.spawn(data, repo)  # wait-free: the upload must not depend on this computer staying awake
    print("spawned", call.object_id, "->", f"https://huggingface.co/datasets/{repo}")


@app.local_entrypoint()
def probe(data: str = "eren_t1k", episodes: str = "cyan_episodes.json", n: int = 3000):
    print(probe_loader.remote(data, episodes, n))


@app.local_entrypoint()
def scan(data: str = "eren_t1k"):
    print(scan_videos.remote(data))


@app.local_entrypoint()
def fetch_data(repo: str = "DAVE-realityhack/eren-beta-sim-t1k", out: str = "eren_t1k"):
    print(fetch_parts.remote(repo, out))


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


@app.function(image=judged_train, volumes={"/vol": VOL}, cpu=4, timeout=1800, secrets=[HF])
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
        snapshot_download("google/paligemma-3b-pt-224", local_dir=str(dst / "paligemma_tok"),
                          allow_patterns=["tokenizer*", "special_tokens_map.json", "added_tokens.json"])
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


@app.function(image=judged, volumes={"/vol": VOL}, gpu=["L40S", "A100-80GB", "H100"], cpu=8, memory=65536,
              timeout=1800)
def openloop(package: str, data: str = "eren_t1k", episode: int = 0, frames: str = "0,40,100"):
    """Open-loop check of a package: the contest wrapper's own prediction on frames of a training episode, next to
    the recorded action. Tells a model that has not learned from an action-convention mismatch in the wrapper."""
    import json
    import os
    import sys

    if os.path.islink("/weights"):
        os.remove("/weights")
    elif os.path.isdir("/weights"):
        os.rmdir("/weights")
    os.symlink(f"/vol/package/{package}", "/weights")  # FLUX packages name their parts by /weights paths
    env = {**os.environ, "RC_WEIGHTS_DIR": "/weights", "HF_HUB_OFFLINE": "1",
           "TRANSFORMERS_OFFLINE": "1", "PYTHONPATH": ""}
    r = subprocess.run([sys.executable, "/f/openloop.py", f"/vol/data/{data}", str(episode), frames], cwd="/tmp",
                       env=env, capture_output=True, text=True)
    lines = (r.stdout + r.stderr).splitlines()
    got = [ln for ln in lines if ln.startswith("RESULT ")]
    res = {"rc": r.returncode, "frames": json.loads(got[-1][7:]) if got else None,
           "dave_log": [ln for ln in lines if ln.startswith("[dave]")][:6], "tail": [] if got else lines[-25:]}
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
    .add_local_file(A / "manifest.json", "/repo/manifest.json", copy=True)
    .add_local_dir(A / "policy", "/repo/policy", copy=True, ignore=["**/__pycache__"])
)


def _score_impl(package: str, task: str, seeds: str, n_exec: int, safety: bool, packs: str = "",
                code: str = "", env: str = "") -> dict:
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
    # the engine, with every safety-box violation printed (the runner only says "protective_stop", not which limit)
    boot = ("import runpy, sys\nimport rc_engine.arm_limits as A\nplain = A.SafetyBox.check\n"
            "def check(self, data):\n    r = plain(self, data)\n    if r: print('SAFETYBOX', r[0], round(float(r[1]), 3), flush=True)\n    return r\n"
            "A.SafetyBox.check = check\nsys.argv = ['rc_engine'] + sys.argv[1:]\nrunpy.run_module('rc_engine', run_name='__main__')\n")
    eng = subprocess.Popen([sys.executable, "-c", boot, "--port", "8090", *eng_args], cwd="/pk/engine", env=eng_env,
                           stdout=open("/tmp/engine.log", "w"), stderr=subprocess.STDOUT)
    pol_env = {**base, "RC_WEIGHTS_DIR": "/weights", "PYTHONPATH": "/repo/rc_sdk:/repo", "DAVE_DEBUG_DIR": "/tmp/dbg"}
    if n_exec:
        pol_env["DAVE_N_EXEC_FORCE"] = str(n_exec)
    pol_env.update(kv.split("=", 1) for kv in env.split(",") if kv)  # wrapper settings, e.g. DAVE_N_REPLAN=32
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
    out["stops"] = [ln for ln in Path("/tmp/engine.log").read_text().splitlines() if ln.startswith("SAFETYBOX")]
    out["traces"] = {t.parent.name: t.read_text().splitlines() for t in sorted(Path("/tmp/dbg").glob("*/trace.txt"))}
    plog = Path("/tmp/policy.log").read_text().splitlines()
    out["policy_log"] = ([ln for ln in plog if "[dave]" in ln][:6] if not code
                         else [ln for ln in plog if "/act" not in ln and "readyz" not in ln][-12:])
    return out


@app.function(image=judged_score, volumes={"/vol": VOL, "/simvol": SIMVOL}, gpu=["L40S", "A10G", "L4", "A100-40GB"],
              cpu=8, memory=32768, timeout=3600)
def score_one(package: str, task: str, seeds: str, n_exec: int = 0, safety: bool = False, packs: str = "",
              code: str = "", env: str = "") -> dict:
    return _score_impl(package, task, seeds, n_exec, safety, packs, code, env)


@app.local_entrypoint()
def score(package: str, bank: str = "smoke", tasks: str = "bolt_to_tray,bolt_and_nut_to_fixture", n_exec: int = 0,
          safety: bool = False, per_container: int = 2, label: str = "", packs: str = "", code: str = "",
          env: str = ""):
    _score_local(package, bank, tasks, n_exec, safety, per_container, label, packs, code, env)


def _score_local(package: str, bank: str = "smoke", tasks: str = "bolt_to_tray,bolt_and_nut_to_fixture",
                 n_exec: int = 0, safety: bool = False, per_container: int = 2, label: str = "", packs: str = "",
                 code: str = "", env: str = ""):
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
    jobs = [(package, t, ",".join(str(s) for s in seeds[i:i + per_container]), n_exec, safety, packs, code, env)
            for t in tasks.split(",") for i in range(0, len(seeds), per_container)]
    res = list(score_one.starmap(jobs, return_exceptions=True))
    eps, errors, extra = [], [], []
    for r in res:
        if isinstance(r, Exception) or "error" in r:
            errors.append(str(r)[:600] if isinstance(r, Exception) else {k: r[k] for k in r if k != "episodes"})
            continue
        eps += r["episodes"]
        extra.append({k: r.get(k) for k in ("task", "seeds", "stops", "traces")})
    summary = {"package": package, "code": code, "bank": bank, "n_exec": n_exec, "safety": safety, "env": env,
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
                                                                    "errors": errors, "extra": extra}, indent=1))
    print(json.dumps(summary, indent=1))
    if errors:
        print("ERRORS", json.dumps(errors[:3], indent=1)[:3000])
