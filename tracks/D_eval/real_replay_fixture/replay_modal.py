"""Open-loop replay of the organisers' real fixture-task episodes through a packaged build, on Modal.
Frame 0 of each episode (arm at home) is fed for every call, so the survey is the real home view.
Run: ultisim/.venv/bin/modal run tmp/rr/rr_modal.py --build-weights aym-c27base"""
import json
from pathlib import Path

import modal

ROOT = Path("/Users/aymeric/Documents/Code/DAVE")
JUDGED = "ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4"
image = (modal.Image.from_registry(JUDGED).entrypoint([])
         .add_local_dir(ROOT / "tmp" / __import__("os").environ.get("RR_TREE", "sub27d"), "/code", copy=True, ignore=["**/__pycache__"]))
app = modal.App("rc-aym-realreplay")
vol = modal.Volume.from_name("rc-track-d")
data = modal.Volume.from_name("rc-aym-data", create_if_missing=True)


dl_image = modal.Image.debian_slim().pip_install("huggingface_hub")


@app.function(image=dl_image, timeout=3000, volumes={"/data": data})
def fetch() -> str:
    import os
    from huggingface_hub import snapshot_download
    root = "/data/reality-check-dataset-v3"
    snapshot_download("w3joe/reality-check-dataset", repo_type="dataset", revision="v3.0", local_dir=root,
                      allow_patterns=["data/*", "meta/*", "videos/*"])
    data.commit()
    return str(sum(len(f) for _, _, f in os.walk(root)))


@app.function(image=dl_image, timeout=3000, volumes={"/vol": vol})
def fetch_w(rev: str) -> str:
    import os
    from huggingface_hub import snapshot_download
    root = f"/vol/builds/rr-w-{rev}/weights"
    if not os.path.isdir(root):
        snapshot_download("termvato/DAVE-policy", revision=rev, local_dir=root)
        vol.commit()
    return root + " " + str(sorted(f for f in os.listdir(root) if f.endswith(".safetensors")))


@app.function(image=image, gpu=["A10G", "L4"], cpu=4, memory=32768, timeout=3000, volumes={"/vol": vol, "/data": data})
def replay(eps: list, weights: str, calls: int, frame_at: int) -> list:
    import io, os, sys, time
    from contextlib import redirect_stdout
    import numpy as np
    root = "/data/reality-check-dataset-v3"
    os.environ["RC_WEIGHTS_DIR"] = f"/vol/builds/{weights}/weights"
    os.environ["RC_SCRATCH"] = "/tmp/rr_scratch"
    os.makedirs("/tmp/rr_scratch", exist_ok=True)
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ["HF_HUB_OFFLINE"] = "1"
    sys.path.insert(0, "/code")
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from rcpolicy.policy import CodePolicy
    ds = LeRobotDataset("w3joe/reality-check-dataset", root=root)
    pol = CodePolicy()
    pol.load()
    ep_from, ep_to = ds.meta.episodes["dataset_from_index"], ds.meta.episodes["dataset_to_index"]
    tasks = ds.meta.tasks
    out = []
    for e in eps:
        lo, hi = int(ep_from[e]), int(ep_to[e])

        def frame(i):
            it = ds[i]
            return it, {c: (it[f"observation.images.{c}"].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
                        for c in ("wrist", "left", "right")}
        last, goal = frame(hi - 1)
        instr = tasks.index[int(last["task_index"])]
        it, img = frame(min(hi - 1, lo + frame_at))
        st = it["observation.state"].numpy()
        buf, step, t0 = io.StringIO(), 0, time.time()
        with redirect_stdout(buf):
            for _ in range(calls):
                obs = {"episode_id": f"real{e}", "step": step, "task_id": "real", "instruction": instr,
                       "images_np": img, "goal_np": goal,
                       "proprio": {"joint_pos": st[:6].tolist(), "joint_vel": it["observation.velocity"].numpy().tolist(),
                                   "gripper": float(st[6]), "ee_pos": [0.0, 0.0, 0.0], "ee_quat": [1.0, 0.0, 0.0, 0.0]}}
                step += max(1, len(pol.act(obs)["actions"]))
        out.append({"ep": e, "task": int(last["task_index"]), "instruction": instr, "gripper0": float(st[6]),
                    "q0": [round(float(x), 4) for x in st[:6]], "s": round(time.time() - t0, 1), "log": buf.getvalue()})
        print("ep", e, int(last["task_index"]), f"{time.time() - t0:.0f}s", flush=True)
    return out


@app.local_entrypoint()
def main(build_weights: str = "aym-c27base", calls: int = 10, frame_at: int = 0, only: str = "", tag: str = "f0", all_eps: bool = False):
    eps = json.loads((ROOT / "tmp" / "rr" / "eps.json").read_text())
    if all_eps:
        eps = list(range(90))
    if only:
        eps = [int(x) for x in only.split(",")]
    print('files', fetch.remote())
    if build_weights.startswith('rr-w-'):
        print(fetch_w.remote(build_weights[5:]))
    chunks = [eps[i::3] for i in range(3) if eps[i::3]]
    res = []
    for rows in replay.starmap([(c, build_weights, calls, frame_at) for c in chunks]):
        res += rows
    (ROOT / "tmp" / "rr" / f"replay_{tag}.json").write_text(json.dumps(sorted(res, key=lambda r: r["ep"])))
    print("written", len(res))


@app.function(image=image, cpu=2, memory=8192, timeout=1200, volumes={"/data": data})
def frames(eps: list, at: int) -> dict:
    import cv2, numpy as np
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ds = LeRobotDataset("w3joe/reality-check-dataset", root="/data/reality-check-dataset-v3")
    ep_from = ds.meta.episodes["dataset_from_index"]
    out = {}
    for e in eps:
        it = ds[int(ep_from[e]) + at]
        img = (it["observation.images.wrist"].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        out[e] = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))[1].tobytes()
    return out


@app.local_entrypoint()
def grab(only: str = "33,40", at: int = 0):
    for e, b in frames.remote([int(x) for x in only.split(",")], at).items():
        (ROOT / "tmp" / "rr" / f"wrist_ep{e}_f{at}.jpg").write_bytes(b)
