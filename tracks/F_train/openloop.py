"""Open-loop check of a packaged policy: the contest wrapper's own prediction on frames of a training episode,
next to the recorded action. Tells a model that has not learned from an action-convention mismatch in the wrapper.
Runs inside a container that has the package at /weights and the policy code at /repo (modal_train.py, modal_flux.py).

  python openloop.py DATA_ROOT EPISODE FRAMES        e.g.  /vol/data/eren_t1k 0 0,40,100
"""
from __future__ import annotations

import base64
import io
import json
import sys
import time

import numpy as np

sys.path[:0] = ["/repo/rc_sdk", "/repo"]
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402
from PIL import Image  # noqa: E402
from policy.dave_smolvla import DaveSmolVLA  # noqa: E402


def jpg(x) -> str:
    buf = io.BytesIO()
    Image.fromarray((x.permute(1, 2, 0).numpy() * 255).astype(np.uint8)).save(buf, "JPEG", quality=95)
    return base64.b64encode(buf.getvalue()).decode()


def main(root: str, episode: int, frames: list[int]) -> None:
    ds = LeRobotDataset(f"local/{root.rstrip('/').split('/')[-1]}", root=root, episodes=[episode])
    policy = DaveSmolVLA()
    policy.load()
    act = np.asarray(ds.hf_dataset["action.clean"], dtype=np.float64)
    out = []
    for t in frames:
        if t >= len(ds):
            continue
        it = ds[t]
        st = it["observation.state"].numpy().astype(np.float64)
        obs = {"proprio": {"joint_pos": st[:6].tolist(), "joint_vel": [0.0] * 6, "gripper": float(st[6])},
               "instruction": it["task"],
               "images": {k: jpg(it["observation.images." + k]) for k in ("wrist", "left", "right")}}
        t0 = time.perf_counter()
        a = policy._infer(obs, it["task"])
        row = {"t": t, "task": it["task"], "infer_ms": round((time.perf_counter() - t0) * 1000),
               "state": np.round(st, 3).tolist()}
        for k in (0, 15):
            if t + k < len(act):
                row[f"pred_{k}"] = np.round(a[k], 3).tolist()
                row[f"true_{k}"] = np.round(act[t + k], 3).tolist()
        n = min(16, len(act) - t)
        row["mean_abs_joint_err_16"] = round(float(np.abs(a[:n, :6] - act[t:t + n, :6]).mean()), 4)
        row["mean_abs_move_true_16"] = round(float(np.abs(act[t:t + n, :6] - st[:6]).mean()), 4)
        out.append(row)
    print("RESULT", json.dumps(out))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), [int(x) for x in sys.argv[3].split(",")])
