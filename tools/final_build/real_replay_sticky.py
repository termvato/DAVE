"""Replay the organisers' REAL episodes (all three cameras + joints) through the full packaged policy, open loop.

The recorded frames do not react to our actions, so this is not a score. It checks that on real data the policy
detects the real arm, every sim-only feature (side cameras, MV2, goal-side, R2C, fixer, twin) either works or falls
back, and nothing raises. The goal image is the episode's last frame (the real recordings carry no goal render).

  env -u PYTHONPATH .venv/bin/python tracks/D_eval/real_replay.py --repo <bNN/repo> --weights <bNN/weights> --eps 0,10,20
"""
from __future__ import annotations

import argparse
import io
import os
import re
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

ROOT = Path("/home/termvato/VatoLabs/reality-check-hack")


_FIRST = 0

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default=str(ROOT / "data" / "reality-check-dataset"))
    ap.add_argument("--eps", default="0,15,30,45,60,75")
    ap.add_argument("--steps", type=int, default=240)
    a = ap.parse_args()
    os.environ["RC_WEIGHTS_DIR"] = a.weights
    os.environ.setdefault("RC_SCRATCH", "/tmp/claude-1000/rr_scratch")
    Path(os.environ["RC_SCRATCH"]).mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MUJOCO_GL", "egl")
    sys.path.insert(0, a.repo)
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from rcpolicy.policy import CodePolicy

    ds = LeRobotDataset("w3joe/reality-check-dataset", root=a.data)
    pol = CodePolicy()
    pol.load()
    ep_from = ds.meta.episodes["dataset_from_index"]
    ep_to = ds.meta.episodes["dataset_to_index"]
    tasks = ds.meta.tasks
    bad = 0
    for e in [int(x) for x in a.eps.split(",")]:
        lo, hi = int(ep_from[e]), int(ep_to[e])

        def frame(i):
            it = ds[i]
            img = {c: (it[f"observation.images.{c}"].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
                   for c in ("wrist", "left", "right")}
            return it, img
        last, goal = frame(hi - 1)
        instr = tasks.index[int(last["task_index"])] if hasattr(tasks, "index") else str(last.get("task", ""))
        buf = io.StringIO()
        t0 = time.time()
        n = 0
        with redirect_stdout(buf):
            step = 0
            i = lo
            while step < a.steps and i < hi:
                it, img = frame(i)
                st = it["observation.state"].numpy()
                obs = {"episode_id": f"real{e}", "step": step, "task_id": "real", "instruction": instr,
                       "images_np": img, "goal_np": goal,
                       "proprio": {"joint_pos": ([st[0] + 0.2] + st[1:6].tolist() if (step == 0 and e != _FIRST) else st[:6].tolist()), "joint_vel": it["observation.velocity"].numpy().tolist(),
                                   "gripper": (0.0 if (step == 0 and e != _FIRST) else float(st[6])), "ee_pos": [0.0, 0.0, 0.0], "ee_quat": [1.0, 0.0, 0.0, 0.0]}}
                out = pol.act(obs)
                k = max(1, len(out["actions"]))
                step += k
                i += k
                n += 1
        log = buf.getvalue()
        errs = log.count("act error") + log.count("Traceback")
        bad += errs
        keys = ["real arm", "sidecam", "side", "MV2", "goalside", "fallback", "nominal", "dropped", "twin", "fixer"]
        hits = {k: len(re.findall(k, log, flags=re.I)) for k in keys}
        print(f"ep {e}: '{instr[:60]}' calls {n} steps {step} {time.time() - t0:.0f}s errors {errs} hits {hits}")
        for ln in log.splitlines():
            if "act error" in ln or "Error" in ln or "real arm" in ln:
                print("   ", ln[:220])
        Path(f"/tmp/claude-1000/rr_ep{e}.log").write_text(log)
    print("TOTAL errors", bad)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
