"""Side-camera detections at the survey pose, as the policy sees them (SideViews, dual segmenter, wrist fixture fit),
vs sim truth. Prints every fused detection with its nearest true part, and every true part the side views miss.

  python dev/side_eval2.py --tasks s_wash_ypos_tray --seeds 0-7
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sim  # noqa: E402

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from rcpolicy.segnet import Segmenter, DualSegmenter  # noqa: E402
from rcpolicy import sidecam, views  # noqa: E402
from rcpolicy.robot import Robot  # noqa: E402
from rcpolicy.perception import fit_fixture_any  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="s_wash_ypos_tray")
    ap.add_argument("--seeds", default="0-3")
    ap.add_argument("--pose", default="survey", choices=["survey", "survey2", "home"])
    args = ap.parse_args()
    from run import parse_seeds
    segm = DualSegmenter(Segmenter("data/segnet_v1.safetensors"), Segmenter("data/segnet_v3.safetensors"))
    robot = Robot(str(sim.ASSETS))
    for task in args.tasks.split(","):
        env = sim.make(task)
        for s in parse_seeds(args.seeds):
            env.reset(s)
            d = env.data
            tr = sim.truth(env)
            if args.pose != "home":
                q = views.survey_q(robot, views.SURVEY_TCP if args.pose == "survey" else views.SURVEY2_TCP)
                d.qpos[:6] = q
                mujoco.mj_forward(env.model, d)
            qs = views.survey_q(robot)
            d2 = d
            img = env._grab(d2, "wrist", (640, 360))
            cp, cR = robot.wrist_cam(d.qpos[:6].copy())
            fixture, _ = fit_fixture_any(img, segm.plain(img), robot.K_wrist, cp, cR)
            obs = {"images_np": {c: env._grab(d, c, (640, 360)) for c in ("left", "right")}}
            sv = sidecam.SideViews(segm, log=lambda m: None)
            vw = sv.views(obs, fixture, sidecam._get_image)
            dets = sidecam.fuse(vw)
            tp = {n: p for n, p in tr["parts"].items()}
            out = []
            for x in dets:
                dd = {n: float(np.linalg.norm(p["pos"][:2] - x["xy"])) for n, p in tp.items()}
                n = min(dd, key=dd.get) if dd else None
                out.append(dict(xy=np.round(x["xy"], 3).tolist(), by=x["seen_by"], px=x["px"], rob=x["touches_robot"],
                                near=n, err_mm=round(1000 * dd[n]) if n else None,
                                pid=tp[n]["part_id"] if n else None))
            miss = [(n, p["part_id"], np.round(p["pos"][:2], 3).tolist()) for n, p in tp.items()
                    if not any(np.linalg.norm(p["pos"][:2] - x["xy"]) < 0.05 for x in dets)]
            print(json.dumps(dict(task=task, seed=s, cal={c: (None if v is None else "ok") for c, v in sv.cal.items()},
                                  dets=out, missed=miss)), flush=True)


if __name__ == "__main__":
    main()
