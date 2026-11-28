"""Render survey-pose wrist views (+ GT segmentation and truth) for perception development.

  python dev/gen_views.py --task bolt_and_nut_to_fixture --seeds 0-39 --out data/views
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sim  # noqa: E402
import seg  # noqa: E402

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from rcpolicy.robot import Robot  # noqa: E402
from rcpolicy import views  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="bolt_and_nut_to_fixture")
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--out", default="data/views")
    ap.add_argument("--pose", default="survey")
    args = ap.parse_args()
    from run import parse_seeds
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    env = sim.make(args.task)
    robot = Robot(str(sim.ASSETS))
    q = views.survey_q(robot)
    for s in parse_seeds(args.seeds):
        raw = env.reset(s)
        goal = env.spec.episode_goal.frames()
        d = env.data
        home_imgs = dict(raw.images)
        home_seg = {c: seg.render_seg(env, c) for c in ("wrist", "left", "right")}
        d.qpos[:6] = q
        mujoco.mj_forward(env.model, d)
        img = env._grab(d, "wrist", (640, 360))
        sg = seg.render_seg(env, "wrist")
        rec = dict(task=args.task, seed=s, instruction=env.spec.instruction, survey_q=q, survey=img, survey_seg=sg,
                   home=home_imgs, home_seg=home_seg, goal=dict(goal), truth=sim.truth(env),
                   names=list(env.part_body),
                   side_cams={c: (d.cam_xpos[env.model.camera(c).id] - [0, 0, sim.BASE_Z],
                                  d.cam_xmat[env.model.camera(c).id].reshape(3, 3).copy()) for c in ("left", "right")})
        with open(out / f"{args.task}_{s:04d}.pkl", "wb") as f:
            pickle.dump(rec, f)
        print(s, flush=True)


if __name__ == "__main__":
    main()
