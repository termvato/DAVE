"""In-process scorer for E3 (camera-only Track C agent + held re-plan). Same loop and seeds as dev/run.py.

  E3_MODE=off|oracle|cam python e3/run_e3.py --task bolt_and_nut_to_fixture --seeds 0-7
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "dev"))
sys.path.insert(0, str(HERE.parent))
import sim  # noqa: E402
import run as R  # noqa: E402

import numpy as np  # noqa: E402

from rcpolicy.robot import Robot  # noqa: E402
from e3.agent_e3 import E3Agent  # noqa: E402


def measures(env):
    out = []
    for g in env.task.goals:
        ms = env.goal_measures(g)
        if ms is None:
            out.append((g.part, None))
            continue
        out.append((g.part, [(m.label, round(m.err * (1000 if "tilt" not in m.label and "align" not in m.label else 57.3), 2),
                              round(m.tol * (1000 if "tilt" not in m.label and "align" not in m.label else 57.3), 2))
                             for m in ms]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="bolt_and_nut_to_fixture")
    ap.add_argument("--seeds", default="0-3")
    ap.add_argument("--bdata", default="/home/termvato/VatoLabs/reality-check-hack/tracks/B_data")
    ap.add_argument("--segnet", default=str(HERE.parent / "data/segnet_v1.safetensors"))
    ap.add_argument("--mode", default=os.environ.get("E3_MODE", "oracle"))
    args = ap.parse_args()
    env = sim.make(args.task)
    robot = Robot(str(sim.ASSETS))
    log = print if os.environ.get("E3_VERBOSE") else (lambda *a, **k: None)
    from rcpolicy.perception import Perceiver
    from rcpolicy.segnet import Segmenter
    from rcpolicy.twin import Twin
    perc = Perceiver(robot, Segmenter(args.segnet), log=log)
    agent = E3Agent(robot, perc, log=log)
    agent.mode = args.mode
    agent.truth = lambda: sim.truth(env)
    if args.mode == "cam":
        from e3.inhand import estimate
        agent.estimator = estimate
    from e3.agent_e3 import E3Twin
    agent.twin = E3Twin(Twin(str(sim.ENGINE), args.bdata, log=log))
    rs = []
    for seed in R.parse_seeds(args.seeds):
        t0 = time.time()
        res, steps, t_act = R.run_episode(env, agent, seed, False, None)
        ev = env.last_eval
        r = dict(task=args.task, mode=args.mode, seed=seed, success=bool(res.success), score=round(res.score, 2),
                 steps=steps, quality=round(res.quality or 0, 3), limit=res.quality_limit, act_s=round(t_act, 1),
                 wall_s=round(time.time() - t0, 1), safety=os.environ.get("RC_SAFETY_STOP", ""),
                 meas=measures(env), e3=getattr(agent, "stats", []),
                 violations=ev.violations if ev else None)
        print(json.dumps(r, default=str), flush=True)
        rs.append(r)
    sc = [r["score"] for r in rs]
    qs = [r["quality"] for r in rs if r["success"]]
    print(f"TASK {args.task} mode={args.mode} n={len(sc)} success={sum(r['success'] for r in rs)}/{len(sc)} "
          f"mean_score={np.mean(sc):.2f} meanQ_success={np.mean(qs) if qs else 0:.3f} "
          f"steps={np.mean([r['steps'] for r in rs]):.0f} act_s_max={max(r['act_s'] for r in rs)}")


if __name__ == "__main__":
    main()
