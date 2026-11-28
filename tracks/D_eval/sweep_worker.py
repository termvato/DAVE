"""In-container runner for the build-5 parameter sweep: Track C's dev/run.py episode loop with settings overridden
from outside (env vars, B's experts.P attributes, Agent / Perceiver defaults). Track C's code is not edited.

  python sweep_worker.py --task T --seeds 0-7 --over '{"P.v_near": 0.3, "env:SK_SETTLE": "4"}' --bdata D --segnet F
Prints one JSON line per episode.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--task", required=True)
ap.add_argument("--seeds", default="0-7")
ap.add_argument("--over", default="{}")
ap.add_argument("--bdata", required=True)
ap.add_argument("--segnet", required=True)
ap.add_argument("--cdir", default="/c")
args = ap.parse_args()
over = json.loads(args.over)
for k, v in over.items():
    if k.startswith("env:"):
        os.environ[k[4:]] = str(v)

sys.path.insert(0, f"{args.cdir}/dev")
sys.path.insert(0, args.cdir)
import run as R  # noqa: E402  (Track C's dev/run.py)
import sim  # noqa: E402

sys.path.insert(0, args.bdata)
import experts  # noqa: E402  (the same module object the twin imports later)
from rcpolicy.agent import Agent  # noqa: E402
from rcpolicy.perception import Perceiver  # noqa: E402
from rcpolicy.robot import Robot  # noqa: E402
from rcpolicy.segnet import Segmenter  # noqa: E402
from rcpolicy.twin import Twin  # noqa: E402

for k, v in over.items():
    if k.startswith("P."):
        assert hasattr(experts.P, k[2:]), k
        setattr(experts.P, k[2:], type(getattr(experts.P, k[2:]))(v))
    elif k == "agent.robust_k":
        Agent._robust.__defaults__ = (int(v),)
    elif k == "perc.refine_h":
        Perceiver.refine.__defaults__ = (float(v), None)
    elif k == "agent.budget":
        Agent.budget_left = lambda self, _b=float(v): _b - self.act_time
    elif not k.startswith("env:"):
        raise SystemExit(f"unknown override {k}")

env = sim.make(args.task)
robot = Robot(str(sim.ASSETS))
quiet = lambda *a, **k: None  # noqa: E731
agent = Agent(robot, Perceiver(robot, Segmenter(args.segnet), log=quiet), log=quiet)
agent.twin = Twin(str(sim.ENGINE), args.bdata, log=quiet)
for seed in R.parse_seeds(args.seeds):
    t0 = time.time()
    err = None
    try:
        res, steps, t_act = R.run_episode(env, agent, seed, False, None)
    except Exception as exc:  # noqa: BLE001
        print(json.dumps(dict(task=args.task, seed=seed, error=repr(exc)[:300])), flush=True)
        continue
    lim = getattr(res, "limits", None) or {}
    stop = lim.get("protective_stop")
    print(json.dumps(dict(task=args.task, seed=seed, success=bool(res.success), score=round(float(res.score), 3),
                          steps=steps, quality=round(float(res.quality or 0), 4), act_s=round(t_act, 2),
                          wall_s=round(time.time() - t0, 1), stop=stop, peaks=lim.get("safety_peaks"))), flush=True)
