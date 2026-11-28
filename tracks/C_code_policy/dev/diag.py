"""Run camera-only twin episodes and print perception vs truth plus agent log lines."""
import sys
sys.path.insert(0, "dev")
import numpy as np
import run, sim
from rcpolicy.robot import Robot
from rcpolicy.perception import Perceiver
from rcpolicy.segnet import Segmenter
from rcpolicy.agent import Agent
from rcpolicy.twin import Twin

task = sys.argv[1]
seeds = run.parse_seeds(sys.argv[2])
seg = sys.argv[3] if len(sys.argv) > 3 else "data/segnet_v1.safetensors"
env = sim.make(task)
robot = Robot(str(sim.ASSETS))
logs = []
perc = Perceiver(robot, Segmenter(seg), log=logs.append)
ag = Agent(robot, perc, log=logs.append)
ag.twin = Twin(str(sim.ENGINE), "/home/termvato/VatoLabs/reality-check-hack/tracks/B_data", log=logs.append)
for seed in seeds:
    logs.clear()
    env.reset(seed)
    t0 = sim.truth(env)
    res, steps, _ = run.run_episode(env, ag, seed, False)
    print("SEED", seed, res.success, round(res.score, 1), steps)
    for k, v in t0["parts"].items():
        if not k.startswith("clutter"):
            print("  truth", k, v["part_id"], np.round(v["pos"], 3).tolist(), "axis", np.round(v["rot"][:, 0], 2).tolist())
    for l in logs:
        if any(w in l for w in ("parts", "refine", "twin plan", "diverged", "goals", "occupied", "error")):
            print("   ", l[:260])
