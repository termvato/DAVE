"""Camera vs joint-state timing: robot-silhouette IoU against a lag (frames, 50 ms each) applied to the joint
states, on fast-motion frames of the policy-rollout episodes, with the refined side-camera poses.

    uv run --with opencv-python python audit/lag_test.py right
"""
import json
import sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from calib_side import SH, SW, Scorer, real_masks  # noqa: E402
from common import *  # noqa: E402,F403

cam = sys.argv[1]
sim = Sim(SW, SH)
c = json.loads((TMP / f"calib_{cam}_lag0.json").read_text())
sim.set_camera(cam, np.array(c["world_pos"]), np.array(c["world_R_cols_xyz"]), c["fovy"])
picks, fg, ignore = real_masks(cam, 12, sim)
speed = []
for ep, f in picks:
    v = velocities(ep)
    speed.append(np.linalg.norm(v[f, :6]))
speed = np.array(speed)
fast = [i for i in range(len(picks)) if speed[i] > np.quantile(speed, 0.75)]
print(f"{cam}: {len(fast)} fast frames, joint speed {np.median(speed[fast]):.2f} rad/s median")
res = {}
for lag in [-3, -2, -1, 0, 1, 2, 3, 4, 6]:
    sc = Scorer(sim, cam, picks, fg, ignore, lag=lag, use_frames=fast)
    res[lag] = sc.score(np.zeros(6))
    print(f"  lag {lag:+d} frames ({lag*50:+d} ms): IoU {res[lag]:.4f}", flush=True)
(TMP / f"lag_{cam}.json").write_text(json.dumps(res, indent=1))
