"""Side camera refined on the robot silhouette AND the fixture at a given pose (default cell.json nominal),
to test whether one camera pose explains both (is the fixture where cell.json says, relative to the robot?).

Fixture term: IoU of the sim fixture mask against the cyan mask of the median real frame (arm and people
removed by the median). Score = robot soft IoU + 0.5 * fixture IoU.

    uv run --with opencv-python python audit/calib_side_joint.py right [--fx 0.548 --fy 0.009 --fyaw -90]
"""
import argparse
import json
import sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import cv2  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
from calib_side import SH, SW, Scorer, pose_from, real_masks  # noqa: E402
from common import *  # noqa: E402,F403
from fixture_masks import fixture_mask  # noqa: E402
from rc_engine import cell  # noqa: E402
from tape_check import median_frame  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("cam")
nom = cell.FIXTURE_NOMINAL
ap.add_argument("--fx", type=float, default=nom["xy"][0])
ap.add_argument("--fy", type=float, default=nom["xy"][1])
ap.add_argument("--fyaw", type=float, default=nom["yaw_deg"])
ap.add_argument("--tag", default="nominal")
a = ap.parse_args()
sim = Sim(SW, SH)
picks, fg, ignore = real_masks(a.cam, 12, sim)
n = len(picks)
sc = Scorer(sim, a.cam, picks, fg, ignore, 0.0, list(range(0, n, 6)))
med = median_frame(a.cam)
fm = cv2.resize(fixture_mask(med), (SW, SH), interpolation=cv2.INTER_NEAREST) > 0
sim.set_fixture(a.fx, a.fy, a.fyaw)
park = states(70)[0]


def fix_iou(p):
    pos, R = pose_from(p, sc.base_pos, sc.base_R)
    sim.set_camera(a.cam, pos, R, sc.base_fovy)
    sim.set_state(park)
    s = sim.segment(a.cam) == 2
    sim.set_camera(a.cam, sc.base_pos, sc.base_R, sc.base_fovy)
    return float((s & fm).sum() / max((s | fm).sum(), 1))


def total(p):
    return sc.score(p) + 0.5 * fix_iou(p)


p0 = np.zeros(6)
simplex = [p0] + [p0 + np.eye(6)[i] * ([1.5] * 3 + [30] * 3)[i] for i in range(6)]
r = minimize(lambda p: -total(p), p0, method="Nelder-Mead",
             options={"initial_simplex": np.array(simplex), "xatol": 0.05, "fatol": 1e-4, "maxfev": 500})
robot_only = json.loads((TMP / f"calib_{a.cam}_lag0.json").read_text())
p_ro = np.array(robot_only["params_cam_frame"]["rot_deg"] + robot_only["params_cam_frame"]["trans_mm"])
out = {"camera": a.cam, "fixture": [a.fx, a.fy, a.fyaw],
       "cell_json": {"robot_iou": sc.score(p0), "fixture_iou": fix_iou(p0)},
       "robot_only_fit": {"robot_iou": sc.score(p_ro), "fixture_iou": fix_iou(p_ro)},
       "joint_fit": {"robot_iou": sc.score(r.x), "fixture_iou": fix_iou(r.x), "rot_deg": r.x[:3].tolist(),
                     "trans_mm": r.x[3:].tolist()}}
pos, R = pose_from(r.x, sc.base_pos, sc.base_R)
out["joint_fit"].update({"world_pos": pos.tolist(), "world_R_cols_xyz": R.tolist(), "fovy": sc.base_fovy})
(TMP / f"joint_{a.cam}_{a.tag}.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: v for k, v in out.items()}, indent=0)[:1500])
