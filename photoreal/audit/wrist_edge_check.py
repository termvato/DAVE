"""Table near-edge row in the wrist image at the home pose (real: 281.2 px at the centre column, edge_curvature.py)
for a wrist camera mount (calib_wrist*.json) and a table near-edge x (cell.json 0.089; 0.082 if scaled by 1/1.0842)."""
import json
import sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from common import *  # noqa: E402,F403

s = Sim()
m = s.m
wid = m.camera("wrist").id
tid = m.geom("table").id
for tag in [None] + sys.argv[1:]:
    if tag:
        c = json.loads((TMP / f"{tag}.json").read_text())
        m.cam_pos[wid], m.cam_quat[wid], m.cam_fovy[wid] = c["cam_pos_in_body"], c["cam_quat_in_body"], c["fovy"]
    for shift in (0.0, -0.007):
        m.geom_pos[tid][0] += shift
        s.set_state(states(0)[0])
        lab = s.segment("wrist")
        col = np.where(lab[:, 320] == 3)[0]
        print(f"{tag or 'organisers'}: table near edge x {0.089 + shift:.3f} -> edge row {col.max() + 1}")
        m.geom_pos[tid][0] -= shift
