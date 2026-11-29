"""Project the FK pad midpoint at release (red cross) and the fixture seats (nominal green, shifted magenta)
into the refined right/left cameras on the real release frames."""
import json
import sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import cv2  # noqa: E402
from PIL import Image  # noqa: E402
from common import *  # noqa: E402,F403
from tape_check import project  # noqa: E402

spec = json.loads((HERE.parent.parent / "reality-check-contestant-pack/reality-check-practice/engine/rc_engine/assets/fixture/fixture_v3.json").read_text())
seats = {b["id"]: (np.array(b["xy"]) / 1000, (115 if b["kind"] == "bore" else b["floor_z"]) / 1000)
         for b in spec["bores"] + spec["hex_pockets"]}
s = Sim()
pads = [s.m.geom("gripper/right_pad1").id, s.m.geom("gripper/left_pad1").id]
cams = {c: json.loads((TMP / f"calib_{c}_lag0.json").read_text()) for c in ("left", "right")}
rel = {r["ep"]: r for r in json.loads((TMP / "release_points.json").read_text())}
rows = []
for ep in (78, 81, 87, 89, 47, 55):
    f = rel[ep]["frame"] - 1
    st = states(ep)
    s.set_state(st[f])
    mid = s.d.geom_xpos[pads].mean(0)
    row = []
    for cam in ("left", "right"):
        c = cams[cam]
        pos, R, fovy = np.array(c["world_pos"]), np.array(c["world_R_cols_xyz"]), c["fovy"]
        o = frames(ep, cam, [f])[0].copy()
        for fx, col in ((0.594, (0, 255, 0)), (0.548, (255, 0, 255))):
            for k, (xy, z) in seats.items():
                w = np.array([fx + xy[1], 0.009 - xy[0], 0.115])
                uv, _ = project(pos, R, fovy, w[None])
                cv2.circle(o, tuple(int(v) for v in uv[0]), 4, col, -1)
        # pad midpoint and its vertical drop line to the block top
        for z in np.linspace(mid[2], 0.115, 12):
            uv, _ = project(pos, R, fovy, np.array([[mid[0], mid[1], z]]))
            cv2.circle(o, tuple(int(v) for v in uv[0]), 2, (255, 0, 0), -1)
        cv2.putText(o, f"ep {ep} f {f} {rel[ep]['seat']}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        row.append(o)
    rows.append(np.concatenate(row, 1))
Image.fromarray(np.concatenate(rows, 0)).save(TMP / "release_points_img.png")
