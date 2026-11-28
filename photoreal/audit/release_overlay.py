"""Release frames with refined side cameras: sim gripper (FK, red), fixture at cell.json nominal (green) and
shifted 46 mm toward the robot (magenta), on the real frames."""
import json
import sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import cv2  # noqa: E402
from PIL import Image  # noqa: E402
from common import *  # noqa: E402,F403

s = Sim()
for cam in ("left", "right"):
    c = json.loads((TMP / f"calib_{cam}_lag0.json").read_text())
    s.set_camera(cam, np.array(c["world_pos"]), np.array(c["world_R_cols_xyz"]), c["fovy"])
rows = []
for ep, f in [(78, 184), (81, 165), (87, 193), (89, 327)]:
    st = states(ep)
    row = []
    for cam in ("left", "right"):
        o = frames(ep, cam, [f])[0].copy()
        for fx, col in ((0.594, (0, 255, 0)), (0.548, (255, 0, 255))):
            s.set_fixture(fx, 0.009, -90.0)
            s.set_state(st[f])
            lab = s.segment(cam)
            o[cv2.Canny((lab == 2).astype(np.uint8) * 255, 50, 150) > 0] = col
        o[cv2.Canny((lab == 1).astype(np.uint8) * 255, 50, 150) > 0] = (255, 0, 0)
        cv2.putText(o, f"ep {ep} f {f}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        row.append(o)
    rows.append(np.concatenate(row, 1))
Image.fromarray(np.concatenate(rows, 0)).save(TMP / "release_overlay.png")
