"""Outline the sim table (blue), pedestal (yellow), fixture (green) and robot at frame 0 (red) on the real median
frame (people and arm motion removed), for the cell.json and the refined side-camera poses.

    uv run --with opencv-python python audit/static_overlay.py [--calib _lag0]
"""
import argparse
import json
import sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import cv2  # noqa: E402
from PIL import Image  # noqa: E402
from common import *  # noqa: E402,F403
from tape_check import median_frame  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--calib", default="")
a = ap.parse_args()
s = Sim()
s.set_state(states(70)[0])
rows = []
for cam in ("left", "right"):
    tiles = []
    for tag in ("", a.calib):
        if tag:
            c = json.loads((TMP / f"calib_{cam}{tag}.json").read_text())
            s.set_camera(cam, np.array(c["world_pos"]), np.array(c["world_R_cols_xyz"]), c["fovy"])
        o = median_frame(cam).copy()
        lab = s.segment(cam)
        for v, col in ((3, (60, 120, 255)), (4, (255, 220, 0)), (2, (0, 255, 0)), (1, (255, 0, 0))):
            o[cv2.Canny((lab == v).astype(np.uint8) * 255, 50, 150) > 0] = col
        cv2.putText(o, f"{cam} {'refined' if tag else 'cell.json'}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        tiles.append(o)
        if not a.calib:
            break
    s.nominal()
    rows.append(np.concatenate(tiles, 1))
Image.fromarray(np.concatenate(rows, 0)).save(TMP / f"static_overlay{a.calib}.png")
