"""Contact sheet of an npz episode: one row per camera, columns = first frame of each expert phase + last frame.

env -u PYTHONPATH .venv/bin/python isaac_standin/contact_sheet.py EP.npz OUT.png
"""
import sys

import numpy as np
from PIL import Image

NAMES = ["approach", "look", "descend", "close", "lift", "transit", "pause", "insert", "release", "retreat", "home",
         "done", "retry", "fail"]
d = np.load(sys.argv[1])
ph = d["phase"]
idx = [0] + [i for i in range(1, len(ph)) if ph[i] != ph[i - 1]]
extra = [i + 4 for i in idx if i + 4 < len(ph)]
idx = sorted(set(idx + extra + [len(ph) - 1]))
cams = [k for k in ("img_wrist_cam", "img_left_cam", "img_right_cam") if k in d]
rows = [np.concatenate([d[c][i] for i in idx], axis=1) for c in cams]
Image.fromarray(np.concatenate(rows, axis=0)).save(sys.argv[2])
print("frames", idx, [NAMES[ph[i]] for i in idx], "T", len(ph), "success", d.get("success"))
