"""Per-frame camera poses of a Stray Scanner capture in the world frame, from its arkit_to_world registration.

    uv run python -I cameras_world.py <capture dir> <registration json> <out json>
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stray import POSE_TO_CV, read_odometry  # noqa: E402

capture, reg, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
A = np.asarray(json.loads(reg.read_text())["arkit_to_world"])
frames = []
for o in read_odometry(capture):
    M = A @ o["T_wc"] @ POSE_TO_CV
    fx, fy, cx, cy = o["K"]
    frames.append({"frame": o["frame"], "timestamp": o["timestamp"], "cam_to_world_opencv": M.tolist(),
                   "fx": fx, "fy": fy, "cx": cx, "cy": cy})
out.write_text(json.dumps({"description": "per-frame camera-to-world (OpenCV axes) in the metric world frame",
                           "width": 1920, "height": 1440, "frames": frames}))
print(f"{len(frames)} frames -> {out}")
