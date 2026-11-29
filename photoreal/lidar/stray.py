"""Reading a Stray Scanner capture: poses, intrinsics, depth, confidence, colour frames."""
from pathlib import Path

import cv2
import numpy as np

# ARKit camera axes (x right, y up, z back) -> OpenCV camera axes (x right, y down, z forward).
ARKIT_TO_CV = np.diag([1.0, -1.0, -1.0, 1.0])
# Stray Scanner's odometry.csv rotations are already in the OpenCV camera convention (checked by
# fuse.check_convention: frame pairs agree to about 1 cm without a flip, 30 cm off with ARKIT_TO_CV).
POSE_TO_CV = np.eye(4)
# ARKit world (y up) -> z-up world, the same turn as the organisers' Scaniverse scans: (x, y, z) -> (x, -z, y).
YUP_TO_ZUP = np.array([[1.0, 0, 0, 0], [0, 0, -1.0, 0], [0, 1.0, 0, 0], [0, 0, 0, 1.0]])
RGB_SIZE = (1920, 1440)


def quat_to_rot(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    x, y, z, w = qx, qy, qz, qw
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def read_odometry(folder: Path) -> list[dict]:
    """Per frame: timestamp, frame index, camera-to-world 4x4 as stored (ARKit world, y up), fx fy cx cy at 1920 x 1440."""
    rows = []
    lines = (folder / "odometry.csv").read_text().strip().splitlines()
    for line in lines[1:]:
        f = [s.strip() for s in line.split(",")]
        pose = np.eye(4)
        pose[:3, :3] = quat_to_rot(*map(float, f[5:9]))
        pose[:3, 3] = list(map(float, f[2:5]))
        rows.append({"timestamp": float(f[0]), "frame": int(f[1]), "T_wc": pose,
                     "K": tuple(map(float, f[9:13]))})
    return rows


def read_depth(folder: Path, frame: int) -> tuple[np.ndarray, np.ndarray]:
    """(depth in metres, confidence) at 256 x 192."""
    d = cv2.imread(str(folder / "depth" / f"{frame:06d}.png"), cv2.IMREAD_UNCHANGED)
    c = cv2.imread(str(folder / "confidence" / f"{frame:06d}.png"), cv2.IMREAD_UNCHANGED)
    if d is None or c is None:
        raise FileNotFoundError(f"depth or confidence missing for frame {frame}")
    return d.astype(np.float32) / 1000.0, c


def read_frames(folder: Path):
    """Yield RGB frames (H x W x 3 uint8) of rgb.mp4 in order."""
    cap = cv2.VideoCapture(str(folder / "rgb.mp4"))
    if not cap.isOpened():
        raise OSError(f"cannot open {folder / 'rgb.mp4'}")
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        yield cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    cap.release()
