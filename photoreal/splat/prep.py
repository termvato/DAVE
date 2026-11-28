"""Frames for the venue splat: the sharpest frame in each window of the LiDAR scan and of the phone video,
the LiDAR poses (ARKit frame, metric, as in odometry.csv) as a Nerfstudio transforms.json, and the fused
LiDAR mesh vertices as the initial point cloud.

    uv run python prep.py ../../capture/lidar/fe57344849 ../../capture/video/robotics_hackathon.mp4 ../../capture/splat

Writes <out>/data/images/scan_NNNNNN.jpg, <out>/data/transforms_scan.json, <out>/data/init.ply and
<out>/video/raw/vid_NNNNNN.jpg (registered later by register_video.py).
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from plyfile import PlyData, PlyElement

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lidar"))
from stray import POSE_TO_CV, read_frames, read_odometry  # noqa: E402

CV_TO_GL = np.diag([1.0, -1.0, -1.0, 1.0])


def sharpness(rgb: np.ndarray) -> float:
    g = cv2.cvtColor(cv2.resize(rgb, (rgb.shape[1] // 4, rgb.shape[0] // 4), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_32F).var())


def pick_sharpest(frames, window: int):
    """Yield (index, frame) of the sharpest frame in each run of `window` consecutive frames."""
    best = None
    for k, f in enumerate(frames):
        s = sharpness(f)
        if best is None or s > best[0]:
            best = (s, k, f)
        if k % window == window - 1:
            yield best[1], best[2]
            best = None
    if best is not None:
        yield best[1], best[2]


def video_frames(path: Path):
    cap = cv2.VideoCapture(str(path))  # OpenCV applies the stream's rotation tag (portrait phone video)
    if not cap.isOpened():
        raise OSError(f"cannot open {path}")
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        yield cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    cap.release()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("scan", type=Path)
    ap.add_argument("video", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--scan-window", type=int, default=3)
    ap.add_argument("--video-window", type=int, default=4)
    args = ap.parse_args()

    img_dir = args.out / "data" / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    odo = read_odometry(args.scan)
    frames = []
    for k, rgb in pick_sharpest(read_frames(args.scan), args.scan_window):
        name = f"scan_{k:06d}.jpg"
        cv2.imwrite(str(img_dir / name), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        fx, fy, cx, cy = odo[k]["K"]
        c2w_gl = odo[k]["T_wc"] @ POSE_TO_CV @ CV_TO_GL
        frames.append({"file_path": f"images/{name}", "transform_matrix": c2w_gl.tolist(),
                       "fl_x": fx, "fl_y": fy, "cx": cx, "cy": cy, "w": rgb.shape[1], "h": rgb.shape[0]})
    print(f"scan: {len(frames)} frames kept of {len(odo)}")

    ply = PlyData.read(str(args.scan.parent / "out" / "venue_scan_arkit.ply"))
    v = ply["vertex"]
    pts = np.empty(v.count, dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    for k in ("x", "y", "z", "red", "green", "blue"):
        pts[k] = v[k]
    PlyData([PlyElement.describe(pts, "vertex")], byte_order="<").write(str(args.out / "data" / "init.ply"))
    print(f"init.ply: {v.count} LiDAR points")

    (args.out / "data" / "transforms_scan.json").write_text(json.dumps(
        {"description": "Stray Scanner frames, camera-to-world OpenGL in the ARKit world (y up, metres)",
         "ply_file_path": "init.ply", "frames": frames}, indent=1))

    raw = args.out / "video" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    n = 0
    for k, rgb in pick_sharpest(video_frames(args.video), args.video_window):
        cv2.imwrite(str(raw / f"vid_{k:06d}.jpg"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        n += 1
    print(f"video: {n} frames kept, {rgb.shape[1]}x{rgb.shape[0]}")


if __name__ == "__main__":
    main()
