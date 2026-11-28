"""Delivery pass of the real cameras, applied offline to rendered frames.

The real chain, measured on the organisers' raw archive (tag raw-20261128) and their converter
(scripts/convert_to_lerobot.py, LeRobot commit 712d75a8):
1. Each camera frame is stored by ROS as /<cam>_camera/color/image_raw/compressed (MCAP) or base64 in the
   JSON episodes: baseline JPEG, 640x360, IJG quality 80 tables (identical to PIL quality=80), 4:2:2 chroma
   (Y sampling 2x1), standard Annex K Huffman tables, JFIF 1.01 (raw ep_20261128_075301.json, all cameras).
2. Decoded with PIL to RGB, given to LeRobot's streaming encoder: av.VideoFrame.from_image, pyav reformat to
   yuv420p (bilinear swscale, BT.601 limited range), libx264 core 165 with g=2, crf=18, preset veryfast,
   threads=2, pyav's slice threading (the SEI string in the dataset mp4s: keyint=2 bframes=1 slices=2 ...).
3. Read back by the training loader (pyav to_ndarray rgb24, bilinear).

Check of record: the raw JPEGs of dataset episode 0 (3 cameras, 224 frames each) pushed through steps 2 and 3
here give a yuv420p stream bit-identical to the dataset's (224/224 frames, max difference 0), and an identical
x264 SEI options string. So this pass is exact from the JPEG on; the JPEG step matches every encoder parameter
that the file records (quality tables, subsampling, Huffman tables).

At inference on the real arm the policy probably sees step 1 only (JPEG, no H.264): use --no-h264 for that.

    uv run python camera/codec.py <dir of PNG frames, one clip in name order> <out dir> [--no-h264]
    uv run python camera/codec.py <render.mjs output dir> <out dir> --per-camera   # one clip per camera suffix
"""
from __future__ import annotations

import argparse
import io
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

W, H = 640, 360


def jpeg_stage(rgb: np.ndarray) -> np.ndarray:
    """ROS compressed image: JPEG quality 80, 4:2:2, decoded back with PIL (libjpeg-turbo)."""
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, "JPEG", quality=80, subsampling=1)
    return np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))


def h264_stage(frames: np.ndarray, fps: int = 20) -> np.ndarray:
    """LeRobot v3 video storage of the dataset, bit-exact: (T, 360, 640, 3) uint8 in, decoded uint8 out."""
    assert frames.dtype == np.uint8 and frames.shape[1:] == (H, W, 3), frames.shape
    enc = ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
           "-sws_flags", "bilinear", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-g", "2",
           "-threads", "2", "-thread_type", "slice", "-pix_fmt", "yuv420p", "-f", "h264", "-"]
    stream = subprocess.run(enc, input=frames.tobytes(), capture_output=True, check=True).stdout
    dec = ["ffmpeg", "-v", "error", "-f", "h264", "-i", "-", "-sws_flags", "bilinear", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    out = subprocess.run(dec, input=stream, capture_output=True, check=True).stdout
    return np.frombuffer(out, np.uint8).reshape(frames.shape)


def deliver(frames: np.ndarray, h264: bool = True) -> np.ndarray:
    jp = np.stack([jpeg_stage(f) for f in frames])
    return h264_stage(jp) if h264 else jp


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--no-h264", action="store_true", help="JPEG only, as the policy sees frames on the real arm")
    ap.add_argument("--per-camera", action="store_true", help="files *_<camera>.png: one clip per camera")
    a = ap.parse_args()
    groups = [sorted(a.src.glob(f"*_{c}.png")) for c in ("left", "right", "wrist")] if a.per_camera else [sorted(a.src.glob("*.png"))]
    groups = [g for g in groups if g]
    if not groups:
        raise FileNotFoundError(f"no PNG in {a.src}")
    a.out.mkdir(parents=True, exist_ok=True)
    for paths in groups:
        frames = np.stack([np.asarray(Image.open(p).convert("RGB")) for p in paths])
        for p, f in zip(paths, deliver(frames, h264=not a.no_h264)):
            Image.fromarray(f).save(a.out / p.name)
    print(f"{sum(len(g) for g in groups)} frames -> {a.out}")


if __name__ == "__main__":
    main()
