"""Delivery pass of the real cameras for a stream of rendered frames (the batch recorder, web/record.mjs).

Reads raw RGBA 640x360 frames on stdin until end of file, puts each through the ROS JPEG stage of codec.py
(quality 80, 4:2:2, PIL) and writes them as the dataset stores them: libx264 with LeRobot's parameters (crf 18, g 2,
preset veryfast, 2 slice threads, yuv420p through bilinear swscale), in an mp4 at the given frame rate. What a
training loader decodes from the file is then what codec.deliver() returns for the same frames.

    python camera/deliver_stream.py <out.mp4> [--fps 20] < frames.rgba
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from codec import H, W, jpeg_stage  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--fps", type=int, default=20)
    a = ap.parse_args()
    enc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(a.fps), "-i", "-",
         "-sws_flags", "bilinear", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-g", "2",
         "-threads", "2", "-thread_type", "slice", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(a.out)],
        stdin=subprocess.PIPE)
    size, n = W * H * 4, 0
    while True:
        buf = sys.stdin.buffer.read(size)
        if not buf:
            break
        if len(buf) != size:
            raise ValueError(f"frame {n}: {len(buf)} bytes, expected {size}")
        rgb = np.frombuffer(buf, np.uint8).reshape(H, W, 4)[..., :3]
        enc.stdin.write(jpeg_stage(np.ascontiguousarray(rgb)).tobytes())
        n += 1
    enc.stdin.close()
    if enc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed with code {enc.returncode}")
    print(f"{n} frames -> {a.out}")


if __name__ == "__main__":
    main()
