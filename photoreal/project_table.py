"""Tabletop decal from the real side cameras: back-project their frames onto the table plane (z = 0).

The per-pixel median over many frames (episodes spread over the session) removes the arm, hands and
parts, leaving the table's fixed markings: hazard tape and masking-tape marks. Agreement between the left
and right projections also checks the organisers' camera calibration.

    uv run python project_table.py <dataset dir> web/assets/scene [--episodes 40] [--mm 2]

Writes table_left.png, table_right.png (median colour, alpha = seen) and table_tape.json (tape strips as
world segments with widths) into the scene folder.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

W, H = 640, 360


def grab(video: Path, ts: float) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{ts:.3f}", "-i", str(video), "-frames:v", "1",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(H, W, 3)


def plane_lookup(cam: dict, xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each world grid point on z = 0: pixel (u, v) in the camera and whether it is in view."""
    x, y = np.asarray(cam["xyaxes"][:3]), np.asarray(cam["xyaxes"][3:])
    R = np.stack([x, y, np.cross(x, y)], 1)  # camera -> world
    gx, gy = np.meshgrid(xs, ys)
    P = np.stack([gx, gy, np.zeros_like(gx)], -1) - np.asarray(cam["pos"])
    c = P @ R  # world -> camera
    f = (H / 2) / np.tan(np.radians(cam["fovy"]) / 2)
    depth = -c[..., 2]
    u = W / 2 + f * c[..., 0] / depth - 0.5
    v = H / 2 - f * c[..., 1] / depth - 0.5
    ok = (depth > 0.05) & (u >= 0) & (u <= W - 1) & (v >= 0) & (v <= H - 1)
    return u, v, ok


def bilinear(img: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    u0, v0 = np.clip(np.floor(u).astype(int), 0, W - 2), np.clip(np.floor(v).astype(int), 0, H - 2)
    du, dv = (u - u0)[..., None], (v - v0)[..., None]
    a, b, c, d = img[v0, u0], img[v0, u0 + 1], img[v0 + 1, u0], img[v0 + 1, u0 + 1]
    return (a * (1 - du) * (1 - dv) + b * du * (1 - dv) + c * (1 - du) * dv + d * du * dv)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", type=Path)
    ap.add_argument("scene", type=Path)
    ap.add_argument("--episodes", type=int, default=40)
    ap.add_argument("--mm", type=float, default=2.0)
    a = ap.parse_args()
    scene = json.loads((a.scene / "scene.json").read_text())
    t = scene["cell"]["table"]
    hx, hy = (t["size"][1] / 2, t["size"][0] / 2) if t["yaw_deg"] == 90 else (t["size"][0] / 2, t["size"][1] / 2)
    cx, cy = t["centre_xy"]
    step = a.mm / 1000
    xs = np.arange(cx - hx, cx + hx, step)
    ys = np.arange(cy - hy, cy + hy, step)
    episodes = pq.read_table(a.dataset / "meta/episodes/chunk-000/file-000.parquet").to_pylist()
    picks = [episodes[i] for i in np.linspace(0, len(episodes) - 1, a.episodes).astype(int)]

    out = {}
    for name in ("left", "right"):
        cam = scene["nominal_cameras"][name]
        u, v, ok = plane_lookup(cam, xs, ys)
        key = f"videos/observation.images.{name}"
        stack = []
        for e in picks:
            video = a.dataset / f"{key}/chunk-{e[key + '/chunk_index']:03d}/file-{e[key + '/file_index']:03d}.mp4"
            for frac in (0.05, 0.5, 0.95):  # start, middle, end: the arm sits elsewhere each time
                ts = e[key + "/from_timestamp"] + frac * (e["length"] - 1) / 20.0
                stack.append(bilinear(grab(video, ts).astype(np.float32), u, v))
        med = np.median(np.stack(stack), 0)
        rgba = np.concatenate([med, ok[..., None] * 255.0], -1).astype(np.uint8)[::-1]  # north up
        Image.fromarray(rgba, "RGBA").save(a.scene / f"table_{name}.png")
        out[name] = (med, ok)
        print(f"{name}: {len(stack)} frames, {ok.mean():.0%} of the table in view")

    # Tape strips from the right camera (the left one grazes the table at ~0.2 m height and smears):
    # saturated yellow, closed over the black stripes, then each connected strip fitted as a segment.
    from scipy.ndimage import binary_dilation, label  # noqa: PLC0415
    med, seen = out["right"]
    r, g, b = med[..., 0], med[..., 1], med[..., 2]
    yellow = (r > 100) & (g > 85) & (r - b > 50) & seen
    # Yellow stripes are separate blobs; group blobs within 8 cm of each other into one strip.
    groups, n = label(binary_dilation(yellow, iterations=max(1, int(round(0.04 / step)))))
    strips = []
    for i in range(1, n + 1):
        iy, ix = np.nonzero(yellow & (groups == i))
        P = np.stack([xs[ix], ys[iy]], 1)
        c = P.mean(0)
        _, _, vt = np.linalg.svd(P - c, full_matrices=False)
        s_ = (P - c) @ vt[0]
        if s_.max() - s_.min() < 0.15:  # shorter than 15 cm: a fragment, not a strip
            continue
        strips.append({"a": (c + vt[0] * s_.min()).round(4).tolist(), "b": (c + vt[0] * s_.max()).round(4).tolist(),
                       "width": 0.05})  # standard 50 mm hazard tape
    (a.scene / "table_tape.json").write_text(json.dumps({"source": "right camera median back-projection",
                                                         "strips": strips}, indent=1))
    for st in strips:
        print("tape strip", st)


if __name__ == "__main__":
    main()
