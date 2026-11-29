"""Single-frame statistics for real vs rendered policy frames at the same poses: luma percentiles (tone and
contrast), mean saturation, clipping, and fine texture in flat areas (std of the luma minus its 5x5 mean, in
blocks whose 5x5-smoothed gradient is low), by luma bin. Fine texture after the codec is what a viewer reads as
noise and compression grain in single frames.

    uv run python camera/frame_stats.py <real dir> <render dir> <frames, e.g. 0,1,...,11>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter, sobel


def stats(frames: list[np.ndarray]) -> dict:
    a = np.stack(frames).astype(np.float32)
    Y = a @ np.array([0.299, 0.587, 0.114], np.float32)
    sat = ((a.max(-1) - a.min(-1)) / np.maximum(a.max(-1), 1)).mean()
    tex = {}
    for lo, hi in ((10, 50), (50, 100), (100, 160), (160, 230)):
        vals = []
        for y in Y:
            hp = y - uniform_filter(y, 5)
            sm = uniform_filter(y, 5)
            g = np.hypot(sobel(sm, 0), sobel(sm, 1))
            m = (sm >= lo) & (sm < hi) & (g < 8)
            if m.sum() > 500:
                vals.append(float(np.sqrt(np.mean(hp[m] ** 2))))
        tex[f"{lo}-{hi}"] = round(float(np.median(vals)), 3) if vals else None
    return {"luma_p1_10_50_90_99": np.percentile(Y, [1, 10, 50, 90, 99]).round(1).tolist(), "mean_saturation": round(float(sat), 3),
            "clip255_pct": round(float(100 * (a.max(-1) >= 254).mean()), 2), "flat_texture_rms": tex}


def main() -> None:
    real_dir, sim_dir, ks = Path(sys.argv[1]), Path(sys.argv[2]), [int(x) for x in sys.argv[3].split(",")]
    for cam in ("left", "right", "wrist"):
        r = stats([np.asarray(Image.open(real_dir / f"real_{k}_{cam}.png").convert("RGB")) for k in ks])
        s = stats([np.asarray(Image.open(sim_dir / f"base_{k:04d}_{cam}.png").convert("RGB")) for k in ks])
        print(cam, "real  ", json.dumps(r)); print(cam, "render", json.dumps(s))


if __name__ == "__main__":
    main()
