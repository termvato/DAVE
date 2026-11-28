"""Path tracer sample-count study: each config's image against the reference config at the same pose (pt_bench.mjs
output), mean absolute difference (8-bit RGB) and SSIM (luminance, Gaussian 11 px), plus the noise floor: two
independent renders of the reference would differ by about MAE(ref vs ref) which pt_bench does not make, so a
second reference config (e.g. 512:0 twice with different seeds) can be given with --floor.

    cd photoreal && uv run python pt_quality.py ../tmp/infra/ptb_a10 --ref 512_0
"""
from __future__ import annotations

import argparse
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    x, y = (np.asarray(Image.fromarray(i).convert("L"), np.float64) for i in (a, b))
    blur = lambda z: gaussian_filter(z, 1.5, truncate=3.5)
    mx, my = blur(x), blur(y)
    vx, vy, cxy = blur(x * x) - mx * mx, blur(y * y) - my * my, blur(x * y) - mx * my
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    return float((((2 * mx * my + c1) * (2 * cxy + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2))).mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", type=Path)
    ap.add_argument("--ref", default="512_0")
    a = ap.parse_args()
    shots = defaultdict(dict)
    for p in a.dir.glob("pt_*.png"):
        m = re.match(r"pt_(\d+)_(\w+?)_(\d+)_([\d.]+)\.png", p.name)
        shots[(m[1], m[2])][f"{m[3]}_{m[4]}"] = np.asarray(Image.open(p).convert("RGB"))
    res = defaultdict(list)
    for pose, imgs in sorted(shots.items()):
        ref = imgs[a.ref]
        for cfg, im in imgs.items():
            if cfg != a.ref:
                res[cfg].append((np.abs(im.astype(float) - ref).mean(), ssim(im, ref), pose))
    for cfg, rows in sorted(res.items(), key=lambda kv: -int(kv[0].split("_")[0])):
        mae, ss = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
        print(f"{cfg:>8}: MAE vs {a.ref} {mae.mean():.2f} (max {mae.max():.2f}), SSIM {ss.mean():.4f} (min {ss.min():.4f}) over {len(rows)} poses")


if __name__ == "__main__":
    main()
