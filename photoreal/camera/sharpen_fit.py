"""Fit the ISP sharpening (unsharp mask in display space, the same 3x3 kernel as web/src/camera_model.js) so that
clean renders, after the delivery chain, have the real frames' edge statistics (edge_stats.py: median 10-90 %
rise and overshoot) at the same poses.

    uv run python camera/sharpen_fit.py <clean render dir> <real dir> <frames, e.g. 0,3,6,9>
Clean renders: render.mjs ... --set noise=0,sharpen=0,vignette=0 (files base_<k>_<cam>.png); real: real_<k>_<cam>.png.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import convolve

PSF = (0.5, 0.7)  # a lens PSF before sharpening: raw path-traced edges alias (judge round 2)
AMOUNTS = (0.0, 0.3, 0.6, 0.9, 1.2, 1.6)

sys.path.insert(0, str(Path(__file__).parent))
from codec import h264_stage, jpeg_stage  # noqa: E402
from edge_stats import edge_stats  # noqa: E402


def k3(b: float) -> np.ndarray:
    w1, w2 = np.exp(-1 / (2 * b ** 2)), np.exp(-2 / (2 * b ** 2))
    return np.array([[w2, w1, w2], [w1, 1, w1], [w2, w1, w2]]) / (1 + 4 * w1 + 4 * w2)


def unsharp(rgb: np.ndarray, amount: float, radius: float, psf: float = 0.0) -> np.ndarray:
    """PSF (3x3 Gaussian) then unsharp mask, as stage 4 of camera/apply_camera.py."""
    f = rgb.astype(np.float32) / 255
    if psf > 0:
        f = np.stack([convolve(f[..., c], k3(psf), mode="nearest") for c in range(3)], -1)
    blur = np.stack([convolve(f[..., c], k3(radius), mode="nearest") for c in range(3)], -1)
    return np.clip(np.round((f + amount * (f - blur)) * 255), 0, 255).astype(np.uint8)


def pooled(frames: list[np.ndarray]) -> tuple[float, float]:
    s = [edge_stats(f) for f in frames]
    s = [x for x in s if x["rise_10_90_px"]]
    return float(np.median([x["rise_10_90_px"][1] for x in s])), float(np.median([x["overshoot"] for x in s]))


def main() -> None:
    clean_dir, real_dir, frames = Path(sys.argv[1]), Path(sys.argv[2]), [int(x) for x in sys.argv[3].split(",")]
    out = {}
    for cam in ("left", "right", "wrist"):
        real = [np.asarray(Image.open(real_dir / f"real_{k}_{cam}.png").convert("RGB")) for k in frames]
        clean = [np.asarray(Image.open(clean_dir / f"base_{k:04d}_{cam}.png").convert("RGB")) for k in frames]
        target = pooled(real)
        grid = []
        for psf, radius, amount in [(p, r, a) for p in PSF for r in (1.0, 1.5) for a in AMOUNTS]:
                sim = [unsharp(c, amount, radius, psf) for c in clean]
                sim = list(h264_stage(np.stack([jpeg_stage(x) for x in sim])))
                st = pooled(sim)
                err = ((st[0] - target[0]) / 0.2) ** 2 + ((st[1] - target[1]) / 0.03) ** 2
                grid.append({"psf": psf, "radius": radius, "amount": amount, "rise": round(st[0], 3), "overshoot": round(st[1], 4), "err": round(err, 3)})
        best = min(grid, key=lambda g: g["err"])
        out[cam] = {"real_rise": round(target[0], 3), "real_overshoot": round(target[1], 4), "best": best,
                    "unsharpened": next(g for g in grid if g["amount"] == 0.0 and g["psf"] == PSF[0]), "grid": grid}
        print(cam, json.dumps({k: v for k, v in out[cam].items() if k != "grid"}), flush=True)
    Path("../tmp/camera/sharpen_fit.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
