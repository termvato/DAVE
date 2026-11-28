"""Cyan-fixture mask IoU between real and sim frames, per camera: a calibration score.

    uv run python fixture_iou.py web/out/real web/out/<sim dir> [--variation base] [--frames 0,1,2]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def cyan(path: Path) -> np.ndarray:
    hsv = np.asarray(Image.open(path).convert("RGB").resize((640, 360)).convert("HSV"), float)
    h, s, v = hsv[..., 0] * 360 / 255, hsv[..., 1] / 255, hsv[..., 2] / 255
    return (h > 170) & (h < 210) & (s > 0.35) & (v > 0.35)


def iou(real: Path, sim: Path) -> float:
    a, b = cyan(real), cyan(sim)
    return float((a & b).sum() / max((a | b).sum(), 1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("real", type=Path)
    ap.add_argument("sim", type=Path)
    ap.add_argument("--variation", default="base")
    ap.add_argument("--frames", default="0,1,2,3,4,5,6")
    ap.add_argument("--cameras", default="left,right,wrist")
    a = ap.parse_args()
    for cam in a.cameras.split(","):
        vals = [iou(a.real / f"real_{k}_{cam}.png", a.sim / f"{a.variation}_{int(k):04d}_{cam}.png") for k in a.frames.split(",")]
        print(f"{cam:6s} IoU mean {np.mean(vals):.3f}  per frame {np.round(vals, 2).tolist()}")
