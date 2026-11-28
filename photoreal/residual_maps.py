"""Top-down maps of LiDAR-vs-model residuals over the fused LiDAR colours, with model object outlines.

    cd photoreal/lidar && uv run python ../residual_maps.py <score out prefix> <model prefix> <out.png> [--z -0.85 1.7]

Left: LiDAR colour (top-most surface). Middle: missing (LiDAR surface in front of the model), coloured by
height. Right: extra (model surface in front of the LiDAR), coloured by height. Grid every 0.5 m, world frame.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw

MESH = Path(__file__).resolve().parent.parent / "capture/lidar/out_metric/venue_scan_world.glb"  # metric registration
X0, X1, Y0, Y1, CELL = -2.3, 1.9, -5.0, 4.7, 0.02


def raster(P: np.ndarray, rgb: np.ndarray) -> np.ndarray:
    W, H = int((X1 - X0) / CELL), int((Y1 - Y0) / CELL)
    img = np.zeros((H, W, 3), np.uint8)
    ix, iy = ((P[:, 0] - X0) / CELL).astype(int), ((P[:, 1] - Y0) / CELL).astype(int)
    ok = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
    o = np.argsort(P[ok, 2])
    img[iy[ok][o], ix[ok][o]] = rgb[ok][o]
    return img[::-1]


def heat(z: np.ndarray) -> np.ndarray:
    t = np.clip((z + 0.8) / 2.4, 0, 1)
    return (np.stack([255 * t, 255 * (1 - np.abs(2 * t - 1)), 255 * (1 - t)], 1)).astype(np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("prefix")
    ap.add_argument("model")
    ap.add_argument("out")
    a = ap.parse_args()
    m = trimesh.load(MESH, force="mesh")
    lid = raster(np.asarray(m.vertices), np.asarray(m.visual.vertex_colors)[:, :3])
    miss = np.load(a.prefix + "_missing.npy")[:, :3]
    extra = np.load(a.prefix + "_extra.npy")[:, :3]
    panels = [lid, raster(miss, heat(miss[:, 2])), raster(extra, heat(extra[:, 2]))]
    im = Image.fromarray(np.concatenate(panels, 1))
    d = ImageDraw.Draw(im)
    W, H = panels[0].shape[1], panels[0].shape[0]
    for k in range(3):
        for gx in np.arange(np.ceil(X0 * 2) / 2, X1, 0.5):
            px = k * W + (gx - X0) / CELL
            d.line([(px, 0), (px, H)], fill=(60, 60, 60) if gx % 1 else (120, 120, 120))
            if gx % 1 == 0: d.text((px + 2, 2), f"{gx:.0f}", fill=(255, 255, 0))
        for gy in np.arange(np.ceil(Y0 * 2) / 2, Y1, 0.5):
            py = H - (gy - Y0) / CELL
            d.line([(k * W, py), (k * W + W, py)], fill=(60, 60, 60) if gy % 1 else (120, 120, 120))
            if gy % 1 == 0: d.text((k * W + 2, py - 11), f"{gy:.0f}", fill=(255, 255, 0))
    im.save(a.out)


if __name__ == "__main__":
    main()
