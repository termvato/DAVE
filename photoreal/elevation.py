"""Front elevation (looking at the window wall from the room, y to the right, z up) of a slab of the metric
LiDAR next to the same slab of the model's static geometry, both coloured by depth (x), 2 cm pixels.

    cd photoreal/lidar && uv run python ../elevation.py <model prefix> <out.png> [--x -1.75 -0.5] [--y -4.8 4.5]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw

MESH = Path(__file__).resolve().parent.parent / "capture/lidar/out_metric/venue_scan_world.glb"
CELL, Z0, Z1 = 0.02, -0.75, 1.75


def raster(P, rgb, y0, y1):
    W, H = int((y1 - y0) / CELL), int((Z1 - Z0) / CELL)
    img = np.zeros((H, W, 3), np.uint8)
    iy, iz = ((P[:, 1] - y0) / CELL).astype(int), ((P[:, 2] - Z0) / CELL).astype(int)
    ok = (iy >= 0) & (iy < W) & (iz >= 0) & (iz < H)
    o = np.argsort(P[ok, 0])[::-1]  # nearest to the viewer (largest x) drawn last
    img[iz[ok][o], iy[ok][o]] = rgb[ok][o]
    return img[::-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--x", type=float, nargs=2, default=(-1.75, -0.5))
    ap.add_argument("--y", type=float, nargs=2, default=(-4.8, 4.5))
    a = ap.parse_args()
    m = trimesh.load(MESH, force="mesh")
    V, C = np.asarray(m.vertices), np.asarray(m.visual.vertex_colors)[:, :3]
    s = (V[:, 0] > a.x[0]) & (V[:, 0] < a.x[1])
    lid = raster(V[s], C[s], *a.y)
    tri = np.fromfile(a.model + ".f32", np.float32).reshape(-1, 3, 3)
    tm = trimesh.Trimesh(tri.reshape(-1, 3), np.arange(len(tri) * 3).reshape(-1, 3), process=False)
    P, _ = trimesh.sample.sample_surface_even(tm, 1500000)
    s = (P[:, 0] > a.x[0]) & (P[:, 0] < a.x[1])
    t = np.clip((P[s, 0] - a.x[0]) / (a.x[1] - a.x[0]), 0, 1)
    dep = (np.stack([255 * t, 180 * np.ones_like(t), 255 * (1 - t)], 1)).astype(np.uint8)
    mod = raster(P[s], dep, *a.y)
    gap = np.zeros((lid.shape[0], 6, 3), np.uint8)
    im = Image.fromarray(np.concatenate([lid, gap, mod], 1))
    d = ImageDraw.Draw(im)
    W = lid.shape[1]
    for k in (0, W + 6):
        for gy in np.arange(np.ceil(a.y[0]), a.y[1], 0.5):
            px = k + (gy - a.y[0]) / CELL
            d.line([(px, 0), (px, im.height)], fill=(80, 80, 80) if gy % 1 else (150, 150, 150))
            if gy % 1 == 0: d.text((px + 2, 2), f"{gy:.0f}", fill=(255, 255, 0))
        for gz in np.arange(-0.5, Z1, 0.5):
            py = im.height - (gz - Z0) / CELL
            d.line([(k, py), (k + W, py)], fill=(80, 80, 80))
            d.text((k + 2, py - 11), f"{gz:.1f}", fill=(255, 255, 0))
    im.save(a.out)


if __name__ == "__main__":
    main()
