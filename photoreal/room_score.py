"""Whole-room per-ray agreement between the 3D model and the organisers' LiDAR scans of the venue.

Rays leave a grid of viewpoints spread over the room (every metre, at 0.9 and 1.6 m above the floor) in
evenly spread directions. Each ray's distance to the first surface of the reference scan is compared with
the same ray in the model: error = |model - reference| / reference. A ray the model misses while the scan
hits counts as 100 % (something is missing). The robot and the loose parts are not in either.

    cd photoreal/lidar && uv run python ../room_score.py <model prefix> <out prefix> [--dirs 1500]

Writes <out>.json, <out>_map.png (top-down mean error at the reference hit points, 10 cm cells) and appends to
photoreal/measured/room_score_history.jsonl.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image, ImageDraw

from pick import room_mesh

HISTORY = Path(__file__).resolve().parent / "measured" / "room_score_history.jsonl"
FLOOR = -0.802
VIEW_X, VIEW_Y = (-1.2, 5.3), (-4.8, 6.1)   # inside the room (floor plan)
MAP = (-2.5, 6.5, -6.0, 7.5, 0.10)


def fibonacci(n: int) -> np.ndarray:
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--dirs", type=int, default=1500)
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    ref = room_mesh()
    tri = np.fromfile(a.model + ".f32", np.float32).reshape(-1, 3)
    labels = json.loads(Path(a.model + ".json").read_text())["labels"]
    tri_label = np.repeat(np.arange(len(labels)), [n for _, n in labels])
    model = o3d.t.geometry.RaycastingScene()
    model.add_triangles(o3d.core.Tensor(tri), o3d.core.Tensor(np.arange(len(tri), dtype=np.uint32).reshape(-1, 3)))
    # Viewpoints must be in free space: drop those inside model or scan geometry (a short upward ray hits).
    views = np.array([(x, y, FLOOR + h) for x in np.arange(VIEW_X[0], VIEW_X[1], 1.0)
                      for y in np.arange(VIEW_Y[0], VIEW_Y[1], 1.0) for h in (0.9, 1.6)], np.float32)
    dirs = fibonacci(a.dirs).astype(np.float32)
    o = np.repeat(views, len(dirs), 0)
    d = np.tile(dirs, (len(views), 1))
    rays = o3d.core.Tensor(np.concatenate([o, d], 1))
    r_hit, m_hit = ref.cast_rays(rays), model.cast_rays(rays)
    t_ref, t_mod = r_hit["t_hit"].numpy(), m_hit["t_hit"].numpy()
    ok = np.isfinite(t_ref) & (t_ref > 0.05)
    e = np.where(np.isfinite(t_mod), np.abs(t_mod - t_ref) / np.maximum(t_ref, 1e-6), 1.0)[ok]
    P = (o + d * t_ref[:, None])[ok]
    lab = np.where(np.isfinite(t_mod), tri_label[np.minimum(m_hit["primitive_ids"].numpy(), len(tri_label) - 1)], -1)[ok]
    names = np.array([n for n, _ in labels] + ["(model miss)"])
    summary = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"), "note": a.note, "rays": int(ok.sum()),
        "model_miss_rate": round(float(np.mean(~np.isfinite(t_mod[ok]))), 4),
        "median_error_pct": round(100 * float(np.median(e)), 2),
        "mean_error_pct_capped_100": round(100 * float(np.mean(np.minimum(e, 1))), 2),
        "within_2pct": round(float(np.mean(e < 0.02)), 4), "within_5pct": round(float(np.mean(e < 0.05)), 4),
        "within_10pct": round(float(np.mean(e < 0.10)), 4),
    }
    by = {}
    for k in np.unique(lab):
        sel = lab == k
        if sel.sum() >= 300:
            by[str(names[k])] = {"rays": int(sel.sum()), "median_error_pct": round(100 * float(np.median(e[sel])), 2),
                                 "mean_error_pct_capped": round(100 * float(np.mean(np.minimum(e[sel], 1))), 2)}
    full = {**summary, "by_model_object_hit": dict(sorted(by.items(), key=lambda kv: -kv[1]["rays"]))}
    Path(a.out + ".json").write_text(json.dumps(full, indent=1))
    with HISTORY.open("a") as fh:
        fh.write(json.dumps(summary) + "\n")

    x0, x1, y0, y1, cell = MAP
    W, H = int((x1 - x0) / cell), int((y1 - y0) / cell)
    ix, iy = ((P[:, 0] - x0) / cell).astype(int), ((P[:, 1] - y0) / cell).astype(int)
    inside = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H) & (P[:, 2] < FLOOR + 2.3)  # below the ceiling
    acc, cnt = np.zeros((H, W)), np.zeros((H, W))
    np.add.at(acc, (iy[inside], ix[inside]), np.minimum(e[inside], 0.3))
    np.add.at(cnt, (iy[inside], ix[inside]), 1)
    t = np.clip(np.where(cnt > 0, acc / np.maximum(cnt, 1), 0) / 0.15, 0, 1)
    img = np.stack([255 * t, 255 * (1 - t), 40 + 0 * t], -1).astype(np.uint8)
    img[cnt == 0] = 0
    im = Image.fromarray(img[::-1]).resize((W * 6, H * 6), Image.NEAREST)
    dr = ImageDraw.Draw(im)
    for gx in range(int(x0), int(x1) + 1):
        px = (gx - x0) / cell * 6
        dr.line([(px, 0), (px, H * 6)], fill=(70, 70, 70)); dr.text((px + 2, 2), str(gx), fill=(220, 220, 220))
    for gy in range(int(y0), int(y1) + 1):
        py = (H - (gy - y0) / cell) * 6
        dr.line([(0, py), (W * 6, py)], fill=(70, 70, 70)); dr.text((2, py - 11), str(gy), fill=(220, 220, 220))
    im.save(a.out + "_map.png")
    print(json.dumps(full, indent=1)[:3000])


if __name__ == "__main__":
    main()
