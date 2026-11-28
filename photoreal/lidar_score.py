"""Per-ray agreement between the 3D model and the full LiDAR capture.

For every confident LiDAR depth pixel of every k-th capture frame, cast the same ray (same pose and pixel)
into the model's static geometry and compare distances: error = |model - lidar| / lidar. The robot and the
loose parts are not in the model export (they move), so rays whose LiDAR point lies in the arm's space above
the table are left out, and so are rays the model misses (counted separately).

    cd photoreal/lidar && uv run python ../lidar_score.py <capture dir> <cameras json> <model prefix> <out prefix> [--every 5]

Writes <out>.json (summary, per hit object), <out>_map.png (top-down mean error per 5 cm cell, world frame)
and appends the summary to photoreal/measured/lidar_score_history.jsonl.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
from PIL import Image, ImageDraw

HISTORY = Path(__file__).resolve().parent / "measured" / "lidar_score_history.jsonl"
ARM_BOX = ((-0.45, 0.95), (-0.65, 0.65), (0.03, 1.7))  # world x, y, z: where the arm moves above the table
MAP = (-2.5, 6.5, -6.0, 7.0, 0.05)                      # x0, x1, y0, y1, cell


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("capture", type=Path)
    ap.add_argument("cameras", type=Path)
    ap.add_argument("model", type=str)
    ap.add_argument("out", type=str)
    ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--note", default="")
    ap.add_argument("--confidence", type=int, default=2, help="minimum LiDAR confidence (0..2)")
    a = ap.parse_args()

    cams = json.loads(a.cameras.read_text())
    reg = json.loads((a.cameras.parent / "venue_scan_world_transform.json").read_text())
    scale = float(reg["scale"])  # LiDAR metres -> world metres, as the registration applied to the poses
    tri = np.fromfile(a.model + ".f32", np.float32).reshape(-1, 3)
    labels = json.loads(Path(a.model + ".json").read_text())["labels"]
    tri_label = np.repeat(np.arange(len(labels)), [n for _, n in labels])
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(tri), o3d.core.Tensor(np.arange(len(tri), dtype=np.uint32).reshape(-1, 3)))

    errs, pts, hit_lab, misses, total, signed, model_pts, frame_ids = [], [], [], 0, 0, [], [], []
    for k in range(0, len(cams["frames"]) - 1, a.every):
        f = cams["frames"][k]
        d = cv2.imread(str(a.capture / "depth" / f"{k:06d}.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0
        c = cv2.imread(str(a.capture / "confidence" / f"{k:06d}.png"), cv2.IMREAD_UNCHANGED)
        h, w = d.shape
        sx, sy = w / cams["width"], h / cams["height"]
        fx, fy, cx, cy = f["fx"] * sx, f["fy"] * sy, f["cx"] * sx, f["cy"] * sy
        v, u = np.nonzero((c >= a.confidence) & (d > 0.1))
        ray_cam = np.stack([(u + 0.5 - cx) / fx, (v + 0.5 - cy) / fy, np.ones(len(u))], 1)
        norm = np.linalg.norm(ray_cam, axis=1)
        M = np.asarray(f["cam_to_world_opencv"])
        dirs = (ray_cam / norm[:, None]) @ M[:3, :3].T
        t_lidar = scale * d[v, u] * norm
        o = np.broadcast_to(M[:3, 3], dirs.shape)
        p = o + dirs * t_lidar[:, None]
        keep = ~np.all([(p[:, i] > lo) & (p[:, i] < hi) for i, (lo, hi) in enumerate(ARM_BOX)], axis=0)
        rays = np.concatenate([o, dirs], 1)[keep].astype(np.float32)
        hit = scene.cast_rays(o3d.core.Tensor(rays))
        t_model = hit["t_hit"].numpy()
        ok = np.isfinite(t_model)
        total += int(keep.sum())
        misses += int((~ok).sum())
        e = np.abs(t_model[ok] - t_lidar[keep][ok]) / t_lidar[keep][ok]
        signed.append(t_model[ok] - t_lidar[keep][ok])
        frame_ids.append(np.full(int(ok.sum()), k, np.int32))
        model_pts.append((o[keep][ok] + dirs[keep][ok] * t_model[ok][:, None]))
        errs.append(e)
        pts.append(p[keep][ok])
        hit_lab.append(tri_label[hit["primitive_ids"].numpy()[ok]])
    e, P, L = np.concatenate(errs), np.concatenate(pts), np.concatenate(hit_lab)
    S, Q, FR = np.concatenate(signed), np.concatenate(model_pts), np.concatenate(frame_ids)
    # Residuals: LiDAR surface in front of the model (missing geometry) and model surface in front of the
    # LiDAR (extra or misplaced geometry), both beyond 5 % and 5 cm.
    big = (e > 0.05) & (np.abs(S) > 0.05)
    np.save(a.out + '_missing.npy', np.concatenate([P[big & (S > 0)], FR[big & (S > 0)][:, None]], 1).astype(np.float32))
    np.save(a.out + '_extra.npy', np.concatenate([Q[big & (S < 0)], L[big & (S < 0)][:, None]], 1).astype(np.float32))

    summary = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"), "note": a.note, "model": a.model, "rays": total,
        "miss_rate": round(misses / total, 4),
        "median_error_pct": round(100 * float(np.median(e)), 2),
        "mean_error_pct_capped_100": round(100 * float(np.mean(np.minimum(e, 1))), 2),
        "within_2pct": round(float(np.mean(e < 0.02)), 4), "within_5pct": round(float(np.mean(e < 0.05)), 4),
        "within_10pct": round(float(np.mean(e < 0.10)), 4),
    }
    per = {}
    names = np.array([n for n, _ in labels])
    for name in np.unique(names[L]):
        sel = names[L] == name
        if sel.sum() >= 200:
            per[name] = {"rays": int(sel.sum()), "median_error_pct": round(100 * float(np.median(e[sel])), 2)}
    summary_full = {**summary, "by_object": dict(sorted(per.items(), key=lambda kv: -kv[1]["rays"]))}
    Path(a.out + ".json").write_text(json.dumps(summary_full, indent=1))
    with HISTORY.open("a") as fh:
        fh.write(json.dumps(summary) + "\n")

    x0, x1, y0, y1, cell = MAP
    W, H = int((x1 - x0) / cell), int((y1 - y0) / cell)
    ix, iy = ((P[:, 0] - x0) / cell).astype(int), ((P[:, 1] - y0) / cell).astype(int)
    inside = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
    acc, cnt = np.zeros((H, W)), np.zeros((H, W))
    np.add.at(acc, (iy[inside], ix[inside]), np.minimum(e[inside], 0.3))
    np.add.at(cnt, (iy[inside], ix[inside]), 1)
    mean = np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)
    t = np.clip(np.nan_to_num(mean / 0.15, nan=0), 0, 1)  # 0 % green .. 15 %+ red
    img = np.stack([255 * t, 255 * (1 - t), 40 + 0 * t], -1).astype(np.uint8)
    img[cnt == 0] = 0
    im = Image.fromarray(img[::-1]).resize((W * 4, H * 4), Image.NEAREST)
    dr = ImageDraw.Draw(im)
    for gx in range(int(x0), int(x1) + 1):
        px = (gx - x0) / cell * 4
        dr.line([(px, 0), (px, H * 4)], fill=(70, 70, 70)); dr.text((px + 2, 2), str(gx), fill=(200, 200, 200))
    for gy in range(int(y0), int(y1) + 1):
        py = (H - (gy - y0) / cell) * 4
        dr.line([(0, py), (W * 4, py)], fill=(70, 70, 70)); dr.text((2, py - 11), str(gy), fill=(200, 200, 200))
    im.save(a.out + "_map.png")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
