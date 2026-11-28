"""Fit each modelled object's pose to the LiDAR by minimising the per-ray error, one object at a time.

For every venue object instance (furniture, not walls, floor, ceiling, table or tripods), try moves on the
floor (dx, dy), turns about its own pivot (dyaw) and removal, and keep the candidate that lowers the mean
capped per-ray error over the rays around it (rays that hit it now, or whose LiDAR point falls within 0.6 m of
it). Objects no LiDAR ray reaches are left alone. Coarse grid, then a finer one around the best.

    cd photoreal/lidar && uv run python ../fit_poses.py <capture dir> <cameras json> <model prefix> <out pose_fit.json> [--every 4]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

SKIP = ("wall", "floor", "ceiling", "table", "tripod", "windowUnit", "panelledWall", "ceilingKit", "tape", "fixture", "unnamed")
ARM_BOX = ((-0.45, 0.95), (-0.65, 0.65), (0.03, 1.7))


def lidar_rays(capture: Path, cams: dict, every: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    O, D, T = [], [], []
    for k in range(0, len(cams["frames"]) - 1, every):
        f = cams["frames"][k]
        d = cv2.imread(str(capture / "depth" / f"{k:06d}.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0
        c = cv2.imread(str(capture / "confidence" / f"{k:06d}.png"), cv2.IMREAD_UNCHANGED)
        h, w = d.shape
        sx, sy = w / cams["width"], h / cams["height"]
        v, u = np.nonzero((c >= 1) & (d > 0.1))
        rc = np.stack([(u + 0.5 - f["cx"] * sx) / (f["fx"] * sx), (v + 0.5 - f["cy"] * sy) / (f["fy"] * sy), np.ones(len(u))], 1)
        n = np.linalg.norm(rc, axis=1)
        M = np.asarray(f["cam_to_world_opencv"])
        dirs = (rc / n[:, None]) @ M[:3, :3].T
        t = d[v, u] * n
        p = M[:3, 3] + dirs * t[:, None]
        keep = ~np.all([(p[:, i] > lo) & (p[:, i] < hi) for i, (lo, hi) in enumerate(ARM_BOX)], axis=0)
        O.append(np.broadcast_to(M[:3, 3], dirs.shape)[keep]); D.append(dirs[keep]); T.append(t[keep])
    return np.concatenate(O).astype(np.float32), np.concatenate(D).astype(np.float32), np.concatenate(T).astype(np.float32)


def scene_of(tris: np.ndarray) -> o3d.t.geometry.RaycastingScene:
    s = o3d.t.geometry.RaycastingScene()
    v = tris.reshape(-1, 3).astype(np.float32)
    s.add_triangles(o3d.core.Tensor(v), o3d.core.Tensor(np.arange(len(v), dtype=np.uint32).reshape(-1, 3)))
    return s


def error(scene, O, D, T) -> float:
    t = scene.cast_rays(o3d.core.Tensor(np.concatenate([O, D], 1)))["t_hit"].numpy()
    e = np.where(np.isfinite(t), np.abs(t - T) / T, 1.0)
    return float(np.mean(np.minimum(e, 1.0)))


def moved(tri: np.ndarray, pivot, dx, dy, dyaw) -> np.ndarray:
    c, s = np.cos(dyaw), np.sin(dyaw)
    q = tri.reshape(-1, 3).copy()
    x, y = q[:, 0] - pivot[0], q[:, 1] - pivot[1]
    q[:, 0], q[:, 1] = pivot[0] + c * x - s * y + dx, pivot[1] + s * x + c * y + dy
    return q.reshape(tri.shape)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("capture", type=Path)
    ap.add_argument("cameras", type=Path)
    ap.add_argument("model")
    ap.add_argument("out", type=Path)
    ap.add_argument("--every", type=int, default=4)
    ap.add_argument("--only", default="", help="comma-separated name prefixes to fit (default: all furniture)")
    ap.add_argument("--coarse", type=float, default=0.15, help="coarse step in metres (grid is 7 x 7 steps)")
    ap.add_argument("--start", type=Path, default=None, help="existing pose_fit.json: its moves are applied first and kept")
    a = ap.parse_args()
    cams = json.loads(a.cameras.read_text())
    O, D, T = lidar_rays(a.capture, cams, a.every)
    P = O + D * T[:, None]
    tri = np.fromfile(a.model + ".f32", np.float32).reshape(-1, 3, 3)
    meta = json.loads(Path(a.model + ".json").read_text())
    lab = np.repeat([l for l, _ in meta["labels"]], [n for _, n in meta["labels"]])
    insts = [i for i in meta["pivots"] if not i.split("#")[0].startswith(SKIP)]
    if a.only:
        insts = [i for i in insts if i.startswith(tuple(a.only.split(",")))]
    base = scene_of(tri)
    hit = base.cast_rays(o3d.core.Tensor(np.concatenate([O, D], 1)))
    prim = hit["primitive_ids"].numpy()
    hit_lab = np.where(np.isfinite(hit["t_hit"].numpy()), lab[np.minimum(prim, len(lab) - 1)], "")
    result = dict(json.loads(a.start.read_text())["objects"]) if a.start else {}
    for inst in insts:
        own = lab == inst
        if not own.any():
            continue
        lo, hi = tri[own].reshape(-1, 3).min(0) - 0.6, tri[own].reshape(-1, 3).max(0) + 0.6
        near = (hit_lab == inst) | np.all((P > lo) & (P < hi), axis=1)
        if near.sum() < 300:
            continue
        o_, d_, t_ = O[near], D[near], T[near]
        rest = tri[~own]
        pv = meta["pivots"][inst]
        def score(dx, dy, dyaw, remove=False):
            return error(scene_of(rest if remove else np.concatenate([rest, moved(tri[own], pv, dx, dy, dyaw)])), o_, d_, t_)
        e0 = score(0, 0, 0)
        best = (e0, 0.0, 0.0, 0.0, False)
        er = score(0, 0, 0, True)
        if er < best[0]:
            best = (er, 0.0, 0.0, 0.0, True)
        for step, span, ystep in ((a.coarse, 3, 0.35), (a.coarse / 3, 2, 0.12), (0.04, 2, 0.06)):
            if best[4]:
                break
            cx, cy, cyaw = best[1], best[2], best[3]
            for dx in cx + step * np.arange(-span, span + 1):
                for dy in cy + step * np.arange(-span, span + 1):
                    for dyaw in cyaw + ystep * np.arange(-2, 3):
                        e = score(dx, dy, dyaw)
                        if e < best[0] - 1e-5:
                            best = (e, float(dx), float(dy), float(dyaw), False)
        gain = e0 - best[0]
        print(f"{inst:18s} rays {int(near.sum()):7d}  err {100 * e0:6.2f}% -> {100 * best[0]:6.2f}%  "
              f"{'REMOVE' if best[4] else f'dx {best[1]:+.2f} dy {best[2]:+.2f} dyaw {best[3]:+.2f}'}", flush=True)
        if gain > 0.002 and not best[4]:  # keep moves worth more than 0.2 points on their own rays; removals are reported only
            prev = result.get(inst, {"dx": 0, "dy": 0, "dyaw": 0})
            result[inst] = {"dx": round(prev["dx"] + best[1], 3), "dy": round(prev["dy"] + best[2], 3), "dyaw": round(prev["dyaw"] + best[3], 3), "remove": False,
                            "rays": int(near.sum()), "error_before_pct": round(100 * e0, 2), "error_after_pct": round(100 * best[0], 2)}
            tri[own] = moved(tri[own], pv, best[1], best[2], best[3])
    a.out.write_text(json.dumps({"source": "photoreal/fit_poses.py against the metric LiDAR registration", "objects": result}, indent=1))
    print(f"{len(result)} objects changed -> {a.out}")


if __name__ == "__main__":
    main()
