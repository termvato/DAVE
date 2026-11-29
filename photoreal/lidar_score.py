"""Per-ray agreement between the 3D model and the full LiDAR capture.

For every confident LiDAR depth pixel of every k-th capture frame, cast the same ray (same pose and pixel)
into the model's static geometry and compare distances: error = |model - lidar| / lidar. The robot and the
loose parts are not in the model export (they move), so rays whose LiDAR point lies in the arm's space above
the table are scored apart (the real arm is in them), and rays the model misses are counted separately. Pixels on people (Mask R-CNN
masks from splat/people_masks.py) are left out when --masks is given, and so are rays longer than MAX_RANGE (5 m,
the LiDAR's measured range). Rays through the window openings and rays in the arm's box are chosen from the LiDAR
side only (identical for every model) and reported apart. The headline also gives the mean with missed rays counted
as 100 %.

    cd photoreal/lidar && uv run python ../lidar_score.py <capture dir> <cameras json> <model prefix> <out prefix> [--every 6] [--masks people_masks.npz]

The LiDAR rays of a (capture, every, confidence, masks, stride) choice are cached in tmp/lidar_ray_cache/ (built
once, a few seconds to load). Writes <out>.json (summary, per hit object), <out>_map.png (top-down mean error
per 5 cm cell, world frame) and appends the summary to photoreal/measured/lidar_score_history.jsonl.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
HISTORY = ROOT / "measured" / "lidar_score_history.jsonl"
CACHE = ROOT.parent / "tmp" / "lidar_ray_cache"
ARM_BOX = ((-0.45, 0.95), (-0.65, 0.65), (0.03, 1.7))  # world x, y, z: where the arm moves above the table
MAP = (-2.5, 6.5, -6.0, 7.0, 0.05)                      # x0, x1, y0, y1, cell
# iPhone LiDAR depth is measured to ~5 m; beyond that ARKit's depth map is estimated (capture 2 has confidence 1
# pixels at 7.8 to 9.9 m, and rays through the windows return such values), so rays longer than this are not scored.
MAX_RANGE = 5.0
CONFIDENCE = 1      # minimum LiDAR confidence (0..2) used by scoreboard.py and remote.py score
CACHE_VERSION = 4   # bump when the ray construction changes (the cache is shared by every agent)
DEFINITION = 4      # score definition, written to every history line: 4 = range 5 m, window (incl. beyond the outer wall) and arm-box rays apart
# Window openings in the window wall (photoreal/web/src/venue/common.js ROOM, from capture 2): LiDAR points behind the
# wall's room face (x < -1.67) inside an opening (y span, z from the sill top -0.35 to the head 1.84) are on or
# through the glass. The phone's depth there is the glass, a blind or a noisy mix, not the exterior; those rays are
# decided from the LiDAR side only (the same rays for every model) and reported apart, not scored. So are LiDAR
# points beyond the window wall's outer face (x < -1.95: glass plane -1.90, wall outer face -1.92, common.js): nothing
# of the room is there, the phone saw through the glass (capture 2: terrace points at x -1.9 to -3.9, below the sill).
WINDOW_X = -1.67
OUTSIDE_X = -1.95
WINDOW_Z = (-0.35, 1.84)
WINDOWS_Y = ((-8.705, -7.615), (-5.705, -4.615), (-2.705, -1.615), (0.295, 1.385), (3.295, 4.385), (6.295, 7.385),
             (9.295, 10.385))


def capture_rays(capture: Path, cameras: Path, every: int, confidence: int, masks: Path | None,
                 stride: int = 1) -> dict[str, np.ndarray]:
    """World-frame LiDAR rays of every `every`-th frame (every `stride`-th pixel in u and v): origin `o`,
    unit direction `d`, LiDAR distance `t`, frame index `frame`, flags `in_arm_box` (LiDAR point where the arm moves
    above the table: the real arm is in these, the export has no robot) and `window` (see WINDOWS_Y); `masked` counts
    rays dropped on people."""
    src = [cameras, cameras.parent / "venue_scan_world_transform.json"] + ([masks] if masks else [])
    code = hashlib.sha1(inspect.getsource(capture_rays).encode()).hexdigest()  # an edit here rebuilds the cache
    key = hashlib.sha1(json.dumps([CACHE_VERSION, code, ARM_BOX, MAX_RANGE, OUTSIDE_X, WINDOW_X, WINDOW_Z, WINDOWS_Y, str(capture.resolve()), every, confidence, stride,
                                   [(str(p.resolve()), p.stat().st_mtime) for p in src]]).encode()).hexdigest()[:12]
    path = CACHE / f"{capture.name}_e{every}_c{confidence}_s{stride}_{'m' if masks else 'u'}_{key}.npz"
    if path.exists():
        z = np.load(path)
        return {k: z[k] for k in z.files}
    cams = json.loads(cameras.read_text())
    scale = float(json.loads(src[1].read_text())["scale"])  # LiDAR metres -> world metres, as the registration applied
    people = None
    if masks:
        z = np.load(masks)
        people = dict(zip(z["frames"].tolist(), z["masks"]))
    O, D, T, F, B, Wn, masked = [], [], [], [], [], [], 0
    for k in range(0, len(cams["frames"]) - 1, every):
        f = cams["frames"][k]
        d = cv2.imread(str(capture / "depth" / f"{k:06d}.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0
        c = cv2.imread(str(capture / "confidence" / f"{k:06d}.png"), cv2.IMREAD_UNCHANGED)
        h, w = d.shape
        valid = (c >= confidence) & (d > 0.1) & (d * scale < MAX_RANGE)  # depth along z <= distance: rechecked below
        if people is not None:
            if k not in people:
                raise KeyError(f"frame {k} has no people mask in {masks} (masks every 2 frames: use an even --every)")
            masked += int((valid & people[k]).sum())
            valid &= ~people[k]
        grid = np.zeros_like(valid)
        grid[::stride, ::stride] = True
        v, u = np.nonzero(valid & grid)
        sx, sy = w / cams["width"], h / cams["height"]
        fx, fy, cx, cy = f["fx"] * sx, f["fy"] * sy, f["cx"] * sx, f["cy"] * sy
        ray_cam = np.stack([(u + 0.5 - cx) / fx, (v + 0.5 - cy) / fy, np.ones(len(u))], 1)
        norm = np.linalg.norm(ray_cam, axis=1)
        M = np.asarray(f["cam_to_world_opencv"])
        dirs = (ray_cam / norm[:, None]) @ M[:3, :3].T
        t = scale * d[v, u] * norm
        p = M[:3, 3] + dirs * t[:, None]
        keep = t < MAX_RANGE
        box = np.all([(p[:, i] > lo) & (p[:, i] < hi) for i, (lo, hi) in enumerate(ARM_BOX)], axis=0)
        window = (p[:, 0] < OUTSIDE_X) | (p[:, 0] < WINDOW_X) & (p[:, 2] > WINDOW_Z[0]) & (p[:, 2] < WINDOW_Z[1]) & np.any(
            [(p[:, 1] > a) & (p[:, 1] < b) for a, b in WINDOWS_Y], axis=0)
        O.append(np.broadcast_to(M[:3, 3], (int(keep.sum()), 3)))
        D.append(dirs[keep]); T.append(t[keep]); F.append(np.full(int(keep.sum()), k, np.int32))
        B.append(box[keep]); Wn.append(window[keep])
    r = {"o": np.concatenate(O).astype(np.float32), "d": np.concatenate(D).astype(np.float32),
         "t": np.concatenate(T).astype(np.float32), "frame": np.concatenate(F), "masked": np.array(masked),
         "in_arm_box": np.concatenate(B), "window": np.concatenate(Wn)}
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npz")  # several agents may build the same cache at once
    np.savez(tmp, **r)
    os.replace(tmp, path)
    return r


def model_sha1(model: str) -> str:
    return hashlib.sha1(Path(model + ".f32").read_bytes() + Path(model + ".json").read_bytes()).hexdigest()[:12]


def load_model(model: str) -> tuple[o3d.t.geometry.RaycastingScene, np.ndarray, np.ndarray]:
    """Raycasting scene of an export_static.mjs export, triangle -> label index, label names."""
    tri = np.fromfile(model + ".f32", np.float32).reshape(-1, 3)
    labels = json.loads(Path(model + ".json").read_text())["labels"]
    tri_label = np.repeat(np.arange(len(labels)), [n for _, n in labels])
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(tri), o3d.core.Tensor(np.arange(len(tri), dtype=np.uint32).reshape(-1, 3)))
    return scene, tri_label, np.array([n for n, _ in labels])


def score(rays: dict[str, np.ndarray], scene: o3d.t.geometry.RaycastingScene, tri_label: np.ndarray) -> dict[str, np.ndarray]:
    """Cast the LiDAR rays into the model. Returns, for the rays the model hits: error `e`, signed model - LiDAR
    distance `s`, LiDAR point `p`, model point `q`, label index `lab`, frame; plus `hit` over all rays."""
    hit = scene.cast_rays(o3d.core.Tensor(np.concatenate([rays["o"], rays["d"]], 1)))
    t_model = hit["t_hit"].numpy()
    ok = np.isfinite(t_model)
    o, d, t = rays["o"][ok], rays["d"][ok], rays["t"][ok]
    return {"hit": ok, "e": np.abs(t_model[ok] - t) / t, "s": t_model[ok] - t, "p": o + d * t[:, None],
            "q": o + d * t_model[ok][:, None], "lab": tri_label[hit["primitive_ids"].numpy()[ok]],
            "frame": rays["frame"][ok]}


def subset(rays: dict[str, np.ndarray], sel: np.ndarray) -> dict[str, np.ndarray]:
    return {k: (v[sel] if v.ndim and len(v) == len(sel) else v) for k, v in rays.items()}


def score_parts(rays: dict[str, np.ndarray], scene, tri_label: np.ndarray) -> dict[str, tuple[dict, dict]]:
    """Score the main ray set and, apart, the rays in the arm's box and through the windows: {part: (rays, result)}."""
    box, win = rays["in_arm_box"], rays["window"]
    parts = {"scored": ~box & ~win, "arm_box": box & ~win, "window": win}
    return {k: (subset(rays, sel), score(subset(rays, sel), scene, tri_label)) for k, sel in parts.items()}


def side_stats(rays: dict[str, np.ndarray], r: dict[str, np.ndarray]) -> dict[str, float]:
    """Rays reported apart (arm box: the real arm is in them; windows: glass): count, misses, median error."""
    n = len(rays["t"])
    return {"rays": n, "miss_rate": round(1 - len(r["e"]) / n, 4) if n else None,
            "median_error_pct": round(100 * float(np.median(r["e"])), 2) if len(r["e"]) else None}


def arm_box_one_sided(rays: dict[str, np.ndarray], r: dict[str, np.ndarray], names: np.ndarray) -> dict:
    """The arm's box, scored one-sided: the real arm can only bring a LiDAR point closer, so a model surface in FRONT
    of the LiDAR point (by more than 2 cm and 5 %) is a model error whatever the arm does (too big or misplaced
    fixture, tripods, props). Rate of such rays and the objects responsible (a missing object cannot show here)."""
    if not len(r["e"]):
        return {"rays": 0}
    front = (r["s"] < -np.maximum(0.02, 0.05 * (rays["t"][r["hit"]])))
    lab = names[r["lab"]]
    by = {}
    for n in np.unique(lab[front]):
        sel = lab == n
        by[str(n)] = {"rays": int(sel.sum()), "in_front_rate": round(float(front[sel].mean()), 3),
                      "median_in_front_cm": round(-100 * float(np.median(r["s"][sel & front])), 1)}
    top = dict(sorted(by.items(), key=lambda kv: -kv[1]["rays"] * kv[1]["in_front_rate"])[:8])
    return {"rays": len(rays["t"]), "model_in_front_rate": round(float(front.mean()), 4), "by_object": top}


def see_through_rate(r: dict[str, np.ndarray], names: np.ndarray) -> float:
    """Share of scored rays whose model hit is outside (exterior/*: terrace, skyline, sky dome) while the LiDAR saw an
    in-room surface (the window rays are already apart): geometry missing in the model. The export includes the sky
    dome, so rays never miss outright; this is the effective miss rate."""
    return round(float(np.mean([n.startswith("exterior/") for n in names[r["lab"]]])), 4) if len(r["lab"]) else 0.0


def scorer_sha() -> str:
    """Hash of the scoring code, written to every history line (the working tree changes under many agents)."""
    here = Path(__file__).resolve().parent
    return hashlib.sha1(b"".join((here / n).read_bytes() for n in ("lidar_score.py", "scoreboard.py"))).hexdigest()[:10]


def stats(e: np.ndarray, misses: int) -> dict[str, float]:
    """Error statistics of the rays the model hits, plus the mean with every missed ray counted as 100 % (removing
    geometry cannot improve that one unless something correct is behind it)."""
    return {"median_error_pct": round(100 * float(np.median(e)), 2),
            "mean_error_pct_with_misses": round(100 * float((np.minimum(e, 1).sum() + misses) / (len(e) + misses)), 2),
            "mean_error_pct_capped_100": round(100 * float(np.mean(np.minimum(e, 1))), 2),
            "within_2pct": round(float(np.mean(e < 0.02)), 4), "within_5pct": round(float(np.mean(e < 0.05)), 4),
            "within_10pct": round(float(np.mean(e < 0.10)), 4)}


def error_map(P: np.ndarray, e: np.ndarray) -> np.ndarray:
    """Top-down mean error per MAP cell (NaN where no ray lands), rows = y from MAP y0 upward."""
    x0, x1, y0, y1, cell = MAP
    W, H = int((x1 - x0) / cell), int((y1 - y0) / cell)
    ix, iy = ((P[:, 0] - x0) / cell).astype(int), ((P[:, 1] - y0) / cell).astype(int)
    inside = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
    cellid = iy[inside] * W + ix[inside]
    acc = np.bincount(cellid, np.minimum(e[inside], 0.3), H * W).reshape(H, W)
    cnt = np.bincount(cellid, None, H * W).reshape(H, W)
    return np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)


def map_image(rgb: np.ndarray, zoom: int = 4) -> Image.Image:
    """Top-down image (rows from MAP y0 up) flipped to north-up, enlarged, with a 1 m grid labelled in metres."""
    x0, x1, y0, y1, cell = MAP
    H, W = rgb.shape[:2]
    im = Image.fromarray(rgb[::-1]).resize((W * zoom, H * zoom), Image.NEAREST)
    dr = ImageDraw.Draw(im)
    for gx in range(int(x0), int(x1) + 1):
        px = (gx - x0) / cell * zoom
        dr.line([(px, 0), (px, H * zoom)], fill=(70, 70, 70)); dr.text((px + 2, 2), str(gx), fill=(200, 200, 200))
    for gy in range(int(y0), int(y1) + 1):
        py = (H - (gy - y0) / cell) * zoom
        dr.line([(0, py), (W * zoom, py)], fill=(70, 70, 70)); dr.text((2, py - 11), str(gy), fill=(200, 200, 200))
    return im


def error_rgb(mean: np.ndarray) -> np.ndarray:
    t = np.clip(np.nan_to_num(mean / 0.15, nan=0), 0, 1)  # 0 % green .. 15 %+ red
    img = np.stack([255 * t, 255 * (1 - t), 40 + 0 * t], -1).astype(np.uint8)
    img[np.isnan(mean)] = 0
    return img


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("capture", type=Path)
    ap.add_argument("cameras", type=Path)
    ap.add_argument("model", type=str)
    ap.add_argument("out", type=str)
    ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--note", default="")
    ap.add_argument("--confidence", type=int, default=CONFIDENCE, help="minimum LiDAR confidence (0..2)")
    ap.add_argument("--masks", type=Path, help="people masks npz (splat/people_masks.py)")
    a = ap.parse_args()

    all_rays = capture_rays(a.capture, a.cameras, a.every, a.confidence, a.masks)
    scene, tri_label, names = load_model(a.model)
    parts = score_parts(all_rays, scene, tri_label)
    rays, r = parts["scored"]
    e, P, L, S, Q, FR = r["e"], r["p"], r["lab"], r["s"], r["q"], r["frame"]
    # Residuals: LiDAR surface in front of the model (missing geometry) and model surface in front of the
    # LiDAR (extra or misplaced geometry), both beyond 5 % and 5 cm.
    big = (e > 0.05) & (np.abs(S) > 0.05)
    np.save(a.out + '_missing.npy', np.concatenate([P[big & (S > 0)], FR[big & (S > 0)][:, None]], 1).astype(np.float32))
    np.save(a.out + '_extra.npy', np.concatenate([Q[big & (S < 0)], L[big & (S < 0)][:, None]], 1).astype(np.float32))

    total = len(rays["t"])
    summary = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "note": a.note, "model": a.model, "tool": "lidar_score",
               "definition": DEFINITION, "scorer_sha": scorer_sha(), "model_sha1": model_sha1(a.model),
               "capture": a.capture.name, "mode": f"every {a.every}, stride 1", "every": a.every, "stride": 1,
               "confidence": a.confidence, "people_masked": bool(a.masks), "max_range_m": MAX_RANGE,
               "arm_box": arm_box_one_sided(*parts["arm_box"], names), "window": side_stats(*parts["window"]),
               "see_through_rate": see_through_rate(r, names),
               "rays": total, "miss_rate": round(1 - len(e) / total, 4), **stats(e, total - len(e))}
    per = {}
    for name in np.unique(names[L]):
        sel = names[L] == name
        if sel.sum() >= 200:
            per[name] = {"rays": int(sel.sum()), "median_error_pct": round(100 * float(np.median(e[sel])), 2)}
    summary_full = {**summary, "by_object": dict(sorted(per.items(), key=lambda kv: -kv[1]["rays"]))}
    Path(a.out + ".json").write_text(json.dumps(summary_full, indent=1))
    with HISTORY.open("a") as fh:
        fh.write(json.dumps(summary) + "\n")
    map_image(error_rgb(error_map(P, e))).save(a.out + "_map.png")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
