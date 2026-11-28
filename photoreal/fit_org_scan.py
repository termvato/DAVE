"""How the organisers' room scan (as placed in the world by the engine) relates to our metric capture 2.

Samples points on their scan geometry (room_real_cell_scan, scan2) and on our fused capture 2 mesh, keeps the
static structure (more than 1 m above the table) in the overlap, and fits (a) a rigid transform, (b) a similarity (one scale), (c) per-axis scales about the world
origin plus a translation, each by ICP-style alternation with nearest neighbours. Prints residuals so the right
model is clear, and writes the fitted mapping to measured/org_scan_to_metric.json.

    cd photoreal/lidar && uv run ../remote.py run fit_org_scan.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import open3d as o3d

ROOT = Path(__file__).resolve().parent
SCENE = ROOT / "web/assets/scene"
CAP2 = ROOT.parent / "capture/lidar/cap2/out_metric/venue_scan_world.glb"


def org_points(n: int) -> np.ndarray:
    s = json.loads((SCENE / "scene.json").read_text())
    blob = (SCENE / "meshes.bin").read_bytes()
    tris = []
    for g in s["geoms"]:
        if g["name"] not in ("room_real_cell_scan", "room_real_cell_scan2"):
            continue
        m = s["meshes"][str(g["mesh"])]
        p = np.frombuffer(blob, "<f4", m["count"] * 3, m["offset"]).reshape(-1, 3).astype(float)
        w, x, y, z = g["quat"]
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                      [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                      [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
        tris.append(p @ R.T + g["pos"])
    v = np.concatenate(tris)
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v), o3d.utility.Vector3iVector(np.arange(len(v)).reshape(-1, 3)))
    return np.asarray(mesh.sample_points_uniformly(n).points)


def fit(src: np.ndarray, tgt: np.ndarray, model: str, iters: int = 40) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Returns (scales (3,), translation (3,), median residual, fraction within 3 cm). Rotation is identity:
    both are already in the same gravity-aligned world frame; only yaw is checked separately."""
    tree = o3d.geometry.KDTreeFlann(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(tgt)))
    s, t = np.ones(3), np.zeros(3)
    for k in range(iters):
        q = src * s + t
        nn = np.array([tree.search_knn_vector_3d(p, 1)[1][0] for p in q])
        d = np.linalg.norm(tgt[nn] - q, axis=1)
        keep = d < max(0.5 * 0.85 ** k, 0.05)
        a, b = src[keep], tgt[nn[keep]]
        if model == "rigid":
            t = (b - a).mean(0)
        elif model == "similarity":
            ac, bc = a - a.mean(0), b - b.mean(0)
            sc = float((ac * bc).sum() / (ac * ac).sum())
            s, t = np.full(3, sc), b.mean(0) - sc * a.mean(0)
        else:  # per-axis scale + translation
            for i in range(3):
                A = np.c_[a[:, i], np.ones(len(a))]
                s[i], t[i] = np.linalg.lstsq(A, b[:, i], rcond=None)[0]
    q = src * s + t
    nn = np.array([tree.search_knn_vector_3d(p, 1)[1][0] for p in q])
    d = np.linalg.norm(tgt[nn] - q, axis=1)
    return s, t, float(np.median(d)), float(np.mean(d < 0.03))


def main() -> None:
    import trimesh
    cap = trimesh.load(CAP2, force="mesh")
    tgt = np.asarray(cap.sample(400000))
    src = org_points(400000)
    # Overlap: organiser points within the capture 2 footprint (and the capture's points near the organiser scan).
    # Static structure only: more than 1 m above the table top (upper walls, beams, ducts, ceiling); furniture
    # moved between the organisers' scan (27 Nov) and capture 2 (28 Nov).
    tgt = tgt[tgt[:, 2] > 1.0]
    src = src[src[:, 2] > 1.0]
    lo, hi = tgt.min(0), tgt.max(0)
    src = src[np.all((src > lo - 0.3) & (src < hi + 0.3), axis=1)]
    rng = np.random.default_rng(0)
    src = src[rng.choice(len(src), min(len(src), 60000), replace=False)]
    out = {}
    for model in ("rigid", "similarity", "per_axis"):
        s, t, med, frac = fit(src, tgt, model)
        out[model] = {"scale_xyz": s.round(4).tolist(), "translation": t.round(4).tolist(),
                      "median_residual_m": round(med, 4), "within_3cm": round(frac, 3)}
        print(model, out[model], flush=True)
    (ROOT / "measured" / "org_scan_to_metric.json").write_text(json.dumps(
        {"description": "organisers' room scan as placed by the engine -> our metric capture 2: metric = org * scale_xyz + translation",
         **out}, indent=1))


if __name__ == "__main__":
    main()
