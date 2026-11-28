"""Cluster LiDAR-vs-model residual points into objects: what the model lacks (missing) or has wrong (extra).

    cd photoreal/lidar && uv run python ../residual_clusters.py <score out prefix> [--voxel 0.03]

Prints clusters (centre, size, points, colour from the fused LiDAR mesh) sorted by size; writes
<prefix>_clusters.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d
import trimesh

MESH = Path(__file__).resolve().parent.parent / "capture/lidar/out_metric/venue_scan_world.glb"  # metric registration


def clusters(P: np.ndarray, voxel: float, colours: tuple[np.ndarray, np.ndarray], frames: np.ndarray | None = None) -> list[dict]:
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P.astype(np.float64)))
    counts = {}
    down, _, idx = pc.voxel_down_sample_and_trace(voxel, pc.get_min_bound(), pc.get_max_bound())
    weight = np.array([len(i) for i in idx])
    lab = np.asarray(down.cluster_dbscan(eps=1.5 * voxel, min_points=6))
    V = np.asarray(down.points)
    tree = o3d.geometry.KDTreeFlann(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(colours[0])))
    out = []
    for k in range(lab.max() + 1):
        sel = lab == k
        if weight[sel].sum() < 400:
            continue
        Q = V[sel]
        cols = [colours[1][tree.search_knn_vector_3d(q, 1)[1][0]] for q in Q[:: max(1, len(Q) // 50)]]
        members = np.concatenate([np.asarray(idx[i]) for i in np.nonzero(sel)[0]])
        fr = np.unique(frames[members]) if frames is not None else np.array([])
        out.append({"frames": int(len(fr)), "frame_span": [int(fr.min()), int(fr.max())] if len(fr) else None,
                    "centre": Q.mean(0).round(3).tolist(), "min": Q.min(0).round(2).tolist(), "max": Q.max(0).round(2).tolist(),
                    "rays": int(weight[sel].sum()), "colour": np.median(cols, 0).astype(int).tolist()})
    return sorted(out, key=lambda c: -c["rays"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("prefix")
    ap.add_argument("--voxel", type=float, default=0.03)
    a = ap.parse_args()
    m = trimesh.load(MESH, force="mesh")
    colours = (np.asarray(m.vertices), np.asarray(m.visual.vertex_colors)[:, :3])
    miss_all = np.load(a.prefix + "_missing.npy")
    miss, miss_frames = miss_all[:, :3], miss_all[:, 3].astype(int)
    extra = np.load(a.prefix + "_extra.npy")
    res = {"missing": clusters(miss, a.voxel, colours, miss_frames), "extra": clusters(extra[:, :3], a.voxel, colours)}
    Path(a.prefix + "_clusters.json").write_text(json.dumps(res, indent=1))
    for kind, cl in res.items():
        print(f"== {kind}: {len(cl)} clusters")
        for c in cl[:30]:
            print(c)


if __name__ == "__main__":
    main()
