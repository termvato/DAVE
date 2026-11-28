"""Register a second Stray Scanner capture onto the first (both metric, rigid, gravity shared), then into the
world frame through the first capture's metric registration.

ARKit frames are y up for both captures, so only a yaw and a translation separate them. Search the yaw on a
1 degree grid with ICP from each start on 5 cm samples, keep the best fitness, refine at 2 cm and 1 cm.

    uv run python -I register_pair.py <mesh 1 arkit .ply> <mesh 2 arkit .ply> <registration 1 json> <out dir>

Writes <out>/venue_scan_world.glb, <out>/venue_scan_world_transform.json (arkit_to_world, scale 1) and prints
fitness and RMSE.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d
import trimesh


def yaw_y(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    T = np.eye(4)
    T[0, 0], T[0, 2], T[2, 0], T[2, 2] = c, s, -s, c  # rotation about ARKit's up axis (y)
    return T


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mesh1", type=Path)
    ap.add_argument("mesh2", type=Path)
    ap.add_argument("reg1", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    m1, m2 = o3d.io.read_triangle_mesh(str(a.mesh1)), o3d.io.read_triangle_mesh(str(a.mesh2))
    p1 = m1.sample_points_uniformly(400000)
    p2 = m2.sample_points_uniformly(800000)
    for p in (p1, p2):
        p.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30))
    d1, d2 = p1.voxel_down_sample(0.05), p2.voxel_down_sample(0.05)
    c1, c2 = np.asarray(d1.points).mean(0), np.asarray(d2.points).mean(0)
    best = None
    for deg in range(0, 360, 4):
        T0 = np.eye(4)
        T0[:3, 3] = -c2
        T0 = yaw_y(np.radians(deg)) @ T0
        T0[:3, 3] += c1
        r = o3d.pipelines.registration.registration_icp(d2, d1, 0.3, T0,
            o3d.pipelines.registration.TransformationEstimationPointToPlane(),
            o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=40))
        if best is None or r.fitness > best.fitness or (r.fitness == best.fitness and r.inlier_rmse < best.inlier_rmse):
            best = r
    T = best.transformation
    print(f"coarse: fitness {best.fitness:.3f} rmse {best.inlier_rmse:.3f}")
    for v, dist in ((0.03, 0.1), (0.015, 0.04), (0.01, 0.02)):
        s1, s2 = p1.voxel_down_sample(v), p2.voxel_down_sample(v)
        r = o3d.pipelines.registration.registration_icp(s2, s1, dist, T,
            o3d.pipelines.registration.TransformationEstimationPointToPlane(),
            o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=60))
        T = r.transformation
        print(f"refine voxel {v}: fitness {r.fitness:.3f} rmse {r.inlier_rmse:.4f} m")
    up = T[:3, :3] @ np.array([0, 1, 0])
    print(f"up axis after registration: {up.round(4)} (tilt {np.degrees(np.arccos(np.clip(up[1], -1, 1))):.2f} deg)")
    A1 = np.asarray(json.loads(a.reg1.read_text())["arkit_to_world"])
    A2 = A1 @ T
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "venue_scan_world_transform.json").write_text(json.dumps({
        "description": "capture 2 ARKit -> world: rigid ICP onto capture 1 (ARKit), then capture 1's metric arkit_to_world",
        "arkit_to_world": A2.tolist(), "capture2_to_capture1": T.tolist(), "scale": 1.0,
        "icp_fitness_1cm": r.fitness, "icp_rmse_1cm": r.inlier_rmse}, indent=1))
    tm = trimesh.load(a.mesh2, force="mesh")
    v = np.c_[np.asarray(tm.vertices), np.ones(len(tm.vertices))] @ A2.T
    tm.vertices = v[:, :3]
    tm.export(a.out / "venue_scan_world.glb")
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
