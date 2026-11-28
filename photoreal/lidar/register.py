"""Register the fused capture (ARKit world) into the robot world frame.

World frame (rc_engine.cell): table top z = 0, robot base at (0, 0, BASE_Z), z up, metres.

1. ARKit y up -> z up. Floor and table planes from horizontal-normal height peaks; scale = cell.json table
   height / our floor-to-table height (our capture is metric, the organisers' scan is about 8 % larger).
2. Coarse: table top to z = 0, our table rectangle's long axis onto cell.json's, centre onto its centre. Of the
   two 180-degree candidates, keep the one with the robot pedestal at world xy (0, 0).
3. Table ICP (rigid, point-to-plane): our points round the table against cell.json's table box. This is the
   primary transform: the sim draws that table, the robot and the fixture, so ours must sit on them.
4. Room ICP (diagnostic): from 3, rigid point-to-plane against the organisers' room scans (scan.obj, scan2.obj,
   which have the table, pedestal and robot cut out). Reported, saved in the JSON, not applied: with the scale
   mismatch the room and the table cannot both fit, and ICP with free scale drifts on their flat synthetic floor.

usage: python -I register.py <capture folder> <out folder> <engine folder>
writes venue_scan_world.glb, venue_scan_world_transform.json, scan_cameras_world.json, reference_world.ply
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stray import ARKIT_TO_CV, POSE_TO_CV, RGB_SIZE, YUP_TO_ZUP, read_odometry  # noqa: E402


def load_cell(engine: Path):
    spec = importlib.util.spec_from_file_location("rc_cell", engine / "rc_engine" / "cell.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def reference_world(engine: Path, cell) -> tuple[o3d.geometry.TriangleMesh, list[o3d.geometry.TriangleMesh]]:
    """The organisers' scans (already z up in their scan frame, see scan_measurements.json "frame") in world."""
    rot, pos = cell.scan_to_world()
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = rot, pos
    meshes = []
    for name in ("scan.obj", "scan2.obj"):
        m = o3d.io.read_triangle_mesh(str(engine / "rc_engine" / "assets" / "rooms" / "real_cell" / name), True)
        if len(m.triangles) == 0:
            raise ValueError(f"could not read {name}")
        m.transform(T)
        m.compute_vertex_normals()
        meshes.append(m)
    return T, meshes


def table_plane(pts: np.ndarray, normals: np.ndarray) -> tuple[float, np.ndarray, float]:
    """(table height, plane normal, floor height) in a z-up cloud: the two strongest horizontal levels
    0.6 to 1.0 m apart are floor and table; RANSAC refines the table."""
    h = np.abs(normals[:, 2]) > 0.97
    z = pts[h, 2]
    hist, edges = np.histogram(z, bins=np.arange(z.min(), z.max() + 0.01, 0.01))
    order = np.argsort(hist)[::-1][:20]
    levels = edges[order] + 0.005
    pair = [(a, b) for a in levels for b in levels if 0.6 < b - a < 1.0]
    if not pair:
        raise ValueError(f"no floor/table pair among horizontal levels {levels}")
    floor, table = pair[0]
    band = h & (np.abs(pts[:, 2] - table) < 0.03)
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts[band]))
    (a, b, c, d), inl = pc.segment_plane(0.005, 3, 2000)
    n = np.array([a, b, c]) * np.sign(c)
    zt = float(np.median(pts[band][inl, 2]))
    return zt, n / np.linalg.norm(n), float(floor)


def table_rect(pts: np.ndarray, normals: np.ndarray, zt: float) -> tuple[np.ndarray, np.ndarray, tuple]:
    """(centre xy, unit long-axis xy, (length, width)) of the table top: the largest connected horizontal
    patch at the table height."""
    band = (np.abs(normals[:, 2]) > 0.97) & (np.abs(pts[:, 2] - zt) < 0.015)
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts[band]))
    lab = np.asarray(pc.cluster_dbscan(0.03, 20))
    top = pts[band][lab == np.bincount(lab[lab >= 0]).argmax()]
    (cx, cy), (w, h), ang = cv2.minAreaRect(top[:, :2].astype(np.float32))
    a = np.radians(ang if w >= h else ang + 90.0)
    return np.array([cx, cy]), np.array([np.cos(a), np.sin(a)]), (max(w, h), min(w, h))


def similarity(s: float, yaw: float, t: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = s * np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    T[:3, 3] = t
    return T


def table_box(cell) -> o3d.geometry.PointCloud:
    """cell.json's table as a sampled box with normals, in world."""
    t = cell.TABLE
    (L, W), th = t["size"], float(t["thickness"])
    yaw = np.radians(float(t["yaw_deg"]))
    box = o3d.geometry.TriangleMesh.create_box(L, W, th)
    box.translate([-L / 2, -W / 2, -th])
    box.transform(similarity(1.0, yaw, np.array([*t["centre_xy"], 0.0])))
    pc = box.sample_points_uniformly(300_000).voxel_down_sample(0.005)
    pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.03, max_nn=30))
    return pc


def icp(src: o3d.geometry.PointCloud, tgt: o3d.geometry.PointCloud, T: np.ndarray, dists: tuple):
    est = o3d.pipelines.registration.TransformationEstimationPointToPlane()
    crit = o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=80)
    for d in dists:
        r = o3d.pipelines.registration.registration_icp(src, tgt, d, T, est, crit)
        T = r.transformation
    return T, r


def apply(T: np.ndarray, p: np.ndarray) -> np.ndarray:
    return (T[:3, :3] @ p.T).T + T[:3, 3]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("capture", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("engine", type=Path)
    args = ap.parse_args()
    cell = load_cell(args.engine)
    reg = o3d.pipelines.registration

    T_ref, refs = reference_world(args.engine, cell)
    ref = refs[0] + refs[1]
    o3d.io.write_triangle_mesh(str(args.out / "reference_world.ply"), ref)
    room = ref.sample_points_uniformly(1_500_000).voxel_down_sample(0.01)
    room.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.05, max_nn=30))
    table = table_box(cell)

    src = o3d.io.read_triangle_mesh(str(args.out / "venue_scan_arkit.ply"))
    if len(src.triangles) == 0:
        raise ValueError("venue_scan_arkit.ply is empty; run fuse.py first")
    src_pc = o3d.geometry.PointCloud(src.vertices).voxel_down_sample(0.01)
    src_pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.05, max_nn=30))
    pts = np.asarray(src_pc.points)

    # 1. planes and scale, in our z-up frame
    zup = o3d.geometry.TriangleMesh(src)
    zup.transform(YUP_TO_ZUP)
    zup.compute_vertex_normals()
    v, n = np.asarray(zup.vertices), np.asarray(zup.vertex_normals)
    zt, normal, floor = table_plane(v, n)
    centre, axis, size = table_rect(v, n, zt)
    ref_h = float(cell.TABLE["height"])
    scale = ref_h / (zt - floor)
    print(f"ours: table top {zt - floor:.3f} m above floor (cell.json {ref_h}), top {size[0]:.3f} x {size[1]:.3f} m "
          f"(cell.json {cell.TABLE['size']}), tilt {np.degrees(np.arccos(normal[2])):.2f} deg -> scale {scale:.4f}")

    # 2. coarse from the table rectangle; the pedestal decides the 180-degree flip
    world_axis_yaw = np.radians(float(cell.TABLE["yaw_deg"]))
    world_centre = np.array([*cell.TABLE["centre_xy"], 0.0])
    cands = []
    for flip in (0.0, np.pi):
        yaw = world_axis_yaw + flip - np.arctan2(axis[1], axis[0])
        c3 = similarity(scale, yaw, np.zeros(3))[:3, :3] @ [centre[0], centre[1], zt]
        T0 = similarity(scale, yaw, world_centre - c3) @ YUP_TO_ZUP
        p = apply(T0, pts)
        column = int(((np.linalg.norm(p[:, :2], axis=1) < 0.2) & (p[:, 2] > cell.FLOOR_Z + 0.2) & (p[:, 2] < 0.5)).sum())
        print(f"flip {np.degrees(flip):.0f}: {column} points in the robot pedestal column")
        cands.append((column, T0))
    column, T0 = max(cands, key=lambda c: c[0])
    if column < 200 or min(c[0] for c in cands) > 0.3 * column:
        raise ValueError(f"pedestal test ambiguous: {[c[0] for c in cands]}")

    # 3. table ICP: our points near the table top and sides against the sim's table box
    p = apply(T0, pts)
    L, W = cell.TABLE["size"]
    local = apply(similarity(1.0, -np.radians(float(cell.TABLE["yaw_deg"])), np.zeros(3)), p - world_centre)
    near = (np.abs(local[:, 0]) < L / 2 + 0.05) & (np.abs(local[:, 1]) < W / 2 + 0.05) & (p[:, 2] > -0.2) & (p[:, 2] < 0.02)
    T, r = icp(src_pc.select_by_index(np.nonzero(near)[0]), table, T0, (0.05, 0.02, 0.01))
    shift = apply(T @ np.linalg.inv(T0), world_centre[None])[0] - world_centre
    print(f"table ICP on {near.sum()} points: fitness {r.fitness:.3f}, inlier RMSE {r.inlier_rmse * 1000:.1f} mm at 10 mm; "
          f"moved the coarse table centre by {shift.round(3)} m")
    table_fit = {"fitness": r.fitness, "inlier_rmse_m": r.inlier_rmse, "max_dist_m": 0.01, "points": int(near.sum())}

    # 4. room ICP, diagnostic only
    T_room, rr = icp(src_pc, room, T, (0.1, 0.05, 0.03, 0.015))
    c_tab = world_centre
    c_room = apply(T_room @ np.linalg.inv(T), world_centre[None])[0]
    dyaw = np.degrees(np.arctan2((T_room[:3, :3] @ np.linalg.inv(T[:3, :3]))[1, 0], (T_room[:3, :3] @ np.linalg.inv(T[:3, :3]))[0, 0]))
    print(f"room ICP would move our table centre by {(c_room - c_tab).round(3)} m and yaw by {dyaw:.2f} deg")
    room_fit = {}
    for name, M in [("table-anchored", T), ("room-icp", T_room)]:
        for d in (0.015, 0.03, 0.1):
            e = reg.evaluate_registration(src_pc, room, d, M)
            room_fit[f"{name}@{d}"] = {"fitness": e.fitness, "inlier_rmse_m": e.inlier_rmse}
            print(f"vs room scans, {name}, at {d} m: fitness {e.fitness:.3f}, inlier RMSE {e.inlier_rmse * 1000:.1f} mm")

    src.transform(T)
    c = (np.asarray(src.vertex_colors) * 255).round().astype(np.uint8)
    glb = trimesh.Trimesh(vertices=np.asarray(src.vertices), faces=np.asarray(src.triangles), vertex_colors=c, process=False)
    glb.export(str(args.out / "venue_scan_world.glb"))
    print(f"venue_scan_world.glb: {len(glb.vertices)} vertices, {len(glb.faces)} triangles")

    (args.out / "venue_scan_world_transform.json").write_text(json.dumps({
        "description": "4x4 row-major similarity (rotation times uniform 'scale'): Stray Scanner / ARKit world "
                       "(y up, as in odometry.csv) -> robot world (table top z = 0, robot base at (0, 0, BASE_Z), "
                       "z up, metres). 'arkit_to_world' is applied to venue_scan_world.glb (anchored on cell.json's "
                       "table); 'room_icp_arkit_to_world' is the alternative fitted to the organisers' room scans.",
        "arkit_to_world": T.tolist(),
        "room_icp_arkit_to_world": T_room.tolist(),
        "coarse_arkit_to_world": T0.tolist(),
        "scan_to_world_reference": T_ref.tolist(),
        "scale": scale,
        "base_z": cell.BASE_Z,
        "ours_table_above_floor_m": zt - floor,
        "ours_table_top_size_m": list(size),
        "table_icp": table_fit,
        "room_eval": room_fit,
        "room_icp_shift_of_table_centre_m": (c_room - c_tab).tolist(),
        "room_icp_yaw_deg": dyaw,
    }, indent=1))

    cams = []
    for row in read_odometry(args.capture):
        T_cv = T @ row["T_wc"] @ POSE_TO_CV
        T_cv[:3, :3] /= scale  # the scale moves camera centres; the rotation stays orthonormal
        fx, fy, cx, cy = row["K"]
        cams.append({"frame": row["frame"], "timestamp": row["timestamp"],
                     "cam_to_world_opencv": T_cv.tolist(),
                     "cam_to_world_opengl": (T_cv @ ARKIT_TO_CV).tolist(),
                     "fx": fx, "fy": fy, "cx": cx, "cy": cy})
    (args.out / "scan_cameras_world.json").write_text(json.dumps({
        "description": "Per-frame camera-to-world 4x4 (row-major, rigid) in the robot world frame, positions "
                       "scaled with the mesh. opencv: x right, y down, z forward. opengl: x right, y up, z "
                       "backward (looks along -z). Intrinsics in pixels for the 1920 x 1440 rgb.mp4 frames. "
                       "Entry k is frame k of rgb.mp4 (the 726th frame does not decode).",
        "width": RGB_SIZE[0], "height": RGB_SIZE[1], "frames": cams}))
    print(f"scan_cameras_world.json: {len(cams)} cameras")


if __name__ == "__main__":
    main()
