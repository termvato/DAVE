"""TSDF-fuse a Stray Scanner capture into a vertex-coloured mesh in the ARKit world frame (y up, metres).

usage: python -I fuse.py <capture folder> <out folder> [--voxel 0.01] [--trunc 4.0] [--size 640x480]
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stray import ARKIT_TO_CV, POSE_TO_CV, RGB_SIZE, read_depth, read_frames, read_odometry  # noqa: E402


def backproject(depth: np.ndarray, conf: np.ndarray, K: tuple, T_wc: np.ndarray, scale: float) -> np.ndarray:
    fx, fy, cx, cy = (k * scale for k in K)
    v, u = np.nonzero((conf == 2) & (depth > 0.1))
    z = depth[v, u]
    pts = np.stack([(u + 0.5 - cx) * z / fx, (v + 0.5 - cy) * z / fy, z, np.ones_like(z)])
    return (T_wc @ pts)[:3].T


def check_convention(folder: Path, odo: list[dict]) -> None:
    """Back-project frame pairs with POSE_TO_CV and with the ARKit -> OpenCV flip; POSE_TO_CV must agree better."""
    scale = 256 / RGB_SIZE[0]
    for i, j in [(100, 102), (300, 302), (500, 502)]:  # close pairs: they overlap even in a fast, wide sweep
        res = {}
        for name, flip in [("flip", ARKIT_TO_CV), ("used", POSE_TO_CV)]:
            a = backproject(*read_depth(folder, i), odo[i]["K"], odo[i]["T_wc"] @ flip, scale)
            b = backproject(*read_depth(folder, j), odo[j]["K"], odo[j]["T_wc"] @ flip, scale)
            pa, pb = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(a)), o3d.geometry.PointCloud(o3d.utility.Vector3dVector(b))
            res[name] = float(np.median(np.asarray(pa.compute_point_cloud_distance(pb))))
        print(f"convention check frames {i}/{j}: median NN distance POSE_TO_CV {res['used']:.4f} m, ARKit flip {res['flip']:.4f} m")
        if not res["used"] < 0.6 * res["flip"]:  # clearly better; a slow camera gives a smaller margin
            raise ValueError("POSE_TO_CV does not make frames agree; check the pose convention")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("capture", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--voxel", type=float, default=0.01)
    ap.add_argument("--trunc", type=float, default=4.0)
    ap.add_argument("--size", default="640x480")
    args = ap.parse_args()
    W, H = map(int, args.size.split("x"))
    args.out.mkdir(parents=True, exist_ok=True)

    odo = read_odometry(args.capture)
    n_depth = len(list((args.capture / "depth").glob("*.png")))
    if n_depth != len(odo):
        raise ValueError(f"{n_depth} depth frames but {len(odo)} poses")
    check_convention(args.capture, odo)

    vol = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=args.voxel, sdf_trunc=4 * args.voxel,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
    s = W / RGB_SIZE[0]
    n = 0
    for k, rgb in enumerate(read_frames(args.capture)):
        if k >= len(odo):
            raise ValueError(f"rgb.mp4 has more frames than odometry ({len(odo)})")
        depth, conf = read_depth(args.capture, odo[k]["frame"])
        depth[conf != 2] = 0.0
        depth = cv2.resize(depth, (W, H), interpolation=cv2.INTER_NEAREST)
        color = cv2.resize(rgb, (W, H), interpolation=cv2.INTER_AREA)
        fx, fy, cx, cy = odo[k]["K"]
        intr = o3d.camera.PinholeCameraIntrinsic(W, H, fx * s, fy * s, cx * s, cy * s)
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(np.ascontiguousarray(color)), o3d.geometry.Image(depth),
            depth_scale=1.0, depth_trunc=args.trunc, convert_rgb_to_intensity=False)
        vol.integrate(rgbd, intr, np.linalg.inv(odo[k]["T_wc"] @ POSE_TO_CV))
        n += 1
    # rgb.mp4 declares 726 frames but its last one does not decode (ffprobe reads 725)
    if n < len(odo) - 1:
        raise ValueError(f"rgb.mp4 decoded {n} frames, odometry has {len(odo)}")
    print(f"integrated {n} frames at {W}x{H}, voxel {args.voxel} m")

    mesh = vol.extract_triangle_mesh()
    print(f"raw mesh: {len(mesh.vertices)} vertices, {len(mesh.triangles)} triangles")
    if len(mesh.triangles) == 0:
        raise ValueError("TSDF produced an empty mesh")
    mesh.remove_degenerate_triangles()
    mesh.remove_unreferenced_vertices()
    # drop small floating fragments
    tri_clusters, cluster_n, _ = mesh.cluster_connected_triangles()
    tri_clusters, cluster_n = np.asarray(tri_clusters), np.asarray(cluster_n)
    mesh.remove_triangles_by_mask(cluster_n[tri_clusters] < 500)
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    path = args.out / "venue_scan_arkit.ply"
    o3d.io.write_triangle_mesh(str(path), mesh)
    print(f"{path}: {len(mesh.vertices)} vertices, {len(mesh.triangles)} triangles")


if __name__ == "__main__":
    main()
