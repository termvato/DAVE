"""Fuse a Stray Scanner capture (Z up, metres).
Pass 1: back-project every depth frame (confidence >= minconf), voxel-average -> cloud.ply
Pass 2: Open3D UniformTSDFVolume over a cube round a given centre -> mesh.ply
(ScalableTSDFVolume returns an empty volume in this open3d 0.20 / numpy 2 install, so the uniform one is used.)
usage: python -I fuse.py <scan_dir> <out_dir> cloud [minconf]
       python -I fuse.py <scan_dir> <out_dir> tsdf cx cy cz length resolution"""
import sys, os, numpy as np, cv2, open3d as o3d
from scipy.spatial.transform import Rotation as R
scan, out, mode = sys.argv[1], sys.argv[2], sys.argv[3]
odo = np.genfromtxt(os.path.join(scan, "odometry.csv"), delimiter=",", skip_header=1)
DW, DH = 256, 192
Y2Z = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])  # ARKit Y-up -> Z-up


def frames(maxd=3.0, minconf=1):
    cap = cv2.VideoCapture(os.path.join(scan, "rgb.mp4"))
    W = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    s = DW / W
    for i, row in enumerate(odo):
        ok, bgr = cap.read()
        if not ok:
            break
        d = cv2.imread(os.path.join(scan, "depth", f"{i:06d}.png"), cv2.IMREAD_UNCHANGED).copy()
        c = cv2.imread(os.path.join(scan, "confidence", f"{i:06d}.png"), cv2.IMREAD_UNCHANGED)
        d[c < minconf] = 0
        d[d > maxd * 1000] = 0
        rgb = cv2.cvtColor(cv2.resize(bgr, (DW, DH), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        T = np.eye(4); T[:3, :3] = R.from_quat(row[5:9]).as_matrix(); T[:3, 3] = row[2:5]
        yield i, d, rgb, Y2Z @ T, (row[9] * s, row[10] * s, row[11] * s, row[12] * s)


if mode == "cloud":
    minconf = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    u, v = np.meshgrid(np.arange(DW), np.arange(DH))
    P, C, poses = [], [], []
    for i, d, rgb, T, (fx, fy, cx, cy) in frames(minconf=minconf):
        poses.append(T)
        m = d > 0
        z = d[m] / 1000.0
        pc = np.stack([(u[m] - cx) / fx * z, (v[m] - cy) / fy * z, z], 1)
        P.append((pc @ T[:3, :3].T + T[:3, 3]).astype(np.float32)); C.append(rgb[m])
    P = np.concatenate(P); C = np.concatenate(C).astype(np.float64) / 255
    np.save(os.path.join(out, "poses_zup.npy"), np.array(poses))
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P.astype(np.float64)))
    pcd.colors = o3d.utility.Vector3dVector(C)
    print("raw points", len(P))
    pcd = pcd.voxel_down_sample(0.004)
    pcd, _ = pcd.remove_statistical_outlier(20, 2.0)
    o3d.io.write_point_cloud(os.path.join(out, f"cloud_c{minconf}.ply"), pcd)
    print("points", len(pcd.points), "bounds", pcd.get_min_bound(), pcd.get_max_bound())
    Pp = np.array(poses)[:, :3, 3]; print("cam path min/max", Pp.min(0), Pp.max(0))
else:
    cx0, cy0, cz0, L, res = [float(a) for a in sys.argv[4:9]]
    vol = o3d.pipelines.integration.UniformTSDFVolume(length=L, resolution=int(res), sdf_trunc=4 * L / res,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8, origin=np.array([cx0 - L / 2, cy0 - L / 2, cz0 - L / 2]))
    for i, d, rgb, T, (fx, fy, cx, cy) in frames():
        K = o3d.camera.PinholeCameraIntrinsic(DW, DH, fx, fy, cx, cy)
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(o3d.geometry.Image(np.ascontiguousarray(rgb)),
            o3d.geometry.Image(d), depth_scale=1000.0, depth_trunc=3.0, convert_rgb_to_intensity=False)
        vol.integrate(rgbd, K, np.linalg.inv(T))
    mesh = vol.extract_triangle_mesh(); mesh.compute_vertex_normals()
    o3d.io.write_triangle_mesh(os.path.join(out, "mesh.ply"), mesh)
    print("mesh", mesh)
