"""Orthorectify full-res RGB frames onto the table plane (plane from that frame's LiDAR depth), 1 mm/px.
Only table-level features are true to scale; anything above the table is displaced away from the camera.
Image axes: U to the right (along the long table edge, toward the robot's left), V down (away from the robot).
usage: python -I ortho.py <scan_dir> <out_dir> frame [frame ...]"""
import sys, os, numpy as np, cv2, open3d as o3d
from scipy.spatial.transform import Rotation as R
scan, out = sys.argv[1], sys.argv[2]
TABLE_YAW = np.radians(19.76)
uax = np.array([np.cos(TABLE_YAW), np.sin(TABLE_YAW), 0]); vax = np.array([np.sin(TABLE_YAW), -np.cos(TABLE_YAW), 0])
odo = np.genfromtxt(os.path.join(scan, "odometry.csv"), delimiter=",", skip_header=1)
DW, DH = 256, 192; Y2Z = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0.0]])
uu, vv = np.meshgrid(np.arange(DW), np.arange(DH))
cap = cv2.VideoCapture(os.path.join(scan, "rgb.mp4")); W = cap.get(cv2.CAP_PROP_FRAME_WIDTH); s = DW / W
HALF = float(os.environ.get("HALF", 0.7)); RES = 0.001
for fr in [int(a) for a in sys.argv[3:]]:
    cap.set(cv2.CAP_PROP_POS_FRAMES, fr); ok, bgr = cap.read(); row = odo[fr]
    d = cv2.imread(os.path.join(scan, "depth", f"{fr:06d}.png"), -1).astype(np.float32) / 1000
    c = cv2.imread(os.path.join(scan, "confidence", f"{fr:06d}.png"), -1)
    m = (c >= 2) & (d > 0.2) & (d < 2.5)
    fx, fy, cx, cy = row[9] * s, row[10] * s, row[11] * s, row[12] * s
    pc = np.stack([(uu[m] - cx) / fx * d[m], (vv[m] - cy) / fy * d[m], d[m]], 1)
    Rw = Y2Z @ R.from_quat(row[5:9]).as_matrix(); P = pc @ Rw.T
    hsv0 = cv2.cvtColor(cv2.resize(bgr, (DW, DH), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2HSV)[m]
    dark = (hsv0[:, 2] < 140) & ((hsv0[:, 0] < 30) | (hsv0[:, 1] < 60))   # table is dark wood; keeps the floor from winning the plane fit
    pl, inl = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P[dark])).segment_plane(0.005, 3, 800); pl = np.array(pl)
    if pl[2] < 0: pl = -pl
    n = pl[:3]; h = P @ n + pl[3]; hin = h[dark][inl]
    hsv = cv2.cvtColor(cv2.resize(bgr, (DW, DH), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2HSV)[m]
    cyan = (hsv[:, 0] > 80) & (hsv[:, 0] < 105) & (hsv[:, 1] > 70) & (h > 0.01) & (h < 0.14)
    ctr = np.median(P[cyan], 0); ctr = ctr - n * (ctr @ n + pl[3])           # fixture centroid dropped onto the plane
    ua = uax - n * (uax @ n); ua /= np.linalg.norm(ua); va = np.cross(ua, n)  # in-plane axes; va = ua rotated cw seen from above
    if va @ vax < 0: va = -va
    N = int(2 * HALF / RES); g = (np.arange(N) - N / 2) * RES
    G = ctr + g[None, :, None] * ua + g[:, None, None] * va                   # world-level points on the plane
    Pc = G @ Rw                                                               # back to camera frame (Rw^T applied)
    mapx = (Pc[..., 0] / Pc[..., 2] * row[9] + row[11]).astype(np.float32); mapy = (Pc[..., 1] / Pc[..., 2] * row[10] + row[12]).astype(np.float32)
    mapx[Pc[..., 2] <= 0] = -1
    o = cv2.remap(bgr, mapx, mapy, cv2.INTER_LINEAR)
    for k in range(0, N, 100):
        cv2.line(o, (k, 0), (k, 8), (255, 255, 255), 1); cv2.line(o, (0, k), (8, k), (255, 255, 255), 1)
    cv2.imwrite(os.path.join(out, f"ortho_{fr:04d}.png"), o)
    nad = -n * pl[3] - ctr   # camera centre (origin of P) dropped onto the plane, relative to the image centre
    print(fr, "nadir px (x,y) %.0f %.0f" % (nad @ ua / RES + N / 2, nad @ va / RES + N / 2), "plane inliers", len(inl), "rms mm %.1f" % (hin.std() * 1000), "cam height above table %.3f" % pl[3], "normal z %.4f" % n[2])
