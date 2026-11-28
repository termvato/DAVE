"""Second pass, better conditioned than the free 6-DoF silhouette fit: the camera's tilt and height come from the
LiDAR table plane of the same frame; only the fixture's place on that plane is fitted to the cyan silhouette:
x, y, yaw, plus a model scale s (1.0 = LiDAR metres agree with the 250 x 230 CAD footprint) and the block height hb.
Output poses T_cam<-fixture have z exactly along the LiDAR plane normal and the origin on the LiDAR plane.
usage: python -I fixture_on_plane.py <scan_dir> <poses_in.npz> <poses_out.npz>"""
import sys, os, numpy as np, cv2
from scipy.optimize import minimize
scan, pin, pout = sys.argv[1:4]
odo = np.genfromtxt(os.path.join(scan, "odometry.csv"), delimiter=",", skip_header=1)
z = np.load(pin); ids, Ts = z["ids"], z["T"]
DW, DH = 256, 192; sc = DW / 1920; uu, vv = np.meshgrid(np.arange(DW), np.arange(DH)); SC = 0.5
cap = cv2.VideoCapture(os.path.join(scan, "rgb.mp4"))
def box(x0, x1, y0, y1, z0, z1): return np.array([[x, y, zz] for x in (x0, x1) for y in (y0, y1) for zz in (z0, z1)], float) / 1000
def model(s, hb): return box(-26, 125, -115, 115, 0, hb * 1000) * [s, s, 1], box(-125, -26, -115, 115, 0, 22) * [s, s, 1]
def mask_of(bgr):
    small = cv2.resize(bgr, None, fx=SC, fy=SC, interpolation=cv2.INTER_AREA); hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (84, 60, 95), (101, 255, 255)); m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(m); b = 1 + np.argmax(st[1:, 4]); mm = (lab == b).astype(np.uint8)
    cs, _ = cv2.findContours(mm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); out = np.zeros_like(mm); cv2.drawContours(out, cs, -1, 1, -1); return out
res = []
for i, T in zip(ids, Ts):
    d = cv2.imread(os.path.join(scan, "depth", f"{i:06d}.png"), -1).astype(np.float32) / 1000
    c = cv2.imread(os.path.join(scan, "confidence", f"{i:06d}.png"), -1); m = (c >= 2) & (d > 0.2) & (d < 2.5)
    fx, fy, cx, cy = odo[i, 9] * sc, odo[i, 10] * sc, odo[i, 11] * sc, odo[i, 12] * sc
    pc = np.stack([(uu[m] - cx) / fx * d[m], (vv[m] - cy) / fy * d[m], d[m]], 1)
    Tfc = np.linalg.inv(T); pf = pc @ Tfc[:3, :3].T + Tfc[:3, 3]
    k = (np.abs(pf[:, 2]) < 0.07) & (np.abs(pf[:, 0]) < 0.55) & (np.abs(pf[:, 1]) < 0.45) & ~((np.abs(pf[:, 0]) < 0.17) & (np.abs(pf[:, 1]) < 0.16))
    q = pc[k]
    if len(q) < 2500: continue
    for _ in range(4):                                     # plane n.x = d0 in camera coords, trimmed least squares
        cen = q.mean(0); n = np.linalg.svd(q - cen, full_matrices=False)[2][2]; r = (q - cen) @ n; q = q[np.abs(r) < max(0.006, 2 * r.std())]
    if n @ T[:3, 2] < 0: n = -n                            # same side as the fixture's z axis
    rms = ((q - cen) @ n).std()
    o0 = T[:3, 3] - n * ((T[:3, 3] - cen) @ n)             # silhouette-pose origin dropped onto the plane
    x0 = T[:3, 0] - n * (T[:3, 0] @ n); x0 /= np.linalg.norm(x0); y0 = np.cross(n, x0)
    Km = np.array([[odo[i, 9], 0, odo[i, 11]], [0, odo[i, 10], odo[i, 12]], [0, 0, 1]])
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(i)); mk = mask_of(cap.read()[1])
    def pose(p):
        ca, sa = np.cos(p[2]), np.sin(p[2]); Rm = np.stack([ca * x0 + sa * y0, -sa * x0 + ca * y0, n], 1); return Rm, o0 + p[0] * x0 + p[1] * y0
    B0 = np.r_[model(1, 0.115)]; pj = cv2.projectPoints(B0, cv2.Rodrigues(pose(np.zeros(3))[0])[0], o0, Km, None)[0][:, 0] * SC; pad = 40
    a0, b0 = max(int(pj[:, 0].min()) - pad, 0), max(int(pj[:, 1].min()) - pad, 0); a1, b1 = int(pj[:, 0].max()) + pad, int(pj[:, 1].max()) + pad
    mc = np.ascontiguousarray(mk[b0:b1, a0:a1]); Kc = Km.copy(); Kc[0, 2] -= a0 / SC; Kc[1, 2] -= b0 / SC
    def cost(p, free):
        s, hb = (p[3], p[4]) if free else (1.0, 0.115); Rm, t = pose(p); out = np.zeros(mc.shape, np.uint8)
        for B in model(s, hb):
            pp = cv2.projectPoints(B, cv2.Rodrigues(Rm)[0], t, Kc, None)[0][:, 0] * SC
            cv2.fillConvexPoly(out, cv2.convexHull(pp.astype(np.float32)).astype(np.int32), 1)
        return 1 - (out & mc).sum() / max((out | mc).sum(), 1)
    b3 = minimize(lambda p: cost(p, False), np.zeros(3), method="Powell", options={"xtol": 1e-4, "ftol": 1e-6})
    b5 = minimize(lambda p: cost(p, True), np.r_[b3.x, 1.0, 0.115], method="Powell", options={"xtol": 1e-4, "ftol": 1e-6})
    Rm, t = pose(b3.x); To = np.eye(4); To[:3, :3] = Rm; To[:3, 3] = t
    Rm5, t5 = pose(b5.x); T5 = np.eye(4); T5[:3, :3] = Rm5; T5[:3, 3] = t5
    res.append((i, To, 1 - b3.fun, T5, 1 - b5.fun, b5.x[3], b5.x[4], rms, -(Tfc[:3, 3] * 0 + (np.zeros(3) - cen) @ n)))
ids2 = np.array([r[0] for r in res]); iou3 = np.array([r[2] for r in res]); iou5 = np.array([r[4] for r in res]); s = np.array([r[5] for r in res]); hb = np.array([r[6] for r in res])
np.savez(pout, ids=ids2, T=np.array([r[1] for r in res]), iou=iou3, T5=np.array([r[3] for r in res]), iou5=iou5, s=s, hb=hb, plane_rms=np.array([r[7] for r in res]), cam_h=np.array([r[8] for r in res]))
def st(x, name): print("%-34s median %.4f  IQR [%.4f %.4f]  n=%d" % (name, np.median(x), *np.percentile(x, [25, 75]), len(x)))
st(iou3, "IoU, CAD size, 3 DoF"); st(iou5, "IoU, with scale + block height"); g = iou5 > 0.95
st(s[g], "model scale s (CAD/LiDAR metres)"); st(hb[g] * 1000, "block height hb (mm, LiDAR metres)"); st(hb[g] / s[g] * 1000, "block height / s (mm, CAD units)")
st(np.array([r[7] for r in res]) * 1000, "LiDAR table plane rms (mm)")
