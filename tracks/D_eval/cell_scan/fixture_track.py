"""Drift-free camera poses from the fixture itself (it is a known 250 x 230 x 115 mm object, fixture_v3.json).
1. PnP on hand-picked corners in one sharp frame.  2. Carry the pose to the other frames with the odometry's
relative motion and refine each by matching the model silhouette to the cyan mask (IoU).
Output: per frame, T_cam<-fixture (OpenCV camera axes, raw landscape image, metres). Fixture frame = fixture_v3.json:
origin footprint centre on the table, +x away from the tray, z up.
usage: python -I fixture_track.py <scan_dir> <out.npz> [step]"""
import sys, os, numpy as np, cv2
from scipy.spatial.transform import Rotation as R
from scipy.optimize import minimize
scan, outp = sys.argv[1], sys.argv[2]; step = int(sys.argv[3]) if len(sys.argv) > 3 else 3
odo = np.genfromtxt(os.path.join(scan, "odometry.csv"), delimiter=",", skip_header=1)
def Twc(i):
    T = np.eye(4); T[:3, :3] = R.from_quat(odo[i, 5:9]).as_matrix(); T[:3, 3] = odo[i, 2:5]; return T
def K(i): return np.array([[odo[i, 9], 0, odo[i, 11]], [0, odo[i, 10], odo[i, 12]], [0, 0, 1]])
def box(x0, x1, y0, y1, z0, z1): return np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)], float) / 1000
BLOCK = box(-26, 125, -115, 115, 0, 115); TRAY = box(-125, -26, -115, 115, 0, 22)
# hand-picked corners, frame 351, upright image px -> raw px (raw x = y_up, raw y = 1439 - x_up)
F0 = 351
PICK = [((-125, 115, 22), (416.6, 1467.0)), ((-125, -115, 22), (640.6, 1330.0)), ((-26, -115, 22), (572.2, 1267.8)), ((-26, -115, 115), (578.0, 1186.5)),
        ((-26, 115, 115), (351.0, 1286.1)), ((-26, 115, 22), (352.2, 1375.7)), ((125, 115, 115), (260.5, 1198.1)), ((125, 115, 0), (265.9, 1299.8))]
obj = np.array([p[0] for p in PICK], float) / 1000; img = np.array([[p[1][1], 1439 - p[1][0]] for p in PICK], float)
ok, rvec, tvec = cv2.solvePnP(obj, img, K(F0), None, flags=cv2.SOLVEPNP_ITERATIVE)
pr = cv2.projectPoints(obj, rvec, tvec, K(F0), None)[0][:, 0]
print("PnP frame", F0, "reprojection px", np.linalg.norm(pr - img, axis=1).round(1), "t", tvec.ravel().round(3))
SC = 0.5; THR = float(os.environ.get("THR", 0.9))
def mask_of(bgr):
    small = cv2.resize(bgr, None, fx=SC, fy=SC, interpolation=cv2.INTER_AREA); hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (84, 60, 95), (101, 255, 255))   # H capped at 101: the window sheen on the table is H 103-108; m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    if n < 2: return None
    b = 1 + np.argmax(st[1:, 4]); mm = (lab == b).astype(np.uint8)
    cs, _ = cv2.findContours(mm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); out = np.zeros_like(mm); cv2.drawContours(out, cs, -1, 1, -1); return out
def render(rv, tv, Km, shape):
    out = np.zeros(shape, np.uint8)
    for B in (BLOCK, TRAY):
        p = cv2.projectPoints(B, rv, tv, Km, None)[0][:, 0] * SC
        cv2.fillConvexPoly(out, cv2.convexHull(p.astype(np.float32)).astype(np.int32), 1)
    return out
def refine(rv, tv, Km, m):
    x0 = np.r_[rv.ravel(), tv.ravel()]
    p = cv2.projectPoints(np.r_[BLOCK, TRAY], rv, tv, Km, None)[0][:, 0] * SC; pad = 40
    a0, b0 = max(int(p[:, 0].min()) - pad, 0), max(int(p[:, 1].min()) - pad, 0); a1, b1 = int(p[:, 0].max()) + pad, int(p[:, 1].max()) + pad
    mc = np.ascontiguousarray(m[b0:b1, a0:a1]); Kc = Km.copy(); Kc[0, 2] -= a0 / SC; Kc[1, 2] -= b0 / SC
    def cost(x):
        r = render(x[:3], x[3:], Kc, mc.shape); i = (r & mc).sum(); u = (r | mc).sum(); return 1 - i / max(u, 1)
    best = minimize(cost, x0, method="Powell", options={"xtol": 1e-4, "ftol": 1e-5, "maxfev": 1500})
    return best.x[:3], best.x[3:], 1 - best.fun
cap = cv2.VideoCapture(os.path.join(scan, "rgb.mp4")); n = len(odo)
def frame(i):
    cap.set(cv2.CAP_PROP_POS_FRAMES, i); ok, f = cap.read(); return f if ok else None
def visible(rv, tv, Km):
    p = cv2.projectPoints(np.r_[BLOCK, TRAY], rv, tv, Km, None)[0][:, 0]
    return (p[:, 0].min() > 15) and (p[:, 0].max() < 1905) and (p[:, 1].min() > 15) and (p[:, 1].max() < 1425) and tv.ravel()[2] > 0.2
res = {}
def run(seq, rv, tv, i_prev):
    for i in seq:
        Tcf = np.eye(4); Tcf[:3, :3] = cv2.Rodrigues(rv)[0]; Tcf[:3, 3] = np.ravel(tv)
        Tn = np.linalg.inv(Twc(i)) @ Twc(i_prev) @ Tcf
        rv0 = cv2.Rodrigues(Tn[:3, :3])[0].ravel(); tv0 = Tn[:3, 3]
        rv, tv, i_prev = rv0, tv0, i            # odometry prediction is the fallback
        if not visible(rv0, tv0, K(i)): continue
        f = frame(i)
        if f is None: continue
        m = mask_of(f)
        if m is None: continue
        r1, t1, iou = refine(rv0, tv0, K(i), m)
        if iou > THR:
            rv, tv = r1, t1; T = np.eye(4); T[:3, :3] = cv2.Rodrigues(r1)[0]; T[:3, 3] = t1; res[i] = (T, iou, np.linalg.norm(t1 - tv0))
m0 = mask_of(frame(F0)); r0, t0, iou0 = refine(rvec.ravel(), tvec.ravel(), K(F0), m0); print("frame", F0, "IoU after refine %.3f" % iou0, "t", t0.round(3))
T = np.eye(4); T[:3, :3] = cv2.Rodrigues(r0)[0]; T[:3, 3] = t0; res[F0] = (T, iou0, 0.0)
if os.environ.get("ONLY0"): sys.exit()
run(range(F0 + step, n, step), r0, t0, F0); run(range(F0 - step, -1, -step), r0, t0, F0)
ids = np.array(sorted(res)); Ts = np.array([res[i][0] for i in ids]); iou = np.array([res[i][1] for i in ids]); jump = np.array([res[i][2] for i in ids])
np.savez(outp, ids=ids, T=Ts, iou=iou, jump=jump)
print("frames with fixture pose", len(ids), "of", len(range(0, n, step)), "IoU median %.3f min %.3f" % (np.median(iou), iou.min()), "odometry-vs-fixture step mm median %.1f p90 %.1f" % (np.median(jump) * 1000, np.percentile(jump, 90) * 1000))
