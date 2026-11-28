"""Robot base position in the fixture frame from three tracked frames.
Hand-picked points (upright image px) on two horizontal circles that share the UR mounting plane:
the black adapter disc's top rim (left/right ends) and the silver base flange's bottom edge (left, right, front).
Fit: circle centre (X, Y), common height Z, two radii; residual = pixel distance from each pick to the projected circle.
usage: python -I base_fit.py <scan_dir> <poses_plane.npz>"""
import sys, numpy as np, cv2
from scipy.optimize import least_squares
S, pf = sys.argv[1], sys.argv[2]
z = np.load(pf); ids, T = list(z["ids"]), z["T5"]; odo = np.genfromtxt(S + "/odometry.csv", delimiter=",", skip_header=1)
PICKS = {175: {"disc": [(997, 533), (1181, 527)], "flange": [(1010, 527), (1168, 522), (1092, 546)]},
         367: {"disc": [(868, 735), (1078, 757)], "flange": [(885, 740), (1058, 762), (970, 782)]},
         479: {"disc": [(1013, 497), (1206, 490)], "flange": [(1030, 492), (1192, 487), (1110, 500)]}}
th = np.linspace(0, 2 * np.pi, 720, endpoint=False)
def proj(i, X, Y, Z, r):
    k = ids.index(i); K = np.array([[odo[i, 9], 0, odo[i, 11]], [0, odo[i, 10], odo[i, 12]], [0, 0, 1]])
    P = np.c_[X + r * np.cos(th), Y + r * np.sin(th), np.full(len(th), Z)]
    p = cv2.projectPoints(P, cv2.Rodrigues(T[k][:3, :3])[0], T[k][:3, 3], K, None)[0][:, 0]
    return np.c_[1439 - p[:, 1], p[:, 0]]                    # raw -> upright px
def resid(x, drop=None):
    X, Y, Z, rd, rf = x; out = []
    for i, d in PICKS.items():
        if i == drop: continue
        for key, r in (("disc", rd), ("flange", rf)):
            e = proj(i, X, Y, Z, r)
            for q in d[key]: out.append(np.linalg.norm(e - np.array(q), axis=1).min())
    return np.array(out)
x0 = np.array([0.0, -0.58, 0.19, 0.11, 0.095])
b = least_squares(resid, x0); print("all 3 frames: X %.4f Y %.4f Z %.4f  r_disc %.4f r_flange %.4f  rms px %.2f" % (*b.x, np.sqrt((b.fun ** 2).mean())))
for d in PICKS:
    bb = least_squares(lambda x: resid(x, d), b.x); print("  without frame %d: X %.4f Y %.4f Z %.4f  r_disc %.4f r_flange %.4f  rms px %.2f" % (d, *bb.x, np.sqrt((bb.fun ** 2).mean())))
# sensitivity: every pick jittered by 2 px (1 sigma), 60 trials
rng = np.random.default_rng(0); orig = {i: {k: list(v) for k, v in d.items()} for i, d in PICKS.items()}; sols = []
for _ in range(60):
    for i in PICKS:
        for k in PICKS[i]: PICKS[i][k] = [(q[0] + rng.normal(0, 2), q[1] + rng.normal(0, 2)) for q in orig[i][k]]
    sols.append(least_squares(resid, b.x).x)
print("2 px pick jitter -> 1 sigma (mm): X %.1f Y %.1f Z %.1f r_disc %.1f r_flange %.1f" % tuple(np.std(sols, 0) * 1000))
