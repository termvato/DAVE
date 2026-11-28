import sys, json, math
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2] / "tracks" / "E_real_video"))
import numpy as np
from scipy.optimize import minimize
import wrist_calib as wc
folder = sys.argv[1]
rows = json.load(open(folder + "/rows.json")); n = len(rows)
masks = np.unpackbits(np.frombuffer(open(folder + "/masks.bits", "rb").read(), np.uint8), count=n * 180 * 320).reshape(n, 180, 320).astype(bool)
fitd = json.load(open(folder + "/fit.json"))
idx = [i for i, r in enumerate(rows) if r["frame"] == 0 and np.abs(np.array(r["q"]) - np.array(wc.E.HOME_Q)).max() < 0.1]
cams = wc.Cams([rows[i]["q"] for i in idx]); M = masks[idx]
for name in ("A model camera, nominal fixture", "C camera corrected, nominal fixture", "C2 camera shifted only, nominal fixture"):
    cam = np.array(fitd[name]["camera"]); out = []
    for k in range(len(idx)):
        def loss(v):
            f = (wc.NOMINAL[0] + v[0] * 0.01, wc.NOMINAL[1] + v[1] * 0.01, wc.NOMINAL[2] + v[2] * 0.03)
            return 1 - float(wc.ious(cams, M, [k], cam, f)[0])
        best = None
        for x0 in ([0, 0, 0], [-5, 0, 0], [3, 0, 0]):
            r = minimize(loss, x0, method="Powell", options={"xtol": 1e-2, "ftol": 1e-4})
            if best is None or r.fun < best.fun: best = r
        out.append((best.x[0] * 10, best.x[1] * 10, math.degrees(best.x[2] * 0.03), 1 - best.fun))
    a = np.array(out)
    print(f"{name[:40]:40s} {len(a)} home frames: fixture dx median {np.median(a[:,0]):+.1f} mm (|.| median {np.median(np.abs(a[:,0])):.1f}, 90th pct {np.percentile(np.abs(a[:,0]),90):.1f}); dy median {np.median(a[:,1]):+.1f} (|.| median {np.median(np.abs(a[:,1])):.1f}, 90th {np.percentile(np.abs(a[:,1]),90):.1f}); yaw |.| median {np.median(np.abs(a[:,2])):.2f} deg; IoU median {np.median(a[:,3]):.3f}; within 10 mm both axes: {int(((np.abs(a[:,0])<=10)&(np.abs(a[:,1])<=10)).sum())}/{len(a)}")
