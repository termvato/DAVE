"""Everything in the fixture frame, using the fixture-tracked camera poses (fixture_track.py), no odometry.
A) LiDAR depth of every tracked frame -> one cloud in fixture coordinates (metres).
B) RGB plane-sweep mosaics: every tracked frame is orthorectified onto the horizontal plane z = Z and the
   frames are averaged (median). What lies ON that plane is sharp and true to scale, the rest smears.
Mosaic axes: right = fixture -x (robot's left), down = fixture +y (away from the robot), 1 mm/px.
usage: python -I fixture_frame.py <scan_dir> <poses.npz> <out_dir> cloud
       python -I fixture_frame.py <scan_dir> <poses.npz> <out_dir> mosaic Z xmin xmax ymin ymax [min_iou]"""
import sys, os, numpy as np, cv2
scan, posef, out, mode = sys.argv[1:5]
odo = np.genfromtxt(os.path.join(scan, "odometry.csv"), delimiter=",", skip_header=1)
z = np.load(posef); ids = z["ids"]
Ts, iou = (z["T5"], z["iou5"]) if "T5" in z else (z["T"], z["iou"])   # plane-constrained poses when available
cap = cv2.VideoCapture(os.path.join(scan, "rgb.mp4"))
def frame(i):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(i)); return cap.read()[1]
if mode == "cloud":
    DW, DH = 256, 192; s = DW / 1920; uu, vv = np.meshgrid(np.arange(DW), np.arange(DH)); P, C, F = [], [], []
    for i, T in zip(ids[iou > 0.95], Ts[iou > 0.95]):
        d = cv2.imread(os.path.join(scan, "depth", f"{i:06d}.png"), -1).astype(np.float32) / 1000
        c = cv2.imread(os.path.join(scan, "confidence", f"{i:06d}.png"), -1); m = (c >= 2) & (d > 0.2) & (d < 2.5)
        fx, fy, cx, cy = odo[i, 9] * s, odo[i, 10] * s, odo[i, 11] * s, odo[i, 12] * s
        pc = np.stack([(uu[m] - cx) / fx * d[m], (vv[m] - cy) / fy * d[m], d[m]], 1)
        Tfc = np.linalg.inv(T); P.append((pc @ Tfc[:3, :3].T + Tfc[:3, 3]).astype(np.float32))
        C.append(cv2.resize(frame(i), (DW, DH), interpolation=cv2.INTER_AREA)[m][:, ::-1]); F.append(np.full(m.sum(), i, np.int32))
    np.savez(os.path.join(out, "cloud_fixture_frame.npz"), P=np.concatenate(P), C=np.concatenate(C), F=np.concatenate(F))
    print("frames", len(P), "points", sum(len(p) for p in P))
else:
    Z, x0, x1, y0, y1 = [float(a) for a in sys.argv[5:10]]; miou = float(sys.argv[10]) if len(sys.argv) > 10 else 0.95
    RES = 0.001; W = int((x1 - x0) / RES); H = int((y1 - y0) / RES)
    gx = x1 - (np.arange(W) + 0.5) * RES; gy = y0 + (np.arange(H) + 0.5) * RES           # right = -x, down = +y
    G = np.stack([np.tile(gx, (H, 1)), np.tile(gy[:, None], (1, W)), np.full((H, W), Z)], -1)
    sel = np.where(iou > miou)[0]; sel = sel[:: max(1, len(sel) // 40)]; stack = []
    for k in sel:
        i, T = ids[k], Ts[k]; Pc = G @ T[:3, :3].T + T[:3, 3]
        mx = (Pc[..., 0] / Pc[..., 2] * odo[i, 9] + odo[i, 11]).astype(np.float32); my = (Pc[..., 1] / Pc[..., 2] * odo[i, 10] + odo[i, 12]).astype(np.float32)
        mx[Pc[..., 2] <= 0.05] = -1
        o = cv2.remap(frame(i), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0)).astype(np.float32)
        o[(mx < 0) | (mx > 1919) | (my < 0) | (my > 1439)] = np.nan; stack.append(o)
        if os.environ.get("SINGLES"): cv2.imwrite(os.path.join(out, "single_z%03d_f%04d.jpg" % (round(Z * 1000), i)), np.nan_to_num(o).astype(np.uint8))
    st = np.array(stack); n = (~np.isnan(st[..., 0])).sum(0)
    with np.errstate(all="ignore"): med = np.nanmedian(st, 0)
    med = np.nan_to_num(med).astype(np.uint8); med[n < 3] = 0
    for g in np.arange(np.ceil(x0 * 10) / 10, x1, 0.1):
        X = int((x1 - g) / RES); cv2.line(med, (X, 0), (X, 12), (255, 255, 255), 1); cv2.putText(med, "x%.1f" % g, (X + 2, 24), 0, 0.4, (255, 255, 255), 1)
    for g in np.arange(np.ceil(y0 * 10) / 10, y1, 0.1):
        Y = int((g - y0) / RES); cv2.line(med, (0, Y), (12, Y), (255, 255, 255), 1); cv2.putText(med, "y%.1f" % g, (14, Y + 4), 0, 0.4, (255, 255, 255), 1)
    cv2.imwrite(os.path.join(out, "mosaic_z%03d.png" % round(Z * 1000)), med); print("mosaic z", Z, "frames", len(sel), med.shape)
