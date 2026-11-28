"""Pick ~30 sharp, spread-out RGB frames (upright, 960x1280 JPEG), write a small cropped cloud, and print colour stats.
usage: python -I export.py <scan_dir> <data_out_dir> <git_out_dir>"""
import sys, os, numpy as np, cv2, open3d as o3d, colorsys
scan, dout, gout = sys.argv[1:4]
cap = cv2.VideoCapture(os.path.join(scan, "rgb.mp4")); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
sharp = []; frames = {}
for i in range(n):
    ok, f = cap.read()
    if not ok: break
    g = cv2.cvtColor(cv2.resize(f, (480, 360)), cv2.COLOR_BGR2GRAY)
    sharp.append(cv2.Laplacian(g, cv2.CV_64F).var())
sharp = np.array(sharp); pick = [int(a + np.argmax(sharp[a:a + 24])) for a in range(0, len(sharp) - 23, 24)]
os.makedirs(os.path.join(gout, "frames"), exist_ok=True)
# bystanders: boxes (x0, y0, x1, y1) in the 960x1280 output, found by eye, blurred before saving
BLUR = {23: (640, 0, 960, 130), 27: (640, 0, 960, 130), 75: (890, 30, 960, 160), 187: (0, 90, 175, 250), 195: (0, 90, 165, 260), 239: (40, 15, 200, 175),
        263: (65, 0, 225, 150), 279: (90, 0, 260, 160), 309: (60, 50, 250, 300), 331: (0, 280, 160, 440), 380: (0, 30, 125, 185), 399: (0, 30, 160, 200),
        412: (0, 0, 160, 70), 566: (800, 0, 900, 100), 598: (830, 25, 950, 125), 622: (860, 40, 960, 135), 626: (875, 40, 960, 135), 650: (865, 25, 960, 125),
        674: (800, 5, 890, 100), 706: (825, 0, 925, 75)}
H = []; 
for i in pick:
    cap.set(cv2.CAP_PROP_POS_FRAMES, i); ok, f = cap.read()
    up = cv2.rotate(f, cv2.ROTATE_90_CLOCKWISE)
    o = cv2.resize(up, (960, 1280), interpolation=cv2.INTER_AREA)
    if i in BLUR:
        x0, y0, x1, y1 = BLUR[i]; x0, y0 = max(x0 - 20, 0), max(y0 - 20, 0); x1, y1 = min(x1 + 20, 960), min(y1 + 20, 1280)
        o[y0:y1, x0:x1] = cv2.GaussianBlur(o[y0:y1, x0:x1], (0, 0), 18)
    cv2.imwrite(os.path.join(gout, "frames", f"real_{i:04d}.jpg"), o, [cv2.IMWRITE_JPEG_QUALITY, 88])
    hsv = cv2.cvtColor(cv2.resize(f, (480, 360), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2HSV).reshape(-1, 3)
    H.append(hsv)
print("frames", len(pick), pick, "sharpness min/median", sharp[pick].min().round(0), np.median(sharp[pick]).round(0), "all-frame median", np.median(sharp).round(0))
H = np.concatenate(H)
def st(m, name):
    p = np.percentile(H[m], [5, 25, 50, 75, 95], axis=0).astype(int)
    print("%-34s n=%8d  H %s  S %s  V %s" % (name, m.sum(), p[:, 0], p[:, 1], p[:, 2]))
print("OpenCV HSV (H 0-179, S,V 0-255), percentiles 5/25/50/75/95 over the picked frames")
cy = (H[:, 0] >= 80) & (H[:, 0] <= 110) & (H[:, 1] > 60) & (H[:, 2] > 60)
st(cy, "cyan-ish (H80-110,S>60,V>60)")
st(cy & (H[:, 1] > 110) & (H[:, 2] > 150), "  bright saturated core (fixture)")
st(cy & ~((H[:, 1] > 110) & (H[:, 2] > 150)), "  dim/pale rest (shadow, reflections, windows)")
for name, rgb in [("sim fixture rgba (cell.json)", (0.2706, 0.7922, 0.9451)), ("organisers' photo rgb (69,202,241)", (69 / 255, 202 / 255, 241 / 255)), ("organisers' scan rgb (62,152,184)", (62 / 255, 152 / 255, 184 / 255))]:
    h, s, v = colorsys.rgb_to_hsv(*rgb); print("%-36s H %.0f S %.0f V %.0f" % (name, h * 180, s * 255, v * 255))
# small cloud for git: crop round the cell, 10 mm voxels
p = o3d.io.read_point_cloud(os.path.join(dout, "cloud_c1.ply")); P = np.asarray(p.points)
k = (P[:, 0] > 4.3) & (P[:, 0] < 6.9) & (P[:, 1] > 6.2) & (P[:, 1] < 8.6) & (P[:, 2] > -1.3) & (P[:, 2] < 0.6)
q = p.select_by_index(np.where(k)[0]).voxel_down_sample(0.020)
tq = o3d.t.geometry.PointCloud(); tq.point.positions = o3d.core.Tensor(np.asarray(q.points).astype(np.float32))
tq.point.colors = o3d.core.Tensor((np.asarray(q.colors) * 255).astype(np.uint8))
o3d.t.io.write_point_cloud(os.path.join(gout, "cell_cloud_20mm.ply"), tq)
print("small cloud points", len(q.points))
