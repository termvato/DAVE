"""Our iPhone LiDAR mesh (metric, ARKit) around the robot base: heights of table, pedestal top, robot parts."""
import json
import sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from common import *  # noqa: E402,F403

LID = HERE.parent.parent / "capture/lidar/out"


def read_ply(path):
    raw = path.read_bytes()
    end = raw.index(b"end_header\n") + len(b"end_header\n")
    header = raw[:end].decode()
    n = int(header.split("element vertex ")[1].split()[0])
    dt = np.dtype([("x", "<f8"), ("y", "<f8"), ("z", "<f8"), ("nx", "<f8"), ("ny", "<f8"), ("nz", "<f8"),
                   ("r", "u1"), ("g", "u1"), ("b", "u1")])
    v = np.frombuffer(raw, dt, count=n, offset=end)
    return np.stack([v["x"], v["y"], v["z"]], 1), np.stack([v["r"], v["g"], v["b"]], 1), np.stack([v["nx"], v["ny"], v["nz"]], 1)


T = json.loads((LID / "venue_scan_world_transform.json").read_text())
M = np.array(T["arkit_to_world"])
scale = T["scale"]
P, C, N = read_ply(LID / "venue_scan_arkit.ply")
W_ = P @ M[:3, :3].T + M[:3, 3]
Nw = N @ (M[:3, :3] / scale).T
Wm = W_ / scale  # metric, origin at robot base xy / table top z (as anchored)
np.save(TMP / "lidar_world_metric.npy", np.c_[Wm, C, Nw])
print("points", len(Wm))
# table top plane: points with up normals near z=0
up = Nw[:, 2] > 0.95
for name, (x0, x1, y0, y1) in {"near robot": (-0.3, 0.3, -0.3, 0.3)}.items():
    sel = (Wm[:, 0] > x0) & (Wm[:, 0] < x1) & (Wm[:, 1] > y0) & (Wm[:, 1] < y1)
    z = Wm[sel, 2]
    h, e = np.histogram(z, bins=np.arange(-0.85, 1.2, 0.01))
    print(name, "z histogram (count per cm, metric):")
    for k in np.argsort(h)[::-1][:25]:
        print(f"  z {e[k]:+.2f}..{e[k+1]:+.2f}: {h[k]}  up-facing {int((up[sel] & (z >= e[k]) & (z < e[k+1])).sum())}")
