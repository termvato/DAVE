"""Hazard tape as a side-camera check: median real frame per camera -> yellow-tape mask; project the LiDAR tape
lines (world, table plane z = 0) with a given camera pose and measure the pixel distance to the real tape.
Also back-projects the real tape with that pose and reports where the strips land on the table.

LiDAR tape lines (coordinator, tmp/lidar_table.png, LiDAR registered to the sim world): cross strips at
y = +0.45 and y = -0.74, far-edge strip at x = 1.13.

    uv run --with opencv-python python audit/tape_check.py right [--calib calib_right_lag0.json] [--fit]
"""
from __future__ import annotations

import argparse
import json
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import cv2  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

from common import *  # noqa: E402,F403
from PIL import Image  # noqa: E402
from rc_engine import cell  # noqa: E402

LIDAR_LINES = {"cross_pos_y": ((0.10, 0.45), (1.13, 0.45)), "cross_neg_y": ((0.10, -0.74), (1.13, -0.74)),
               "far_x": ((1.13, -0.74), (1.13, 0.45))}


def median_frame(cam: str) -> np.ndarray:
    cache = TMP / f"median_{cam}.png"
    if cache.exists():
        return np.asarray(Image.open(cache))
    stack = []
    for ep in range(0, 90, 2):
        n = int(episodes()[ep]["length"])
        stack.append(frames(ep, cam, [int(n * 0.05), int(n * 0.5), int(n * 0.95)]))
    med = np.median(np.concatenate(stack), 0).astype(np.uint8)
    Image.fromarray(med).save(cache)
    return med


def yellow_mask(img: np.ndarray) -> np.ndarray:
    r, g, b = [img[..., i].astype(int) for i in range(3)]
    y = ((r > 100) & (g > 85) & (r - b > 50)).astype(np.uint8)
    return cv2.morphologyEx(y, cv2.MORPH_OPEN, np.ones((2, 2)))


def project(pos, R, fovy, P):
    c = (P - pos) @ R
    f = (H / 2) / np.tan(np.radians(fovy) / 2)
    d = -c[:, 2]
    return np.stack([W / 2 + f * c[:, 0] / d - 0.5, H / 2 - f * c[:, 1] / d - 0.5], 1), d


def backproject(pos, R, fovy, uv):
    f = (H / 2) / np.tan(np.radians(fovy) / 2)
    ray = np.stack([(uv[:, 0] + 0.5 - W / 2) / f, -(uv[:, 1] + 0.5 - H / 2) / f, -np.ones(len(uv))], 1) @ R.T
    t = -pos[2] / ray[:, 2]
    return pos[None, :2] + t[:, None] * ray[:, :2]


def line_points(step=0.01):
    out = {}
    for k, (a, b) in LIDAR_LINES.items():
        n = int(np.hypot(b[0] - a[0], b[1] - a[1]) / step)
        t = np.linspace(0, 1, n)[:, None]
        p = np.array(a) + t * (np.array(b) - np.array(a))
        out[k] = np.c_[p, np.zeros(n)]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cam")
    ap.add_argument("--calib", default="")
    ap.add_argument("--fit", action="store_true", help="fit the camera pose to the LiDAR tape lines")
    a = ap.parse_args()
    eye, axes, fovy = cell.side_cameras()[a.cam]
    x, y = np.array(axes[:3]), np.array(axes[3:])
    x /= np.linalg.norm(x)
    y -= x * (x @ y)
    y /= np.linalg.norm(y)
    pos, R = np.array(eye), np.c_[x, y, np.cross(x, y)]
    label = "cell.json"
    if a.calib:
        c = json.loads((TMP / a.calib).read_text())
        pos, R, fovy = np.array(c["world_pos"]), np.array(c["world_R_cols_xyz"]), c["fovy"]
        label = a.calib
    med = median_frame(a.cam)
    ym = yellow_mask(med)
    dist = cv2.distanceTransform((1 - ym).astype(np.uint8), cv2.DIST_L2, 5)
    lines = line_points()

    def tape_px(pos, R, fovy):
        res = {}
        for k, P in lines.items():
            uv, d = project(pos, R, fovy, P)
            ok = (d > 0.05) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
            if ok.sum() < 5:
                continue
            ui, vi = uv[ok, 0].astype(int), uv[ok, 1].astype(int)
            res[k] = float(np.median(np.minimum(dist[vi, ui], 40)))
        return res

    base = tape_px(pos, R, fovy)
    print(f"{a.cam} with {label}: median px distance from LiDAR tape lines to real tape: "
          + ", ".join(f"{k} {v:.1f}" for k, v in base.items()))
    # back-projected real tape (pixels of the yellow mask) onto the table with this pose
    vv, uu = np.nonzero(ym)
    XY = backproject(pos, R, fovy, np.c_[uu, vv].astype(float))
    for name, sel in {"cross +y": (XY[:, 1] > 0.25) & (XY[:, 0] < 1.0), "cross -y": (XY[:, 1] < -0.3) & (XY[:, 0] < 1.0),
                      "far x": (XY[:, 0] > 0.95) & (np.abs(XY[:, 1]) < 0.4)}.items():
        if sel.sum() > 20:
            q = np.median(XY[sel], 0)
            print(f"  back-projected real tape {name}: median xy ({q[0]:.3f}, {q[1]:.3f}) from {sel.sum()} px")
    out = {"camera": a.cam, "pose": label, "px_to_lidar_tape": base}
    if a.fit:
        def score(p):
            Rn = R @ Rotation.from_rotvec(np.radians(p[:3])).as_matrix()
            pn = pos + R @ (np.asarray(p[3:6]) / 1000)
            r = tape_px(pn, Rn, fovy)
            return float(np.mean(list(r.values()))) if r else 40.0
        p0 = np.zeros(6)
        simplex = [p0] + [p0 + np.eye(6)[i] * ([1.5] * 3 + [30] * 3)[i] for i in range(6)]
        r = minimize(score, p0, method="Nelder-Mead", options={"initial_simplex": np.array(simplex), "maxfev": 1500})
        Rn = R @ Rotation.from_rotvec(np.radians(r.x[:3])).as_matrix()
        pn = pos + R @ (r.x[3:6] / 1000)
        out.update({"fit_rot_deg_cam": r.x[:3].tolist(), "fit_trans_mm_cam": r.x[3:6].tolist(),
                    "fit_rotation_deg": float(np.linalg.norm(r.x[:3])), "fit_translation_mm": float(np.linalg.norm(r.x[3:6])),
                    "fit_px": tape_px(pn, Rn, fovy), "fit_world_pos": pn.tolist(), "fit_R": Rn.tolist()})
        print(f"  tape-only fit: rot {np.linalg.norm(r.x[:3]):.2f} deg {r.x[:3].round(2)}, trans {np.linalg.norm(r.x[3:6]):.0f} mm "
              f"{r.x[3:6].round(0)} -> px {out['fit_px']}")
    # overlay
    o = med.copy()
    for k, P in lines.items():
        uv, d = project(pos, R, fovy, P)
        for (u, v), dd in zip(uv, d):
            if dd > 0.05 and 0 <= u < W and 0 <= v < H:
                cv2.circle(o, (int(u), int(v)), 2, (255, 0, 255), -1)
    o[ym > 0] = (0.5 * o[ym > 0] + [0, 0, 127]).astype(np.uint8)
    Image.fromarray(o).save(TMP / f"tape_{a.cam}_{label.replace('.json', '')}.png")
    (TMP / f"tape_{a.cam}_{label.replace('.json', '')}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    from PIL import Image
    main()
