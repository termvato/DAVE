"""Bake a real texture for a planar surface from the posed LiDAR captures' colour frames.

Each texel is a world point on the plane. For every k-th frame of every capture: project the texels, keep those
inside the image whose distance agrees with the LiDAR depth at that pixel (visible, not occluded: within
3 cm + 2 %), drop pixels the people masks flag, and collect their colour. The texel's colour is the per-channel
median over the frames that saw it; alpha marks coverage.

    cd photoreal/lidar && uv run python ../bake_plane.py <plane name> <out.png> --cap DIR:CAMS:MASKS ... [--every 3]

Planes (world frame, metric) are defined in PLANES below: origin, u axis, v axis, size (m), metres per texel.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import json
from PIL import Image

FLOOR_Z, TABLE = -0.738, (0.07, 1.07, -1.04, 1.29)
PLANES = {
    # name: (origin, u axis, v axis, (size u, size v), metres per texel); image u right, v down = -v axis
    "floor": ((-1.64, -4.9, FLOOR_Z + 0.002), (1, 0, 0), (0, 1, 0), (7.1, 11.0), 0.008),
    "table_top": ((TABLE[0], TABLE[2], 0.0005), (1, 0, 0), (0, 1, 0), (TABLE[1] - TABLE[0], TABLE[3] - TABLE[2]), 0.002),
    "window_wall": ((-1.635, -4.9, FLOOR_Z), (0, 1, 0), (0, 0, 1), (11.0, 3.3), 0.008),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("plane")
    ap.add_argument("out", type=Path)
    ap.add_argument("--cap", action="append", required=True, help="capture dir : cameras json : people masks npz")
    ap.add_argument("--every", type=int, default=3)
    a = ap.parse_args()
    origin, U, V, (su, sv), res = PLANES[a.plane]
    origin, U, V = np.asarray(origin, float), np.asarray(U, float), np.asarray(V, float)
    W, H = int(round(su / res)), int(round(sv / res))
    gu, gv = np.meshgrid((np.arange(W) + 0.5) * res, (np.arange(H) + 0.5) * res)
    X = origin + gu[..., None] * U + gv[..., None] * V       # H x W x 3 world points
    Xf = X.reshape(-1, 3)
    samples = [[] for _ in range(3)]
    idx_all, col_all = [], []
    for spec in a.cap:
        cdir, cams_path, masks_path = spec.split(":")
        cams = json.loads(Path(cams_path).read_text())
        masks = np.load(masks_path)
        mask_of = dict(zip(masks["frames"].tolist(), masks["masks"]))
        cap = cv2.VideoCapture(str(Path(cdir) / "rgb.mp4"))
        k = -1
        while True:
            ok, bgr = cap.read()
            k += 1
            if not ok:
                break
            if k % a.every or k not in mask_of or k >= len(cams["frames"]):
                continue
            f = cams["frames"][k]
            M = np.asarray(f["cam_to_world_opencv"])
            Pc = (Xf - M[:3, 3]) @ M[:3, :3]
            z = Pc[:, 2]
            front = z > 0.15
            u = f["fx"] * Pc[:, 0] / np.where(front, z, 1) + f["cx"]
            v = f["fy"] * Pc[:, 1] / np.where(front, z, 1) + f["cy"]
            inside = front & (u >= 0) & (u < 1919) & (v >= 0) & (v < 1439)
            ii = np.nonzero(inside)[0]
            if len(ii) == 0:
                continue
            depth = cv2.imread(str(Path(cdir) / "depth" / f"{k:06d}.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0
            conf = cv2.imread(str(Path(cdir) / "confidence" / f"{k:06d}.png"), cv2.IMREAD_UNCHANGED)
            du, dv = (u[ii] * 256 / 1920).astype(int), (v[ii] * 192 / 1440).astype(int)
            d = depth[dv, du]
            dist = z[ii]  # depth is along the optical axis, like z
            vis = (conf[dv, du] >= 1) & (np.abs(d - dist) < 0.03 + 0.02 * dist) & ~mask_of[k][dv, du]
            # Grazing views smear texture: keep views within 70 degrees of the plane normal.
            normal = np.cross(U, V)
            ray = Xf[ii] - M[:3, 3]
            cosang = np.abs(ray @ normal) / np.linalg.norm(ray, axis=1)
            vis &= cosang > np.cos(np.radians(70))
            jj = ii[vis]
            col = bgr[v[jj].astype(int), u[jj].astype(int)][:, ::-1]
            idx_all.append(jj.astype(np.int32))
            col_all.append(col.astype(np.uint8))
        cap.release()
    idx = np.concatenate(idx_all)
    col = np.concatenate(col_all)
    order = np.argsort(idx, kind="stable")
    idx, col = idx[order], col[order]
    starts = np.r_[0, np.nonzero(np.diff(idx))[0] + 1]
    out = np.zeros((W * H, 4), np.uint8)
    for s, e in zip(starts, np.r_[starts[1:], len(idx)]):
        out[idx[s], :3] = np.median(col[s:e], axis=0)
        out[idx[s], 3] = 255
    img = out.reshape(H, W, 4)[::-1]  # v axis up in the world -> image rows down
    Image.fromarray(img, "RGBA").save(a.out)
    print(f"{a.plane}: {W} x {H} texels, {np.mean(out[:, 3] > 0):.0%} covered, {len(idx) / max(1, np.sum(out[:, 3] > 0)):.1f} views per covered texel -> {a.out}")


if __name__ == "__main__":
    main()
