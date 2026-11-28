"""Radial lens distortion from straight scene edges (plumb-line method), per camera.

Long straight segments (OpenCV LSD, >= min_len px) are traced to sub-pixel edge points (parabola on the
gradient magnitude across the segment, every 2 px). Model (Brown, normalised coordinates about the principal
point, focal from the vertical FOV of cell.json): x_u = x_d (1 + k1 r^2 + k2 r^4). For a given k1 (k2), each
segment's undistorted points get a total-least-squares line; the cost is the sum of squared residuals in pixels.
A segment that is straight in the image already biases the fit to k = 0 only if it is a real straight edge
that happens to pass through the centre; those carry no information and are kept (they do not bias).
Uncertainty: bootstrap over segments (200 resamples).

    cd photoreal/lidar && uv run python ../camera/distortion_fit.py <cam> <fovy deg> <png> [<png> ...]
"""
from __future__ import annotations

import json
import sys

import cv2
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import minimize


def segments(gray: np.ndarray, min_len: float) -> list[np.ndarray]:
    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_ADV)
    lines = lsd.detect(gray)[0]
    g = gray.astype(np.float32)
    gx = cv2.Sobel(cv2.GaussianBlur(g, (0, 0), 0.8), cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(cv2.GaussianBlur(g, (0, 0), 0.8), cv2.CV_32F, 0, 1)
    mag = np.hypot(gx, gy)
    out = []
    for x1, y1, x2, y2 in lines[:, 0]:
        L = np.hypot(x2 - x1, y2 - y1)
        if L < min_len:
            continue
        d = np.array([x2 - x1, y2 - y1]) / L
        n = np.array([-d[1], d[0]])
        s = np.arange(4, L - 4, 2.0)
        base = np.array([x1, y1])[None] + s[:, None] * d[None]
        off = np.arange(-3, 3.01, 0.5)
        pts = base[:, None, :] + off[None, :, None] * n[None, None, :]
        m = map_coordinates(mag, [pts[..., 1].ravel(), pts[..., 0].ravel()], order=1).reshape(pts.shape[:2])
        k = np.argmax(m, 1)
        ok = (k > 0) & (k < len(off) - 1) & (m.max(1) > 40)
        kk = k[ok]
        a, b, c = m[ok, kk - 1], m[ok, kk], m[ok, kk + 1]
        sub = off[kk] + 0.5 * 0.5 * (a - c) / np.where(a - 2 * b + c != 0, a - 2 * b + c, -1)
        p = base[ok] + sub[:, None] * n[None]
        if len(p) >= 0.7 * len(s) and len(p) > 20:
            out.append(p)
    return out


def residual(segs: list[np.ndarray], k: np.ndarray, c: np.ndarray, f: float) -> np.ndarray:
    r = []
    for p in segs:
        q = (p - c) / f
        r2 = (q ** 2).sum(1, keepdims=True)
        u = q * (1 + k[0] * r2 + k[1] * r2 ** 2) * f
        u = u - u.mean(0)
        r.append(np.linalg.svd(u, compute_uv=False)[1] ** 2)  # sum of squared perpendicular residuals
    return np.array(r)


def main() -> None:
    cam, fovy, paths = sys.argv[1], float(sys.argv[2]), sys.argv[3:]
    f = 180 / np.tan(np.radians(fovy) / 2)
    segs = []
    for p in paths:
        segs += segments(cv2.imread(p, cv2.IMREAD_GRAYSCALE), 90)
    n_pts = sum(len(s) for s in segs)
    c0 = np.array([319.5, 179.5])

    def fit(ss, free_k2=False):
        fun = lambda x: residual(ss, np.array([x[0], x[1] if free_k2 else 0.0]), c0, f).sum()
        return minimize(fun, [0.0, 0.0] if free_k2 else [0.0], method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-6}).x
    k1 = fit(segs)[0]
    k12 = fit(segs, True)
    rng = np.random.default_rng(0)
    boot = [fit([segs[i] for i in rng.integers(0, len(segs), len(segs))])[0] for _ in range(100)]
    rms0 = np.sqrt(residual(segs, np.zeros(2), c0, f).sum() / n_pts)
    rms1 = np.sqrt(residual(segs, np.array([k1, 0.0]), c0, f).sum() / n_pts)
    # what k1 does at the corner: radial pixel displacement at r = corner
    rc = np.hypot(320, 180) / f
    corner_px = k1 * rc ** 3 * f
    out = {"camera": cam, "fovy_deg": fovy, "focal_px": round(f, 2), "images": len(paths), "segments": len(segs), "points": n_pts,
           "k1": round(float(k1), 5), "k1_std_boot": round(float(np.std(boot)), 5),
           "k1_k2_joint": [round(float(x), 5) for x in k12],
           "corner_shift_px": round(float(corner_px), 2), "rms_line_px_k0": round(float(rms0), 4), "rms_line_px_fit": round(float(rms1), 4)}
    print(json.dumps(out))


if __name__ == "__main__":
    main()
