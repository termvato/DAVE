"""Exposure time from motion blur: how much edges widen with image motion.

For consecutive frames of a moving camera, dense optical flow (Farneback) gives the image motion per frame
interval (50 ms at 20 Hz). At strong step edges (same detector as edge_stats.py), the 10-90 % rise width along
the gradient is measured. A box blur of length s = |v . n| * t_exp / 50 ms widens a step whose static 10-90 % rise is
w0 to about sqrt(w0^2 + (0.8 s)^2) (box 10-90 % = 0.8 s, added in quadrature as an approximation).
Fit t_exp by least squares over edges binned by projected motion (bootstrap over frames for the uncertainty).

    cd photoreal/lidar && uv run python ../camera/exposure_fit.py <frames.npy> [first last]
"""
from __future__ import annotations

import json
import sys

import cv2
import numpy as np
from scipy.ndimage import map_coordinates, maximum_filter, sobel, gaussian_filter
from scipy.optimize import minimize_scalar


def edges(rgb: np.ndarray, min_step: float = 50):
    f = rgb.astype(np.float32)
    Y = f @ np.array([0.299, 0.587, 0.114], np.float32)
    Ys = gaussian_filter(Y, 0.7)
    gx, gy = sobel(Ys, 1), sobel(Ys, 0)
    g = np.hypot(gx, gy)
    peak = (g == maximum_filter(g, 5)) & (g > min_step * 1.2)
    peak[:12] = peak[-12:] = False
    peak[:, :12] = peak[:, -12:] = False
    ys, xs = np.nonzero(peak)
    nx, ny = gx[ys, xs] / g[ys, xs], gy[ys, xs] / g[ys, xs]
    t = np.arange(-8, 8.001, 0.25)
    px = xs[:, None] + nx[:, None] * t[None]
    py = ys[:, None] + ny[:, None] * t[None]
    p = map_coordinates(Y, [py.ravel(), px.ravel()], order=1).reshape(px.shape)
    lo, hi = p[:, :8].mean(1), p[:, -8:].mean(1)
    ok = (p[:, :8].std(1) < 5) & (p[:, -8:].std(1) < 5) & (hi - lo > min_step)
    n = (p - lo[:, None]) / np.maximum(hi - lo, 1)[:, None]
    def cross(level):
        k = np.clip(np.argmax(n >= level, 1), 1, len(t) - 1)
        a, b = n[np.arange(len(n)), k - 1], n[np.arange(len(n)), k]
        return t[k - 1] + 0.25 * (level - a) / np.maximum(b - a, 1e-6)
    w = cross(0.9) - cross(0.1)
    mono = np.all(np.diff(gaussian_filter(n, (0, 1)), axis=1) > -0.05, 1)
    ok &= mono
    return ys[ok], xs[ok], nx[ok], ny[ok], w[ok]


def main() -> None:
    a = np.load(sys.argv[1], mmap_mode="r")
    lo, hi = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (0, len(a))
    rows, pairs = [], []
    for i in range(max(lo, 1), min(hi, len(a) - 1)):
        g0 = cv2.cvtColor(np.asarray(a[i - 1]), cv2.COLOR_RGB2GRAY)
        g1 = cv2.cvtColor(np.asarray(a[i]), cv2.COLOR_RGB2GRAY)
        g2 = cv2.cvtColor(np.asarray(a[i + 1]), cv2.COLOR_RGB2GRAY)
        # motion at frame i: central difference of the flows (pixels per frame interval)
        fa = cv2.calcOpticalFlowFarneback(g0, g1, None, 0.5, 4, 21, 5, 7, 1.5, 0)
        fb = cv2.calcOpticalFlowFarneback(g1, g2, None, 0.5, 4, 21, 5, 7, 1.5, 0)
        flow = 0.5 * (fa + fb)
        ys, xs, nx, ny, w = edges(np.asarray(a[i]))
        v = np.abs(flow[ys, xs, 0] * nx + flow[ys, xs, 1] * ny)
        vt = np.hypot(flow[ys, xs, 0], flow[ys, xs, 1])
        rows.append(np.stack([v, w], 1))
        pairs.append(np.stack([v, w, vt], 1))
    R = np.concatenate(rows)
    R = R[(R[:, 1] > 0.3) & (R[:, 1] < 12)]
    static = R[R[:, 0] < 0.5, 1]
    w0 = float(np.median(static))
    bins = np.array([0, 0.5, 2, 4, 6, 8, 11, 15, 20, 30])
    med = []
    for b0, b1 in zip(bins[:-1], bins[1:]):
        m = (R[:, 0] >= b0) & (R[:, 0] < b1)
        if m.sum() > 30:
            med.append((float(np.median(R[m, 0])), float(np.median(R[m, 1])), int(m.sum())))
    med = np.array(med)
    def cost(te):
        pred = np.sqrt(w0 ** 2 + (0.8 * med[:, 0] * te) ** 2)
        return float(np.sum(med[:, 2] * (pred - med[:, 1]) ** 2))
    te = minimize_scalar(cost, bounds=(0, 1), method="bounded").x
    # bootstrap over frames
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(50):
        RR = np.concatenate([rows[j] for j in rng.integers(0, len(rows), len(rows))])
        RR = RR[(RR[:, 1] > 0.3) & (RR[:, 1] < 12)]
        mm = []
        for b0, b1 in zip(bins[:-1], bins[1:]):
            m = (RR[:, 0] >= b0) & (RR[:, 0] < b1)
            if m.sum() > 30:
                mm.append((np.median(RR[m, 0]), np.median(RR[m, 1]), m.sum()))
        mm = np.array(mm)
        w00 = np.median(RR[RR[:, 0] < 0.5, 1])
        boots.append(minimize_scalar(lambda t: np.sum(mm[:, 2] * (np.sqrt(w00 ** 2 + (0.8 * mm[:, 0] * t) ** 2) - mm[:, 1]) ** 2), bounds=(0, 1), method="bounded").x)
    # Controlled estimate: among edges moving by 6 to 20 px per frame interval, compare edges across the motion
    # (|cos| > 0.9: blurred by the full motion) with edges along it (|cos| < 0.3: not blurred) of the same frames.
    P = np.concatenate(pairs)
    P = P[(P[:, 2] > 6) & (P[:, 2] < 20) & (P[:, 1] > 0.3) & (P[:, 1] < 14)]
    cosv = P[:, 0] / P[:, 2]
    across, along = P[cosv > 0.9], P[cosv < 0.3]
    wa, wl, va = np.median(across[:, 1]), np.median(along[:, 1]), np.median(across[:, 0])
    te2 = np.sqrt(max(wa ** 2 - wl ** 2, 0)) / (0.8 * va)
    print(json.dumps({"controlled": {"edges_across": int(len(across)), "edges_along": int(len(along)), "rise_across_px": round(float(wa), 3),
                                     "rise_along_px": round(float(wl), 3), "median_motion_px": round(float(va), 2),
                                     "exposure_ms": round(50 * float(te2), 1)}}))
    print(json.dumps({"frames": len(rows), "edges": int(len(R)), "static_rise_px": round(w0, 3),
                      "binned_motion_px_rise_px_n": [[round(x, 2), round(y, 3), int(n)] for x, y, n in med],
                      "exposure_fraction_of_50ms": round(float(te), 3), "exposure_ms": round(50 * float(te), 1),
                      "exposure_ms_std_boot": round(50 * float(np.std(boots)), 1)}))


if __name__ == "__main__":
    main()
