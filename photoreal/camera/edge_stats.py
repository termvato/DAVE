"""Edge sharpness statistic, applied identically to real and rendered frames.

At strong, clean step edges (gradient-magnitude maxima along the gradient, contrast above `min_step` levels,
flat plateaus on both sides), sample the luma profile across the edge (bilinear, 0.25 px steps, +-5 px),
normalise it between the plateaus and measure the 10-90 % rise distance. Also reports the overshoot beyond the
plateaus (sharpening halo) and, per edge, the lateral shift between the R and B edge positions (chromatic
aberration) as a function of distance from the image centre.

    uv run python camera/edge_stats.py <png> [<png> ...]
"""
from __future__ import annotations

import sys

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates, maximum_filter, sobel, gaussian_filter


def edge_stats(rgb: np.ndarray, min_step: float = 50, max_edges: int = 4000, mask: np.ndarray | None = None) -> dict:
    f = rgb.astype(np.float32)
    Y = f @ np.array([0.299, 0.587, 0.114], np.float32)
    Ys = gaussian_filter(Y, 0.7)
    gx, gy = sobel(Ys, 1), sobel(Ys, 0)
    g = np.hypot(gx, gy)
    peak = (g == maximum_filter(g, 5)) & (g > min_step * 1.2)
    peak[:8] = peak[-8:] = False
    peak[:, :8] = peak[:, -8:] = False
    if mask is not None:
        peak &= mask
    ys, xs = np.nonzero(peak)
    if len(ys) > max_edges:
        sel = np.random.default_rng(0).choice(len(ys), max_edges, replace=False)
        ys, xs = ys[sel], xs[sel]
    nx, ny = gx[ys, xs] / g[ys, xs], gy[ys, xs] / g[ys, xs]
    t = np.arange(-5, 5.001, 0.25)
    px = xs[:, None] + nx[:, None] * t[None]
    py = ys[:, None] + ny[:, None] * t[None]
    prof = {c: map_coordinates(f[..., c], [py.ravel(), px.ravel()], order=1).reshape(px.shape) for c in range(3)}
    pY = 0.299 * prof[0] + 0.587 * prof[1] + 0.114 * prof[2]
    lo, hi = pY[:, :6].mean(1), pY[:, -6:].mean(1)
    flat = (pY[:, :6].std(1) < 4) & (pY[:, -6:].std(1) < 4) & (hi - lo > min_step)
    pY, lo, hi = pY[flat], lo[flat], hi[flat]
    n = (pY - lo[:, None]) / (hi - lo)[:, None]
    def cross(nn, level):  # first crossing position (linear interpolation)
        k = np.argmax(nn >= level, 1)
        k = np.clip(k, 1, len(t) - 1)
        a, b = nn[np.arange(len(nn)), k - 1], nn[np.arange(len(nn)), k]
        return t[k - 1] + 0.25 * (level - a) / np.maximum(b - a, 1e-6)
    width = cross(n, 0.9) - cross(n, 0.1)
    over = np.maximum(n.max(1) - 1, 0) + np.maximum(-n.min(1), 0)
    # chromatic shift: 50 % crossing of R minus that of B along the gradient
    res = {}
    for c in (0, 2):
        pc = prof[c][flat]
        l, h = pc[:, :6].mean(1), pc[:, -6:].mean(1)
        ok = np.abs(h - l) > 20
        nc = (pc - l[:, None]) / np.where(np.abs(h - l) > 1e-3, h - l, 1)[:, None]
        res[c] = np.where(ok, cross(nc, 0.5), np.nan)
    ca = res[0] - res[2]
    r = np.hypot(xs[flat] - 320, ys[flat] - 180) / 367.0  # 0 centre, 1 corner
    radial = (nx[flat] * (xs[flat] - 320) + ny[flat] * (ys[flat] - 180)) / np.maximum(np.hypot(xs[flat] - 320, ys[flat] - 180), 1)
    ca_rad = ca * np.sign(radial)  # positive: R edge outward of B
    outer = (r > 0.6) & np.isfinite(ca_rad) & (np.abs(radial) > 0.7)
    return {
        "edges": int(flat.sum()),
        "rise_10_90_px": [round(float(x), 3) for x in np.percentile(width, [25, 50, 75])] if flat.sum() else None,
        "overshoot": round(float(np.median(over)), 4) if flat.sum() else None,
        "ca_R_minus_B_px_outer": round(float(np.median(ca_rad[outer])), 3) if outer.sum() > 20 else None,
        "ca_outer_n": int(outer.sum()),
    }


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(p, edge_stats(np.asarray(Image.open(p).convert("RGB"))))
