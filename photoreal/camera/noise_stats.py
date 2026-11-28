"""Temporal noise statistics of a static-camera clip, robust to moving objects, applied identically to real
and rendered clips so the comparison is objective.

From consecutive-frame differences d = f[t+1] - f[t] (per-frame, per-channel median removed: auto exposure
drift), in 8x8 blocks aligned with the JPEG and H.264 grids:
- sigma per channel per luma bin: sqrt(median block variance / 2), after iteratively rejecting blocks whose
  total variance exceeds twice the median (motion);
- rho2: 4 * var(2x2-binned d) / var(d) on the kept blocks (1 = white noise, up to 4 = correlated over 2 px);
- chroma share: var of (R - B) / (var R + var B), 1 for independent channels, 0 for pure luma noise;
- skip share: fraction of kept blocks whose difference is exactly zero (H.264 skipped them).
"""
from __future__ import annotations

import numpy as np

BINS = [(16, 48), (48, 80), (80, 112), (112, 144), (144, 176), (176, 208), (208, 240)]


def block_noise(a: np.ndarray, B: int = 8) -> dict:
    a = a.astype(np.float32)
    d = a[1:] - a[:-1]
    d -= np.median(d.reshape(len(d), -1, 3), 1)[:, None, None, :]
    lvl = 0.5 * (a[1:] + a[:-1])
    T, Hh, Ww, _ = d.shape
    db = d.reshape(T, Hh // B, B, Ww // B, B, 3).transpose(0, 1, 3, 2, 4, 5).reshape(-1, B, B, 3)
    L = lvl.reshape(T, Hh // B, B, Ww // B, B, 3).mean((2, 4)).reshape(-1, 3)
    Y = L @ np.array([0.299, 0.587, 0.114], np.float32)
    v = db.var((1, 2))
    out = {}
    for lo, hi in BINS:
        m = (Y >= lo) & (Y < hi)
        if m.sum() < 200:
            continue
        vv, bb = v[m], db[m]
        tot = vv.sum(1)
        keep = np.ones(len(vv), bool)
        for _ in range(5):
            keep = tot < 2.0 * np.median(tot[keep])
        vv, bb = vv[keep], bb[keep]
        b2 = bb.reshape(-1, B // 2, 2, B // 2, 2, 3).mean((2, 4))
        rb = (bb[..., 0] - bb[..., 2]).var((1, 2))
        out[f"{lo}-{hi}"] = {
            "n": int(keep.sum()),
            "sigma_rgb": [round(float(x), 3) for x in np.sqrt(np.median(vv, 0) / 2)],
            "rho2": round(float(4 * np.median(b2.var((1, 2)).sum(1)) / max(np.median(vv.sum(1)), 1e-6)), 3),
            "chroma_share": round(float(np.median(rb) / max(np.median(vv[:, 0] + vv[:, 2]), 1e-6)), 3),
            "skip_share": round(float((vv.sum(1) == 0).mean()), 3),
        }
    return out
