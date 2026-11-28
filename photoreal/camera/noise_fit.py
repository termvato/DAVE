"""Fit the pre-JPEG sensor noise model so that, after the exact delivery chain (codec.py), its temporal
statistics (noise_stats.py) match the real clip's.

Model (mirrored in web/src/camera_model.js), on display values in 0..255 after the tone curve:
    sigma(Y): piecewise linear in luma Y over the knots KNOTS (a measured table: the ISP's noise reduction and
              tone curve make the physical shot/read form a poor fit, darks are quieter than mid-tones)
    n = sigma(Y) * (n_luma * (1, 1, 1) + chroma * n_rgb) / sqrt(1 + chroma^2) * (1, 1, kb)
    n_luma: unit-variance white noise blurred by a 3x3 Gaussian of `blur_l` px (demosaic correlation);
    n_rgb: per-channel unit-variance noise blurred by a 3x3 Gaussian of `blur_c` px (chroma noise is blotchier).
Fit: fixed-point iteration, each step scaling sigma at each knot by real/synthetic sigma at the JPEG stage, the
chroma amplitude by the chroma-share ratio and the luma blur by the rho2 ratio. Then the same model is pushed
through H.264 and compared with the dataset frames (a check, not fitted).
Real side: the raw JPEGs of dataset episode 0 (tmp/camera/ep0/src_<cam>.npy, from the codec verification);
clean scene: their temporal median.

    uv run python camera/noise_fit.py left right
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import convolve

sys.path.insert(0, str(Path(__file__).parent))
from codec import h264_stage, jpeg_stage  # noqa: E402
from noise_stats import BINS, block_noise  # noqa: E402

EP0 = Path(__file__).resolve().parents[2] / "tmp/camera/ep0"
KNOTS = np.array([(lo + hi) / 2 for lo, hi in BINS], np.float32)  # 32, 64, ..., 224


def kernel3(b: float) -> np.ndarray:
    k = np.exp(-(np.arange(-1, 2)[:, None] ** 2 + np.arange(-1, 2)[None] ** 2) / (2 * b * b))
    return k / np.sqrt((k ** 2).sum())  # unit output variance for white input


def make_noise(clean: np.ndarray, p: dict, T: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = clean.astype(np.float32)
    Y = v @ np.array([0.299, 0.587, 0.114], np.float32)
    s = np.interp(Y, KNOTS, p["sigma"])[..., None] * np.array([1, 1, p["kb"]], np.float32)
    kl, kc = kernel3(p["blur_l"]), kernel3(p["blur_c"])
    out = []
    for _ in range(T):
        nl = convolve(rng.standard_normal(Y.shape).astype(np.float32), kl, mode="wrap")
        nc = np.stack([convolve(rng.standard_normal(Y.shape).astype(np.float32), kc, mode="wrap") for _ in range(3)], -1)
        n = (nl[..., None] + p["chroma"] * nc) / np.sqrt(1 + p["chroma"] ** 2)
        out.append(np.clip(np.round(v + s * n), 0, 255).astype(np.uint8))
    return np.stack(out)


def interp_bins(stats: dict, key, default: float) -> np.ndarray:
    vals = []
    for lo, hi in BINS:
        s = stats.get(f"{lo}-{hi}")
        vals.append(np.nan if s is None or s["skip_share"] > 0.3 else key(s))
    vals = np.array(vals, float)
    ok = np.isfinite(vals)
    return np.interp(KNOTS, KNOTS[ok], vals[ok]) if ok.any() else np.full(len(KNOTS), default)


def main() -> None:
    result = {}
    T = 12
    for cam in sys.argv[1:]:
        nf = 5 if cam == "wrist" else 30  # the wrist camera is static only for the first 5 frames (joint speed < 0.01 rad/s)
        src = np.asarray(np.load(EP0 / f"src_{cam}.npy", mmap_mode="r")[:nf])
        clean = np.median(src, 0).astype(np.uint8)
        real = block_noise(src)
        r_sig = interp_bins(real, lambda s: s["sigma_rgb"][1], 1.0)
        r_cs = np.nanmedian([s["chroma_share"] for s in real.values() if s["skip_share"] < 0.3])
        r_rho = np.nanmedian([s["rho2"] for s in real.values() if s["skip_share"] < 0.3])
        r_kb = np.nanmedian([s["sigma_rgb"][2] / s["sigma_rgb"][1] for s in real.values() if s["skip_share"] < 0.3])
        p = {"sigma": (1.3 * r_sig).tolist(), "chroma": 0.6, "kb": float(r_kb), "blur_l": 0.6, "blur_c": 1.2}
        for it in range(5):
            syn = block_noise(np.stack([jpeg_stage(f) for f in make_noise(clean, p, T, seed=it)]))
            s_sig = interp_bins(syn, lambda s: s["sigma_rgb"][1], 1.0)
            s_cs = np.nanmedian([s["chroma_share"] for s in syn.values()])
            s_rho = np.nanmedian([s["rho2"] for s in syn.values()])
            s_kb = np.nanmedian([s["sigma_rgb"][2] / max(s["sigma_rgb"][1], 1e-3) for s in syn.values()])
            print(cam, it, "sigma err %", np.round(100 * (s_sig / r_sig - 1)).tolist(), "chroma share", round(s_cs, 3), "vs", round(r_cs, 3),
                  "rho2", round(s_rho, 2), "vs", round(r_rho, 2), "kb", round(s_kb, 3), "vs", round(r_kb, 3), flush=True)
            p["sigma"] = (np.array(p["sigma"]) * (r_sig / s_sig) ** 1.2).tolist()
            p["chroma"] = float(np.clip(p["chroma"] * (r_cs / max(s_cs, 1e-3)) ** 0.5, 0.05, 6))
            p["blur_l"] = float(np.clip(p["blur_l"] * (r_rho / s_rho) ** 1.5, 0.3, 1.5))
            p["kb"] = float(p["kb"] * r_kb / s_kb)
        syn = make_noise(clean, p, T, seed=99)
        jp = np.stack([jpeg_stage(f) for f in syn])
        result[cam] = {"params": {**p, "knots": KNOTS.tolist()}, "real_jpeg": real, "syn_jpeg": block_noise(jp),
                       "real_dataset": block_noise(np.asarray(np.load(EP0 / f"ds_{cam}.npy", mmap_mode="r")[:nf])),
                       "syn_dataset": block_noise(h264_stage(jp))}
        print(cam, json.dumps({k: (np.round(v, 3).tolist() if isinstance(v, list) else round(v, 3)) for k, v in p.items()}), flush=True)
    out = EP0.parent / "noise_fit.json"
    out.write_text(json.dumps(result, indent=1))
    print(out)


if __name__ == "__main__":
    main()
