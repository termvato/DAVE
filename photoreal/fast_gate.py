"""Quality gate of the fast renderer (web renderer=2): same-pose image metrics against the path tracer (renderer=1)
and against the real held-out frames.

    cd photoreal && uv run python fast_gate.py <out dir> --real web/out/real_heldout --ref <path tracer renders>
        --fast <fast renders> [--raster <renderer=0 renders>] [--frames 0,1,2] [--sheet-frames 3,16,30]

Render folders are render.mjs outputs (base_<frame>_<camera>.png) of web/assets/scene/states_heldout.json; real
frames are real_<frame>_<camera>.png with people_masks.npz beside them (pixels on people are left out of every
comparison with the real frames). Per camera and per pair of sources: SSIM (luminance, Gaussian sigma 1.5, as
scoreboard.py), mean absolute difference (levels of 255), colour error (CIE76 delta E between the image means, and
the mean RGB difference). Writes <out>/gate.json, <out>/gate.md and sheets <out>/sheet_<camera>.jpg
(real | path tracer | fast | raster).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

CAMERAS = ("left", "right", "wrist")


def ssim_map(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    grey = lambda i: i.astype(np.float64) @ np.array([0.299, 0.587, 0.114])
    x, y = grey(a), grey(b)
    blur = lambda z: gaussian_filter(z, 1.5, truncate=3.5)
    mx, my = blur(x), blur(y)
    vx, vy, cxy = blur(x * x) - mx * mx, blur(y * y) - my * my, blur(x * y) - mx * my
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    return ((2 * mx * my + c1) * (2 * cxy + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2))


def lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB (0..255, shape (n, 3)) to CIE Lab, D65."""
    c = rgb / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    xyz = lin @ np.array([[0.4124, 0.2126, 0.0193], [0.3576, 0.7152, 0.1192], [0.1805, 0.0722, 0.9505]]) / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])], 1)


def metrics(a: np.ndarray, b: np.ndarray, valid: np.ndarray) -> dict[str, float]:
    ma, mb = a[valid].astype(np.float64).mean(0), b[valid].astype(np.float64).mean(0)
    return {"ssim": float(ssim_map(a, b)[valid].mean()), "mae": float(np.abs(a.astype(np.float64) - b)[valid].mean()),
            "delta_e_means": float(np.linalg.norm(lab(ma[None]) - lab(mb[None]))), "rgb_b_minus_a": (mb - ma).round(1).tolist()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--real", type=Path, required=True)
    ap.add_argument("--ref", type=Path, required=True)
    ap.add_argument("--fast", type=Path, required=True)
    ap.add_argument("--raster", type=Path)
    ap.add_argument("--frames", default=",".join(map(str, range(45))))
    ap.add_argument("--sheet-frames", default="3,16,30,41")
    a = ap.parse_args()
    frames = [int(x) for x in a.frames.split(",")]
    z = np.load(a.real / "people_masks.npz")
    people = dict(zip([str(n) for n in z["names"]], z["masks"]))
    load = lambda p: np.asarray(Image.open(p).convert("RGB").resize((640, 360)))
    sources = {"real": lambda k, c: load(a.real / f"real_{k}_{c}.png"), "pt": lambda k, c: load(a.ref / f"base_{k:04d}_{c}.png"),
               "fast": lambda k, c: load(a.fast / f"base_{k:04d}_{c}.png")}
    if a.raster:
        sources["raster"] = lambda k, c: load(a.raster / f"base_{k:04d}_{c}.png")
    pairs = [("pt", "fast"), ("real", "fast"), ("real", "pt")] + ([("pt", "raster"), ("real", "raster")] if a.raster else [])
    rows = {f"{x} vs {y}": {c: [] for c in CAMERAS} for x, y in pairs}
    sheet_frames = [int(x) for x in a.sheet_frames.split(",")]
    a.out.mkdir(parents=True, exist_ok=True)
    tiles = {c: [] for c in CAMERAS}
    for k in frames:
        for c in CAMERAS:
            im = {n: f(k, c) for n, f in sources.items()}
            mask = np.asarray(people[f"real_{k}_{c}.png"]).astype(bool)
            if mask.shape != (360, 640):
                mask = np.asarray(Image.fromarray(mask).resize((640, 360)))
            for x, y in pairs:
                valid = ~mask if "real" in (x, y) else np.ones((360, 640), bool)
                rows[f"{x} vs {y}"][c].append(metrics(im[x], im[y], valid))
            if k in sheet_frames:
                tiles[c].append(np.hstack([im[n] for n in sources]))
    for c in CAMERAS:
        if tiles[c]:
            Image.fromarray(np.vstack(tiles[c])).save(a.out / f"sheet_{c}.jpg", quality=90)
    summary = {}
    for pair, cams in rows.items():
        summary[pair] = {}
        for c, ms in cams.items():
            summary[pair][c] = {"ssim": round(float(np.mean([m["ssim"] for m in ms])), 3), "mae": round(float(np.mean([m["mae"] for m in ms])), 1),
                                "delta_e_means": round(float(np.mean([m["delta_e_means"] for m in ms])), 1),
                                "rgb_b_minus_a": np.mean([m["rgb_b_minus_a"] for m in ms], 0).round(1).tolist()}
    (a.out / "gate.json").write_text(json.dumps({"frames": frames, "columns_of_sheets": list(sources), "summary": summary}, indent=1))
    lines = ["| pair | camera | SSIM | mean abs diff | delta E of means | mean RGB (second minus first) |", "|---|---|---|---|---|---|"]
    for pair, cams in summary.items():
        for c, m in cams.items():
            lines.append(f"| {pair} | {c} | {m['ssim']:.3f} | {m['mae']:.1f} | {m['delta_e_means']:.1f} | {m['rgb_b_minus_a']} |")
    (a.out / "gate.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
