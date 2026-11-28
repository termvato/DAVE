"""Lens shading (vignetting) of the wrist camera from the average of many dataset frames.

The wrist camera sees a different part of the scene in every frame, so the mean image over thousands of frames
spread over all episodes approaches the camera's shading times a smooth scene average. The scene average is not
flat (bright table and highlights near the centre, gripper fingers at the bottom), so only the top 60 % of rows
is used and the fit is reported with that caveat. Model (as in web/src/camera_model.js): shade = 1 - k d^2,
d = 0 at the centre and 1 at the corner, applied to linear light; the mean display image is linearised with the
sRGB curve before fitting. The side cameras are static, so their shading cannot be separated from the scene
this way (not measured).

    uv run python camera/vignette_fit.py <dataset dir> [--every 10]

Scene-controlled variant (the measurement of record): real wrist frames and renders without shading at the same
62 poses (replay_real.py + render.mjs --set camVignette=0); the ratio of the two pose-averaged linear images
cancels the scene layout, leaving the shading (plus any large-scale lighting mismatch, absorbed by the tilt):
    uv run python camera/vignette_fit.py --pairs <real dir> <render dir> <n poses>
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np


def srgb_to_linear(v: np.ndarray) -> np.ndarray:
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def fit_k(img: np.ndarray, rows: int) -> tuple[float, float, float]:
    h, w = img.shape
    yy, xx = np.mgrid[0:h, 0:w]
    d2 = ((((xx + 0.5) / w - 0.5) * (16 / 9)) ** 2 + (((yy + 0.5) / h - 0.5)) ** 2) / (np.hypot(16 / 9, 1) / 2) ** 2
    ks = []
    for m in (yy < rows, (yy < rows) & (xx < w / 2), (yy < rows) & (xx >= w / 2)):
        X = np.stack([np.ones(m.sum()), d2[m], (xx[m] - w / 2) / (w / 2), (yy[m] - h / 2) / (h / 2)], 1)
        c, *_ = np.linalg.lstsq(X, img[m], rcond=None)
        ks.append(float(-c[1] / c[0]))
    return ks[0], ks[1], ks[2]


def pairs(real_dir: Path, sim_dir: Path, n: int) -> None:
    from PIL import Image
    def lin(p):
        a = np.asarray(Image.open(p).convert("RGB").resize((160, 90), Image.BOX), np.float32) / 255
        return srgb_to_linear(a) @ np.array([0.2126, 0.7152, 0.0722])
    R = np.mean([lin(real_dir / f"real_{k}_wrist.png") for k in range(n)], 0)
    S = np.mean([lin(sim_dir / f"base_{k:04d}_wrist.png") for k in range(n)], 0)
    rows = 60  # above the gripper fingers (rows 60..90 of 90 hold the fingers in most poses)
    out = {"poses": n, "k_ratio": [round(x, 3) for x in fit_k(R / S, rows)], "k_real_alone": [round(x, 3) for x in fit_k(R, rows)],
           "k_render_alone": [round(x, 3) for x in fit_k(S, rows)], "note": "each: [all, left half, right half]"}
    # bootstrap over poses
    rng = np.random.default_rng(0)
    Rs = np.stack([lin(real_dir / f"real_{k}_wrist.png") for k in range(n)]); Ss = np.stack([lin(sim_dir / f"base_{k:04d}_wrist.png") for k in range(n)])
    boot = [fit_k(Rs[i].mean(0) / Ss[i].mean(0), rows)[0] for i in (rng.integers(0, n, n) for _ in range(200))]
    out["k_ratio_std_boot"] = round(float(np.std(boot)), 3)
    print(json.dumps(out))


def main() -> None:
    import sys
    if sys.argv[1] == "--pairs":
        pairs(Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]))
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--every", type=int, default=10)
    a = ap.parse_args()
    acc, n = np.zeros((90, 160), np.float64), 0
    for f in sorted((a.dataset / "videos/observation.images.wrist/chunk-000").glob("*.mp4")):
        cmd = ["ffmpeg", "-v", "error", "-threads", "2", "-i", str(f), "-vf", f"select=not(mod(n\\,{a.every})),scale=160:90:flags=area",
               "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
        raw = subprocess.run(cmd, capture_output=True, check=True).stdout
        fr = np.frombuffer(raw, np.uint8).reshape(-1, 90, 160, 3).astype(np.float32) / 255
        lin = srgb_to_linear(fr) @ np.array([0.2126, 0.7152, 0.0722])
        acc += lin.sum(0)
        n += len(fr)
    mean = acc / n
    yy, xx = np.mgrid[0:90, 0:160]
    d2 = (((xx + 0.5) / 160 - 0.5) * (16 / 9)) ** 2 + (((yy + 0.5) / 90 - 0.5)) ** 2
    d2 /= (np.hypot(16 / 9, 1) / 2) ** 2
    m = yy < 54
    # fit mean = A (1 - k d2) (1 + bx x + by y): a smooth tilt absorbs the scene's large-scale gradient
    X = np.stack([np.ones(m.sum()), d2[m], (xx[m] - 80) / 80, (yy[m] - 45) / 45], 1)
    coef, *_ = np.linalg.lstsq(X, mean[m], rcond=None)
    k = -coef[1] / coef[0]
    # bootstrap over left/right halves and frame subsets is not possible after averaging; report the spread
    # between the left and right halves as the uncertainty.
    ks = []
    for half in (xx < 80, xx >= 80):
        mm = m & half
        Xh = np.stack([np.ones(mm.sum()), d2[mm], (yy[mm] - 45) / 45], 1)
        c, *_ = np.linalg.lstsq(Xh, mean[mm], rcond=None)
        ks.append(-c[1] / c[0])
    row = mean[27]
    print(json.dumps({"frames": n, "k": round(float(k), 3), "k_left_half": round(float(ks[0]), 3), "k_right_half": round(float(ks[1]), 3),
                      "mid_row_lin_profile_8": [round(float(x), 4) for x in row[::20]]}))
    np.save(Path(__file__).resolve().parents[2] / "tmp/camera/wrist_mean_lin.npy", mean)


if __name__ == "__main__":
    main()
