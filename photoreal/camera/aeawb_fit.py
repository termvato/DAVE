"""Auto exposure and auto white balance as a function of scene content, from same-pose pairs of real dataset
frames and raw renders (camRaw=1: tone-mapped radiance, no camera stages).

For each frame: M = mean radiance luma of the render (linear, the curve's linear branch undone), m = mean linear
luma of the real frame; chromaticity r = mean R / mean G, b = mean B / mean G of each. A camera with auto exposure
of strength alpha (0 = fixed exposure, 1 = output mean held constant) gives log m = const + (1 - alpha) log M; a
grey-world auto white balance of strength beta gives log r_real = const + (1 - beta) log r_render (same for b).
Slopes by least squares with a bootstrap over frames. The render carries the same scene layout, so content
variation drives the regression (the dataset's lighting barely changes).

    uv run python camera/aeawb_fit.py <real dir> <raw render dir> <n frames>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from colour_fit import inverse_neutral, srgb_to_linear  # noqa: E402


def means(p: Path, raw: bool) -> np.ndarray:
    a = srgb_to_linear(np.asarray(Image.open(p).convert("RGB"), np.float32)[::2, ::2] / 255)
    if raw:
        a = inverse_neutral(a)
    return a.reshape(-1, 3).mean(0)


def slope(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    rng = np.random.default_rng(0)
    s = np.polyfit(x, y, 1)[0]
    boot = [np.polyfit(x[i], y[i], 1)[0] for i in (rng.integers(0, len(x), len(x)) for _ in range(300))]
    return float(s), float(np.std(boot))


def main() -> None:
    real_dir, raw_dir, n = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
    out = {}
    for cam in ("left", "right", "wrist"):
        R = np.array([means(real_dir / f"real_{k}_{cam}.png", False) for k in range(n)])
        S = np.array([means(raw_dir / f"base_{k:04d}_{cam}.png", True) for k in range(n)])
        w = np.array([0.2126, 0.7152, 0.0722])
        sl, sl_sd = slope(np.log(S @ w), np.log(R @ w))
        sr, sr_sd = slope(np.log(S[:, 0] / S[:, 1]), np.log(R[:, 0] / R[:, 1]))
        sb, sb_sd = slope(np.log(S[:, 2] / S[:, 1]), np.log(R[:, 2] / R[:, 1]))
        out[cam] = {"alpha_ae": round(1 - sl, 3), "alpha_sd": round(sl_sd, 3), "beta_awb_r": round(1 - sr, 3), "beta_r_sd": round(sr_sd, 3),
                    "beta_awb_b": round(1 - sb, 3), "beta_b_sd": round(sb_sd, 3),
                    "render_log_luma_sd": round(float(np.std(np.log(S @ w))), 3), "real_log_luma_sd": round(float(np.std(np.log(R @ w))), 3),
                    "render_mean_luma_ref": round(float(np.exp(np.mean(np.log(S @ w)))), 4),
                    "render_rg_ref": round(float(np.exp(np.mean(np.log(S[:, 0] / S[:, 1])))), 4), "render_bg_ref": round(float(np.exp(np.mean(np.log(S[:, 2] / S[:, 1])))), 4)}
        print(cam, json.dumps(out[cam]))
    Path(Path(__file__).resolve().parents[2] / "tmp/camera/aeawb_fit.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
