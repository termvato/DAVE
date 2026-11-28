"""Per-camera colour processing: linear-light channel gains that take the renders to the real frames, per camera,
at the same poses. The same scene objects appear in all three cameras, so per-camera differences between the
gains are camera processing (auto white balance and exposure), not albedo.

Two references per camera, reported separately so their agreement can be judged:
- fixture: pixels whose HSV hue is cyan (170..215 deg) and saturation > 0.35, in each image separately;
- frame: the whole image.
Gain per channel = median linear value real / render (sRGB decoding), pooled over frames; uncertainty = spread
(half the 16..84 % range) of the per-frame ratios.
Then the model applied by web/src/camera_model.js after the tone curve, on sRGB-decoded values:
    c' = g * (Y + s (c - Y)),  Y = Rec.709 luma of c
fitted per camera (g: 3 gains, s: saturation) to the fixture and frame medians of every frame (log error),
with a bootstrap over frames for the uncertainty.

    uv run python camera/colour_fit.py <real dir> <render dir> <frames, e.g. 0,1,...,11>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).parent))
from apply_camera import auto_gains, neutral, srgb_encode  # noqa: E402


def srgb_to_linear(v: np.ndarray) -> np.ndarray:
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def inverse_neutral(c: np.ndarray) -> np.ndarray:
    """Inverse of three.js NeutralToneMapping below its compression knee (peak < 0.76); compressed pixels are
    returned as they are (a few highlights)."""
    m = c.min(-1, keepdims=True)
    x = np.sqrt(np.clip(m, 0, None) / 6.25)  # dark branch: min_out = 6.25 x^2 for x < 0.08
    return c + np.where(m < 0.04, x - 6.25 * x * x, 0.04)


def cyan_mask(rgb: np.ndarray) -> np.ndarray:
    hsv = np.asarray(Image.fromarray(rgb).convert("HSV"), np.float32)
    hue = hsv[..., 0] * 360 / 255
    return (hue > 170) & (hue < 215) & (hsv[..., 1] > 0.35 * 255) & (hsv[..., 2] > 60)


def main() -> None:
    real_dir, sim_dir, frames = Path(sys.argv[1]), Path(sys.argv[2]), [int(x) for x in sys.argv[3].split(",")]
    cams = sys.argv[4].split(",") if len(sys.argv) > 4 else ["left", "right", "wrist"]
    no_fixture = "--no-fixture" in sys.argv  # wrist: the fixture's red channel is not reachable by gains + saturation
    out = {}
    for cam in cams:
        per = {"fixture": [], "frame": []}
        med = {"fixture_real": [], "fixture_render": []}
        for k in frames:
            r = np.asarray(Image.open(real_dir / f"real_{k}_{cam}.png").convert("RGB"))
            s = np.asarray(Image.open(sim_dir / f"base_{k:04d}_{cam}.png").convert("RGB"))
            mr, ms = cyan_mask(r), cyan_mask(s)
            lr, ls = srgb_to_linear(r / 255.0), srgb_to_linear(s / 255.0)
            if mr.sum() > 500 and ms.sum() > 500:
                a, b = np.median(lr[mr], 0), np.median(ls[ms], 0)
                per["fixture"].append(a / b)
                med["fixture_real"].append(np.median(r[mr], 0)); med["fixture_render"].append(np.median(s[ms], 0))
            per["frame"].append(np.median(lr.reshape(-1, 3), 0) / np.median(ls.reshape(-1, 3), 0))
        res = {}
        for ref, v in per.items():
            v = np.array(v)
            if len(v) == 0:
                continue
            g = np.median(v, 0)
            res[ref] = {"n": len(v), "gain_rgb": np.round(g, 3).tolist(), "gain_rgb_over_g": np.round(g / g[1], 3).tolist(),
                        "spread": np.round((np.percentile(v, 84, 0) - np.percentile(v, 16, 0)) / 2, 3).tolist()}
        if med["fixture_real"]:
            res["fixture_median_srgb_real"] = np.median(med["fixture_real"], 0).round(0).tolist()
            res["fixture_median_srgb_render"] = np.median(med["fixture_render"], 0).round(0).tolist()
        # joint fit of the colour stage of web/src/camera_model.js, emulated exactly on the renders (it acts per
        # pixel after the tone curve): lin' = black + (1 - black) lin; c' = gain (Y + s (lin' - Y)).
        # Targets per frame: fixture and frame median colours, luma percentiles 1/10/50/90 and mean saturation.
        R_img = [np.asarray(Image.open(real_dir / f"real_{k}_{cam}.png").convert("RGB")) for k in frames]
        S_img = [np.asarray(Image.open(sim_dir / f"base_{k:04d}_{cam}.png").convert("RGB"))[::4, ::4] for k in frames]
        print(cam, "render pixels above the Neutral knee (sRGB 225): %.2f %%" % (100 * np.mean([(x.max(-1) > 225).mean() for x in S_img])), flush=True)
        S_lin = [srgb_to_linear(x / 255.0) for x in S_img]
        S_cy = [cyan_mask(x) for x in S_img]
        def targets(imgs, cy):
            t = []
            for im, m in zip(imgs, cy):
                f = im.astype(np.float32)
                Yl = f @ np.array([0.299, 0.587, 0.114], np.float32)
                sat = ((f.max(-1) - f.min(-1)) / np.maximum(f.max(-1), 1)).mean()
                fix = np.median(f[m], 0) if m.sum() > 30 else np.full(3, np.nan)
                t.append(np.r_[fix, np.median(f.reshape(-1, 3), 0), np.percentile(Yl, [1, 10, 50, 90]), 100 * sat])
            return np.array(t)
        T_real = targets(R_img, [cyan_mask(x) for x in R_img])
        auto = json.loads((Path(__file__).resolve().parents[1] / "measured/camera_model.json").read_text())["cameras"][cam]["auto"]
        S_auto = [auto_gains(inverse_neutral(l), auto) for l in S_lin]
        def apply(x, lin, ag):
            # renders are camRaw (sRGB of NeutralToneMapping(radiance)): undo the curve's linear branch to get the
            # radiance, then the camera stages of apply_camera.py without noise and sharpening.
            hdr = inverse_neutral(lin)
            l = np.clip(hdr * x[:3] * ag, 0, 1)  # hard sensor clip, as in apply_camera.py
            b = x[4]
            l2 = b + (1 - b) * l
            Y = l2 @ np.array([0.2126, 0.7152, 0.0722])
            c = np.clip(Y[..., None] + x[3] * (l2 - Y[..., None]), 0, 1)
            return np.clip(np.round(255 * srgb_encode(c)), 0, 255)
        def loss(x, idx):
            if x[4] < 0 or x[4] > 0.1 or x[3] < 0.3:
                return 1e9
            T = targets([apply(x, S_lin[i], S_auto[i]) for i in idx], [S_cy[i] for i in idx])
            d = T - T_real[idx]
            if no_fixture:
                d[:, :3] = 0
            d[:, 10] = 0  # mean saturation: dominated by scene content (blue windows, floor), not a camera target
            return float(np.nansum(d ** 2))
        x0 = np.array([1.3, 1.5, 1.8, 0.9, 0.005])
        fit = lambda idx: minimize(loss, x0, args=(idx,), method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-3, "maxfev": 350}).x
        allidx = np.arange(len(frames))
        x = fit(allidx)
        rng = np.random.default_rng(0)
        boot = np.array([fit(rng.integers(0, len(frames), len(frames))) for _ in range(1)])
        after = targets([apply(x, S_lin[i], S_auto[i]) for i in allidx], S_cy)
        res["model"] = {"gain_rgb": np.round(x[:3], 3).tolist(), "saturation": round(float(x[3]), 3), "black": round(float(x[4]), 4),
                        "std_boot": np.round(boot.std(0), 3).tolist(),
                        "real_targets_median": np.round(np.nanmedian(T_real, 0), 1).tolist(),
                        "render_before_median": np.round(np.nanmedian(targets(S_img, S_cy), 0), 1).tolist(),
                        "render_after_median": np.round(np.nanmedian(after, 0), 1).tolist(),
                        "targets": "fixture RGB, frame median RGB, luma p1 p10 p50 p90, 100 x mean saturation"}
        out[cam] = res
        print(cam, json.dumps(res))
    name = "colour_fit" + ("_" + "_".join(cams) if len(cams) < 3 else "") + ("_nofixture" if no_fixture else "")
    Path(Path(__file__).resolve().parents[2] / f"tmp/camera/{name}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
