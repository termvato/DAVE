"""Numpy reference of the camera model (web/src/camera_model.js), for any renderer that produces scene-linear
radiance (the photoreal path tracer, ultisim, ...): apply_camera(linear_rgb, cam) -> uint8 display frame.
Parameters: photoreal/measured/camera_model.json (the file camera_model.js reads, through the web/assets link).

Scene-linear radiance unit (shared definition, from the lighting work): 1.0 = 159 cd/m2; a white diffuse
surface under pi units of irradiance reads 1.0. The per-renderer part is only `renderer_calibration`
(three exposure gains of the reference camera); everything else is a property of the cameras.

Stages, per pixel unless noted (same order as the shader):
  1. gains: lin * exposure_rgb (renderer calibration) * relative_gain (camera) * per-frame jitter * auto
     (partial auto exposure and grey-world white balance from a 12 x 7 grid of the frame's radiance)
  2. hard clip at 1 (sensor saturation); sRGB encoding after stage 3
  3. black lift and saturation on linear values: l' = black + (1 - black) l; c = Y + saturation (l' - Y), sRGB-encoded
  4. optics and ISP sharpening (neighbourhood): 3x3 Gaussian PSF of `psf` px, then unsharp mask
     (amount, 3x3 Gaussian of `radius` px)
  5. noise in 8-bit levels: sigma(luma) piecewise linear over the knots; luma part (3x3 blur blur_l) plus
     per-channel part (3x3 blur blur_c) weighted by `chroma`, normalised; blue x kb
  6. round to 8 bits. Then, offline, camera/codec.py (JPEG q80 4:2:2, the dataset's H.264).
The shader draws its noise from a PCG hash, this reference from numpy: same statistics, different draws.

    uv run python camera/apply_camera.py   # self-test on a synthetic ramp
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.ndimage import convolve

PARAMS = Path(__file__).resolve().parents[1] / "measured/camera_model.json"


def load(path: Path = PARAMS) -> dict:
    return json.loads(path.read_text())


def neutral(c: np.ndarray) -> np.ndarray:
    start, desat = 0.8 - 0.04, 0.15
    x = c.min(-1, keepdims=True)
    c = c - np.where(x < 0.08, x - 6.25 * x * x, 0.04)
    peak = c.max(-1, keepdims=True)
    d = 1 - start
    new_peak = 1 - d * d / (peak + d - start)
    comp = c * new_peak / np.maximum(peak, 1e-9)
    g = 1 - 1 / (desat * (peak - new_peak) + 1)
    comp = comp * (1 - g) + new_peak * g
    return np.where(peak < start, c, comp)


def srgb_encode(l: np.ndarray) -> np.ndarray:
    l = np.clip(l, 0, 1)
    return np.where(l <= 0.0031308, 12.92 * l, 1.055 * l ** (1 / 2.4) - 0.055)


def srgb_decode(v: np.ndarray) -> np.ndarray:
    v = np.clip(v, 0, 1)
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def gauss3(b: float, unit_variance: bool) -> np.ndarray:
    yy, xx = np.mgrid[-1:2, -1:2]
    k = np.exp(-(xx ** 2 + yy ** 2) / (2 * b * b))
    return k / (np.sqrt((k ** 2).sum()) if unit_variance else k.sum())


def conv(img: np.ndarray, k: np.ndarray) -> np.ndarray:
    return np.stack([convolve(img[..., c], k, mode="nearest") for c in range(img.shape[-1])], -1)


def auto_gains(linear_rgb: np.ndarray, auto: dict) -> np.ndarray:
    """Partial auto exposure and grey-world auto white balance from the 12 x 7 grid of radiance samples."""
    h, w, _ = linear_rgb.shape
    ys = ((np.arange(7) + 0.5) / 7 * h).astype(int)
    xs = ((np.arange(12) + 0.5) / 12 * w).astype(int)
    m = linear_rgb[ys][:, xs].reshape(-1, 3).mean(0)
    M = max(float(m @ np.array([0.2126, 0.7152, 0.0722])), 1e-6)
    rg, bg = m[0] / max(m[1], 1e-6), m[2] / max(m[1], 1e-6)
    ae = (auto["ref_luma"] / M) ** auto["alpha"]
    return ae * np.array([(auto["ref_rg"] / max(rg, 1e-6)) ** auto["beta_r"], 1.0, (auto["ref_bg"] / max(bg, 1e-6)) ** auto["beta_b"]])


def apply_camera(linear_rgb: np.ndarray, cam: str, params: dict | None = None, rng: np.random.Generator | None = None,
                 noise: float = 1.0, sharpen: float = 1.0) -> np.ndarray:
    P = params or load()
    c = P["cameras"][cam]
    rng = rng or np.random.default_rng()
    jitter = 1 + noise * c["jitter"] * rng.standard_normal(3)
    gain = np.array(P["renderer_calibration"]["exposure_rgb"]) * np.array(c["relative_gain"]) * jitter * auto_gains(linear_rgb, c["auto"])
    l = np.clip(linear_rgb * gain, 0, 1)  # the sensor clips (no soft shoulder)
    l = c["black"] + (1 - c["black"]) * l
    Y = l @ np.array([0.2126, 0.7152, 0.0722])
    v = srgb_encode(Y[..., None] + c["saturation"] * (l - Y[..., None]))
    if c["psf"] > 0:
        v = conv(v, gauss3(c["psf"], False))
    a = sharpen * c["sharpen"]["amount"]
    if a > 0:
        v = np.clip(v + a * (v - conv(v, gauss3(c["sharpen"]["radius"], False))), 0, 1)
    n = c["noise"]
    luma = 255 * v @ np.array([0.299, 0.587, 0.114])
    sigma = np.interp(luma, n["knots"], n["sigma"])
    nl = convolve(rng.standard_normal(luma.shape), gauss3(n["blur_l"], True), mode="wrap")
    nc = conv(rng.standard_normal(v.shape), gauss3(n["blur_c"], True))
    field = (nl[..., None] + n["chroma"] * nc) / np.sqrt(1 + n["chroma"] ** 2) * np.array([1, 1, n["kb"]])
    return np.clip(np.round(255 * v + noise * sigma[..., None] * field), 0, 255).astype(np.uint8)


if __name__ == "__main__":
    ramp = np.tile(np.linspace(0, 2, 640)[None, :, None], (360, 1, 3))
    for cam in ("left", "right", "wrist"):
        out = apply_camera(ramp, cam, rng=np.random.default_rng(0))
        print(cam, "row means at radiance 0, 0.25, 0.5, 1, 2:", [int(out[:, i].mean()) for i in (0, 80, 160, 320, 639)])
