"""Held-out metrics of the camera model (capture/eval_frames held_out split, 45 frames per camera): per-frame
colour error of the frame median and of the fixture median (mean absolute sRGB difference over channels,
median over frames), luma percentile error, mean saturation, edge rise and overshoot; before (camRaw) and after
(full camera model), both after the codec pass.

    uv run python camera/heldout_metrics.py <real dir> <before dir> <after dir> <n>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from colour_fit import cyan_mask  # noqa: E402
from edge_stats import edge_stats  # noqa: E402


def per_frame(im: np.ndarray) -> dict:
    f = im.astype(np.float32)
    m = cyan_mask(im)
    Y = f @ np.array([0.299, 0.587, 0.114], np.float32)
    return {"frame": np.median(f.reshape(-1, 3), 0), "fixture": np.median(f[m], 0) if m.sum() > 300 else None,
            "pct": np.percentile(Y, [1, 10, 50, 90, 99]), "sat": float(((f.max(-1) - f.min(-1)) / np.maximum(f.max(-1), 1)).mean())}


def main() -> None:
    real_dir, dirs, n = Path(sys.argv[1]), {"before": Path(sys.argv[2]), "after": Path(sys.argv[3])}, int(sys.argv[4])
    out = {}
    for cam in ("left", "right", "wrist"):
        R = [np.asarray(Image.open(real_dir / f"real_{k}_{cam}.png").convert("RGB")) for k in range(n)]
        r = [per_frame(x) for x in R]
        er = [edge_stats(x) for x in R[::3]]
        res = {"real_edge_rise_overshoot": [round(float(np.median([e["rise_10_90_px"][1] for e in er if e["rise_10_90_px"]])), 3),
                                            round(float(np.median([e["overshoot"] for e in er if e["overshoot"] is not None])), 3)]}
        for name, d in dirs.items():
            S = [np.asarray(Image.open(d / f"base_{k:04d}_{cam}.png").convert("RGB")) for k in range(n)]
            s = [per_frame(x) for x in S]
            es = [edge_stats(x) for x in S[::3]]
            fx = [np.abs(a["fixture"] - b["fixture"]).mean() for a, b in zip(r, s) if a["fixture"] is not None and b["fixture"] is not None]
            res[name] = {"frame_median_err": round(float(np.median([np.abs(a["frame"] - b["frame"]).mean() for a, b in zip(r, s)])), 2),
                         "fixture_median_err": round(float(np.median(fx)), 2) if fx else None, "fixture_frames": len(fx),
                         "luma_pct_err_1_10_50_90_99": np.round(np.median([b["pct"] - a["pct"] for a, b in zip(r, s)], 0), 1).tolist(),
                         "mean_sat_render_vs_real": [round(float(np.mean([b["sat"] for b in s])), 3), round(float(np.mean([a["sat"] for a in r])), 3)],
                         "edge_rise_overshoot": [round(float(np.median([e["rise_10_90_px"][1] for e in es if e["rise_10_90_px"]])), 3),
                                                 round(float(np.median([e["overshoot"] for e in es if e["overshoot"] is not None])), 3)]}
        out[cam] = res
        print(cam, json.dumps(res))
    Path(Path(__file__).resolve().parents[2] / "tmp/camera/heldout_metrics.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
