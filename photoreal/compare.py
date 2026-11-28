"""Side-by-side sim vs real sheet, plus a per-camera colour-statistics gap.

    uv run python compare.py web/out/real web/out/cmp out.jpg [--frames 0,1,2] [--overlay]

Rows are replayed frames; per camera: real | sim (| 50 % blend with --overlay, for pose checks).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

CAMERAS = ("left", "right", "wrist")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("real", type=Path)
    ap.add_argument("sim", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--frames", default="0,1,2")
    ap.add_argument("--variation", default="base")
    ap.add_argument("--overlay", action="store_true")
    ap.add_argument("--scale", type=float, default=0.5)
    a = ap.parse_args()
    frames = [int(x) for x in a.frames.split(",")]
    w, h = int(640 * a.scale), int(360 * a.scale)
    cols = len(CAMERAS) * (3 if a.overlay else 2)
    sheet = Image.new("RGB", (cols * w, len(frames) * h))
    gaps = {c: [] for c in CAMERAS}
    for r, k in enumerate(frames):
        for c, cam in enumerate(CAMERAS):
            real = Image.open(a.real / f"real_{k}_{cam}.png").convert("RGB").resize((640, 360))
            sim = Image.open(a.sim / f"{a.variation}_{k:04d}_{cam}.png").convert("RGB").resize((640, 360))
            tiles = [real, sim] + ([Image.blend(real, sim, 0.5)] if a.overlay else [])
            for j, t in enumerate(tiles):
                sheet.paste(t.resize((w, h)), ((c * len(tiles) + j) * w, r * h))
            rv, sv = np.asarray(real, float), np.asarray(sim, float)
            gaps[cam].append(np.concatenate([sv.mean((0, 1)) - rv.mean((0, 1)), sv.std((0, 1)) - rv.std((0, 1))]))
    sheet.save(a.out, quality=90)
    for cam, g in gaps.items():
        m = np.mean(g, 0)
        print(f"{cam:6s} mean RGB sim-real {m[:3].round(1)}  std RGB sim-real {m[3:].round(1)}")


if __name__ == "__main__":
    main()
