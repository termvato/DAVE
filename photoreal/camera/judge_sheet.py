"""Blind sheets for the independent judge: real and rendered frames at the same pose, order shuffled per pair,
labelled A/B; plus 3x nearest-neighbour crops of the same regions (camera artifacts are pixel-scale). The key
(which of A/B is real) goes to a separate JSON that the judge never sees.

    uv run python camera/judge_sheet.py <real dir> <render dir> <out dir> --frames 0,6 [--seed 1]
Render files: base_<k:04d>_<cam>.png (after the codec pass if one was applied); real: real_<k>_<cam>.png.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

CROPS = {"left": [(380, 200), (100, 60)], "right": [(250, 150), (420, 40)], "wrist": [(260, 60), (420, 240)]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("real", type=Path)
    ap.add_argument("render", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    key = {}
    for k in [int(x) for x in a.frames.split(",")]:
        for cam in ("left", "right", "wrist"):
            real = Image.open(a.real / f"real_{k}_{cam}.png").convert("RGB")
            sim = Image.open(a.render / f"base_{k:04d}_{cam}.png").convert("RGB")
            swap = bool(rng.integers(2))
            A, B = (sim, real) if swap else (real, sim)
            name = f"pair_{k}_{cam}"
            key[name] = "B is real" if swap else "A is real"
            tiles = [A, B]
            for x, y in CROPS[cam]:
                tiles += [im.crop((x, y, x + 213, y + 90)).resize((639, 270), Image.NEAREST) for im in (A, B)]
            sheet = Image.new("RGB", (1280 + 20, 360 + 20 + 2 * 290), "white")
            sheet.paste(A, (0, 0)); sheet.paste(B, (660, 0))
            for i, (x, y) in enumerate(CROPS[cam]):
                sheet.paste(tiles[2 + 2 * i], (0, 380 + 290 * i))
                sheet.paste(tiles[3 + 2 * i], (660, 380 + 290 * i))
            d = ImageDraw.Draw(sheet)
            d.text((5, 5), "A", fill=(255, 0, 0)); d.text((665, 5), "B", fill=(255, 0, 0))
            sheet.save(a.out / f"{name}.png")
    (a.out.parent / f"{a.out.name}_key.json").write_text(json.dumps(key, indent=1))
    print(f"{len(key)} sheets in {a.out}")


if __name__ == "__main__":
    main()
