"""Real capture frame | sim render from the same pose | 50 % blend, one row per frame.

    uv run python capture_sheet.py <capture dir with rgb.mp4> <sim dir from capture_compare.mjs> out.jpg --frames 0,100
"""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image


def frame(video: Path, index: int, size: tuple[int, int]) -> Image.Image:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-vf", f"select=eq(n\\,{index}),scale={size[0]}:{size[1]}",
                          "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], check=True, capture_output=True).stdout
    return Image.fromarray(np.frombuffer(raw, np.uint8).reshape(size[1], size[0], 3))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("capture", type=Path)
    ap.add_argument("sim", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--tile", type=int, default=480, help="tile width in the sheet")
    a = ap.parse_args()
    rows = []
    for f in (int(x) for x in a.frames.split(",")):
        sim = Image.open(a.sim / f"sim_{f:04d}.png").convert("RGB")
        real = frame(a.capture / "rgb.mp4", f, sim.size)
        tw, th = a.tile, a.tile * sim.size[1] // sim.size[0]
        row = Image.new("RGB", (3 * tw, th))
        for i, t in enumerate((real, sim, Image.blend(real, sim, 0.5))):
            row.paste(t.resize((tw, th)), (i * tw, 0))
        rows.append(row)
    sheet = Image.new("RGB", (rows[0].width, sum(r.height for r in rows)))
    y = 0
    for r in rows:
        sheet.paste(r, (0, y))
        y += r.height
    sheet.save(a.out, quality=88)


if __name__ == "__main__":
    main()
