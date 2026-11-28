"""Blind same-pose pairs for the independent judge loop (AGENTS_BRIEF.md): real and sim side by side as A | B in
random order, so a fresh judge agent rates realism without knowing which is which.

    cd photoreal && uv run python judge_pack.py <out dir> [--policy <render.mjs dir> --frames 0,6 --cameras left,right,wrist]
                                                         [--capture cap1|cap2 <capture_compare.mjs dir> --cframes 60,300]
                                                         [--crop x0,y0,x1,y1] [--seed N]

Writes <out>/pair_<k>.jpg (A left, B right, each 640 px wide), <out>/judge_prompt.txt (what to paste into the judge
agent, with the image paths) and <out>_key.json NEXT TO the folder (which side is real; outside the folder the judge
reads). The A/B layout is random per run unless --seed is given. --crop (fractions of
the image, e.g. 0.3,0.4,1,1) zooms both images on your area. After the judge answers, `--score <out> A,B,...`
(the judge's guesses of the real side per pair) prints how often it found the real one (50 % = indistinguishable).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
CAPTURES = {"cap1": HERE.parent / "capture/lidar/fe57344849", "cap2": HERE.parent / "capture/lidar/cap2/257f4ff57c"}
PROMPT = """You are judging photorealism of a robot cell renderer. Each image pair_<k>.jpg shows two photos, A (left)
and B (right), taken from the same camera pose: one is a real camera frame, the other a render. Area to judge: {area}.
Open every image with the Read tool. For each pair, say which side you think is real (A or B) and why.
Then rate the realism of the render for this area out of 10 (10 = indistinguishable from real) and list the
concrete defects you see in the renders, most visible first (geometry, colour, texture, lighting, shadows, noise,
reflections, scale, missing objects). Be specific (where in the image, what is wrong). Images:
{paths}
End with one line: GUESSES: <A or B per pair, comma separated, in pair order>"""


def video_frame(video: Path, index: int, size: tuple[int, int]) -> Image.Image:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-vf", f"select=eq(n\\,{index}),scale={size[0]}:{size[1]}",
                          "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], check=True, capture_output=True).stdout
    return Image.fromarray(np.frombuffer(raw, np.uint8).reshape(size[1], size[0], 3))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--policy", type=Path)
    ap.add_argument("--frames", default="0,6")
    ap.add_argument("--cameras", default="left,right,wrist")
    ap.add_argument("--capture", nargs=2, action="append", default=[], metavar=("CAP", "DIR"))
    ap.add_argument("--cframes", default="60,300,540")
    ap.add_argument("--crop", default="0,0,1,1")
    ap.add_argument("--area", default="the whole image")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--score", help="the judge's GUESSES line (A,B,...): compare with the key")
    a = ap.parse_args()
    if a.score:
        key = json.loads(a.out.with_name(a.out.name + "_key.json").read_text())
        guess = [g.strip().upper() for g in a.score.split(",")]
        if len(guess) != len(key):
            raise SystemExit(f"{len(guess)} guesses for {len(key)} pairs")
        hits = sum(g == k["real"] for g, k in zip(guess, key))
        n = len(key)
        p = sum(math.comb(n, k) for k in range(hits, n + 1)) / 2 ** n  # one-sided: P(at least this many by guessing)
        print(f"judge found the real image in {hits}/{n} pairs ({100 * hits / n:.0f} %; 50 % = indistinguishable); "
              f"chance of doing at least this well by guessing: p = {p:.3f}" + (" (too few pairs to tell)" if p > 0.05 else ""))
        return
    pairs = []
    if a.policy:
        for k in (int(x) for x in a.frames.split(",")):
            for cam in a.cameras.split(","):
                pairs.append((f"policy frame {k} {cam}", Image.open(HERE / "web/out/real" / f"real_{k}_{cam}.png").convert("RGB"),
                              Image.open(a.policy / f"base_{k:04d}_{cam}.png").convert("RGB")))
    for cap, d in a.capture:
        for k in (int(x) for x in a.cframes.split(",")):
            sim = Image.open(Path(d) / f"sim_{k:04d}.png").convert("RGB")
            pairs.append((f"{cap} frame {k}", video_frame(CAPTURES[cap] / "rgb.mp4", k, sim.size), sim))
    if not pairs:
        raise SystemExit("nothing to pack: give --policy and/or --capture")
    x0, y0, x1, y1 = (float(v) for v in a.crop.split(","))
    rnd = random.Random(a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    key, paths = [], []
    for i, (what, real, sim) in enumerate(pairs):
        sim = sim.resize(real.size)
        box = (int(x0 * real.width), int(y0 * real.height), int(x1 * real.width), int(y1 * real.height))
        real, sim = real.crop(box), sim.crop(box)
        real_left = rnd.random() < 0.5
        left, right = (real, sim) if real_left else (sim, real)
        w = 640
        h = w * real.height // real.width
        im = Image.new("RGB", (2 * w + 8, h + 22), (255, 255, 255))
        im.paste(left.resize((w, h)), (0, 22)); im.paste(right.resize((w, h)), (w + 8, 22))
        dr = ImageDraw.Draw(im)
        dr.text((6, 5), "A", fill=(0, 0, 0)); dr.text((w + 14, 5), "B", fill=(0, 0, 0))
        p = a.out / f"pair_{i:02d}.jpg"
        im.save(p, quality=92)
        paths.append(str(p))
        key.append({"pair": i, "what": what, "real": "A" if real_left else "B"})
    a.out.with_name(a.out.name + "_key.json").write_text(json.dumps(key, indent=1))
    (a.out / "judge_prompt.txt").write_text(PROMPT.format(area=a.area, paths="\n".join(paths)))
    print(f"{len(pairs)} pairs -> {a.out}; prompt in {a.out / 'judge_prompt.txt'}; the key is {a.out.name}_key.json beside it, for you, not the judge")


if __name__ == "__main__":
    main()
