"""PSNR of Brush's held-out renders (--eval-split-every, --eval-save-to-disk) against the capture frames,
on pixels outside the people masks, per source (scan, vid) and overall.

    uv run python eval_psnr.py ../../capture/splat/train/eval_30000 ../../capture/splat/data
"""
import argparse
from pathlib import Path

import cv2
import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("renders", type=Path)
    ap.add_argument("data", type=Path)
    args = ap.parse_args()
    res: dict[str, list[float]] = {}
    for r in sorted(args.renders.glob("*.png")):
        pred = cv2.imread(str(r))[:, :, :3].astype(np.float64)
        h, w = pred.shape[:2]
        gt = cv2.resize(cv2.imread(str(args.data / "images" / f"{r.stem}.jpg")), (w, h), interpolation=cv2.INTER_AREA).astype(np.float64)
        keep = cv2.resize(cv2.imread(str(args.data / "masks" / f"{r.stem}.png"), 0), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        mse = ((pred - gt) ** 2)[keep].mean()
        res.setdefault(r.stem.split("_")[0], []).append(10 * np.log10(255 ** 2 / mse))
    for k, v in res.items():
        print(f"{k}: {len(v)} held-out views, PSNR mean {np.mean(v):.2f} dB, median {np.median(v):.2f} dB")
    allv = [x for v in res.values() for x in v]
    print(f"all: {len(allv)} views, PSNR mean {np.mean(allv):.2f} dB")


if __name__ == "__main__":
    main()
