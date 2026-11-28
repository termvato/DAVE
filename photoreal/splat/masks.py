"""People masks for splat training (the venue was busy): torchvision Mask R-CNN (COCO weights), every
person instance above a score threshold, dilated. Brush reads <data>/masks/<stem>.png: black is ignored
in the loss, white is kept.

    uv run python masks.py ../../capture/splat/data
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.models.detection import MaskRCNN_ResNet50_FPN_V2_Weights, maskrcnn_resnet50_fpn_v2

PERSON = 1  # COCO label


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("--score", type=float, default=0.5)
    ap.add_argument("--dilate", type=int, default=25, help="pixels at 1920 px on the long side")
    args = ap.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = maskrcnn_resnet50_fpn_v2(weights=MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1).eval().to(device)
    out = args.data / "masks"
    out.mkdir(exist_ok=True)
    images = sorted((args.data / "images").glob("*.jpg"))
    masked = []
    for path in images:
        bgr = cv2.imread(str(path))
        h, w = bgr.shape[:2]
        s = 960 / max(h, w)  # detect at 960 px: people are large in these frames
        small = cv2.resize(bgr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        x = torch.from_numpy(small[:, :, ::-1].copy()).permute(2, 0, 1).float().div(255).to(device)
        with torch.no_grad():
            r = model([x])[0]
        keep = (r["labels"] == PERSON) & (r["scores"] > args.score)
        person = (r["masks"][keep, 0] > 0.5).any(0).cpu().numpy() if keep.any() else np.zeros(small.shape[:2], bool)
        person = cv2.resize(person.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        k = max(1, round(args.dilate * max(h, w) / 1920))
        person = cv2.dilate(person, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))
        cv2.imwrite(str(out / f"{path.stem}.png"), np.where(person > 0, 0, 255).astype(np.uint8))
        masked.append(float(person.mean()))
    masked = np.array(masked)
    print(f"{len(images)} masks, people cover {100 * masked.mean():.1f} % of pixels on average, "
          f"{(masked > 0).sum()} images have people, worst {100 * masked.max():.1f} %")


if __name__ == "__main__":
    main()
