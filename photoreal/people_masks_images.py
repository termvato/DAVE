"""People masks for a folder of real policy frames (same model and threshold as splat/people_masks.py: torchvision
Mask R-CNN COCO, person score > 0.5, dilated by 5 px), saved as one npz: `names` (file names) and `masks`
(N x H x W bool, True = person). The scoreboard leaves these pixels out of the policy-camera metrics.

    cd photoreal/lidar && uv run ../remote.py masks --images ../web/out/real_heldout ../web/out/real_heldout/people_masks.npz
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
    ap.add_argument("images", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--score", type=float, default=0.5)
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = maskrcnn_resnet50_fpn_v2(weights=MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1).eval().to(device)
    names, masks = [], []
    for p in sorted(a.images.glob("real_*.png")):
        rgb = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        x = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255).to(device)
        with torch.no_grad():
            r = model([x])[0]
        keep = (r["labels"] == PERSON) & (r["scores"] > a.score)
        m = (r["masks"][keep, 0] > 0.5).any(0).cpu().numpy() if keep.any() else np.zeros(rgb.shape[:2], bool)
        masks.append(cv2.dilate(m.astype(np.uint8), np.ones((11, 11), np.uint8)).astype(bool))
        names.append(p.name)
    if not names:
        raise FileNotFoundError(f"no real_*.png in {a.images}")
    people = np.stack(masks)
    np.savez_compressed(a.out, names=np.array(names), masks=people)
    print(f"{len(names)} images -> {a.out}; {np.mean(people.any((1, 2))):.0%} contain a person, {people.mean():.1%} of pixels")


if __name__ == "__main__":
    main()
