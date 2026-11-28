"""People masks for the LiDAR score: torchvision Mask R-CNN (COCO) on every k-th frame of the capture video,
every person instance above a score threshold, dilated, saved at the depth resolution (256 x 192).

    uv run python people_masks.py <capture dir> <out.npz> [--every 2]

The npz holds `frames` (indices) and `masks` (N x 192 x 256 bool, True = person).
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
    ap.add_argument("capture", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--every", type=int, default=2)
    ap.add_argument("--score", type=float, default=0.5)
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"  # cuda: remote.py masks
    model = maskrcnn_resnet50_fpn_v2(weights=MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1).eval().to(device)
    cap = cv2.VideoCapture(str(a.capture / "rgb.mp4"))
    if not cap.isOpened():
        raise OSError(f"cannot open {a.capture / 'rgb.mp4'}")
    frames, masks, k = [], [], 0
    kernel = np.ones((5, 5), np.uint8)
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        if k % a.every == 0:
            rgb = cv2.cvtColor(cv2.resize(bgr, (960, 720)), cv2.COLOR_BGR2RGB)
            x = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255).to(device)
            with torch.no_grad():
                r = model([x])[0]
            keep = (r["labels"] == PERSON) & (r["scores"] > a.score)
            m = (r["masks"][keep, 0] > 0.5).any(0).cpu().numpy() if keep.any() else np.zeros((720, 960), bool)
            small = cv2.resize(m.astype(np.uint8), (256, 192), interpolation=cv2.INTER_NEAREST)
            masks.append(cv2.dilate(small, kernel).astype(bool))
            frames.append(k)
            if len(frames) % 50 == 0:
                print(f"{len(frames)} frames, last person fraction {masks[-1].mean():.3f}", flush=True)
        k += 1
    np.savez_compressed(a.out, frames=np.array(frames), masks=np.stack(masks))
    people = np.stack(masks)
    print(f"{len(frames)} frames -> {a.out}; {np.mean(people.any((1, 2))):.0%} of frames contain a person, "
          f"{people.mean():.1%} of pixels")


if __name__ == "__main__":
    main()
