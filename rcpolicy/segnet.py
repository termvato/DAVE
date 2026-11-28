"""Small U-Net on a ResNet-18 encoder for wrist-view semantic segmentation (11 classes)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

CLASSES = ["bg", "fixture", "robot", "bolt_m16x50", "bolt_m24x70", "bolt_m30x100", "nut_m24", "nut_m30", "nut_m36",
           "washer_m33", "clutter"]
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class Up(nn.Module):
    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(cin + cskip, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], 1))


class SegNet(nn.Module):
    def __init__(self, n_classes: int = len(CLASSES), pretrained: bool = False):
        super().__init__()
        w = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        r = torchvision.models.resnet18(weights=w)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)  # /2, 64
        self.pool = r.maxpool
        self.l1, self.l2, self.l3, self.l4 = r.layer1, r.layer2, r.layer3, r.layer4  # /4 64, /8 128, /16 256, /32 512
        self.u4 = Up(512, 256, 256)
        self.u3 = Up(256, 128, 128)
        self.u2 = Up(128, 64, 64)
        self.u1 = Up(64, 64, 48)
        self.u0 = Up(48, 3, 32)
        self.head = nn.Conv2d(32, n_classes, 1)

    def forward(self, x):  # x: (B,3,H,W) float in [0,1]
        xn = (x - MEAN.to(x.device, x.dtype)) / STD.to(x.device, x.dtype)
        s0 = self.stem(xn)
        s1 = self.l1(self.pool(s0))
        s2 = self.l2(s1)
        s3 = self.l3(s2)
        s4 = self.l4(s3)
        y = self.u4(s4, s3)
        y = self.u3(y, s2)
        y = self.u2(y, s1)
        y = self.u1(y, s0)
        y = self.u0(y, x)
        return self.head(y)


class Segmenter:
    """Inference wrapper: numpy RGB uint8 (H,W,3) -> class map (H,W) uint8 and per-class probabilities."""

    def __init__(self, weights_path: str, device: str | None = None):
        from safetensors.torch import load_file
        import os
        self.device = device or os.environ.get("RCP_SEG_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
        if self.device == "cpu":
            torch.set_num_threads(int(os.environ.get("RCP_TORCH_THREADS", "4")))
        self.net = SegNet().to(self.device).eval()
        self.net.load_state_dict(load_file(weights_path))
        if self.device == "cuda":
            self.net = self.net.half()

    @torch.no_grad()
    def __call__(self, img, return_prob: bool = False):
        x = torch.from_numpy(img).to(self.device).permute(2, 0, 1)[None].float() / 255.0
        if self.device == "cuda":
            x = x.half()
        logits = self.net(x).float()
        lab = logits.argmax(1)[0].to(torch.uint8).cpu().numpy()
        if return_prob:
            return lab, torch.softmax(logits, 1)[0].cpu().numpy()
        return lab


class DualSegmenter:
    """Two segmenters: `plain` (v1, best on the nominal cyan fixture / grey parts) and `robust` (v3, trained on
    colour-randomised views). The perceiver picks one per episode from the first survey image (colour gate);
    RCP_SEGMODE=plain|robust forces one."""

    def __init__(self, plain: Segmenter, robust: Segmenter):
        import os
        self.plain, self.robust = plain, robust
        self.device = plain.device
        self.mode = os.environ.get("RCP_SEGMODE", "auto")
        self.active = "robust" if self.mode == "robust" else "plain"

    def __call__(self, img, return_prob: bool = False):
        net = self.robust if self.active == "robust" else self.plain
        return net(img, return_prob=return_prob)
