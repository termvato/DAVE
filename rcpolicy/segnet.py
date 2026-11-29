from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
_a = ['bg', 'fixture', 'robot', 'bolt_m16x50', 'bolt_m24x70', 'bolt_m30x100', 'nut_m24', 'nut_m30', 'nut_m36', 'washer_m33', 'clutter']
_b = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_c = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

class _e(nn.Module):

    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(cin + cskip, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True), nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
        return self.conv(torch.cat([x, skip], 1))

class _d(nn.Module):

    def __init__(self, n_classes: int=len(_a), pretrained: bool=False):
        super().__init__()
        w = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        r = torchvision.models.resnet18(weights=w)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)
        self.pool = r.maxpool
        self.l1, self.l2, self.l3, self.l4 = (r.layer1, r.layer2, r.layer3, r.layer4)
        self.u4 = _e(512, 256, 256)
        self.u3 = _e(256, 128, 128)
        self.u2 = _e(128, 64, 64)
        self.u1 = _e(64, 64, 48)
        self.u0 = _e(48, 3, 32)
        self.head = nn.Conv2d(32, n_classes, 1)

    def forward(self, x):
        _k = (x - _b.to(x.device, x.dtype)) / _c.to(x.device, x.dtype)
        _f = self.stem(_k)
        _g = self.l1(self.pool(_f))
        _h = self.l2(_g)
        _i = self.l3(_h)
        _j = self.l4(_i)
        y = self.u4(_j, _i)
        y = self.u3(y, _h)
        y = self.u2(y, _g)
        y = self.u1(y, _f)
        y = self.u0(y, x)
        return self.head(y)

class Segmenter:

    def __init__(self, weights_path: str, device: str | None=None):
        from safetensors.torch import load_file
        import os
        self.device = device or os.environ.get('RCP_SEG_DEVICE') or ('cuda' if torch.cuda.is_available() else 'cpu')
        if self.device == 'cpu':
            torch.set_num_threads(int(os.environ.get('RCP_TORCH_THREADS', '4')))
        self.net = _d().to(self.device).eval()
        self.net.load_state_dict(load_file(weights_path))
        if self.device == 'cuda':
            self.net = self.net.half()

    @torch.no_grad()
    def __call__(self, img, return_prob: bool=False):
        x = torch.from_numpy(img).to(self.device).permute(2, 0, 1)[None].float() / 255.0
        if self.device == 'cuda':
            x = x.half()
        _m = self.net(x).float()
        _l = _m.argmax(1)[0].to(torch.uint8).cpu().numpy()
        if return_prob:
            return (_l, torch.softmax(_m, 1)[0].cpu().numpy())
        return _l

class DualSegmenter:

    def __init__(self, plain: Segmenter, robust: Segmenter):
        import os
        self.plain, self.robust = (plain, robust)
        self.device = plain.device
        self.mode = os.environ.get('RCP_SEGMODE', 'auto')
        self.active = 'robust' if self.mode == 'robust' else 'plain'

    def __call__(self, img, return_prob: bool=False):
        net = self.robust if self.active == 'robust' else self.plain
        return net(img, return_prob=return_prob)
