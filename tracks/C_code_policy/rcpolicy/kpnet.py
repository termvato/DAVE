"""E1: CenterNet-style part detector with keypoints on the segmenter's ResNet-18 U-Net (stride-2 output).

Outputs (stride 2, 180x320 for a 640x360 image):
  heat[NC]   centre heatmap per kit part id (sigmoid)
  ctr[2]     dense vector pixel -> part centre (px / 50)
  head[2]    dense vector pixel -> bolt head centre (px / 50)
  tip[2]     dense vector pixel -> bolt tip (px / 50)
  z[1]       centre height above the table (m x 10)
  yaw6[2]    nut flat-normal image angle as (cos 6a, sin 6a)
  pose[3]    0 lying/flat, 1 standing (bolt on head) / nut on edge, 2 leaning
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .geometry import KIT
from .segnet import SegNet

KIT_IDS = list(KIT)  # class index = position in geometry.KIT (13 ids: 7 targets + small clutter sizes)
NC = len(KIT_IDS)
NOUT = NC + 2 + 2 + 2 + 1 + 2 + 3
VEC = 50.0


class KPNet(SegNet):
    def __init__(self, pretrained: bool = False):
        super().__init__(pretrained=pretrained)
        del self.u0, self.head
        self.kp = nn.Sequential(nn.Conv2d(48, 64, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(64, NOUT, 1))
        with torch.no_grad():
            self.kp[2].bias[:NC].fill_(-4.0)

    def forward(self, x):
        from .segnet import MEAN, STD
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
        return self.kp(y)


def split(out):
    i = 0
    d = {}
    for k, n in (("heat", NC), ("ctr", 2), ("head", 2), ("tip", 2), ("z", 1), ("yaw6", 2), ("pose", 3)):
        d[k] = out[:, i:i + n]
        i += n
    return d


class KPDetector:
    """numpy RGB (360,640,3) -> list of detections in full-res pixels."""

    def __init__(self, weights_path: str, device: str | None = None, thr: float = 0.3):
        from safetensors.torch import load_file
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net = KPNet().to(self.device).eval()
        self.net.load_state_dict(load_file(weights_path))
        if self.device == "cuda":
            self.net = self.net.half()
        self.thr = thr

    @torch.no_grad()
    def __call__(self, img):
        x = torch.from_numpy(np.ascontiguousarray(img)).to(self.device).permute(2, 0, 1)[None].float() / 255.0
        if self.device == "cuda":
            x = x.half()
        o = split(self.net(x).float())
        return decode(o, self.thr)


def decode(o, thr=0.3, win=2):
    heat = torch.sigmoid(o["heat"][0])  # NC,h,w
    hm = heat.max(0).values
    peak = (hm == F.max_pool2d(hm[None, None], 7, 1, 3)[0, 0]) & (hm > thr)
    ys, xs = torch.nonzero(peak, as_tuple=True)
    H, W = hm.shape
    dets = []
    for y, x in zip(ys.tolist(), xs.tolist()):
        y0, y1, x0, x1 = max(0, y - win), min(H, y + win + 1), max(0, x - win), min(W, x + win + 1)
        gy, gx = torch.meshgrid(torch.arange(y0, y1, device=hm.device), torch.arange(x0, x1, device=hm.device),
                                indexing="ij")
        px = torch.stack([gx, gy], 0).float() * 2 + 0.5  # full-res pixel centres of the stride-2 cells

        def vote(key):
            v = o[key][0][:, y0:y1, x0:x1] * VEC
            return ((px + v).reshape(2, -1).mean(1)).cpu().numpy()

        probs = heat[:, y, x].cpu().numpy()
        c = int(probs.argmax())
        ys6 = o["yaw6"][0][:, y0:y1, x0:x1].reshape(2, -1).mean(1).cpu().numpy()
        dets.append(dict(cls=KIT_IDS[c], score=float(probs[c]), probs=probs, ctr=vote("ctr"), head=vote("head"),
                         tip=vote("tip"), z=float(o["z"][0][0, y0:y1, x0:x1].mean()) / 10.0,
                         yaw_img=float(math.atan2(ys6[1], ys6[0]) / 6.0),
                         pose=int(o["pose"][0][:, y0:y1, x0:x1].reshape(3, -1).mean(1).argmax())))
    return dets


# ---------------------------------------------------------------- targets


def project(K, cp, cR, P):
    pc = (P - cp) @ cR  # camera frame: x right, y up, looks along -z
    z = -pc[:, 2]
    return np.stack([K[0, 0] * pc[:, 0] / z + K[0, 2], -K[1, 1] * pc[:, 1] / z + K[1, 2]], 1), z


def part_labels(pid_idx, pos, R):
    """Per part: (centre3, head3, tip3, pose class, nut flat normal 3D or None)."""
    pidn = KIT_IDS[pid_idx]
    k = KIT[pidn]
    ax = R[:, 0]
    if k["shape"] == "bolt":
        head = pos + ax * 0.5 * k["L"]
        tip = pos - ax * 0.5 * (k["L"] + k["hh"])
        pose = 1 if ax[2] < -0.9 else (0 if abs(ax[2]) < 0.35 else 2)
        return pos, head, tip, pose, None
    if k["shape"] == "nut":
        pose = 1 if abs(R[2, 2]) < 0.5 else 0
        return pos, pos, pos, pose, (ax if pose == 0 else None)
    return pos, pos, pos, 0, None


def make_targets(inst, K, cp, cR, pid, pos, rot, table_z, stride=2, min_px=20):
    """Dense targets at stride 2 from one labelled image."""
    H, W = inst.shape[0] // stride, inst.shape[1] // stride
    heat = np.zeros((NC, H, W), np.float32)
    vec = np.zeros((6, H, W), np.float32)
    z = np.zeros((1, H, W), np.float32)
    yaw = np.zeros((2, H, W), np.float32)
    pose = np.full((H, W), -1, np.int64)
    m_part = np.zeros((H, W), np.float32)
    m_bolt = np.zeros((H, W), np.float32)
    m_nut = np.zeros((H, W), np.float32)
    ins = inst[stride // 2::stride, stride // 2::stride]
    gy, gx = np.mgrid[0:H, 0:W]
    pxf = np.stack([gx * stride + 0.5, gy * stride + 0.5], 0)
    full_counts = np.bincount(inst.ravel(), minlength=3 + len(pid))
    for k in range(len(pid)):
        if pid[k] < 0 or pid[k] >= NC:
            continue
        if full_counts[3 + k] < min_px:
            continue
        m = ins == 3 + k
        c3, h3, t3, pc, fn = part_labels(int(pid[k]), pos[k].astype(np.float64), rot[k].astype(np.float64))
        uv, zc = project(K, cp, cR, np.stack([c3, h3, t3]))
        if zc.min() <= 0.02:
            continue
        cu, cv = int(uv[0, 0] / stride), int(uv[0, 1] / stride)
        if not (0 <= cu < W and 0 <= cv < H):
            continue
        kk = KIT[KIT_IDS[pid[k]]]
        rad3 = 0.5 * (kk["L"] + kk["hh"]) if kk["shape"] == "bolt" else (kk["af"] / 1.7 if kk["shape"] == "nut" else kk["od"] / 2)
        rad_px = K[0, 0] * rad3 / zc[0] / stride
        sig = float(np.clip(0.25 * rad_px, 1.0, 6.0))
        r = int(3 * sig) + 1
        x0, x1, y0, y1 = int(max(0, cu - r)), int(min(W, cu + r + 1)), int(max(0, cv - r)), int(min(H, cv + r + 1))
        if x0 < x1 and y0 < y1:
            g = np.exp(-((gx[y0:y1, x0:x1] - cu) ** 2 + (gy[y0:y1, x0:x1] - cv) ** 2) / (2 * sig * sig))
            heat[pid[k], y0:y1, x0:x1] = np.maximum(heat[pid[k], y0:y1, x0:x1], g)
        if not m.any():
            continue
        for j in range(3):
            vec[2 * j:2 * j + 2, m] = (uv[j][:, None] - pxf[:, m]) / VEC
        z[0, m] = (c3[2] - table_z) * 10.0
        pose[m] = pc
        m_part[m] = 1
        if kk["shape"] == "bolt":
            m_bolt[m] = 1
        if fn is not None:
            u2, _ = project(K, cp, cR, np.stack([c3, c3 + 0.02 * fn]))
            d = u2[1] - u2[0]
            a = math.atan2(d[1], d[0])
            yaw[:, m] = np.array([math.cos(6 * a), math.sin(6 * a)])[:, None]
            m_nut[m] = 1
    return dict(heat=heat, vec=vec, z=z, yaw=yaw, pose=pose, m_part=m_part, m_bolt=m_bolt, m_nut=m_nut)
