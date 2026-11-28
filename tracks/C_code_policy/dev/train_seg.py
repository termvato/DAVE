"""Train the wrist-view segmenter on data/seg/*.npz.

  python dev/train_seg.py --minutes 20 --out data/segnet.safetensors
"""
from __future__ import annotations

import argparse
import glob
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from rcpolicy.segnet import CLASSES, SegNet


def load(files):
    imgs, labs = [], []
    for f in files:
        d = np.load(f)
        imgs.append(d["img"])
        labs.append(d["lab"])
    return np.concatenate(imgs), np.concatenate(labs)


def augment(x: torch.Tensor) -> torch.Tensor:
    """Photometric jitter on (B,3,H,W) in [0,1]: brightness, contrast, colour gains, noise, blur-ish."""
    B = x.shape[0]
    dev = x.device
    b = torch.empty(B, 1, 1, 1, device=dev).uniform_(0.75, 1.25)
    c = torch.empty(B, 1, 1, 1, device=dev).uniform_(0.8, 1.2)
    g = torch.empty(B, 3, 1, 1, device=dev).uniform_(0.92, 1.08)
    m = x.mean((1, 2, 3), keepdim=True)
    x = ((x - m) * c + m) * b * g
    x = x + torch.randn_like(x) * torch.empty(B, 1, 1, 1, device=dev).uniform_(0, 0.03)
    return x.clamp(0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/seg")
    ap.add_argument("--minutes", type=float, default=20)
    ap.add_argument("--out", default="data/segnet.safetensors")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--init", default="")
    a = ap.parse_args()
    files = sorted(glob.glob(f"{a.data}/*.npz"))
    val_files, tr_files = files[:1], files[1:]
    X, Y = load(tr_files)
    Xv, Yv = load(val_files)
    print("train", X.shape, "val", Xv.shape, flush=True)
    counts = np.bincount(Y[::4, ::4, ::4].ravel(), minlength=len(CLASSES)).astype(float) + 1
    w = (counts.sum() / counts) ** 0.5
    w = torch.tensor(w / w.mean(), dtype=torch.float32).cuda()
    print("class weights", w.cpu().numpy().round(2), flush=True)
    net = SegNet(pretrained=not a.init).cuda()
    if a.init:
        from safetensors.torch import load_file
        net.load_state_dict(load_file(a.init))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    scaler = torch.amp.GradScaler()
    t0 = time.time()
    it = 0
    total = a.minutes * 60
    n = len(X)
    while time.time() - t0 < total:
        frac = (time.time() - t0) / total
        for gp in opt.param_groups:
            gp["lr"] = 1e-3 * (0.5 * (1 + np.cos(np.pi * frac))) + 2e-5
        idx = np.random.randint(0, n, a.bs)
        x = torch.from_numpy(X[idx]).cuda().permute(0, 3, 1, 2).float() / 255
        y = torch.from_numpy(Y[idx]).cuda().long()
        if np.random.rand() < 0.5:  # horizontal flip
            x, y = x.flip(-1), y.flip(-1)
        x = augment(x)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = net(x)
        loss = F.cross_entropy(logits.float(), y, weight=w)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        it += 1
        if it % 200 == 0:
            print(f"it {it} t {time.time()-t0:.0f}s loss {loss.item():.4f}", flush=True)
    net.eval()
    # validation: per-class IoU
    inter = np.zeros(len(CLASSES))
    union = np.zeros(len(CLASSES))
    with torch.no_grad():
        for i in range(0, len(Xv), 8):
            x = torch.from_numpy(Xv[i:i + 8]).cuda().permute(0, 3, 1, 2).float() / 255
            p = net(x).argmax(1).cpu().numpy()
            y = Yv[i:i + 8]
            for c in range(len(CLASSES)):
                inter[c] += ((p == c) & (y == c)).sum()
                union[c] += ((p == c) | (y == c)).sum()
    for c, name in enumerate(CLASSES):
        print(f"IoU {name:14s} {inter[c] / max(union[c], 1):.3f}  (px {union[c]:.0f})")
    save_file({k: v.contiguous() for k, v in net.state_dict().items()}, a.out)
    print("saved", a.out, "iters", it)


if __name__ == "__main__":
    main()
