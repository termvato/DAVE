"""E1: train the keypoint detector on data/kp/*.npz (from dev/gen_kp.py).

  python dev/train_kp.py --data data/kp --minutes 20 --out data/kpnet.safetensors --init data/segnet_v1.safetensors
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

from rcpolicy.kpnet import NC, KPNet, make_targets, split
from rcpolicy.robot import IMG_H, IMG_W, TABLE_Z


def wrist_K():
    import json, math  # noqa: E401
    # same as Robot.K_wrist (fovy from the asset); read once from a Robot when available
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import sim
        from rcpolicy.robot import Robot
        return Robot(str(sim.ASSETS)).K_wrist
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"need the engine assets for K: {exc}")


class DS(torch.utils.data.Dataset):
    def __init__(self, files, K):
        self.d = {k: [] for k in ("img", "inst", "cam_pos", "cam_R", "pid", "pos", "rot")}
        for f in files:
            z = np.load(f)
            for k in self.d:
                self.d[k].append(z[k])
        self.d = {k: np.concatenate(v) for k, v in self.d.items()}
        self.K = K

    def __len__(self):
        return len(self.d["img"])

    def __getitem__(self, i):
        d = self.d
        t = make_targets(d["inst"][i], self.K, d["cam_pos"][i].astype(np.float64), d["cam_R"][i].astype(np.float64),
                         d["pid"][i], d["pos"][i], d["rot"][i], TABLE_Z)
        t["img"] = d["img"][i]
        return {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in t.items()}


def augment(x):
    B = x.shape[0]
    dev = x.device
    b = torch.empty(B, 1, 1, 1, device=dev).uniform_(0.7, 1.3)
    c = torch.empty(B, 1, 1, 1, device=dev).uniform_(0.75, 1.25)
    g = torch.empty(B, 3, 1, 1, device=dev).uniform_(0.9, 1.1)
    m = x.mean((1, 2, 3), keepdim=True)
    x = ((x - m) * c + m) * b * g
    x = x + torch.randn_like(x) * torch.empty(B, 1, 1, 1, device=dev).uniform_(0, 0.03)
    return x.clamp(0, 1)


def focal(pred, gt):
    p = torch.sigmoid(pred).clamp(1e-4, 1 - 1e-4)
    pos = gt.ge(0.99).float()
    neg = 1 - pos
    pl = torch.log(p) * (1 - p) ** 2 * pos
    nl = torch.log(1 - p) * p ** 2 * (1 - gt) ** 4 * neg
    npos = pos.sum().clamp(min=1)
    return -(pl.sum() + nl.sum()) / npos


def losses(o, t):
    o = split(o.float())
    L = {"heat": focal(o["heat"], t["heat"])}
    mp, mb, mn = t["m_part"][:, None], t["m_bolt"][:, None], t["m_nut"][:, None]
    def ml1(a, b, m):  # noqa: E306
        return (F.smooth_l1_loss(a, b, reduction="none", beta=0.02) * m).sum() / (m.sum() * a.shape[1]).clamp(min=1)
    L["ctr"] = ml1(o["ctr"], t["vec"][:, 0:2], mp)
    L["head"] = ml1(o["head"], t["vec"][:, 2:4], mb)
    L["tip"] = ml1(o["tip"], t["vec"][:, 4:6], mb)
    L["z"] = ml1(o["z"], t["z"], mp)
    L["yaw"] = ml1(o["yaw6"], t["yaw"], mn)
    L["pose"] = F.cross_entropy(o["pose"], t["pose"], ignore_index=-1)
    tot = L["heat"] + 5 * (L["ctr"] + L["head"] + L["tip"]) + 5 * L["z"] + L["yaw"] + 0.5 * L["pose"]
    return tot, L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/kp")
    ap.add_argument("--minutes", type=float, default=20)
    ap.add_argument("--out", default="data/kpnet.safetensors")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--init", default="")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--lr", type=float, default=6e-4)
    a = ap.parse_args()
    K = wrist_K()
    files = sorted(glob.glob(f"{a.data}/*.npz"))
    ds = DS(files, K)
    print("train images", len(ds), flush=True)
    dl = torch.utils.data.DataLoader(ds, batch_size=a.bs, shuffle=True, num_workers=a.workers, drop_last=True,
                                     persistent_workers=True, pin_memory=True)
    net = KPNet(pretrained=not a.init).cuda()
    if a.init:
        from safetensors.torch import load_file
        sd = {k: v for k, v in load_file(a.init).items() if not k.startswith(("u0.", "head."))}
        missing, unexpected = net.load_state_dict(sd, strict=False)
        print("init from", a.init, "missing", len(missing), "unexpected", len(unexpected), flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    t0 = time.time()
    total = a.minutes * 60
    it = 0
    done = False
    while not done:
        for b in dl:
            frac = (time.time() - t0) / total
            if frac >= 1:
                done = True
                break
            for gp in opt.param_groups:
                gp["lr"] = a.lr * min(1.0, it / 300) * (0.5 * (1 + np.cos(np.pi * frac))) + 1e-5
            b = {k: v.cuda(non_blocking=True) for k, v in b.items()}
            x = augment(b["img"].permute(0, 3, 1, 2).float() / 255)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = net(x)
            loss, L = losses(o, b)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            it += 1
            if it % 100 == 0:
                print(f"it {it} t {time.time() - t0:.0f}s loss {loss.item():.3f} " +
                      " ".join(f"{k} {v.item():.3f}" for k, v in L.items()), flush=True)
    save_file({k: v.contiguous() for k, v in net.state_dict().items()}, a.out)
    print("saved", a.out, "iters", it, flush=True)


if __name__ == "__main__":
    main()
