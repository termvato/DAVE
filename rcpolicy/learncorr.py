from __future__ import annotations
import math
import os
import numpy as np
CLS = ['bolt_m16x50', 'bolt_m24x70', 'bolt_m30x100', 'nut_m24', 'nut_m30', 'nut_m36', 'washer_m33', 'bore_m16', 'bore_m24', 'bore_m30', 'hex_m24', 'hex_m30', 'hex_m36']
SIZE = 128
F_PIX = 305.0
XY_SCALE = 16.0

def yaw_period(ci: int, pose: int) -> int:
    if ci < 3:
        return 1 if pose == 0 else 0
    if ci < 6:
        return 6 if pose == 0 else 0
    return 0 if ci == 6 else 1

def build(width: int=48):
    import torch
    import torch.nn as nn

    class Block(nn.Module):

        def __init__(self, cin, cout, stride):
            super().__init__()
            self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
            self.b1 = nn.BatchNorm2d(cout)
            self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
            self.b2 = nn.BatchNorm2d(cout)
            self.sk = None if stride == 1 and cin == cout else nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

        def forward(self, x):
            y = torch.relu(self.b1(self.c1(x)))
            y = self.b2(self.c2(y))
            return torch.relu(y + (x if self.sk is None else self.sk(x)))

    class Net(nn.Module):

        def __init__(self):
            super().__init__()
            w = width
            self.stem = nn.Sequential(nn.Conv2d(9, w, 3, 1, 1, bias=False), nn.BatchNorm2d(w), nn.ReLU())
            self.emb = nn.Embedding(len(CLS), w)
            chans = [w, w, 2 * w, 3 * w, 4 * w]
            layers = []
            for i in range(4):
                layers += [Block(chans[i], chans[i + 1], 2), Block(chans[i + 1], chans[i + 1], 1)]
            self.body = nn.Sequential(*layers)
            self.red = nn.Sequential(nn.Conv2d(4 * w, 32, 1), nn.ReLU())
            self.emb2 = nn.Embedding(len(CLS), 32)
            self.head = nn.Sequential(nn.Linear(32 * 64 + 32, 384), nn.ReLU(), nn.Linear(384, 8))

        def forward(self, x, ci):
            y = self.stem(x) + self.emb(ci)[:, :, None, None]
            y = self.red(self.body(y)).flatten(1)
            return self.head(torch.cat([y, self.emb2(ci)], 1))
    return Net()

def aux_channels(u0, v0, cam_h, grav, K=None):
    fx, cx, cy = (F_PIX, 320.0, 180.0) if K is None else (float(K[0][0]), float(K[0][2]), float(K[1][2]))
    xs = (u0 + np.arange(SIZE, dtype=np.float32) - cx) / fx
    ys = (v0 + np.arange(SIZE, dtype=np.float32) - cy) / fx
    out = np.empty((6, SIZE, SIZE), np.float32)
    out[0] = xs[None, :]
    out[1] = ys[:, None]
    out[2] = cam_h
    out[3], out[4], out[5] = (grav[0], grav[1], grav[2])
    return out

class Corrector:

    def __init__(self, path: str):
        import torch
        from safetensors.torch import load_file
        self.torch = torch
        sd = load_file(path)
        self.net = build(int(sd['stem.0.weight'].shape[0]))
        self.net.load_state_dict(sd)
        self.net.eval()

    def predict(self, img, K, cp, cR, items, table_z: float):
        from .robot import project
        torch = self.torch
        grav = cR.T @ np.array([0, 0, -1.0])
        H, W = img.shape[:2]
        pad = np.zeros((H + 2 * SIZE, W + 2 * SIZE, 3), np.uint8)
        pad[SIZE:SIZE + H, SIZE:SIZE + W] = img
        xs, cis, org, idx = ([], [], [], [])
        for k, (cls, pos) in enumerate(items):
            if cls not in CLS:
                continue
            uv = project(K, cp, cR, np.asarray(pos, float)[None])[0]
            if not (np.all(np.isfinite(uv)) and 0 <= uv[0] < W and (0 <= uv[1] < H)):
                continue
            u0, v0 = (int(round(uv[0])) - SIZE // 2, int(round(uv[1])) - SIZE // 2)
            crop = pad[v0 + SIZE:v0 + 2 * SIZE, u0 + SIZE:u0 + 2 * SIZE].astype(np.float32).transpose(2, 0, 1) / 255.0
            xs.append(np.concatenate([crop, aux_channels(u0, v0, float(cp[2] - table_z), grav, K)], 0))
            cis.append(CLS.index(cls))
            org.append((u0, v0))
            idx.append(k)
        out = [None] * len(items)
        if not xs:
            return out
        with torch.no_grad():
            y = self.net(torch.from_numpy(np.stack(xs)), torch.tensor(cis)).numpy()
        for k, (u0, v0), r in zip(idx, org, y):
            pl = r[3:6] - r[3:6].max()
            pp = np.exp(pl) / np.exp(pl).sum()
            n = float(np.hypot(r[6], r[7]))
            out[k] = dict(uv=np.array([u0 + SIZE / 2 + r[0] * XY_SCALE, v0 + SIZE / 2 + r[1] * XY_SCALE]), sigma_px=float(math.exp(min(float(r[2]), 5.0)) * XY_SCALE), pose=int(pp.argmax()), pose_p=float(pp.max()), yaw_cs=(float(r[6]) / max(n, 1e-06), float(r[7]) / max(n, 1e-06)), yaw_n=n)
        return out
_CORR: dict = {}

def get(path: str | None=None):
    path = path or os.environ.get('RCP_LEARNCORR_W') or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'learncorr_v1.safetensors')
    if path not in _CORR:
        _CORR[path] = Corrector(path) if os.path.exists(path) else None
    return _CORR[path]

def _wrap(a: float, period: float) -> float:
    return (a + period / 2) % period - period / 2

def _sigma_mm(r, pos, K, cp, cR) -> float:
    depth = float(-((np.asarray(pos, float) - cp) @ cR)[2])
    return r['sigma_px'] * depth / float(K[0][0]) * 1000.0

def correct_part(corr, img, K, cp, cR, st, table_z: float, far: bool=False):
    from .robot import backproject_plane
    if st.part_id not in CLS[:7]:
        return None
    pose = st.extra.get('pose')
    if pose == 'leaning' or st.extra.get('lean_fit') is not None:
        return None
    ci = CLS.index(st.part_id)
    exp = 1 if pose == 'standing' or st.extra.get('on_edge') else 0
    pos0 = np.asarray(st.pos, float)
    pos = pos0.copy()
    r = None
    for _it in range(2):
        r = corr.predict(img, K, cp, cR, [(st.part_id, pos)], table_z)[0]
        if r is None:
            return None
        new = backproject_plane(K, cp, cR, r['uv'][None], pos[2])[0]
        step = float(np.linalg.norm(new[:2] - pos[:2]))
        pos = np.array([new[0], new[1], pos[2]])
        if step < 0.002:
            break
    sig = _sigma_mm(r, pos, K, cp, cR)
    shift = float(np.linalg.norm(pos[:2] - pos0[:2])) * 1000
    sig_max = float(os.environ.get('RCP_LC_SIG_FAR' if far else 'RCP_LC_SIG', '0.6' if far else '0.5'))
    clamp = float(os.environ.get('RCP_LC_CLAMP_FAR' if far else 'RCP_LC_CLAMP', '25' if far else '5'))
    info = dict(sigma_mm=round(sig, 3), shift_mm=round(shift, 2), pose=r['pose'], pose_p=round(r['pose_p'], 3), exp=exp, ok=bool(r['pose'] == exp and r['pose_p'] >= 0.9 and (sig <= sig_max) and (shift <= clamp)), dyaw_deg=None)
    if not info['ok']:
        return info
    per = yaw_period(ci, exp)
    yaw_ok = per == 0
    if per and r['yaw_n'] > 0.5:
        az = math.atan2(cR[1, 0], cR[0, 0])
        psi = math.atan2(r['yaw_cs'][1], r['yaw_cs'][0]) / per + az
        psi0 = math.atan2(st.rot[1][0], st.rot[0][0])
        d = _wrap(psi - psi0, 2 * math.pi / per)
        info['dyaw_deg'] = round(math.degrees(d), 2)
        if ci < 3 and os.environ.get('RCP_LC_BOLTYAW', '0') != '1':
            yaw_ok = abs(d) <= math.radians(float(os.environ.get('RCP_LC_BOLTYAW_AGREE', '3')))
        elif abs(d) <= math.radians(float(os.environ.get('RCP_LC_YAWCLAMP', '12')) / (1 if per == 1 else 2)):
            c, s = (math.cos(d), math.sin(d))
            st.rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]) @ np.asarray(st.rot, float)
            yaw_ok = True
    st.pos = pos
    st.extra['lc'] = info['sigma_mm']
    info['yaw_ok'] = yaw_ok
    return info

def correct_fixture(corr, img, K, cp, cR, fixture, table_z: float, far: bool=False):
    from . import geometry as G
    from .robot import backproject_plane
    fx0 = tuple((float(v) for v in fixture))
    fx = fx0
    sig_max = float(os.environ.get('RCP_LC_FSIG', '0.6'))
    info = dict(n=0, ok=False)
    for _it in range(2):
        seats = G.seats(fx)
        items = [(sid, np.array([seats[sid].xy[0], seats[sid].xy[1], seats[sid].top_z])) for sid in CLS[7:]]
        rs = corr.predict(img, K, cp, cR, items, table_z)
        loc, wor, sg = ([], [], [])
        for (sid, pos), r in zip(items, rs):
            if r is None:
                continue
            s_mm = _sigma_mm(r, pos, K, cp, cR)
            if s_mm > sig_max:
                continue
            wor.append(backproject_plane(K, cp, cR, r['uv'][None], pos[2])[0][:2])
            loc.append(G.to_local(fx, pos[:2]))
            sg.append(s_mm)
        if len(loc) < 2:
            return (fixture, dict(n=len(loc), ok=False))
        loc, wor = (np.array(loc), np.array(wor))
        yaw = fx[2]
        if len(loc) >= 4:
            a, b = (loc - loc.mean(0), wor - wor.mean(0))
            yaw = math.atan2(float((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum()), float((a * b).sum()))
        c, s = (math.cos(yaw), math.sin(yaw))
        Rm = np.array([[c, -s], [s, c]])
        t = (wor - loc @ Rm.T).mean(0)
        res = wor - (loc @ Rm.T + t)
        fx = (float(t[0]), float(t[1]), float(yaw))
        info = dict(n=len(loc), rms_mm=round(float(np.sqrt((res ** 2).sum(1).mean())) * 1000, 3), sigma_mm=round(float(np.median(sg)), 3))
    shift = math.hypot(fx[0] - fx0[0], fx[1] - fx0[1]) * 1000
    dyaw = abs(math.degrees(_wrap(fx[2] - fx0[2], 2 * math.pi)))
    info.update(shift_mm=round(shift, 2), dyaw_deg=round(dyaw, 3))
    info['ok'] = bool(info['rms_mm'] <= float(os.environ.get('RCP_LC_FRMS', '0.5')) and shift <= (12.0 if far else 5.0) and (dyaw <= 1.5))
    info['strong'] = bool(info['ok'] and info['n'] >= 5 and (info['rms_mm'] <= float(os.environ.get('RCP_LC_FRMS_SKIP', '0.35'))))
    return (fx if info['ok'] else fixture, info)
