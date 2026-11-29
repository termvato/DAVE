from __future__ import annotations
import math
import os
import numpy as np
_a = ['bolt_m16x50', 'bolt_m24x70', 'bolt_m30x100', 'nut_m24', 'nut_m30', 'nut_m36', 'washer_m33', 'bore_m16', 'bore_m24', 'bore_m30', 'hex_m24', 'hex_m30', 'hex_m36']
_d = 128
_c = 305.0
_e = 16.0

def _j(ci: int, pose: int) -> int:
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
            self.emb = nn.Embedding(len(_a), w)
            _fb = [w, w, 2 * w, 3 * w, 4 * w]
            _gb = []
            for i in range(4):
                _gb += [Block(_fb[i], _fb[i + 1], 2), Block(_fb[i + 1], _fb[i + 1], 1)]
            self.body = nn.Sequential(*_gb)
            self.red = nn.Sequential(nn.Conv2d(4 * w, 32, 1), nn.ReLU())
            self.emb2 = nn.Embedding(len(_a), 32)
            self.head = nn.Sequential(nn.Linear(32 * 64 + 32, 384), nn.ReLU(), nn.Linear(384, 8))

        def forward(self, x, ci):
            y = self.stem(x) + self.emb(ci)[:, :, None, None]
            y = self.red(self.body(y)).flatten(1)
            return self.head(torch.cat([y, self.emb2(ci)], 1))
    return Net()

def _i(u0, v0, cam_h, grav, K=None):
    _k, cx, cy = (_c, 320.0, 180.0) if K is None else (float(K[0][0]), float(K[0][2]), float(K[1][2]))
    _l = (u0 + np.arange(_d, dtype=np.float32) - cx) / _k
    _m = (v0 + np.arange(_d, dtype=np.float32) - cy) / _k
    out = np.empty((6, _d, _d), np.float32)
    out[0] = _l[None, :]
    out[1] = _m[:, None]
    out[2] = cam_h
    out[3], out[4], out[5] = (grav[0], grav[1], grav[2])
    return out

class _b:

    def __init__(self, path: str):
        import torch
        from safetensors.torch import load_file
        self.torch = torch
        _7 = load_file(path)
        self.net = build(int(_7['stem.0.weight'].shape[0]))
        self.net.load_state_dict(_7)
        self.net.eval()

    def predict(self, img, K, cp, cR, items, table_z: float):
        from .robot import project
        torch = self.torch
        _ab = cR.T @ np.array([0, 0, -1.0])
        H, W = img.shape[:2]
        pad = np.zeros((H + 2 * _d, W + 2 * _d, 3), np.uint8)
        pad[_d:_d + H, _d:_d + W] = img
        _eb, _8, _bb, idx = ([], [], [], [])
        for k, (cls, pos) in enumerate(items):
            if cls not in _a:
                continue
            uv = project(K, cp, cR, np.asarray(pos, float)[None])[0]
            if not (np.all(np.isfinite(uv)) and 0 <= uv[0] < W and (0 <= uv[1] < H)):
                continue
            u0, v0 = (int(round(uv[0])) - _d // 2, int(round(uv[1])) - _d // 2)
            _9 = pad[v0 + _d:v0 + 2 * _d, u0 + _d:u0 + 2 * _d].astype(np.float32).transpose(2, 0, 1) / 255.0
            _eb.append(np.concatenate([_9, _i(u0, v0, float(cp[2] - table_z), _ab, K)], 0))
            _8.append(_a.index(cls))
            _bb.append((u0, v0))
            idx.append(k)
        out = [None] * len(items)
        if not _eb:
            return out
        with torch.no_grad():
            y = self.net(torch.from_numpy(np.stack(_eb)), torch.tensor(_8)).numpy()
        for k, (u0, v0), r in zip(idx, _bb, y):
            _cb = r[3:6] - r[3:6].max()
            _db = np.exp(_cb) / np.exp(_cb).sum()
            n = float(np.hypot(r[6], r[7]))
            out[k] = dict(uv=np.array([u0 + _d / 2 + r[0] * _e, v0 + _d / 2 + r[1] * _e]), sigma_px=float(math.exp(min(float(r[2]), 5.0)) * _e), pose=int(_db.argmax()), pose_p=float(_db.max()), yaw_cs=(float(r[6]) / max(n, 1e-06), float(r[7]) / max(n, 1e-06)), yaw_n=n)
        return out
_f: dict = {}

def get(path: str | None=None):
    path = path or os.environ.get('RCP_LEARNCORR_W') or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'learncorr_v1.safetensors')
    if path not in _f:
        _f[path] = _b(path) if os.path.exists(path) else None
    return _f[path]

def _h(a: float, period: float) -> float:
    return (a + period / 2) % period - period / 2

def _g(r, pos, K, cp, cR) -> float:
    depth = float(-((np.asarray(pos, float) - cp) @ cR)[2])
    return r['sigma_px'] * depth / float(K[0][0]) * 1000.0

def correct_part(corr, img, K, cp, cR, st, table_z: float, far: bool=False):
    from .robot import backproject_plane
    if st.part_id not in _a[:7]:
        return None
    pose = st.extra.get('pose')
    if pose == 'leaning' or st.extra.get('lean_fit') is not None:
        return None
    _p = _a.index(st.part_id)
    exp = 1 if pose == 'standing' or st.extra.get('on_edge') else 0
    _q = np.asarray(st.pos, float)
    pos = _q.copy()
    r = None
    for _n in range(2):
        r = corr.predict(img, K, cp, cR, [(st.part_id, pos)], table_z)[0]
        if r is None:
            return None
        new = backproject_plane(K, cp, cR, r['uv'][None], pos[2])[0]
        step = float(np.linalg.norm(new[:2] - pos[:2]))
        pos = np.array([new[0], new[1], pos[2]])
        if step < 0.002:
            break
    _t = _g(r, pos, K, cp, cR)
    shift = float(np.linalg.norm(pos[:2] - _q[:2])) * 1000
    _u = float(os.environ.get('RCP_LC_SIG_FAR' if far else 'RCP_LC_SIG', '0.6' if far else '0.5'))
    clamp = float(os.environ.get('RCP_LC_CLAMP_FAR' if far else 'RCP_LC_CLAMP', '25' if far else '5'))
    info = dict(sigma_mm=round(_t, 3), shift_mm=round(shift, 2), pose=r['pose'], pose_p=round(r['pose_p'], 3), exp=exp, ok=bool(r['pose'] == exp and r['pose_p'] >= 0.9 and (_t <= _u) and (shift <= clamp)), dyaw_deg=None)
    if not info['ok']:
        return info
    per = _j(_p, exp)
    yaw_ok = per == 0
    if per and r['yaw_n'] > 0.5:
        _o = math.atan2(cR[1, 0], cR[0, 0])
        _r = math.atan2(r['yaw_cs'][1], r['yaw_cs'][0]) / per + _o
        _s = math.atan2(st.rot[1][0], st.rot[0][0])
        d = _h(_r - _s, 2 * math.pi / per)
        info['dyaw_deg'] = round(math.degrees(d), 2)
        if _p < 3 and os.environ.get('RCP_LC_BOLTYAW', '0') != '1':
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
    _z = tuple((float(v) for v in fixture))
    _y = _z
    _5 = float(os.environ.get('RCP_LC_FSIG', '0.6'))
    info = dict(n=0, ok=False)
    for _w in range(2):
        seats = G.seats(_y)
        items = [(sid, np.array([seats[sid].xy[0], seats[sid].xy[1], seats[sid].top_z])) for sid in _a[7:]]
        _2 = corr.predict(img, K, cp, cR, items, table_z)
        _0, _6, _4 = ([], [], [])
        for (sid, pos), r in zip(items, _2):
            if r is None:
                continue
            _3 = _g(r, pos, K, cp, cR)
            if _3 > _5:
                continue
            _6.append(backproject_plane(K, cp, cR, r['uv'][None], pos[2])[0][:2])
            _0.append(G.to_local(_y, pos[:2]))
            _4.append(_3)
        if len(_0) < 2:
            return (fixture, dict(n=len(_0), ok=False))
        _0, _6 = (np.array(_0), np.array(_6))
        yaw = _y[2]
        if len(_0) >= 4:
            a, b = (_0 - _0.mean(0), _6 - _6.mean(0))
            yaw = math.atan2(float((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum()), float((a * b).sum()))
        c, s = (math.cos(yaw), math.sin(yaw))
        _v = np.array([[c, -s], [s, c]])
        t = (_6 - _0 @ _v.T).mean(0)
        _1 = _6 - (_0 @ _v.T + t)
        _y = (float(t[0]), float(t[1]), float(yaw))
        info = dict(n=len(_0), rms_mm=round(float(np.sqrt((_1 ** 2).sum(1).mean())) * 1000, 3), sigma_mm=round(float(np.median(_4)), 3))
    shift = math.hypot(_y[0] - _z[0], _y[1] - _z[1]) * 1000
    _x = abs(math.degrees(_h(_y[2] - _z[2], 2 * math.pi)))
    info.update(shift_mm=round(shift, 2), dyaw_deg=round(_x, 3))
    info['ok'] = bool(info['rms_mm'] <= float(os.environ.get('RCP_LC_FRMS', '0.5')) and shift <= (12.0 if far else 5.0) and (_x <= 1.5))
    info['strong'] = bool(info['ok'] and info['n'] >= 5 and (info['rms_mm'] <= float(os.environ.get('RCP_LC_FRMS_SKIP', '0.35'))))
    return (_y if info['ok'] else fixture, info)
