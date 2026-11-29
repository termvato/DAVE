from __future__ import annotations
import functools
import math
from pathlib import Path
import cv2
import numpy as np
from . import geometry as G
from .robot import TABLE_Z, project
_e = np.array([0.0, 0.0, 1.0])

def _g(pid: str) -> Path | None:
    try:
        from rc_engine.tasks import tabletop as T
        p = T.KIT[pid]
        return Path(p.mesh_path or T._FASTENERS / f'{pid}.obj')
    except Exception:
        return None

def _f(pts: np.ndarray) -> np.ndarray:
    keep = set()
    _q = np.random.default_rng(0).normal(size=(400, 3))
    _q /= np.linalg.norm(_q, axis=1, keepdims=True)
    _r = pts @ _q.T
    keep.update(np.argmax(_r, 0).tolist())
    keep.update(np.argmin(_r, 0).tolist())
    return pts[sorted(keep)]

@functools.lru_cache(maxsize=None)
def model(pid: str) -> dict | None:
    path = _g(pid)
    if path is None or not path.is_file():
        return None
    v = np.array([list(map(float, l.split()[1:4])) for l in path.read_text().splitlines() if l.startswith('v ')])
    k = G.KIT[pid]
    out = {'pieces': [], 'holes': []}
    if k['shape'] == 'bolt':
        under = 0.5 * (k['L'] + k['hh']) - k['hh']
        head = v[v[:, 0] >= under - 0.0001]
        shank = v[v[:, 0] <= under + 0.0001]
        r = np.hypot(shank[:, 1], shank[:, 2])
        shank = shank[r <= 0.5 * k['d'] + 0.0001]
        out['pieces'] = [_f(head), _f(shank)]
    else:
        out['pieces'] = [_f(v)]
        r = np.hypot(v[:, 0], v[:, 1])
        _s = k['af'] / 2 if k['shape'] == 'nut' else k['od'] / 2
        inner = r[r < 0.8 * _s]
        r_in = float(np.percentile(inner, 5)) if len(inner) else 0.5 * k['hole']
        _u, _t = (float(v[:, 2].max()), float(v[:, 2].min()))
        a = np.linspace(0, 2 * math.pi, 48, endpoint=False)
        ring = np.stack([r_in * np.cos(a), r_in * np.sin(a)], 1)
        out['holes'] = [(np.c_[ring, np.full(len(a), _u)], np.c_[ring, np.full(len(a), _t)])]
        out['r_in'] = r_in
    return out

def _frame(x, z) -> np.ndarray:
    x = x / np.linalg.norm(x)
    z = z - x * (z @ x)
    z /= np.linalg.norm(z)
    return np.stack([x, np.cross(z, x), z], 1)

def _p(pid: str, mode: str, p) -> tuple[np.ndarray, np.ndarray]:
    k = G.KIT[pid]
    if k['shape'] == 'bolt':
        _y = k['L'] + k['hh']
        if mode == 'lying':
            _z, _1, yaw = p
            s = 0.5 * (k['af'] - k['d']) / k['L']
            c = math.sqrt(1 - s * s)
            _w = np.array([c * math.cos(yaw), c * math.sin(yaw), s])
            side = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
            _v = _frame(_w, np.cross(_w, side))
            _3 = TABLE_Z + 0.5 * k['d'] * c + 0.5 * _y * s
            return (np.array([_z, _1, _3]), _v)
        if mode == 'standing':
            _z, _1, yaw = p
            _v = _frame(-_e, np.array([math.cos(yaw), math.sin(yaw), 0.0]))
            return (np.array([_z, _1, TABLE_Z + 0.5 * _y]), _v)
        if mode == 'leaning':
            _z, _1, _x, th = p
            n = np.array([math.cos(_x), math.sin(_x), 0.0])
            c, s = (math.cos(th), math.sin(th))
            _0 = -c * _e - s * n
            _2 = (n + s * _0) / c
            _v = _frame(_0, _2)
            return (np.array([_z, _1, TABLE_Z + 0.5 * _y * c + 0.5 * k['af'] * s]), _v)
    if k['shape'] == 'nut':
        if mode == 'on_edge':
            _z, _1, _x = p
            _2 = np.array([math.cos(_x), math.sin(_x), 0.0])
            _v = _frame(_e, _2)
            return (np.array([_z, _1, TABLE_Z + 0.5 * k['af']]), _v)
        _z, _1, yaw = p
        c, s = (math.cos(yaw), math.sin(yaw))
        return (np.array([_z, _1, TABLE_Z + 0.5 * k['th']]), np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]))
    _z, _1 = p[:2]
    return (np.array([_z, _1, TABLE_Z + 0.5 * k['th']]), np.eye(3))

def _o(pid: str, mode: str, pos, R) -> list:
    k = G.KIT[pid]
    if k['shape'] == 'bolt':
        _4 = R[:, 0]
        if mode in ('lying', 'standing'):
            if mode == 'standing':
                return [pos[0], pos[1], math.atan2(R[1, 2], R[0, 2])]
            return [pos[0], pos[1], math.atan2(_4[1], _4[0])]
        n = -_4[:2] / max(np.linalg.norm(_4[:2]), 1e-09)
        th = math.acos(min(1.0, abs(_4[2])))
        return [pos[0], pos[1], math.atan2(n[1], n[0]), th]
    if k['shape'] == 'nut':
        if mode == 'on_edge':
            return [pos[0], pos[1], math.atan2(R[1, 2], R[0, 2])]
        return [pos[0], pos[1], math.atan2(R[1, 0], R[0, 0])]
    return [pos[0], pos[1]]

def render(pid: str, pos, R, K, cp, cR, roi, holes: bool=False) -> np.ndarray:
    m = model(pid)
    x0, y0, w, h = roi
    off = np.array([x0, y0], float) + 0.5
    img = np.zeros((h, w), np.uint8)
    for piece in m['pieces']:
        uv = project(K, cp, cR, piece @ R.T + pos) - off
        _7 = cv2.convexHull(uv.astype(np.float32))
        cv2.fillConvexPoly(img, np.round(_7 * 16).astype(np.int32), 255, lineType=cv2.LINE_AA, shift=4)
    out = img.astype(np.float32) / 255.0
    for top, _5 in m['holes'] if holes else ():
        a = np.zeros((h, w), np.uint8)
        b = np.zeros((h, w), np.uint8)
        for ring, _6 in ((top, a), (_5, b)):
            uv = project(K, cp, cR, ring @ R.T + pos) - off
            cv2.fillConvexPoly(_6, np.round(uv * 16).astype(np.int32), 255, lineType=cv2.LINE_AA, shift=4)
        hole = np.minimum(a, b).astype(np.float32) / 255.0
        out = out * (1.0 - hole)
    return out

def _i(mask: np.ndarray, pad: int=40):
    _9, _8 = np.nonzero(mask)
    H, W = mask.shape
    x0, x1 = (max(0, _8.min() - pad), min(W, _8.max() + pad + 1))
    y0, y1 = (max(0, _9.min() - pad), min(H, _9.max() + pad + 1))
    return (int(x0), int(y0), int(x1 - x0), int(y1 - y0))

class _b:

    def __init__(self, mask, lab, K, cp, cR, dontcare=None):
        self.roi = _i(mask)
        x0, y0, w, h = self.roi
        m = mask[y0:y0 + h, x0:x0 + w].astype(np.uint8)
        _tb, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(m, _tb, -1, 1, thickness=cv2.FILLED)
        self.m = m.astype(np.float32)
        if dontcare is None and lab is not None:
            _ub = lab[y0:y0 + h, x0:x0 + w]
            dontcare = (_ub == 1) | (_ub == 2) | (_ub >= 3) & (self.m == 0)
        self.v = (~dontcare).astype(np.float32) if dontcare is not None else np.ones_like(self.m)
        self.K, self.cp, self.cR = (K, cp, cR)
        self.n = 0

    def score(self, pid, mode, p) -> float:
        self.n += 1
        pos, _vb = _p(pid, mode, p)
        r = render(pid, pos, _vb, self.K, self.cp, self.cR, self.roi)
        _yb = r * self.v
        _xb = self.m * self.v
        _wb = np.minimum(_yb, _xb).sum()
        _zb = np.maximum(_yb, _xb).sum()
        return float(_wb / max(_zb, 1e-06)) - 0.2 * float((r * (1 - self.v)).sum() / max(r.sum(), 1e-06))

def descend(f, p, steps, min_steps, iters=60):
    p = list(map(float, p))
    best = f(p)
    steps = list(steps)
    for _ in range(iters):
        _ab = False
        for i in range(len(p)):
            if steps[i] < min_steps[i]:
                continue
            for _bb in (1, -1):
                q = list(p)
                q[i] += _bb * steps[i]
                s = f(q)
                if s > best:
                    best, p, _ab = (s, q, True)
                    break
        if not _ab:
            steps = [st * 0.5 for st in steps]
            if all((st < ms for st, ms in zip(steps, min_steps))):
                break
    return (p, best)
MM, DEG = (0.001, math.radians(1.0))
_d = {'lying': ([2 * MM, 2 * MM, 4 * DEG], [0.05 * MM, 0.05 * MM, 0.1 * DEG]), 'standing': ([2 * MM, 2 * MM, 8 * DEG], [0.05 * MM, 0.05 * MM, 0.5 * DEG]), 'leaning': ([2 * MM, 2 * MM, 4 * DEG, 2 * DEG], [0.05 * MM, 0.05 * MM, 0.1 * DEG, 0.05 * DEG]), 'flat': ([2 * MM, 2 * MM, 4 * DEG if __import__('os').environ.get('RCP_R2C_NUTYAW') == '1' else 0.0], [0.05 * MM, 0.05 * MM, 0.1 * DEG]), 'on_edge': ([2 * MM, 2 * MM, 4 * DEG], [0.05 * MM, 0.05 * MM, 0.1 * DEG]), 'washer': ([2 * MM, 2 * MM], [0.05 * MM, 0.05 * MM])}

def _l(fixture):
    try:
        from rc_engine.tasks.fixture import FIXTURE_SPEC, FixturePose, lean_face
    except Exception:
        return None
    point, _db, _cb = lean_face(FIXTURE_SPEC, FixturePose(float(fixture[0]), float(fixture[1]), float(fixture[2])), 0.0)
    return (np.asarray(point, float), np.asarray(_db, float))

def _k(pid, pos, R, face) -> float:
    k = G.KIT[pid]
    n = np.append(face[1], 0.0)
    x = R[:, 0]
    tip = pos - x * 0.5 * (k['L'] + k['hh'])
    _eb = n - x * (x @ n)
    _eb /= max(np.linalg.norm(_eb), 1e-09)
    return float((np.append(face[0], 0.0) - (tip + _eb * 0.5 * k['d'])) @ n)
_c = 0.0005
_a = float(__import__('os').environ.get('RCP_R2C_FACEW', '0.02'))

def _m(mask, lab, K, cp, cR, pid: str, mode: str, init_pos, init_R, starts: list | None=None, face=None):
    if model(pid) is None:
        return None
    F = _b(mask, lab, K, cp, cR)
    p0 = _o(pid, mode, init_pos, init_R)
    if mode == 'leaning' and face is not None:
        az = math.atan2(face[1][1], face[1][0])
        base = F.score

        def sc(pid_, mode_, q):
            _2b = [q[0], q[1], az, q[2]]
            _1b, _0b = _p(pid_, mode_, _2b)
            return base(pid_, mode_, _2b) - _a * (1000 * _k(pid_, _1b, _0b, face)) ** 2
        cands = [[c[0], c[1], c[3]] for c in [p0] + (starts or [])]
        best = max(((c, sc(pid, mode, c)) for c in cands), key=lambda t: t[1])
        lo, hi = _d[mode]
        p, s = descend(lambda q: sc(pid, mode, q), best[0], [lo[0], lo[1], lo[3]], [hi[0], hi[1], hi[3]])
        p = [p[0], p[1], az, p[2]]
        pos, _fb = _p(pid, mode, p)
        pos = pos + np.array([-_c * face[1][0], -_c * face[1][1], _c])
        return (pos, _fb, p, s, F.n)
    cands = [p0] + (starts or [])
    if mode == 'lying':
        cands.append([p0[0], p0[1], p0[2] + math.pi])
    best = None
    for c in cands:
        _gb = F.score(pid, mode, c)
        if best is None or _gb > best[1]:
            best = (c, _gb)
    lo, hi = _d[mode]
    p, s = descend(lambda q: F.score(pid, mode, q), best[0], lo, hi)
    pos, _fb = _p(pid, mode, p)
    return (pos, _fb, p, s, F.n)

def _n(st: G.PartState, mask, lab, K, cp, cR, fixture=None) -> tuple[G.PartState, dict]:
    k = G.KIT.get(st.part_id)
    if k is None:
        return (st, {})
    if k['shape'] == 'bolt':
        mode = st.extra.get('pose') or 'lying'
    elif k['shape'] == 'nut':
        mode = 'on_edge' if st.extra.get('on_edge') else 'flat'
    else:
        mode = 'washer'
    starts = []
    if mode == 'leaning':
        _jb = _o(st.part_id, mode, st.pos, st.rot)
        for _ib in (-4, -2, 2, 4, 6):
            starts.append([_jb[0], _jb[1], _jb[2], _jb[3] + math.radians(_ib)])
    face = _l(fixture) if mode == 'leaning' and fixture is not None and (_a > 0) else None
    r = _m(mask, lab, K, cp, cR, st.part_id, mode, st.pos, st.rot, starts, face=face)
    if r is None:
        return (st, {})
    pos, _hb, p, s, n = r
    out = G.PartState(st.name, st.part_id, pos, _hb, conf=st.conf, extra=dict(st.extra))
    out.extra['r2c_iou'] = round(s, 4)
    return (out, dict(mode=mode, iou=s, evals=n, params=p))

def _h(st: G.PartState) -> str:
    k = G.KIT[st.part_id]
    if k['shape'] == 'bolt':
        return st.extra.get('pose') or 'lying'
    if k['shape'] == 'nut':
        return 'on_edge' if st.extra.get('on_edge') else 'flat'
    return 'washer'

def _j(st: G.PartState, mode: str, fixture) -> G.PartState | None:
    pid = st.part_id
    k = G.KIT[pid]
    yaw = math.atan2(st.rot[1, 0], st.rot[0, 0])
    if mode == 'leaning':
        face = _l(fixture) if fixture is not None else None
        if face is None:
            return None
        _lb = math.atan2(face[1][1], face[1][0])
        try:
            from rc_engine.tasks import tabletop as T
            th = T.tip_over_angle(T.KIT[pid]) + math.radians(5.5)
        except Exception:
            th = math.radians(32.0)
        pos, _kb = _p(pid, mode, [st.pos[0], st.pos[1], _lb, th])
    else:
        pos, _kb = _p(pid, mode, [st.pos[0], st.pos[1], yaw])
    out = G.PartState(st.name, pid, pos, _kb, conf=st.conf, extra=dict(st.extra))
    out.extra['pose'] = mode
    return out

def refine_state(st: G.PartState, mask, lab, K, cp, cR, fixture=None, force: str | None=None, near_fixture: bool=False, log=None, alt_modes: bool=True) -> G.PartState:
    if G.KIT.get(st.part_id) is None or model(st.part_id) is None or mask.sum() < 30:
        return st
    _pb = _h(st)
    fits = []
    _nb, _qb = _n(st, mask, lab, K, cp, cR, fixture)
    if _qb:
        fits.append((_qb['iou'], _pb, _nb))
    if G.KIT[st.part_id]['shape'] == 'bolt' and force is None and alt_modes:
        _mb = ['lying', 'standing'] + (['leaning'] if near_fixture else [])
        for m in _mb:
            if m == _pb:
                continue
            _sb = _j(st, m, fixture)
            if _sb is None:
                continue
            _ob, _rb = _n(_sb, mask, lab, K, cp, cR, fixture)
            if _rb:
                fits.append((_rb['iou'] - 0.03, m, _ob))
    if not fits:
        return st
    sc, mode, best = max(fits, key=lambda t: t[0])
    if log is not None:
        log(f'[r2c] {st.name} {st.part_id} heur {_pb} -> {mode} iou {best.extra.get('r2c_iou')} {np.round(st.pos, 4).tolist()} -> {np.round(best.pos, 4).tolist()} ' + ' '.join((f'{m}:{s:.3f}' for s, m, _ in fits)))
    if best.extra.get('r2c_iou', 0) < 0.8:
        return st
    best.extra['pose'] = mode if G.KIT[st.part_id]['shape'] == 'bolt' else best.extra.get('pose')
    if mode != _pb:
        best.extra['r2c_mode_from'] = _pb
    return best
