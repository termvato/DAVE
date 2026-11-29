from __future__ import annotations
import math
import os
import numpy as np
from .robot import IMG_H, IMG_W, TABLE_Z, side_camera_K, xyaxes_to_rot
_b = {'left': ([1.0258, 0.3027, 0.0043], [-0.57209, 0.82018, -0.00376, -0.09034, -0.05846, 0.99419], 54.9), 'right': ([1.1212, -0.1976, 0.3731], [0.43279, 0.90074, -0.03695, -0.59615, 0.3167, 0.73777], 54.9)}

def _i() -> dict:
    try:
        from rc_engine.cell import CELL
        src = {n: (c['pos'], c['xyaxes'], float(c['fovy'])) for n, c in CELL['cameras'].items() if n != 'wrist'}
    except Exception:
        src = _b
    return {n: (np.asarray(p, float), xyaxes_to_rot(ax)) for n, (p, ax, _f) in src.items()}

def fovy(name: str) -> float:
    try:
        from rc_engine.cell import CELL
        return float(CELL['cameras'][name]['fovy'])
    except Exception:
        return _b[name][2]

def K(name: str) -> np.ndarray:
    return side_camera_K(fovy(name))

def _k(rv) -> np.ndarray:
    rv = np.asarray(rv, float)
    th = float(np.linalg.norm(rv))
    if th < 1e-12:
        return np.eye(3)
    k = rv / th
    _o = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * _o + (1 - math.cos(th)) * _o @ _o

def _h(uv, margin: float=2.0) -> np.ndarray:
    uv = np.atleast_2d(uv)
    return (uv[:, 0] >= margin) & (uv[:, 0] < IMG_W - margin) & (uv[:, 1] >= margin) & (uv[:, 1] < IMG_H - margin)

def _e(lab: np.ndarray, fixture, pos0, R0, Kc, scale: float=0.5):
    import cv2
    from .perception import render_fixture, _descend
    m = (lab == 1).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    _r, sh = (int(IMG_W * scale), int(IMG_H * scale))
    mb = cv2.resize(m, (_r, sh), interpolation=cv2.INTER_NEAREST).astype(bool)
    valid = cv2.resize((lab != 2).astype(np.uint8), (_r, sh), interpolation=cv2.INTER_NEAREST).astype(bool)
    if mb.sum() < 100:
        return (pos0, R0, 0.0, 0.0)

    def pose_of(p):
        return (pos0 + np.asarray(p[3:]), R0 @ _k(p[:3]))

    def iou(p) -> float:
        _db, _cb = pose_of(p)
        r = render_fixture(fixture, Kc, _db, _cb, scale).astype(bool)
        return float((r & mb & valid).sum()) / max(float(((r | mb) & valid).sum()), 1.0)
    _q = [0.0] * 6
    _p = iou(_q)
    best = (_p, _q)
    d = math.radians(1.0)
    for a in (-2 * d, -d, 0, d, 2 * d):
        for b in (-2 * d, -d, 0, d, 2 * d):
            p = [a, b, 0, 0, 0, 0]
            s = iou(p)
            if s > best[0]:
                best = (s, p)
    p, s = _descend(iou, best[1], [math.radians(0.5)] * 3 + [0.005] * 3, math.radians(0.03), iters=40)
    cp, cR = pose_of(p)
    return (cp, cR, _p, s)
_a = ((0.25, 1.08), (-0.68, 0.45))

def blobs(lab: np.ndarray, pos, R, Kc, fixture, z_guess: float=0.012, min_px: int=20) -> list[dict]:
    import cv2
    from .perception import part_instances, render_fixture
    from .robot import TABLE_Z, backproject_plane
    _u = cv2.dilate(render_fixture(fixture, Kc, pos, R, 1.0), np.ones((7, 7), np.uint8)).astype(bool)
    _v = cv2.dilate((lab == 2).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    out = []
    for inst in part_instances(lab, min_px=min_px):
        m = inst['mask']
        if (m & _u).sum() > 0.3 * inst['px']:
            continue
        _z, _x = np.nonzero(m)
        c = inst['centroid']
        _w = np.array([[c[0], _z.max()]])
        xy = backproject_plane(Kc, pos, R, np.array([c]), TABLE_Z + z_guess)[0]
        _s = xy - pos
        if _s @ -R[:, 2] <= 0:
            continue
        if not (_a[0][0] <= xy[0] <= _a[0][1] and _a[1][0] <= xy[1] <= _a[1][1]):
            continue
        _y = backproject_plane(Kc, pos, R, _w, TABLE_Z)[0]
        out.append(dict(uv=np.asarray(c, float), xy=xy[:2], xy_bottom=_y[:2], px=inst['px'], cls=inst['cls'], touches_robot=bool((m & _v).any()), mask=m, bbox=(_x.min(), _z.min(), _x.max(), _z.max())))
    return out

def _j(Kc, pos, R, uv) -> np.ndarray:
    x = (uv[0] - Kc[0, 2]) / Kc[0, 0]
    y = -(uv[1] - Kc[1, 2]) / Kc[1, 1]
    d = R @ np.array([x, y, -1.0])
    return d / np.linalg.norm(d)

def _m(p1, d1, p2, d2):
    w = p1 - p2
    a, b, c = (d1 @ d1, d1 @ d2, d2 @ d2)
    _0, e = (d1 @ w, d2 @ w)
    _1 = a * c - b * b
    if abs(_1) < 1e-09:
        return (None, 1000000000.0)
    s = (b * e - c * _0) / _1
    t = (a * e - b * _0) / _1
    q1, _2 = (p1 + s * d1, p2 + t * d2)
    return (0.5 * (q1 + _2), float(np.linalg.norm(q1 - _2)))

def _g(views: dict, match_m: float=0.06) -> list[dict]:
    names = [n for n in views if views[n][0] is not None]
    dets = []
    used = set()
    if len(names) == 2:
        a, b = names
        ba, _9, _6, _3 = views[a]
        bb, _bb, _7, _4 = views[b]
        _ab = sorted(((np.linalg.norm(x['xy'] - y['xy']), i, j) for i, x in enumerate(ba) for j, y in enumerate(bb)), key=lambda t: t[0])
        for _8, i, j in _ab:
            if _8 > match_m or (a, i) in used or (b, j) in used:
                continue
            _5, gap = _m(_9, _j(_3, _9, _6, ba[i]['uv']), _bb, _j(_4, _bb, _7, bb[j]['uv']))
            if _5 is None or gap > 0.03:
                continue
            used.add((a, i))
            used.add((b, j))
            dets.append(dict(xyz=_5, xy=_5[:2], seen_by=(a, b), cls=(ba[i]['cls'], bb[j]['cls']), px=(ba[i]['px'], bb[j]['px']), gap=gap, touches_robot=ba[i]['touches_robot'] or bb[j]['touches_robot']))
    for n in names:
        for i, x in enumerate(views[n][0]):
            if (n, i) in used:
                continue
            dets.append(dict(xyz=None, xy=x['xy'], seen_by=(n,), cls=(x['cls'],), px=(x['px'],), gap=None, touches_robot=x['touches_robot']))
    return dets
_c = []

def _l():
    if os.environ.get('RCP_SIDENET', '1') != '1':
        return None
    if not _c:
        p = os.environ.get('RCP_SIDENET_PATH', '')
        net = None
        if p and os.path.isfile(p):
            try:
                from .segnet import Segmenter
                net = Segmenter(p)
            except Exception:
                net = None
        _c.append(net)
    return _c[0]

class SideViews:

    def __init__(self, seg, log=print):
        self.seg = seg
        self.log = log
        self.ep = None
        self.cal = {}
        self.probes = []
        self.labs, self.ref, self.ref_unk, self._sil_now = ({}, None, {}, {})

    def reset_if_new(self, ep):
        if ep != self.ep:
            self.ep, self.cal, self.probes = (ep, {}, [])
            self.labs, self.ref, self.ref_unk, self._sil_now = ({}, None, {}, {})

    def views(self, obs, fixture, get_image):
        out = {}
        _mb = _i()
        for c in ('left', 'right'):
            try:
                img = get_image(obs, c)
            except Exception:
                continue
            _eb = K(c)
            if c not in self.cal:
                _nb, _fb = _mb[c]
                _kb = [('plain', self.seg.plain), ('robust', self.seg.robust)] if hasattr(self.seg, 'robust') else [('seg', self.seg)]
                _pb = _l()
                if _pb is not None:
                    _kb = [('side', _pb)] if os.environ.get('RCP_SIDENET_ONLY', '0') == '1' else _kb + [('side', _pb)]
                best = None
                for _lb, net in _kb:
                    _jb = net(img)
                    _ob, _gb, _hb, _ib = _e(_jb, fixture, _nb, _fb, _eb)
                    if best is None or _ib > best[4]:
                        best = (_lb, net, _ob, _gb, _ib, _hb, _jb)
                _lb, net, _ob, _gb, _ib, _hb, _jb = best
                ok = _ib >= 0.8
                self.log(f'[side] {c} camera calibrated on the fixture ({_lb} net): iou {_hb:.3f} -> {_ib:.3f} shift {1000 * np.linalg.norm(_ob - _nb):.0f} mm' + ('' if ok else ' (rejected: unused)'))
                self.cal[c] = (_ob, _gb, net) if ok else None
            else:
                _jb = None
            if self.cal.get(c) is None:
                continue
            _ob, _gb, net = self.cal[c]
            if _jb is None:
                _jb = net(img)
            self.labs[c] = _jb
            try:
                self.labs_q = np.array(obs['proprio']['joint_pos'], float)
            except Exception:
                self.labs_q = None
            out[c] = (blobs(_jb, _ob, _gb, _eb, fixture), _ob, _gb, _eb)
        return out

    def goal_residual(self, obs, fixture, robot, goal_q, min_px: int=None) -> list | None:
        import cv2
        from .perception import CLASS_OFFSET, get_image, render_fixture
        from .robot import TABLE_Z, backproject_plane
        if not self.calibrated():
            return None
        min_px = min_px or int(os.environ.get('RCP_GOALSIDE_MINPX', '60'))
        _wb = self.__dict__.setdefault('_goal_labs', {})
        if _wb.get('_ep') != self.ep:
            _wb.clear()
            _wb['_ep'] = self.ep
        self.labs = {}
        self.views(obs, fixture, _d)
        q = getattr(self, 'labs_q', None)
        out = []
        _yb = np.ones((5, 5), np.uint8)
        for c in ('left', 'right'):
            _zb = self.labs.get(c)
            if _zb is None:
                return None
            _2b, _rb, net = self.cal[c]
            _qb = K(c)
            if c not in _wb:
                try:
                    _wb[c] = net(get_image(obs, c, goal=True))
                except Exception:
                    return None
            _0b = _wb[c]
            _5b = ((_zb == 2) | (_0b == 2)).astype(np.uint8)
            if q is not None:
                _5b |= robot.silhouette(q, _qb, _2b, _rb, _zb.shape)
            for _xb in goal_q if isinstance(goal_q, (list, tuple)) else [goal_q]:
                _5b |= robot.silhouette(_xb, _qb, _2b, _rb, _zb.shape)
            valid = cv2.dilate(_5b, np.ones((15, 15), np.uint8)) == 0
            _4b, _3b = ((_zb >= CLASS_OFFSET).astype(np.uint8), (_0b >= CLASS_OFFSET).astype(np.uint8))
            _vb = cv2.dilate(render_fixture(fixture, _qb, _2b, _rb, 1.0).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
            for kind, a, b in (('extra', _4b, _3b), ('missing', _3b, _4b)):
                _ub = (a.astype(bool) & ~cv2.dilate(b, _yb).astype(bool) & valid).astype(np.uint8)
                _ub = cv2.morphologyEx(_ub, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
                n, _sb, st, _tb = cv2.connectedComponentsWithStats(_ub, connectivity=8)
                for i in range(1, n):
                    if st[i, cv2.CC_STAT_AREA] < min_px:
                        continue
                    m = _sb == i
                    _1b = float((m & _vb).sum()) / float(m.sum()) > 0.5
                    _9b, _8b = np.nonzero(m)
                    _6b = np.array([[float(np.median(_8b)), float(_9b.max())]])
                    xyz = backproject_plane(_qb, _2b, _rb, _6b, TABLE_Z + 0.005)[0]
                    if (xyz - _2b) @ -_rb[:, 2] <= 0:
                        continue
                    if not _1b and (not (_a[0][0] <= xyz[0] <= _a[0][1] and _a[1][0] <= xyz[1] <= _a[1][1])):
                        continue
                    out.append(dict(cam=c, kind=kind, px=int(st[i, cv2.CC_STAT_AREA]), uv=_tb[i].tolist(), xy=np.round(xyz[:2], 3), on_fixture=_1b))
            if os.environ.get('RCP_MV2_DBG'):
                import time as _t
                _7b = np.concatenate([_4b * 200 + ~valid * 50, _3b * 200 + ~valid * 50], 0).astype(np.uint8)
                cv2.imwrite(f'{os.environ['RCP_MV2_DBG']}/goal_{c}_{int(_t.time() * 1000)}.png', np.concatenate([cv2.cvtColor(_7b, cv2.COLOR_GRAY2BGR), _d(obs, c)[..., ::-1], get_image(obs, c, goal=True)[..., ::-1]], 0))
        return out

    def calibrated(self) -> bool:
        return all((self.cal.get(c) is not None for c in ('left', 'right')))

    def snapshot(self, robot=None) -> None:
        self.ref = {c: l.copy() for c, l in self.labs.items() if self.cal.get(c) is not None}
        q = getattr(self, 'labs_q', None)
        self.ref_unk = {}
        for c, l in self.ref.items():
            u = (l == 2).astype(np.uint8)
            if robot is not None and q is not None:
                _cc, _ac, _bc = self.cal[c]
                u |= robot.silhouette(q, K(c), _cc, _ac, l.shape)
            self.ref_unk[c] = u

    def changes(self, obs, fixture, ignore: list, robot=None, r: float=0.05, min_px: int=None) -> list | None:
        import cv2
        from .perception import CLASS_OFFSET, render_fixture
        from .robot import TABLE_Z, backproject_plane, project
        if not self.ref or not self.calibrated():
            return None
        min_px = min_px or int(os.environ.get('RCP_MV2_MINPX', '40'))
        self.labs = {}
        self._sil_now = {}
        self.views(obs, fixture, _d)
        out = []
        for c, _kc in self.ref.items():
            _lc = self.labs.get(c)
            if _lc is None:
                return None
            _nc, _ec, _fc = self.cal[c]
            _dc = K(c)
            _mc, p1 = (_kc >= CLASS_OFFSET, _lc >= CLASS_OFFSET)
            _jc = np.ones((15, 15), np.uint8)
            now = (_lc == 2).astype(np.uint8)
            if robot is not None and getattr(self, 'labs_q', None) is not None:
                now |= robot.silhouette(self.labs_q, _dc, _nc, _ec, _kc.shape)
            self._sil_now[c] = now
            mask = cv2.dilate(now | self.ref_unk.get(c, np.zeros_like(now)), _jc)
            mask |= cv2.dilate(render_fixture(fixture, _dc, _nc, _ec, 1.0).astype(np.uint8), np.ones((11, 11), np.uint8))
            ang = np.linspace(0, 2 * math.pi, 16, endpoint=False)
            for xy in ignore:
                pts = np.array([[xy[0] + r * math.cos(a), xy[1] + r * math.sin(a), TABLE_Z + z] for a in ang for z in (0.0, 0.06)])
                uv = project(_dc, _nc, _ec, pts)
                if not np.all(np.isfinite(uv)):
                    continue
                cv2.fillConvexPoly(mask, cv2.convexHull(uv.astype(np.float32)).astype(np.int32), 1)
            _ic = ((_mc ^ p1) & (mask == 0)).astype(np.uint8)
            _ic = cv2.morphologyEx(_ic, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            if os.environ.get('RCP_MV2_DBG'):
                import time as _t
                _oc = np.concatenate([_mc * 120 + (_kc == 2) * 60, p1 * 120 + (_lc == 2) * 60, _ic * 255 + mask * 40], 0).astype(np.uint8)
                img = _d(obs, c)
                cv2.imwrite(f'{os.environ['RCP_MV2_DBG']}/{c}_{int(_t.time() * 1000)}.png', np.concatenate([cv2.cvtColor(_oc, cv2.COLOR_GRAY2BGR), img[..., ::-1]], 0))
            n, _gc, st, _hc = cv2.connectedComponentsWithStats(_ic, connectivity=8)
            for i in range(1, n):
                if st[i, cv2.CC_STAT_AREA] >= min_px:
                    xyz = backproject_plane(_dc, _nc, _ec, np.array([_hc[i]]), TABLE_Z + 0.01)[0]
                    xy = xyz[:2]
                    if (xyz - _nc) @ -_ec[:, 2] <= 0 or not (_a[0][0] <= xy[0] <= _a[0][1] and _a[1][0] <= xy[1] <= _a[1][1]):
                        continue
                    out.append((c, int(st[i, cv2.CC_STAT_AREA]), np.round(xy, 3).tolist()))
        return out

    def part_height(self, xy, fixture, robot=None, q=None) -> dict:
        import cv2
        from .perception import CLASS_OFFSET, render_fixture
        from .robot import TABLE_Z, project
        out = {}
        for c, _yc in self.labs.items():
            if self.cal.get(c) is None:
                continue
            _0c, _rc, _sc = self.cal[c]
            _pc = K(c)
            _wc = np.array([xy[0], xy[1], TABLE_Z + 0.012])
            uv0 = project(_pc, _0c, _rc, _wc[None])[0]
            if not _h(uv0, 10)[0]:
                continue
            _tc = (_yc >= CLASS_OFFSET).astype(np.uint8)
            n, _vc = cv2.connectedComponents(_tc, connectivity=8)
            u0, v0 = (int(round(uv0[0])), int(round(uv0[1])))
            _1c, _uc = (max(0, v0 - 10), max(0, u0 - 10))
            win = _vc[_1c:v0 + 11, _uc:u0 + 11]
            ids = [i for i in np.unique(win) if i > 0]
            if not ids:
                continue
            ys_, xs_ = np.mgrid[_1c:_1c + win.shape[0], _uc:_uc + win.shape[1]]
            best = min(ids, key=lambda i: np.min(np.hypot(xs_[win == i] - uv0[0], ys_[win == i] - uv0[1])))
            m = _vc == best
            _8c, _7c = np.nonzero(m)
            if _7c.min() <= 1 or _8c.min() <= 1 or _7c.max() >= IMG_W - 2 or (_8c.max() >= IMG_H - 2):
                continue
            _xc = cv2.dilate(render_fixture(fixture, _pc, _0c, _rc, 1.0).astype(np.uint8), np.ones((5, 5), np.uint8))
            if (m & _xc.astype(bool)).sum() > 0.05 * m.sum():
                continue
            if robot is not None and q is not None and (m & robot.silhouette(q, _pc, _0c, _rc, _yc.shape).astype(bool)).any():
                continue
            _zc = np.array([xy[0] - _0c[0], xy[1] - _0c[1], 0.0])
            _zc /= np.linalg.norm(_zc) + 1e-12
            _qc = np.array([xy[0], xy[1], TABLE_Z])
            x = (_7c - _pc[0, 2]) / _pc[0, 0]
            y = -(_8c - _pc[1, 2]) / _pc[1, 1]
            d = np.stack([x, y, -np.ones_like(x)], 1) @ _rc.T
            t = (_qc - _0c) @ _zc / (d @ _zc)
            pts = _0c + t[:, None] * d
            side = np.cross(np.array([0, 0, 1.0]), _zc)
            w = float(np.percentile(pts @ side, 98) - np.percentile(pts @ side, 2))
            down = d[:, 2] < -1e-06
            if down.sum() < 5:
                continue
            _6c = (TABLE_Z - _0c[2]) / d[down, 2]
            _4c = (_0c + _6c[:, None] * d[down] - _qc) @ _zc
            _3c = float(np.percentile(_4c, 3))
            _2c = max(0.0, -_3c)
            _5c = ((_qc - _0c) @ _zc + _2c) / (d @ _zc)
            _9c = _0c[2] + _5c * d[:, 2]
            h = float(np.percentile(_9c, 98) - TABLE_Z)
            h0 = float(np.percentile(pts[:, 2], 98) - TABLE_Z)
            out[c] = dict(h=round(h, 4), h0=round(h0, 4), w=round(w, 4), depth=round(2 * _2c, 4), px=int(m.sum()))
        return out

    def accept(self) -> None:
        if not self.ref:
            return
        for c, _bd in self.labs.items():
            if c in self.ref and c in self._sil_now:
                _ad = self._sil_now[c].astype(bool)
                self.ref[c] = np.where(_ad, self.ref[c], _bd)
                self.ref_unk[c] = (_ad & self.ref_unk[c].astype(bool)).astype(np.uint8)

    def unexplained(self, obs, fixture, known_xy, min_dist: float=0.07) -> list[dict]:
        from .perception import min_fixture_dist
        self.labs = {}
        _cd = self.views(obs, fixture, _d)
        if not _cd:
            return []
        dets = _g(_cd)
        self.last_dets = dets
        if os.environ.get('RCP_SIDEDBG'):
            self.log('[side] dets ' + str([(np.round(d['xy'], 3).tolist(), d['seen_by'], d['px'], d['touches_robot']) for d in dets]))
        out = []
        for d in dets:
            if d['touches_robot']:
                continue
            blind = d['xy'][0] < 0.5 or d['xy'][1] > 0.15
            if not blind or d['xy'][1] < -0.45:
                continue
            if len(d['seen_by']) == 1 and d['px'][0] < 100:
                continue
            if d['xyz'] is not None and d['xyz'][2] > TABLE_Z + 0.035:
                continue
            if min_fixture_dist(fixture, np.asarray(d['xy'])[None]) < 0.01:
                continue
            if known_xy and min((np.linalg.norm(np.asarray(k) - d['xy']) for k in known_xy)) < min_dist:
                continue
            out.append(d)
        return out

def _d(obs, cam):
    from .perception import get_image
    return get_image(obs, cam)
