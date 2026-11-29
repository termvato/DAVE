from __future__ import annotations
import math
import os
import cv2
import numpy as np
from . import geometry as G
from . import task_parse
from .robot import IMG_H, IMG_W, TABLE_Z, backproject_plane, project
MM = 0.001

def _cb(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_RGB2HSV)

def _4(img: np.ndarray, h: np.ndarray | None=None) -> np.ndarray:
    h = _cb(img) if h is None else h
    return ((h[..., 0] >= 82) & (h[..., 0] <= 106) & (h[..., 1] >= 90) & (h[..., 2] >= 50)).astype(np.uint8)

def _db(img: np.ndarray, h: np.ndarray | None=None) -> np.ndarray:
    h = _cb(img) if h is None else h
    return ((h[..., 1] <= 45) & (h[..., 2] >= 135)).astype(np.uint8)
SPEC = G.SPEC
_l = (np.array(SPEC['block']['x']) * MM, np.array(SPEC['block']['y']) * MM, SPEC['block']['top_z'] * MM)
_u = (-0.5 * SPEC['footprint'][0] * MM, SPEC['block']['x'][0] * MM)
_v = (-0.5 * SPEC['footprint'][1] * MM, 0.5 * SPEC['footprint'][1] * MM)
_w = SPEC['tray']['wall_top_z'] * MM

def _x(xr, yr, z0, z1) -> np.ndarray:
    return np.array([[x, y, z] for x in xr for y in yr for z in (z0, z1)])
_o = _x(_l[0], _l[1], 0.0, _l[2])
_t = _x(_u, _v, 0.0, _w)

def _9(pose, local: np.ndarray) -> np.ndarray:
    x, y, yaw = pose
    c, s = (math.cos(yaw), math.sin(yaw))
    _ib = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    return local @ _ib.T + np.array([x, y, TABLE_Z])

def render_fixture(pose, K, cam_pos, cam_R, scale: float=1.0) -> np.ndarray:
    w, h = (int(round(IMG_W * scale)), int(round(IMG_H * scale)))
    out = np.zeros((h, w), np.uint8)
    for corners in (_o, _t):
        uv = project(K, cam_pos, cam_R, _9(pose, corners)) * scale
        _jb = cv2.convexHull(uv.astype(np.float32))
        cv2.fillConvexPoly(out, np.round(_jb * 16).astype(np.int32), 1, lineType=cv2.LINE_8, shift=4)
    return out

def _descend(score, p, steps, min_step, iters=40):
    p = list(p)
    _lb = score(p)
    for _ in range(iters):
        _kb = False
        for i in range(len(p)):
            for _mb in (1, -1):
                q = list(p)
                q[i] += _mb * steps[i]
                s = score(q)
                if s > _lb:
                    _lb, p, _kb = (s, q, True)
        if not _kb:
            steps = [st * 0.5 for st in steps]
            if steps[0] < min_step:
                break
    return (tuple(p), _lb)

def _7(img: np.ndarray, K, cam_pos, cam_R, valid: np.ndarray | None=None, init=None, scale: float=0.5, yaw_range=math.radians(30), mask: np.ndarray | None=None) -> tuple[tuple | None, float]:
    _tb = _4(img) if mask is None else mask.astype(np.uint8)
    _tb = cv2.morphologyEx(_tb, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    if valid is None:
        valid = np.ones_like(_tb)
    _vb, sh = (int(IMG_W * scale), int(IMG_H * scale))
    mb = cv2.resize(_tb, (_vb, sh), interpolation=cv2.INTER_NEAREST).astype(bool)
    v = cv2.resize(valid.astype(np.uint8), (_vb, sh), interpolation=cv2.INTER_NEAREST).astype(bool)
    if mb.sum() < 50:
        return (None, 0.0)
    if init is None:
        _xb, _wb = np.nonzero(_tb)
        c = backproject_plane(K, cam_pos, cam_R, np.array([[_wb.mean(), _xb.mean()]]), TABLE_Z + 0.06)[0]
        init = (c[0], c[1], G.NOMINAL[2])

    def iou(p) -> float:
        r = render_fixture(p, K, cam_pos, cam_R, scale).astype(bool)
        return (r & mb & v).sum() / max(((r | mb) & v).sum(), 1)
    best = (iou(init), tuple(init))
    x0, y0, _ob = best[1]
    for _qb in np.linspace(-yaw_range, yaw_range, 13):
        for _rb in np.linspace(-0.05, 0.05, 6):
            for _sb in np.linspace(-0.05, 0.05, 6):
                p = (x0 + _rb, y0 + _sb, _ob + _qb)
                s = iou(p)
                if s > best[0]:
                    best = (s, p)
    p, _nb = _descend(iou, best[1], [0.01, 0.01, math.radians(2.5)], 0.0005)
    mbf, vf = (_tb.astype(bool), valid.astype(bool))

    def iou_full(p) -> float:
        r = render_fixture(p, K, cam_pos, cam_R, 1.0).astype(bool)
        return (r & mbf & vf).sum() / max(((r | mbf) & vf).sum(), 1)
    p, sc = _descend(iou_full, p, [0.002, 0.002, math.radians(0.5)], 0.0002, iters=30)
    c, _ub = (math.cos(p[2]), math.sin(p[2]))
    _pb, by = _a
    return ((p[0] - (c * _pb - _ub * by), p[1] - (_ub * _pb + c * by), p[2]), sc)
_a = (-0.0015, 0.0006)

def _8(img, lab, K, cp, cR, **kw):
    valid = (lab != 2).astype(np.uint8)
    best = (None, 0.0)
    _yb = lab == 1
    if _yb.sum() > 200:
        best = _7(img, K, cp, cR, valid=valid, mask=_yb, **kw)
    if best[1] < 0.97:
        alt = _7(img, K, cp, cR, valid=valid, **kw)
        if alt[0] is not None and alt[1] > best[1]:
            best = alt
    return best
_d = ['bolt_m16x50', 'bolt_m24x70', 'bolt_m30x100', 'nut_m24', 'nut_m30', 'nut_m36', 'washer_m33', 'clutter']
CLASS_OFFSET = 3
_h = 70
_j = (115, 220)
_g = 0.00035
_f = 240
_e = (290, 410)

def _eb(inst: dict, hsv_img: np.ndarray, K, cam_pos, pos) -> bool:
    m = inst['mask']
    _0b = np.nonzero(m)[0]
    u, v = (float(inst['centroid'][0]), float(inst['centroid'][1]))
    if v > _f and (not _e[0] <= u <= _e[1]) or int(_0b.max()) >= m.shape[0] - 8:
        return False
    sat, _zb = (float(hsv_img[..., 1][m].mean()), float(hsv_img[..., 2][m].mean()))
    if sat >= _h or not _j[0] < _zb < _j[1]:
        return False
    _ct = float(os.environ.get('RCP_REALCONTRAST', '0') or 0)
    if _ct > 0:
        _rg = cv2.dilate(m.astype(np.uint8), np.ones((11, 11), np.uint8)).astype(bool) & ~m
        _vv = hsv_img[..., 2].astype(float)
        if _rg.any() and _zb - float(_vv[_rg].mean()) < _ct and float(_vv[m].std()) < 45.0:
            return False
    rng = float(np.linalg.norm(np.asarray(cam_pos) - np.asarray(pos)))
    return inst['px'] * (rng / K[0, 0]) ** 2 >= _g

def part_instances(lab: np.ndarray, min_px: int=6, prob: np.ndarray | None=None) -> list[dict]:
    _1b = (lab >= CLASS_OFFSET).astype(np.uint8)
    n, _2b, _5b, _3b = cv2.connectedComponentsWithStats(_1b, connectivity=8)
    out = []
    for i in range(1, n):
        if _5b[i, cv2.CC_STAT_AREA] < min_px:
            continue
        m = _2b == i
        _4b = np.bincount(lab[m].ravel(), minlength=CLASS_OFFSET + len(_d))[CLASS_OFFSET:]
        c = int(_4b.argmax())
        out.append(dict(mask=m, cls=_d[c], px=int(_5b[i, cv2.CC_STAT_AREA]), purity=float(_4b[c] / _4b.sum()), centroid=_3b[i], hist=_4b))
    return out

def mask_points(mask: np.ndarray, K, cam_pos, cam_R, z: float, edge_only: bool=False) -> np.ndarray:
    m = mask.astype(np.uint8)
    if edge_only:
        m = m - cv2.erode(m, np.ones((3, 3), np.uint8))
    _7b, _6b = np.nonzero(m)
    uv = np.stack([_6b + 0.5, _7b + 0.5], 1).astype(float) - 0.5
    return backproject_plane(K, cam_pos, cam_R, uv, z)[:, :2]

def _3(yaw: float) -> np.ndarray:
    c, s = (math.cos(yaw), math.sin(yaw))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])

def _bb(pts: np.ndarray, af: float) -> float:
    p = pts - pts.mean(0)
    if len(p) > 4000:
        p = p[::len(p) // 4000]
    best, by = (1000000000.0, 0.0)
    for yaw in np.radians(np.arange(0.0, 60.0, 1.0)):
        _8b = np.array([[math.cos(yaw + k * math.pi / 3), math.sin(yaw + k * math.pi / 3)] for k in range(3)])
        _9b = p @ _8b.T
        w = float(np.sum(_9b.max(0) - _9b.min(0)))
        if w < best:
            best, by = (w, yaw)
    for step in (math.radians(0.5), math.radians(0.25)):
        for yaw in (by - step, by + step):
            _8b = np.array([[math.cos(yaw + k * math.pi / 3), math.sin(yaw + k * math.pi / 3)] for k in range(3)])
            _9b = p @ _8b.T
            w = float(np.sum(_9b.max(0) - _9b.min(0)))
            if w < best:
                best, by = (w, yaw)
    return float(by % (math.pi / 3))

def _6(inst: dict, K, cam_pos, cam_R, fixture=None, force: str | None=None) -> G.PartState | None:
    cls = inst['cls']
    if cls == 'clutter':
        pts = mask_points(inst['mask'], K, cam_pos, cam_R, TABLE_Z + 0.005)
        c = pts.mean(0)
        return G.PartState('clutter', 'clutter', np.array([c[0], c[1], TABLE_Z + 0.005]), np.eye(3), extra={})
    k = G.KIT[cls]
    if k['shape'] == 'washer':
        pts = mask_points(inst['mask'], K, cam_pos, cam_R, TABLE_Z + k['th'])
        c = pts.mean(0)
        return G.PartState(cls, cls, np.array([c[0], c[1], TABLE_Z + k['th'] / 2]), np.eye(3))
    if k['shape'] == 'nut':
        pts = mask_points(inst['mask'], K, cam_pos, cam_R, TABLE_Z + k['th'])
        c = pts.mean(0)
        rect = cv2.minAreaRect(pts.astype(np.float32) * 1000)
        w, h = rect[1]
        lo, hi = sorted((w, h))
        on_edge = lo < 0.75 * k['af'] * 1000 and hi > 1.4 * lo
        if on_edge:
            _cc = math.radians(rect[2]) + (0 if w < h else math.pi / 2)
            _dc = np.array([math.cos(_cc), math.sin(_cc), 0.0])
            _wc = mask_points(inst['mask'], K, cam_pos, cam_R, TABLE_Z + k['af'] * 0.55)
            c = _wc.mean(0)
            z = _dc
            x = np.array([0, 0, 1.0])
            y = np.cross(z, x)
            _ac = np.stack([x, y, z], 1)
            return G.PartState(cls, cls, np.array([c[0], c[1], TABLE_Z + k['af'] / 2]), _ac, extra={'on_edge': True})
        yaw = _bb(pts, k['af'])
        return G.PartState(cls, cls, np.array([c[0], c[1], TABLE_Z + k['th'] / 2]), _3(yaw))
    af, _xc = (k['af'], k['L'] + k['hh'])
    pts = mask_points(inst['mask'], K, cam_pos, cam_R, TABLE_Z + af / 2)
    c = pts.mean(0)
    p = pts - c
    _fc = p.T @ p / len(p)
    _lc, _mc = np.linalg.eigh(_fc)
    _dc = _mc[:, 1]
    s = p @ _dc
    length = s.max() - s.min()
    _tc = fixture is not None and min_fixture_dist(fixture, pts) < 0.015
    _ec = length < 0.6 * _xc and _lc[0] / max(_lc[1], 1e-12) > 0.35
    if force == 'lean_fit' and fixture is not None:
        fit = _z(cls, fixture, c, inst['mask'], K, cam_pos, cam_R)
        if os.environ.get('RCP_LEANSIZE', '0') == '1':
            for alt in ('bolt_m16x50', 'bolt_m24x70', 'bolt_m30x100'):
                if alt == cls:
                    continue
                _nc = _z(alt, fixture, c, inst['mask'], K, cam_pos, cam_R)
                if _nc is not None and (fit is None or _nc[2][1] > fit[2][1] + 0.05):
                    fit, cls = (_nc, alt)
        if fit is not None:
            return G.PartState(cls, cls, fit[0], fit[1], extra={'pose': 'leaning', 'lean_fit': fit[2]})
        force = 'lying'
    if force == 'lying':
        _tc = False
    elif force == 'standing' or ((_ec or length < 0.85 * _xc) and (not _tc)):
        _wc = mask_points(inst['mask'], K, cam_pos, cam_R, TABLE_Z + 0.5 * _xc)
        c = _wc.mean(0)
        _ac = np.array([[0, 0, 1.0], [0, 1.0, 0], [-1.0, 0, 0]])
        return G.PartState(cls, cls, np.array([c[0], c[1], TABLE_Z + 0.5 * _xc]), _ac, extra={'pose': 'standing'})
    _uc = p @ np.array([-_dc[1], _dc[0]])
    _sc = s < s.min() + 0.3 * length
    _qc = s > s.max() - 0.3 * length
    _zc = np.ptp(_uc[_sc]) if _sc.sum() > 3 else 0
    _yc = np.ptp(_uc[_qc]) if _qc.sum() > 3 else 0
    _oc = _dc if _yc >= _zc else -_dc
    if _tc:
        if fixture is not None:
            _ic, _jc = (c + _dc * s.max(), c + _dc * s.min())
            _gc, _hc = (min_fixture_dist(fixture, _ic[None]), min_fixture_dist(fixture, _jc[None]))
            _yc, _zc = (1.0, 0.0) if _gc > _hc else (0.0, 1.0)
            _oc = _dc if _yc >= _zc else -_dc
        _kc = _y(cls, fixture, c) if fixture is not None else None
        if _kc is not None:
            return G.PartState(cls, cls, _kc[0], _kc[1], extra={'pose': 'leaning'})
        _rc = math.radians(30.0)
        _bc = np.array([_oc[0] * math.sin(_rc), _oc[1] * math.sin(_rc), -math.cos(_rc)])
        _bc /= np.linalg.norm(_bc)
        _pc = c + _oc * (s.max() if _yc >= _zc else -s.min())
        centre = np.array([_pc[0], _pc[1], TABLE_Z + af / 2]) - _bc * (0.5 * k['L'])
        x = _bc
        y = np.cross(np.array([0, 0, 1.0]), x)
        y /= np.linalg.norm(y) + 1e-09
        z = np.cross(x, y)
        return G.PartState(cls, cls, centre, np.stack([x, y, z], 1), extra={'pose': 'leaning'})
    centre_xy = c + _dc * 0.5 * (s.max() + s.min())
    _vc = math.atan2(0.5 * (af - k['d']), 0.5 * k['L'] + 0.5 * _xc)
    x = np.array([_oc[0] * math.cos(_vc), _oc[1] * math.cos(_vc), math.sin(_vc)])
    y = np.array([-_oc[1], _oc[0], 0.0])
    y /= np.linalg.norm(y)
    z = np.cross(x, y)
    _ac = np.stack([x, y, z], 1)
    _0c = TABLE_Z + 0.5 * (af / 2 + k['d'] / 2) + 0.25 * (af - k['d']) * 0
    return G.PartState(cls, cls, np.array([centre_xy[0], centre_xy[1], _0c]), _ac, extra={'pose': 'lying'})

def _y(cls: str, fixture, c_xy):
    try:
        from rc_engine.tasks import tabletop as T
        from rc_engine.tasks.fixture import FIXTURE_SPEC, FixturePose, LEAN_FACE
    except Exception:
        return None
    part = T.KIT[cls]
    _2c = FixturePose(float(fixture[0]), float(fixture[1]), float(fixture[2]))
    _3c = _2c.to_local(c_xy)
    u = float(_3c[1] if LEAN_FACE % 2 == 0 else _3c[0])
    theta = T.tip_over_angle(part) + math.radians(T.LEAN_OVER_DEG[1])
    if os.environ.get('RCP_TEST_LEANMID') == '1':
        theta = T.tip_over_angle(part) + math.radians(0.5 * sum(T.LEAN_OVER_DEG))
    pos, quat = T.lean_pose(part, _2c, FIXTURE_SPEC, u, theta)
    _1c = np.zeros(9)
    import mujoco
    mujoco.mju_quat2Mat(_1c, quat)
    return (np.asarray(pos, float) - np.array([0, 0, 0.187]), _1c.reshape(3, 3))

def _z(cls: str, fixture, c_xy, mask, K, cp, cR):
    try:
        from rc_engine.tasks import tabletop as T
        from rc_engine.tasks.fixture import FIXTURE_SPEC, FixturePose, LEAN_FACE
        import mujoco
    except Exception:
        return None
    part = T.KIT[cls]
    _7c = FixturePose(float(fixture[0]), float(fixture[1]), float(fixture[2]))
    _8c = _7c.to_local(c_xy)
    u0 = float(_8c[1] if LEAN_FACE % 2 == 0 else _8c[0])
    m = mask.astype(bool)
    _ed, _dd = np.nonzero(m)
    if len(_dd) < 30:
        return None
    pad = 40
    x0, x1, y0, y1 = (max(0, _dd.min() - pad), min(m.shape[1], _dd.max() + pad), max(0, _ed.min() - pad), min(m.shape[0], _ed.max() + pad))
    _9c = m[y0:y1, x0:x1]
    _5c = np.linspace(0, 2 * math.pi, 16, endpoint=False)
    circ = np.stack([np.zeros_like(_5c), np.cos(_5c), np.sin(_5c)], 1)
    L = part.length + part.head_height

    def body_pts(a, b, r, n):
        return np.concatenate([circ * r + np.array([x, 0, 0]) for x in np.linspace(a, b, n)])
    shank = body_pts(part.tip_x, part.under_head_x, 0.5 * part.diameter, 5)
    head = body_pts(part.under_head_x, 0.5 * L, 0.5 * part.across_flats / math.cos(math.pi / 6), 3)
    best = None
    for _6c in (-0.004, 0.0, 0.004):
        for _cd in range(27, 66):
            pos, quat = T.lean_pose(part, _7c, FIXTURE_SPEC, u0 + _6c, math.radians(_cd))
            _4c = np.zeros(9)
            mujoco.mju_quat2Mat(_4c, quat)
            _4c = _4c.reshape(3, 3)
            pos = np.asarray(pos, float) - np.array([0, 0, 0.187])
            _bd = np.zeros(_9c.shape, np.uint8)
            for pts in (shank, head):
                uv = project(K, cp, cR, pos + pts @ _4c.T) - np.array([x0, y0])
                cv2.fillConvexPoly(_bd, cv2.convexHull(uv.astype(np.float32)).astype(np.int32), 1)
            _ad = _bd.astype(bool)
            iou = float((_ad & _9c).sum()) / max(1, float((_ad | _9c).sum()))
            if best is None or iou > best[0]:
                best = (iou, _cd, pos, _4c)
    iou, _cd, pos, _4c = best
    if os.environ.get('RCP_DBGLEAN'):
        print(f'[dbg] lean fit {cls}: best tilt {_cd} iou {iou:.3f} u0 {u0:.3f}')
    if iou < float(os.environ.get('RCP_LEANFIT_MIN', '0.45')) or (_cd >= 64 and iou < 0.6):
        return None
    return (pos, _4c, (_cd, round(iou, 3)))

def min_fixture_dist(fixture, pts: np.ndarray) -> float:
    _jd = np.array([G.to_local(fixture, p) for p in pts[::max(1, len(pts) // 200)]])
    _hd, _id = (0.5 * SPEC['footprint'][0] * MM, 0.5 * SPEC['footprint'][1] * MM)
    _fd = np.clip(np.abs(_jd[:, 0]) - _hd, 0, None)
    _gd = np.clip(np.abs(_jd[:, 1]) - _id, 0, None)
    return float(np.min(np.hypot(_fd, _gd)))

def _2(K, cp, cR, centre3, r_in: float, r_out: float, shape) -> np.ndarray:

    def disc(r):
        ring = np.array([centre3 + np.array([r * math.cos(a), r * math.sin(a), 0]) for a in np.linspace(0, 2 * math.pi, 24)])
        uv = project(K, cp, cR, ring)
        m = np.zeros(shape, np.uint8)
        cv2.fillConvexPoly(m, cv2.convexHull(uv.astype(np.float32)).astype(np.int32), 1)
        return m.astype(bool)
    out = disc(r_out)
    if r_in > 0:
        out &= ~disc(r_in)
    return out

def _hb(lab, K, cp, cR, seat, frac: float=0.5, washer: bool=False, ignore_robot: bool=False) -> bool:
    if seat.kind == 'hole_vertical' and (not washer):
        m = _2(K, cp, cR, np.array([seat.xy[0], seat.xy[1], seat.top_z + 0.005]), 0, seat.diameter / 2 * 0.6, lab.shape)
    elif seat.kind == 'hole_vertical':
        m = _2(K, cp, cR, np.array([seat.xy[0], seat.xy[1], seat.top_z + 0.003]), 0.019, 0.028, lab.shape)
    else:
        a = seat.across_flats / 2
        m = _2(K, cp, cR, np.array([seat.xy[0], seat.xy[1], seat.top_z + 0.01]), 0.5 * a, 0.85 * a, lab.shape)
        frac = min(frac, 0.25)
    if ignore_robot:
        _kd = m & (lab != 2)
        if _kd.sum() < max(4, 0.2 * m.sum()):
            return False
        m = _kd
    if m.sum() < 4:
        return False
    return float((lab[m] >= CLASS_OFFSET).mean()) > frac
_p = {'bolt_m16x50': 0.06, 'bolt_m24x70': 0.085, 'bolt_m30x100': 0.1187}

def _fb(insts: list, K, cp, cR) -> list:
    for inst in insts:
        if not inst['cls'].startswith('bolt'):
            continue
        pts = mask_points(inst['mask'], K, cp, cR, TABLE_Z + 0.015)
        if len(pts) < 8:
            continue
        w, h = cv2.minAreaRect(pts.astype(np.float32) * 1000)[1]
        lo, hi = sorted((w, h))
        inst['dims_mm'] = (round(hi, 1), round(lo, 1))
        inst['cls'] = 'bolt_m16x50' if lo < 37.5 else 'bolt_m24x70' if lo < 48.0 else 'bolt_m30x100'
    return insts
_c = {'plain': (46.0, 54.5), 'robust': (44.5, 56.5) if os.environ.get('RCP_NUTCUT3', '1') == '1' else (46.0, 54.5)}
_k = ['plain']

def _gb(insts: list, K, cp, cR) -> list:
    for inst in insts:
        if inst['cls'] not in ('nut_m24', 'nut_m30', 'nut_m36', 'clutter'):
            continue
        pts = mask_points(inst['mask'], K, cp, cR, TABLE_Z + 0.01)
        if len(pts) < 8:
            continue
        w, h = cv2.minAreaRect(pts.astype(np.float32) * 1000)[1]
        lo, hi = sorted((w, h))
        inst['dims_mm'] = (round(hi, 1), round(lo, 1))
        if hi / max(lo, 1e-06) > 1.45:
            continue
        if lo < 37.5:
            inst['cls'] = 'clutter'
        elif lo < 39.5 and inst['cls'] == 'clutter':
            pass
        else:
            _ld, _md = _c.get(_k[0], _c['plain'])
            inst['cls'] = 'nut_m24' if lo < _ld else 'nut_m30' if lo < _md else 'nut_m36'
    if os.environ.get('RCP_REALNUT30', '0') == '1':
        for inst in insts:
            if inst['cls'] in ('nut_m24', 'nut_m36'):
                inst['cls'] = 'nut_m30'
    return insts
_b = np.array([-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307])
_q = np.array([-0.5729, -1.8367, 1.9775, -1.935, -1.1251, 1.8863 - 7 * math.pi / 8])

def _ab(img, lab, robot) -> tuple[set, tuple | None]:
    best = None
    for q in (_b, _q, _q + np.array([0, 0, 0, 0, 0, -0.4])):
        if best is not None and best[1] > 0.9:
            break
        _pd, _od = robot.wrist_cam(q)
        fx, iou = _8(img, lab, robot.K_wrist, _pd, _od)
        if fx is not None and (best is None or iou > best[1]):
            best = (fx, iou, _pd, _od)
    if best is None or best[1] < 0.85:
        return (set(), None)
    fx, _nd, _pd, _od = best
    out = set()
    S = G.seats(fx)
    K = robot.K_wrist
    for _rd, st in S.items():
        if _rd == 'tray':
            _qd = np.zeros(lab.shape, bool)
            corners = [G.to_world(fx, (x * MM, y * MM)) for x, y in ((SPEC['tray']['inner_x'][0], SPEC['tray']['inner_y'][0]), (SPEC['tray']['inner_x'][1], SPEC['tray']['inner_y'][0]), (SPEC['tray']['inner_x'][1], SPEC['tray']['inner_y'][1]), (SPEC['tray']['inner_x'][0], SPEC['tray']['inner_y'][1]))]
            uv = project(K, _pd, _od, np.array([[c[0], c[1], st.floor_z] for c in corners]))
            m = np.zeros(lab.shape, np.uint8)
            cv2.fillConvexPoly(m, cv2.convexHull(uv.astype(np.float32)).astype(np.int32), 1)
            _qd = m.astype(bool)
            if _qd.sum() and (lab[_qd] >= CLASS_OFFSET).sum() > 40:
                out.add('tray')
            continue
        if _hb(lab, K, _pd, _od, st, ignore_robot=True):
            out.add(_rd)
        elif st.kind == 'hole_vertical' and _hb(lab, K, _pd, _od, st, frac=0.4, washer=True, ignore_robot=True):
            out.add(_rd + ':washer')
    return (out, fx)

def get_image(obs: dict, cam: str, goal: bool=False) -> np.ndarray:
    _ud = 'goal_np' if goal else 'images_np'
    if _ud in obs and cam in obs[_ud]:
        return obs[_ud][cam]
    _td = obs.setdefault('_decoded', {})
    k = ('goal' if goal else 'img', cam)
    if k not in _td:
        import base64
        raw = base64.b64decode((obs['goal'] if goal else obs['images'])[cam])
        _sd = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        _td[k] = cv2.cvtColor(_sd, cv2.COLOR_BGR2RGB)
    return _td[k]
_r = {'nut_m24': 39.5, 'nut_m30': 51.0, 'nut_m36': 60.0, 'bolt_m16x50': 29.0, 'bolt_m24x70': 43.0, 'bolt_m30x100': 53.5}

def _5(goals: list, table: dict, log=print) -> list:
    import itertools
    by_seat = {}
    for n, seat in goals:
        by_seat.setdefault(seat, []).append(n)
    if all((len(v) == 1 or seat not in G.SEAT_PART for seat, v in by_seat.items())):
        return goals
    used = {seat for seat, v in by_seat.items() if len(v) == 1}
    new_seat = {}
    for seat, names in by_seat.items():
        if len(names) == 1 or seat not in G.SEAT_PART:
            continue
        shape = G.KIT[G.SEAT_PART[seat]]['shape']
        free = sorted([s for s in G.SEAT_PART if s not in used and G.KIT[G.SEAT_PART[s]]['shape'] == shape], key=lambda s: _r.get(G.SEAT_PART[s], 0))

        def size(n):
            d = table[n].extra.get('dims_mm') if n in table else None
            if not d:
                return _r.get(table[n].part_id, 0) if n in table else 0
            return d[0] - 7.0 if d[0] / max(d[1], 1e-06) > 1.45 else d[1]
        names_s = sorted(names, key=size)
        if len(free) < len(names_s):
            continue
        best = min(itertools.combinations(free, len(names_s)), key=lambda c: sum((abs(size(n) - _r.get(G.SEAT_PART[s_], 0)) for n, s_ in zip(names_s, c))))
        for n, s_ in zip(names_s, best):
            new_seat[n] = s_
            used.add(s_)
            if n in table and table[n].part_id != G.SEAT_PART[s_]:
                table[n].part_id = G.SEAT_PART[s_]
        log(f'[perc] seat clash on {seat}: {[(n, round(size(n), 1)) for n in names_s]} -> {list(best)}')
    return [(n, new_seat.get(n, seat)) for n, seat in goals]
GATE_CYAN, GATE_GREY = (0.5, 0.3)

def _1(q, margin_deg: float=8.0) -> bool:
    from .robot import HOME_Q
    m = math.radians(margin_deg)
    return abs(q[0] - HOME_Q[0]) < math.radians(90) - m and math.radians(-160) + m < q[2] < math.radians(-30) - m

def _0(robot, q0, q1, margin: float=0.05, n: int=16) -> bool:
    q0, q1 = (np.asarray(q0, float), np.asarray(q1, float))
    return all((robot.box_margin(q0 + (q1 - q0) * k / n) > margin for k in range(1, n + 1)))

class Perceiver:

    def __init__(self, robot, segmenter, log=print):
        self.robot = robot
        self.seg = segmenter
        self.log = log
        self.debug = {}
        self.goal_spec = None
        self.registry = {}
        self.ordered = False
        self.goal_last = {}
        self.goal_episode = None
        self._inst_centroid = {}

    def _lc_on(self, what: str='') -> bool:
        if os.environ.get('RCP_LEARNCORR', '0') != '1' or self.robot.real_cam:
            return False
        if what and os.environ.get('RCP_LC_' + what, '1') != '1':
            return False
        from . import learncorr
        return learncorr.get() is not None

    def _lc_part(self, img, K, cp, cR, st, far: bool, tag: str=''):
        try:
            from . import learncorr
            info = learncorr.correct_part(learncorr.get(), img, K, cp, cR, st, TABLE_Z, far=far)
            if info is not None:
                self.log(f'[lc] {tag or st.name} {st.part_id} {('survey' if far else 'close')}: {info}')
            return info
        except Exception as exc:
            self.log(f'[lc] part correction skipped: {exc!r}'[:200])
            return None

    def _lc_fixture(self, img, K, cp, cR, fixture, far: bool):
        try:
            from . import learncorr
            _vd, info = learncorr.correct_fixture(learncorr.get(), img, K, cp, cR, fixture, TABLE_Z, far=far)
            self.log(f'[lc] fixture {('survey' if far else 'close')}: {np.round(fixture, 4).tolist()} -> {np.round(_vd, 4).tolist()} {info}')
            return (_vd, info)
        except Exception as exc:
            self.log(f'[lc] fixture correction skipped: {exc!r}'[:200])
            return (fixture, None)

    def look(self, obs):
        q = np.array(obs['proprio']['joint_pos'])
        img = get_image(obs, 'wrist')
        _yd = self.seg(img)
        _xd, _wd = self.robot.wrist_cam(q)
        return (img, _yd, _xd, _wd)

    def colour_gate(self, obs) -> None:
        seg = self.seg
        if hasattr(seg, 'robust'):
            _k[0] = seg.active
        if not hasattr(seg, 'robust') or seg.mode != 'auto' or getattr(self, '_gate_ep', None) == obs.get('episode_id'):
            return
        self._gate_ep = obs.get('episode_id')
        img = get_image(obs, 'wrist')
        _0d = seg.robust(img)
        h = _cb(img)
        _zd = _0d == 1
        pt = _0d >= CLASS_OFFSET
        cyan = float(_4(img, h)[_zd].mean()) if _zd.sum() > 200 else 0.0
        grey = float(_db(img, h)[pt].mean()) if pt.sum() > 100 else 1.0
        seg.active = 'plain' if cyan > GATE_CYAN and grey > GATE_GREY else 'robust'
        _k[0] = seg.active
        self.log(f'[perc] colour gate: fixture cyan {cyan:.2f} parts grey {grey:.2f} -> {seg.active} segmenter')

    def _first_view_enough(self, mentions, parts) -> bool:
        if not mentions or getattr(self, '_want_survey2', False):
            return False
        kinds = {}
        for n, p in parts.items():
            if p.part_id in G.TARGET_PARTS:
                k = G.KIT[p.part_id]['shape']
                kinds[k] = kinds.get(k, 0) + 1
        for m in mentions:
            if m['kind'] == 'any' or m.get('mod') is not None or m.get('count', 1) > 1 or m.get('exclude') or m.get('not_mod') or (kinds.get(m['kind'], 0) != 1):
                return False
        self.log('[perc] first survey sees every named part: second survey skipped')
        return True

    def initial(self, agent, obs):
        from . import task_parse, views
        mentions = task_parse.parse(obs.get('instruction', ''))
        self.last_mentions = mentions
        self.log(f'[perc] instruction: {obs.get('instruction')!r} -> {[(m['kind'], m['mod'], m['dest']) for m in mentions]}')
        if not mentions:
            self.log('[perc] instruction parsed to no goals: the goal view decides')
        _af = False
        if os.environ.get('RCP_HOMESURVEY', '0') == '1' and obs.get('step', 0) == 0 and (not self.robot.real_cam) and mentions and (not getattr(self, '_want_survey2', False)):
            try:
                self.colour_gate(obs)
                _5d, _8d, _3d, _2d = self.look(obs)
                _1d = self.robot.K_wrist
                _4d, _7d = _8(_5d, _8d, _1d, _3d, _2d)
                if _4d is not None and _7d >= float(os.environ.get('RCP_HOMESURVEY_IOU', '0.975')):
                    from . import plausible as _pl
                    _6d = _gb(_fb(part_instances(_8d), _1d, _3d, _2d), _1d, _3d, _2d)
                    _6d = _pl.filter_instances(_6d, _1d, _3d, _2d, _4d, log=lambda *a_, **k_: None, lab=_8d)
                    _9d = {}
                    for _i, inst in enumerate(sorted(_6d, key=lambda d: -d['px'])):
                        st = _6(inst, _1d, _3d, _2d, _4d)
                        if st is not None and 0.3 <= st.pos[0] <= 1.02 and (-0.62 <= st.pos[1] <= 0.32):
                            _9d[f'{inst['cls']}#{_i}'] = st
                    _af = self._first_view_enough(mentions, _9d)
                self.log(f'[perc] home view: fixture iou {_7d:.3f}, ' + ('enough: no survey trip' if _af else 'survey needed'))
            except Exception as exc:
                self.log(f'[perc] home view check failed: {exc!r}'[:160])
                _af = False
        if self.robot.real_cam and os.environ.get('RCP_REALFIX', '0') == '1' and (obs.get('step', 0) == 0):
            _rfx = (G.NOMINAL[0] - 0.021, G.NOMINAL[1] - 0.002, G.NOMINAL[2])
            self._real_fix = (obs.get('episode_id'), _rfx)
            try:
                from .robot import HOME_Q as _rfh
                if float(np.max(np.abs(np.array(obs['proprio']['joint_pos'], float) - _rfh))) < 0.01:
                    self.colour_gate(obs)
                    self._gate_ep = None
                    _rfi, _rfl, _rfp, _rfr = self.look(obs)
                    _rff, _rfu = _8(_rfi, _rfl, self.robot.K_wrist, _rfp, _rfr)
                    if _rff is not None and math.hypot(_rff[0] - G.NOMINAL[0], _rff[1] - G.NOMINAL[1]) < math.hypot(_rff[0] - _rfx[0], _rff[1] - _rfx[1]):
                        self._real_fix = (obs.get('episode_id'), G.NOMINAL)
                    self.log(f"[perc] real arm: home fit {(np.round(_rff, 4) if _rff else None)} iou {_rfu:.3f}: fixture taken at the {('nominal' if self._real_fix[1] is G.NOMINAL else 'recorded')} pose")
                else:
                    self.log('[perc] real arm: not at home at step 0: fixture taken at the recorded pose')
            except Exception as exc:
                self.log(f'[perc] real arm: home fit failed ({exc!r}): fixture taken at the recorded pose'[:160])
        if not _af:
            yield agent.motion.joint_move(views.survey_q(self.robot), grip=1.0)
            obs = (yield from agent.wait_obs())
        self.colour_gate(obs)
        img, _re, _ge, _be = self.look(obs)
        K = self.robot.K_wrist
        fixture, iou = _8(img, _re, K, _ge, _be)
        if self.robot.real_cam and fixture is not None and (math.hypot(fixture[0] - G.NOMINAL[0], fixture[1] - G.NOMINAL[1]) > 0.06):
            self.log(f'[perc] real camera puts the fixture at {np.round(fixture, 4)}: not the real cell, model camera')
            self.robot.set_real_camera(False)
            img, _re, _ge, _be = self.look(obs)
            K = self.robot.K_wrist
            fixture, iou = _8(img, _re, K, _ge, _be)
        if self.robot.real_cam:
            _rfs = getattr(self, '_real_fix', None)
            _rfs = _rfs[1] if _rfs is not None and _rfs[0] == obs.get('episode_id') and (os.environ.get('RCP_REALFIX', '0') == '1') else G.NOMINAL
            self.log(f"[perc] real arm: fixture fit {(np.round(fixture, 4) if fixture else None)} iou {iou:.3f}; using the {('nominal' if _rfs is G.NOMINAL else 'recorded')} pose")
            fixture = _rfs
        _te = None
        if fixture is not None and self._lc_on('FIX'):
            fixture, _te = self._lc_fixture(img, K, _ge, _be, fixture, far=True)
        _le = getattr(self, '_fixture_fine', None)
        if not self.robot.real_cam and os.environ.get('RCP_RETARGET', '0') == '1' and (_le is not None) and (_le[0] == obs.get('episode_id')) and (fixture is not None) and (math.hypot(fixture[0] - _le[1][0], fixture[1] - _le[1][1]) < 0.006) and (abs(fixture[2] - _le[1][2]) < math.radians(1.5)):
            self.log(f'[perc] survey fixture {np.round(fixture, 4)} -> close-look fixture {np.round(_le[1], 4)}')
            fixture = tuple(_le[1])
        self.fixture = fixture
        self.log(f'[perc] fixture {(np.round(fixture, 4) if fixture else None)} iou {iou:.3f}')
        if fixture is None:
            fixture = G.NOMINAL
        parts = {}
        self._inst_centroid = {}
        _pe = _gb(_fb(part_instances(_re), K, _ge, _be), K, _ge, _be)
        from . import plausible
        _pe = plausible.filter_instances(_pe, K, _ge, _be, fixture, log=self.log, lab=_re)
        _ne = _cb(img)
        dropped = 0
        for inst in sorted(_pe, key=lambda d: -d['px']):
            st = _6(inst, K, _ge, _be, fixture)
            if st is None:
                continue
            if self.robot.real_cam and (not _eb(inst, _ne, K, _ge, st.pos)):
                dropped += 1
                continue
            if self._lc_on('FAR') and st.part_id in G.TARGET_PARTS:
                _df, _bf = np.nonzero(inst['mask'])
                inside = _bf.min() > 2 and _df.min() > 2 and (_bf.max() < IMG_W - 3) and (_df.max() < IMG_H - 3)
                _ue = self._lc_part(img, K, _ge, _be, st, far=True, tag=inst['cls']) if inside else None
                if _ue is not None and _ue['ok'] and _ue.get('yaw_ok') and (_ue['exp'] == 0):
                    st.extra['lc_ok'] = True
            st.extra['dims_mm'] = inst.get('dims_mm')
            name = inst['cls']
            i = 1
            while name in parts:
                i += 1
                name = f'{inst['cls']}#{i}'
            st.name = name
            st.conf = inst['px'] * inst['purity']
            if not (0.3 <= st.pos[0] <= 1.02 and -0.62 <= st.pos[1] <= 0.32):
                continue
            parts[name] = st
            self._inst_centroid[name] = inst['centroid']
        if os.environ.get('RCP_SURVEY2', '1') == '1' and (self.goal_episode != obs.get('episode_id') or getattr(self, '_want_survey2', False)) and (not (os.environ.get('RCP_S2SKIP', '1') == '1' and self._first_view_enough(mentions, parts))):
            self._want_survey2 = False
            _1e = views.survey_q(self.robot, views.SURVEY2_TCP)
            yield agent.motion.joint_move(_1e, grip=1.0)
            _xe = (yield from agent.wait_obs())
            _oe, _se, _he, _ce = self.look(_xe)
            _qe = _gb(_fb(part_instances(_se), K, _he, _ce), K, _he, _ce)
            _qe = plausible.filter_instances(_qe, K, _he, _ce, fixture, log=self.log, lab=_se)
            _me = _cb(_oe)
            added = []
            for inst in sorted(_qe, key=lambda d: -d['px']):
                st = _6(inst, K, _he, _ce, fixture)
                if st is None or not (0.3 <= st.pos[0] <= 1.02 and -0.62 <= st.pos[1] <= 0.32):
                    continue
                if self.robot.real_cam and (not _eb(inst, _me, K, _he, st.pos)):
                    dropped += 1
                    continue
                if not (st.pos[0] < 0.5 or st.pos[1] > 0.18):
                    continue
                near = [n_ for n_, p in parts.items() if np.linalg.norm(p.pos[:2] - st.pos[:2]) < (0.08 if p.part_id == st.part_id else 0.04)]
                _fe = inst['px'] * inst['purity']
                if near:
                    if len(near) == 1 and _fe > 1.5 * (parts[near[0]].conf or 0) and (os.environ.get('RCP_S2REPL', '1') == '1'):
                        self.log(f'[perc] second survey replaces {near[0]} ({parts[near[0]].conf:.0f}) by {inst['cls']} ({_fe:.0f})')
                        del parts[near[0]]
                        self._inst_centroid.pop(near[0], None)
                    else:
                        continue
                if min_fixture_dist(fixture, st.pos[None, :2]) <= 0.0:
                    continue
                name = inst['cls']
                i = 1
                while name in parts:
                    i += 1
                    name = f'{inst['cls']}#{i}'
                st.name = name
                st.conf = inst['px'] * inst['purity']
                parts[name] = st
                added.append(name)
            if added:
                self.log(f'[perc] second survey adds {added}')
        if dropped:
            self.log(f'[perc] real arm: dropped {dropped} blobs that cannot be printed parts (tape, glare, fingers)')
        if os.environ.get('RCP_SIDECAM', '0') == '1':
            yield from self._side_probe(agent, obs, fixture, parts)
            if os.environ.get('RCP_MV2', '0') == '1' and getattr(self, 'side', None) is not None:
                self.side.snapshot(self.robot)
            if os.environ.get('RCP_GOALSIDE', '0') == '1' and getattr(self, 'side', None) is not None:
                self._goalside(obs, fixture, parts)
        self.log(f'[perc] parts {[(n, np.round(p.pos, 3).tolist(), p.extra.get('pose')) for n, p in parts.items()]}')
        _8e = project(K, _ge, _be, _9(fixture, np.array([[x, y, _l[2]] for x, y in ((_l[0][0], _l[1][0]), (_l[0][1], _l[1][0]), (_l[0][1], _l[1][1]), (_l[0][0], _l[1][1]))])))
        _7e = np.zeros(_re.shape, np.uint8)
        cv2.fillConvexPoly(_7e, cv2.convexHull(_8e.astype(np.float32)).astype(np.int32), 1)
        for n, p in parts.items():
            c = self._inst_centroid.get(n)
            _ye = False
            if c is not None and _7e[int(np.clip(c[1], 0, IMG_H - 1)), int(np.clip(c[0], 0, IMG_W - 1))]:
                _9e = backproject_plane(K, _ge, _be, np.array([c]), TABLE_Z + _l[2])[0, :2]
                _we = G.to_local(fixture, _9e)
                _ye = _l[0][0] + 0.01 < _we[0] < _l[0][1] - 0.01 and _l[1][0] + 0.01 < _we[1] < _l[1][1] - 0.01
            if _ye or min_fixture_dist(fixture, p.pos[None, :2]) <= 0.0:
                p.extra['on_fixture'] = True
        if os.environ.get('RCP_MV2', '0') == '1' and getattr(self, 'side', None) is not None:
            self._side_sizes(obs, fixture, parts)
        if os.environ.get('RCP_EPMEM', '0') == '1':
            mem = self._epmem(obs.get('episode_id'))
            self._step = int(obs.get('step', 0))
            gh = [n for n in parts if not parts[n].extra.get('on_fixture') and mem.is_ghost(parts[n])]
            live = [n for n in parts if not parts[n].extra.get('on_fixture') and n not in gh and (parts[n].part_id in G.TARGET_PARTS)]
            for n in gh:
                if not live and mem.revive(parts[n]):
                    self.log(f'[mem] {n} matches a ghost but nothing else is left: one more try')
                    continue
                self.log(f'[mem] {n} at {np.round(parts[n].pos[:2], 3).tolist()} matches a ghost: not a table part')
                del parts[n]
            mem.observe(parts, self._step)
        _2e = self.registry if self.goal_episode == obs.get('episode_id') else {}
        for n, p in parts.items():
            for _3e, _4e in _2e.items():
                if np.linalg.norm(_4e.pos[:2] - p.pos[:2]) < 0.03 and _4e.part_id in G.KIT and (p.part_id in G.KIT) and (G.KIT[_4e.part_id]['shape'] == G.KIT[p.part_id]['shape']) and (_4e.part_id != p.part_id):
                    self.log(f'[perc] identity lock: {n} keeps type {_4e.part_id} (survey said {p.part_id})')
                    p.part_id = _4e.part_id
                    break
        self.registry = {n: G.PartState(n, p.part_id, p.pos.copy(), p.rot.copy()) for n, p in parts.items()}
        step = int(obs.get('step', 0))
        if self.goal_spec is None or self.goal_episode != obs.get('episode_id'):
            table = {n: p for n, p in parts.items() if not p.extra.get('on_fixture')}
            goals = task_parse.resolve(mentions, table, fixture, alt=getattr(self, 'variant', 0) == 1)
            self.ordered = any((m.get('ordered') for m in mentions))
            goals = task_parse.apply_seat_words(obs.get('instruction', ''), goals, table)
            goals = self.merge_goal_view(obs, goals, table)
            if not goals and os.environ.get('RCP_WORDFIX', '0') == '1':
                goals = task_parse.scene_fallback(table)
                if goals:
                    self.log(f'[perc] no goal from text or goal view: one washer and one bolt -> {goals}')
            goals = _5(goals, table, self.log)
            if os.environ.get('RCP_GOALSIDE', '0') == '1':
                goals = (yield from self._gs_swap(agent, goals, table))
            self.goal_spec = [(seat, table[n].part_id) for n, seat in goals]
            if os.environ.get('RCP_F1', '1') == '1':
                self.goal_last = {k_: table[n].pos.copy() for k_, (n, seat) in enumerate(goals)}
            else:
                self.goal_last = {seat: table[n].pos.copy() for n, seat in goals}
            self.goal_episode = obs.get('episode_id')
        elif self._clear_all(mentions):
            ca0 = getattr(self, '_ca_first', None)
            if ca0 is None or getattr(self, '_ca_ep', None) != obs.get('episode_id'):
                ca0 = self._ca_first = [p.pos.copy() for p in parts.values() if not p.extra.get('on_fixture') and p.part_id in G.TARGET_PARTS]
                self._ca_ep = obs.get('episode_id')
            goals = [(n, 'tray') for n, p in parts.items() if not p.extra.get('on_fixture') and p.part_id in G.TARGET_PARTS and (not (os.environ.get('RCP_PFIX', '0') == '1' and os.environ.get('RCP_GOALSIDE', '0') == '1' and (p.extra.get('gs') == 'stay') and (not any((np.linalg.norm(p.pos[:2] - q_[:2]) < 0.04 for q_ in ca0)))))]
            goals.sort(key=lambda g: (G.KIT[parts[g[0]].part_id]['shape'] != 'bolt', g[0]))
            self.log(f'[mem] clear-all task: goals re-resolved from the current map')
        else:
            goals = []
            seats = G.seats(fixture)
            used = set()
            _ke = os.environ.get('RCP_F1', '1') == '1'
            for gk, (seat, pid) in enumerate(self.goal_spec):
                _ve = gk if _ke else seat
                table = [n for n, p in parts.items() if not p.extra.get('on_fixture') and n not in used and (p.part_id in G.KIT) and (G.KIT[p.part_id]['shape'] == G.KIT[pid]['shape']) and (not (os.environ.get('RCP_GOALSIDE', '0') == '1' and p.extra.get('gs') == 'stay'))]
                _ie = [n for n in table if parts[n].part_id == pid]
                last = self.goal_last.get(_ve)
                _0e = os.environ.get('RCP_MV2', '0') == '1' and (seat, pid) in (getattr(agent, '_placed', None) or set())
                if last is not None and (not _0e):
                    near = [n for n in table if np.linalg.norm(parts[n].pos[:2] - last[:2]) < 0.03]
                    if near and (not _ie):
                        _ie = near
                occupied = seat in seats and seat != 'tray' and _hb(_re, K, _ge, _be, seats[seat])
                if occupied and (not _ie) and (os.environ.get('RCP_SEATB', '1') == '1'):
                    _6e = []
                    for n_, _ze in parts.items():
                        if n_ in used or not _ze.extra.get('on_fixture') or _ze.part_id not in G.KIT or (G.KIT[_ze.part_id]['shape'] != G.KIT[pid]['shape']):
                            continue
                        _de = self._inst_centroid.get(n_)
                        _ae = False
                        if _de is not None:
                            for _5e in seats.values():
                                if _5e.kind == 'tray':
                                    continue
                                _cf = backproject_plane(K, _ge, _be, np.array([_de]), _5e.top_z + 0.01)[0, :2]
                                if np.linalg.norm(_cf - _5e.xy[:2]) < 0.02:
                                    _ae = True
                                    break
                        if not _ae:
                            _6e.append(n_)
                    if _6e:
                        ref = last[:2] if last is not None else seats[seat].xy[:2]
                        n_ = min(_6e, key=lambda m: np.linalg.norm(parts[m].pos[:2] - ref))
                        parts[n_].extra.pop('on_fixture', None)
                        _ie = [n_]
                        self.log(f'[perc] {seat} looks occupied but {n_} ({parts[n_].extra.get('pose')}) is on the fixture off any seat: it is the {pid} still to place')
                if occupied and (not _ie) and table and (os.environ.get('RCP_SEATC', '1') == '1'):
                    others = sum((1 for k2, (s2, p2) in enumerate(self.goal_spec) if k2 != gk and p2 in G.KIT and (G.KIT[p2]['shape'] == G.KIT[pid]['shape'])))
                    _ee = [n_ for n_ in table if parts[n_].part_id == pid or parts[n_].extra.get('pose') == 'leaning']
                    if len(table) > others and _ee:
                        ref = last[:2] if last is not None else seats[seat].xy[:2] if seat in seats else np.zeros(2)
                        n_ = min(_ee, key=lambda m: np.linalg.norm(parts[m].pos[:2] - ref))
                        _ie = [n_]
                        self.log(f'[perc] {seat} looks occupied but {n_} ({parts[n_].part_id}, {parts[n_].extra.get('pose')}) is still on the table: not done')
                if occupied and (not _ie):
                    ok = (yield from self.verify_seat(agent, seats[seat], pid=pid))
                    if ok:
                        self.log(f'[perc] {seat} verified occupied (close look) and no {pid} on the table: goal done')
                        continue
                    self.log(f'[perc] {seat} looked occupied but the close look disagrees: not done')
                if occupied:
                    self.log(f'[perc] {seat} looks occupied but a {pid} is still on the table: not done')
                if not _ie:
                    for n in sorted(table, key=lambda m: np.linalg.norm(parts[m].pos[:2] - (last[:2] if last is not None else parts[m].pos[:2]))):
                        if any((n == g[0] for g in goals)):
                            continue
                        st = (yield from self.refine(agent, parts[n]))
                        if st.part_id == pid:
                            parts[n] = st
                            _ie = [n]
                            self.log(f'[perc] close look: {n} is {pid}')
                            break
                if not _ie and last is not None:
                    n = f'{pid}@last'
                    _2e = min(self.registry.values(), key=lambda r: np.linalg.norm(r.pos[:2] - last[:2]), default=None)
                    rot = _2e.rot if _2e is not None and _2e.part_id == pid else np.eye(3)
                    parts[n] = G.PartState(n, pid, last.copy(), rot, conf=0.1, extra={'unseen': True})
                    _ie = [n]
                    self.log(f'[perc] {pid} not seen: searching at its last place {np.round(last, 3).tolist()}')
                if not _ie:
                    self._want_survey2 = True
                    continue
                n = _ie[0]
                parts[n].part_id = pid
                self.goal_last[_ve] = parts[n].pos.copy()
                used.add(n)
                goals.append((n, seat))
        if os.environ.get('RCP_GOALSIDE', '0') == '1' and (not goals) and self.goal_spec and (self.goal_episode == obs.get('episode_id')):
            goals = (yield from self._gs_reopen(agent, parts))
        self.log(f'[perc] goals {goals}')
        _no_fix = ('tray', 'on') if os.environ.get('RCP_WASHFIX', '0') == '1' and (not self.robot.real_cam) else ('tray',)
        if any((seat not in _no_fix for _n, seat in goals)) and (not getattr(self, '_fixture_refined', None) == obs.get('episode_id')):
            if _te is not None and _te.get('strong') and self._lc_on('FIXSKIP'):
                self.log('[lc] fixture: confident from this view, no fixture close look')
                self._fixture_refined = obs.get('episode_id')
                self._fixture_fine = (obs.get('episode_id'), tuple(fixture))
            else:
                _je = fixture
                fixture = (yield from self.refine_fixture(agent, fixture))
                self._fixture_refined = obs.get('episode_id')
                if fixture is not _je:
                    self._fixture_fine = (obs.get('episode_id'), tuple(fixture))
        self.debug.update(survey=(img, _re), fixture=fixture, parts=parts)
        return G.World(fixture, parts, goals)

    def _goalside(self, obs, fixture, parts) -> None:
        try:
            res = self.side.goal_residual(obs, fixture, self.robot, [_b, _q, _q + np.array([0, 0, 0, 0, 0, -0.4])])
        except Exception as exc:
            self.log(f'[goalside] failed: {exc!r}')
            res = None
        self.goalres = res
        if res is None:
            self.log('[goalside] side views cannot judge')
            return
        self.log('[goalside] residual ' + str([(r['cam'], r['kind'], r['px'], r['xy'].tolist(), r['on_fixture']) for r in res]))
        ext = [r for r in res if r['kind'] == 'extra' and (not r['on_fixture'])]
        for n, p in parts.items():
            if p.part_id not in G.KIT or min_fixture_dist(fixture, p.pos[None, :2]) <= 0.0:
                continue
            d = [float(np.linalg.norm(r['xy'] - p.pos[:2])) for r in ext]
            p.extra['gs'] = 'move' if d and min(d) < 0.06 else 'stay' if not d or min(d) > 0.1 else None
        self.log('[goalside] ' + str({n: p.extra.get('gs') for n, p in parts.items() if 'gs' in p.extra}))

    def _gs_swap(self, agent, goals, table):
        out = []
        claimed = {n for n, _s in goals}
        for n, seat in goals:
            p = table.get(n)
            if p is None or p.extra.get('gs') != 'stay':
                out.append((n, seat))
                continue
            _hf = G.KIT[G.SEAT_PART[seat]]['shape'] if seat in G.SEAT_PART else G.KIT.get(p.part_id, {}).get('shape')
            _ef = sorted([m for m, q in table.items() if q.extra.get('gs') == 'move' and m not in claimed], key=lambda m: np.linalg.norm(table[m].pos[:2] - p.pos[:2]))
            took = None
            _gf = [m for m, q in table.items() if q.extra.get('gs') == 'move']
            stays = [g for g in goals if table.get(g[0]) is not None and table[g[0]].extra.get('gs') == 'stay']
            _ff = len(_gf) == len(goals) and len(_ef) == len(stays)
            for m in _ef[:2]:
                st = (yield from self.refine(agent, table[m]))
                if G.KIT.get(st.part_id, {}).get('shape') == _hf or (_ff and st.part_id in G.KIT):
                    st.extra['gs'] = 'move'
                    table[m] = st
                    took = m
                    break
            if took is None:
                out.append((n, seat))
                continue
            if seat in G.SEAT_PART:
                table[took].part_id = G.SEAT_PART[seat]
            self.log(f'[goalside] {n} stays put in the goal side views: {seat} takes {took} ({table[took].part_id}), which the goal frame shows moved')
            claimed.add(took)
            out.append((took, seat))
        return out

    def _gs_reopen(self, agent, parts):
        _jf = self.__dict__.setdefault('_gs_reopened', {})
        ep = self.goal_episode
        if _jf.get(ep, 0) >= 2:
            return []
        _if = [m for m, q in parts.items() if q.extra.get('gs') == 'move' and (not q.extra.get('on_fixture'))]
        for m in _if:
            st = (yield from self.refine(agent, parts[m]))
            if st.part_id not in G.KIT or st.extra.get('lost'):
                continue
            shape = G.KIT[st.part_id]['shape']
            specs = [(seat, pid) for seat, pid in self.goal_spec if G.KIT.get(pid, {}).get('shape') == shape]
            specs.sort(key=lambda sp: sp[1] != st.part_id)
            if not specs:
                continue
            seat, pid = specs[0]
            st.part_id = pid
            parts[m] = st
            _kf = getattr(agent, '_placed', None)
            if _kf is not None:
                _kf.discard((seat, pid))
            _jf[ep] = _jf.get(ep, 0) + 1
            self.log(f'[goalside] no goal left but {m} (close look: {st.part_id}) is on the table and not in the goal frame: {seat} reopened')
            return [(m, seat)]
        return []

    def _side_sizes(self, obs, fixture, parts) -> None:
        _mf = self.side
        if _mf.ep != obs.get('episode_id') or not _mf.labs:
            return
        try:
            q = np.array(obs['proprio']['joint_pos'], float)
        except Exception:
            q = None
        for n, p in parts.items():
            if p.extra.get('on_fixture') or p.part_id not in G.KIT or G.KIT[p.part_id]['shape'] == 'washer':
                continue
            if min_fixture_dist(fixture, p.pos[None, :2]) < 0.03:
                continue
            try:
                r = _mf.part_height(p.pos[:2], fixture, self.robot, q)
            except Exception as exc:
                self.log(f'[mv2] side size failed: {exc!r}')
                return
            p.extra['side'] = r
            if G.KIT[p.part_id]['shape'] == 'bolt' and r:
                _lf = [v['h'] for v in r.values()]
                _nf = [v['w'] for v in r.values()]
                if max(_lf) < float(os.environ.get('RCP_MV2_LYING_H', '0.050')) and max(_nf) > 0.035:
                    p.extra['side_pose'] = 'lying'
                elif min(_lf) > 0.056 and max(_nf) < 0.7 * min(_lf):
                    p.extra['side_pose'] = 'standing'
            self.log(f'[mv2] side size {n} ({p.part_id}, {p.extra.get('pose')}): ' + ', '.join((f'{c} h {1000 * v['h']:.0f} (raw {1000 * v['h0']:.0f}) w {1000 * v['w']:.0f} d {1000 * v['depth']:.0f} mm' for c, v in r.items())) + f' -> {p.extra.get('side_pose')}')

    def _clear_all(self, mentions) -> bool:
        if os.environ.get('RCP_EPMEM', '0') != '1' or not self.goal_spec:
            return False
        if any((seat != 'tray' for seat, _pid in self.goal_spec)):
            return False
        return any((m['kind'] == 'any' and m.get('count', 1) > 1 and (not m.get('exclude')) and (not m.get('not_mod')) for m in mentions)) and all((m['kind'] == 'any' for m in mentions))

    def _epmem(self, ep=None):
        from .epmem import EpisodeMemory
        m = getattr(self, '_mem', None)
        if m is None or (ep is not None and m.ep != ep):
            m = self._mem = EpisodeMemory(ep)
        return m

    def _side_probe(self, agent, obs, fixture, parts):
        from . import sidecam
        if getattr(self, 'side', None) is None:
            self.side = sidecam.SideViews(self.seg, log=self.log)
        sv = self.side
        sv.reset_if_new(obs.get('episode_id'))
        _pf = [p.pos[:2] for p in parts.values()]
        try:
            _of = sv.unexplained(obs, fixture, _pf)
        except Exception as exc:
            self.log(f'[side] failed: {exc!r}')
            return
        for d in _of[:2]:
            xy = np.asarray(d['xy'], float)
            _qf = [r for pxy, r in sv.probes if np.linalg.norm(pxy - xy) < 0.04]
            if _qf:
                continue
            if len(sv.probes) >= 3:
                break
            self.log(f'[side] part seen by {d['seen_by']} at {np.round(xy, 3).tolist()} ({d['cls']}), not in the wrist map: close look')
            probe = G.PartState('probe', 'probe', np.array([xy[0], xy[1], TABLE_Z + 0.01]), np.eye(3), extra={'probe': True})
            st = (yield from self._refine(agent, probe))
            found = st is not probe and st.part_id in G.KIT and (st.part_id != 'clutter')
            sv.probes.append((xy, st.part_id if found else None))
            if not found:
                self.log('[side] close look found no part there')
                continue
            if any((np.linalg.norm(p.pos[:2] - st.pos[:2]) < 0.04 for p in parts.values())):
                continue
            same = [n_ for n_, p in parts.items() if G.KIT.get(p.part_id, {}).get('shape') == G.KIT[st.part_id]['shape'] and np.linalg.norm(p.pos[:2] - st.pos[:2]) < 0.15]
            if same:
                n_ = min(same, key=lambda m: np.linalg.norm(parts[m].pos[:2] - st.pos[:2]))
                old = parts[n_]
                old.pos, old.rot = (st.pos.copy(), st.rot.copy())
                old.extra.update({k_: v_ for k_, v_ in st.extra.items() if k_ in ('pose', 'lean_fit', 'on_edge')})
                self.log(f'[side] close look re-places {n_} at {np.round(st.pos, 3).tolist()}')
                continue
            name = st.part_id
            i = 1
            while name in parts:
                i += 1
                name = f'{st.part_id}#{i}'
            st.name = name
            st.conf = 50.0
            st.extra.pop('retyped_from', None)
            parts[name] = st
            self.log(f'[side] adds {name} at {np.round(st.pos, 3).tolist()}')

    def merge_goal_view(self, obs, goals, table):
        try:
            _uf = get_image(obs, 'wrist', goal=True)
            _vf = self.seg(_uf)
            filled, _tf = _ab(_uf, _vf, self.robot)
        except Exception as exc:
            self.log(f'[perc] goal view failed: {exc!r}')
            filled = set()
        self.log(f'[perc] goal view seats {sorted(filled)}')
        self.goal_view_filled = set(filled)
        out, used, claimed = ([], set(task_parse.LAST_EXCLUDED), set())
        kind_of = lambda sid: 'hole' if sid.startswith('bore') else 'pocket'
        _wf = any((seat.endswith('+washer') for _n, seat in goals))
        for n, seat in goals:
            if seat == 'on' and _wf:
                _xf = [f.split(':')[0] for f in filled if f.endswith(':washer')]
                thru = [sg.split('+')[0] for _m, sg in goals if sg.endswith('+washer')]
                seat = _xf[0] if _xf else thru[0]
            if seat.endswith('?'):
                _xf = [f.split(':')[0] for f in filled if f.endswith(':washer')]
                seat = _xf[0] if _xf else seat[:-1]
            if seat in G.SEAT_PART and filled and (seat not in filled):
                _rf = [f for f in filled if f in G.SEAT_PART and kind_of(f) == kind_of(seat) and (f not in claimed) and (f not in {g[1] for g in goals})]
                if len(_rf) == 1 and getattr(self, 'variant', 0) == 1:
                    self.log(f'[perc] memory variant 1: text seat {seat} kept over goal view {_rf[0]}')
                elif len(_rf) == 1:
                    new = _rf[0]
                    other = [m for m, p in table.items() if p.part_id == G.SEAT_PART[new] and m != n and (m not in used) and (m not in {g[0] for g in goals})]
                    if other and (not task_parse.explicit_seat_size(obs.get('instruction', ''))):
                        self.log(f'[perc] goal view: {new} is filled; switching {n} -> {other[0]} ({G.SEAT_PART[new]})')
                        n = other[0]
                        seat = new
                    elif task_parse.explicit_seat_size(obs.get('instruction', '')):
                        self.log(f'[perc] goal view: {n} goes to {new} (text names that seat by size; part kept)')
                    else:
                        self.log(f'[perc] goal view: {n} goes to {new} (text said {seat}); retyped {G.SEAT_PART[new]}')
                        table[n].part_id = G.SEAT_PART[new]
                    seat = new
            out.append((n, seat))
            used.add(n)
            claimed.add(seat.split('+')[0])
        for sid in sorted(filled):
            if sid in G.SEAT_PART and sid not in claimed:
                pid = G.SEAT_PART[sid]
                _sf = [n for n, p in table.items() if p.part_id == pid and n not in used]
                if not _sf:
                    shape = G.KIT[pid]['shape']
                    _sf = [n for n, p in table.items() if p.part_id in G.TARGET_PARTS and G.KIT[p.part_id]['shape'] == shape and (n not in used)]
                    if len(_sf) > 1:
                        _sf = [min(_sf, key=lambda m: abs(task_parse._size(table[m].part_id) - task_parse._size(pid)))]
                if _sf:
                    n = max(_sf, key=lambda m: table[m].conf)
                    out.append((n, sid))
                    used.add(n)
                    claimed.add(sid)
                    self.log(f'[perc] goal view adds {n} -> {sid}')
            if sid.endswith(':washer') and sid.split(':')[0] not in claimed:
                _sf = [n for n, p in table.items() if p.part_id == 'washer_m33' and n not in used]
                if _sf:
                    out.append((_sf[0], sid.split(':')[0]))
                    used.add(_sf[0])
                    self.log(f'[perc] goal view adds washer {_sf[0]} -> {sid}')
        if not goals and 'tray' in filled and (not any((seat.startswith('tray') for _n, seat in out))):
            rest = [n for n, p in table.items() if p.part_id in G.TARGET_PARTS and n not in used]
            if len(rest) == 1:
                out.append((rest[0], 'tray'))
                used.add(rest[0])
                self.log(f'[perc] goal view adds {rest[0]} -> tray')
        thru = [seat.split('+')[0] for _n, seat in out if seat.endswith('+washer')]
        if thru:
            out = [(n, thru[0]) if table.get(n) is not None and table[n].part_id == 'washer_m33' and (seat in G.SEAT_PART) else (n, seat) for n, seat in out]
        out.sort(key=lambda g: 0 if table.get(g[0]) is not None and table[g[0]].part_id.startswith('washer') and (g[1] in G.SEAT_PART) else 1)
        return out

    def verify_seat(self, agent, seat, height: float=0.4, pid: str | None=None):
        from . import views
        p, _yf = views.tcp_for_cam(self.robot, np.array([seat.xy[0], seat.xy[1], TABLE_Z + height]))
        q, ok = self.robot.ik(p, _yf, agent.motion.target, iters=300)
        if not ok:
            return True
        yield agent.motion.joint_move(q, vfrac=0.9)
        obs = (yield from agent.wait_obs())
        img, lab, _1f, _zf = self.look(obs)
        _8f = _hb(lab, self.robot.K_wrist, _1f, _zf, seat, frac=0.4)
        if _8f and pid is not None and (seat.kind == 'hole_vertical') and (G.KIT.get(pid, {}).get('shape') == 'bolt') and (os.environ.get('RCP_SEATB', '1') == '1'):
            k = G.KIT[pid]
            K = self.robot.K_wrist
            uv = project(K, _1f, _zf, np.array([[seat.xy[0], seat.xy[1], seat.top_z + k['hh']]]))[0]
            _5f = [i_ for i_ in part_instances(lab) if i_['cls'] != 'clutter']
            hit = None
            for i_ in _5f:
                _ag, _9f = np.nonzero(i_['mask'])
                if len(_9f) and np.min(np.hypot(_9f - uv[0], _ag - uv[1])) < 6:
                    hit = i_
                    break
            _6f = False
            if hit is not None:
                pts = mask_points(hit['mask'], K, _1f, _zf, seat.top_z + k['hh'])
                _0f = pts.mean(0)
                _7f = pts - _0f
                _2f, _3f = np.linalg.eigh(_7f.T @ _7f / len(_7f))
                _4f = float(np.ptp(_7f @ _3f[:, 1]))
                off = float(np.linalg.norm(_0f - seat.xy[:2]))
                _6f = off < 0.008 and _4f < 1.35 * k['af'] / math.cos(math.pi / 6)
                self.log(f'[perc] verify {seat.seat_id}: blob centre off {1000 * off:.1f} mm, length {1000 * _4f:.1f} mm -> upright head {_6f}')
            _8f = _6f
        self.debug.setdefault('verify', []).append((img, lab, seat.seat_id, _8f))
        return _8f

    def refine_fixture(self, agent, fixture, height: float=float(os.environ.get('RCP_FIX_H', '0.50'))):
        from . import views
        if self.robot.real_cam:
            return fixture
        p, _bg = views.tcp_for_cam(self.robot, np.array([fixture[0], fixture[1], TABLE_Z + height]))
        q, ok = self.robot.ik(p, _bg, agent.motion.target, iters=300)
        if not ok:
            return fixture
        yield agent.motion.joint_move(q, vfrac=0.9)
        obs = (yield from agent.wait_obs())
        img, _ig, _gg, _fg = self.look(obs)
        _hg, iou = _8(img, _ig, self.robot.K_wrist, _gg, _fg, init=fixture, yaw_range=math.radians(4))
        if _hg is None or iou < 0.9 or np.hypot(_hg[0] - fixture[0], _hg[1] - fixture[1]) > 0.01:
            self.log(f'[perc] fixture refine rejected (iou {iou:.3f})')
            return fixture
        self.log(f'[perc] fixture refined {np.round(fixture, 4)} -> {np.round(_hg, 4)} iou {iou:.3f}')
        fb = os.environ.get('RCP_FIXBIAS', '')
        if fb and fb != '0':
            _dg, _eg = (0.37, -0.34) if fb == '1' else (float(v) for v in fb.split(':'))
            _hg = (_hg[0] - _dg * 0.001, _hg[1] - _eg * 0.001, _hg[2])
        if self._lc_on('FIX'):
            _hg, _cg = self._lc_fixture(img, self.robot.K_wrist, _gg, _fg, _hg, far=False)
        self.fixture = _hg
        return _hg

    def _yaw_view(self, agent, cam_pos, q, q5: float, name: str):
        from . import views

        def wrap(a):
            return (a + math.pi) % (2 * math.pi) - math.pi
        _rg = float(agent.motion.target[5])
        budget = max(float(np.max(np.abs(np.asarray(q[:5], float) - agent.motion.target[:5]))), abs(q[5] - _rg))
        if os.environ.get('RCP_LOOKYAW_FULL', '0') == '1':
            budget = 99.0
        q5 = _rg + float(np.clip(q5 - _rg, -budget, budget))
        _lg = q5 - float(q[5])
        if abs(_lg) < 0.15:
            return q
        best = None
        _sg = np.asarray(agent.motion.target, float)
        for _mg in (1.0, 0.8, 0.6, 0.4):
            d = _lg * _mg
            _tg = q[5] + d
            for _qg in (1.0, -1.0):
                c, _pg = (math.cos(_qg * d), math.sin(_qg * d))
                _kg = np.array([[c, -_pg, 0], [_pg, c, 0], [0, 0, 1.0]])
                p2, _jg = views.tcp_for_cam(self.robot, cam_pos, _kg @ views.DOWN_CAM_R)
                seed = np.asarray(q, float).copy()
                seed[5] = _tg
                _og, _ng = self.robot.ik(p2, _jg, seed, iters=300)
                if not _ng:
                    continue
                _og = np.asarray(_og, float).copy()
                _og[5] = _tg + wrap(_og[5] - _tg)
                if abs(_og[5] - _tg) < 0.2 and abs(_og[5]) < 2 * math.pi - 0.2 and _1(_og) and (float(np.max(np.abs(_og - _sg))) <= budget + 0.05) and _0(self.robot, _sg, _og):
                    best = _og
                    break
            if best is not None:
                break
        self.log(f'[perc] lookyaw close view of {name}: wrist 3 {q[5]:.2f} -> {('kept' if best is None else round(float(best[5]), 2))} (aim {q5:.2f})')
        return q if best is None else best

    def refine(self, agent, part: G.PartState, height: float=0.36, force: str | None=None, q5=None):
        _xg = os.environ.get('RCP_RCACHE', '1') == '1' and force is None
        _ug = getattr(self, '_rcache', None)
        if _ug is None or _ug[0] != self.goal_episode:
            _ug = self._rcache = (self.goal_episode, [])
        if _xg:
            for _vg, pid, _wg in _ug[1]:
                if pid == part.part_id and np.linalg.norm(_vg[:2] - part.pos[:2]) < 0.008:
                    st = G.PartState(part.name, _wg.part_id, _wg.pos.copy(), _wg.rot.copy())
                    st.extra = dict(_wg.extra)
                    st.conf = part.conf
                    self.log(f'[perc] refine {part.name}: unchanged since the last close look, kept')
                    return st
        st = (yield from self._refine(agent, part, height, force, q5=q5))
        if _xg and st is not part:
            _ug[1].append((part.pos.copy(), part.part_id, st))
        return st

    def _refine(self, agent, part: G.PartState, height: float=0.36, force: str | None=None, q5=None):
        from . import views
        _2g = np.array([part.pos[0], part.pos[1], TABLE_Z + height])
        p, _yg = views.tcp_for_cam(self.robot, _2g)
        q, ok = self.robot.ik(p, _yg, agent.motion.target, iters=300)
        if ok and q5 is not None and (not self.robot.real_cam):
            q = self._yaw_view(agent, _2g, q, float(q5), part.name)
        if ok and part.extra.get('probe') and (not (_1(q) and _0(self.robot, agent.motion.target, q))):
            ok = False
        _8g = os.environ.get('RCP_F2', '1') == '1'
        if not ok and _8g:
            for yaw, h in ((math.pi, height), (math.pi / 2, height), (-math.pi / 2, height), (math.pi, 0.45), (0.0, 0.5), (0.0, 0.55)):
                c, _lh = (math.cos(yaw), math.sin(yaw))
                _zg = np.array([[c, -_lh, 0], [_lh, c, 0], [0, 0, 1.0]])
                p, _yg = views.tcp_for_cam(self.robot, np.array([part.pos[0], part.pos[1], TABLE_Z + h]), _zg @ views.DOWN_CAM_R)
                q, ok = self.robot.ik(p, _yg, agent.motion.target, iters=300)
                if ok and _1(q) and _0(self.robot, agent.motion.target, q):
                    self.log(f'[perc] refine {part.name}: alternative view yaw {math.degrees(yaw):.0f} h {h:.2f}')
                    break
                ok = False
        if not ok:
            if _8g:
                self.log(f'[perc] refine {part.name}: no reachable close view')
            return part
        yield agent.motion.joint_move(q, vfrac=0.9)
        obs = (yield from agent.wait_obs())
        img, _ch, _5g, _1g = self.look(obs)
        K = self.robot.K_wrist
        expect = project(K, _5g, _1g, part.pos[None])[0]
        best, _0g = (None, 1000000000.0)
        insts = part_instances(_ch)
        _fh = os.environ.get('RCP_PFIX', '0') == '1'
        _ah = getattr(self, 'goal_spec', None) or []
        _dh = _fh and len(_ah) == 1 and (_ah[0][0] == 'tray') and (sum((1 for i_ in insts if i_['cls'] != 'clutter' and i_['px'] >= 150)) == 1)
        for inst in insts:
            if inst['cls'] == 'clutter' and part.part_id != 'clutter':
                continue
            if part.extra.get('unseen') and os.environ.get('RCP_F1', '1') == '1' and (not _dh) and (G.KIT.get(inst['cls'], {}).get('shape') != G.KIT.get(part.part_id, {}).get('shape')):
                continue
            d = np.linalg.norm(inst['centroid'] - expect)
            if inst['cls'] != part.part_id and (not part.extra.get('probe')):
                d += 80
            if d < _0g:
                best, _0g = (inst, d)
        if best is None or _0g > 150:
            self.log(f'[perc] refine {part.name}: not found (best d {_0g:.0f}px)')
            _mh = any((sg == 'tray' and str(pid_).startswith('bolt') for sg, pid_ in (x for x in getattr(agent, '_placed', set()) if isinstance(x, tuple))))
            if os.environ.get('RCP_EPMEM', '0') == '1' and (not part.extra.get('unseen')) and (not part.extra.get('probe')) and (part.part_id in G.KIT) and (part.extra.get('pose') not in ('leaning', 'standing') or _mh):
                self._epmem().ghost(part.part_id, part.pos, int(getattr(self, '_step', 0)))
                part.extra['lost'] = True
                self.log(f'[mem] {part.name} at {np.round(part.pos[:2], 3).tolist()} remembered as a ghost')
            if _8g and part.extra.get('unseen'):
                if height < 0.5:
                    st = (yield from self.refine(agent, part, height=0.55, force=force))
                    return st
                part.extra['lost'] = True
            return part
        if _fh and best['px'] < int(os.environ.get('RCP_PFIX_MINPX', '150')) and (not part.extra.get('probe')) and (not part.extra.get('unseen')):
            self.log(f'[perc] refine {part.name}: blob of {best['px']} px too small: survey pose kept')
            return part
        new_id = part.part_id
        if part.extra.get('probe'):
            new_id = best['cls']
            if new_id == 'clutter' or new_id not in G.KIT:
                return part
            st = _6(dict(best, cls=new_id), K, _5g, _1g, getattr(self, 'fixture', None))
            return part if st is None else st
        if G.KIT.get(part.part_id, {}).get('shape') == 'nut':
            errs = {}
            for _3g in ('nut_m24', 'nut_m30', 'nut_m36'):
                _bh = G.KIT[_3g]
                pts = mask_points(best['mask'], K, _5g, _1g, TABLE_Z + _bh['th'])
                if len(pts) < 30:
                    continue
                w, h = cv2.minAreaRect(pts.astype(np.float32) * 1000)[1]
                lo, hi = sorted((w, h))
                if hi / max(lo, 1e-06) >= 1.35:
                    break
                yaw = _bb(pts, _bh['af'])
                _eh = np.array([[math.cos(yaw + k_ * math.pi / 3), math.sin(yaw + k_ * math.pi / 3)] for k_ in range(3)])
                _gh = pts @ _eh.T
                errs[_3g] = float(np.mean(_gh.max(0) - _gh.min(0))) * 1000 - _bh['af'] * 1000
            if errs:
                _3g = min(errs, key=lambda c_: abs(errs[c_]))
                cur = errs.get(part.part_id, 99.0)
                self.log(f'[perc] refine nut size errors { {k_: round(v, 1) for k_, v in errs.items()}}')
                if _3g != part.part_id and abs(errs[_3g]) < 2.5 and (abs(cur) > 4.0) and (os.environ.get('RCP_REALNUT30', '0') != '1'):
                    new_id = _3g
                elif os.environ.get('RCP_NUTSIZE_RELAX', '0') == '1' and (not self.robot.real_cam) and (_3g != part.part_id) and (abs(errs[_3g]) < 4.0) and (abs(cur) > 4.5):
                    self.log(f'[perc] nut size relax: {part.name} {part.part_id} -> {_3g} (err {errs[_3g]:.1f} vs {cur:.1f} mm)')
                    new_id = _3g
        if G.KIT.get(part.part_id, {}).get('shape') == 'bolt':
            pts = mask_points(best['mask'], K, _5g, _1g, TABLE_Z + 0.02)
            if len(pts) > 30:
                _hh = pts - pts.mean(0)
                _6g, _7g = np.linalg.eigh(_hh.T @ _hh / len(_hh))
                perp = _hh @ _7g[:, 0]
                along = _hh @ _7g[:, 1]
                bins = np.linspace(along.min(), along.max() + 1e-09, 9)
                _nh = [np.ptp(perp[(along >= bins[i]) & (along < bins[i + 1])]) for i in range(8) if ((along >= bins[i]) & (along < bins[i + 1])).sum() > 5]
                w = 1000 * max(_nh) if _nh else 0.0
                _3g = 'bolt_m16x50' if w < 33.5 else 'bolt_m24x70' if w < 45.7 else 'bolt_m30x100'
                self.log(f'[perc] refine bolt head width {w:.1f} mm -> {_3g}')
                if os.environ.get('RCP_MV2', '0') == '1' and w > 15:
                    L = 1000 * float(np.ptp(along))
                    _ph, _oh = np.nonzero(best['mask'])
                    inside = _oh.min() > 2 and _ph.min() > 2 and (_oh.max() < IMG_W - 3) and (_ph.max() < IMG_H - 3)
                    if inside and (force == 'lying' or L > 2.0 * w):
                        _4g = 'bolt_m16x50' if L < 72 else 'bolt_m24x70' if L < 102 else 'bolt_m30x100'
                        if _4g != _3g:
                            self.log(f'[mv2] lying bolt length {L:.0f} mm says {_4g} (head width said {_3g})')
                            _3g = _4g
                if w > 15 and _3g != part.part_id:
                    new_id = _3g
        best = dict(best, cls=new_id)
        st = _6(best, K, _5g, _1g, getattr(self, 'fixture', None), force=force)
        if st is None:
            return part
        _ih = os.environ.get('RCP_R2C_MODE', '') == 'refine'
        if _ih and (force is not None or st.part_id == 'bolt_m16x50' or st.extra.get('pose') == 'leaning' or (st.extra.get('lean_fit') is not None)):
            pass
        elif _ih and os.environ.get('RCP_R2C', '0') == '1':
            from . import r2c
            st = r2c.refine_state(st, best['mask'], _ch, K, _5g, _1g, getattr(self, 'fixture', None), force=None, near_fixture=False, log=self.log, alt_modes=False)
        elif os.environ.get('RCP_R2C', '0') == '1':
            from . import r2c
            _9g = getattr(self, 'fixture', None)
            near = _9g is not None and min_fixture_dist(_9g, mask_points(best['mask'], K, _5g, _1g, TABLE_Z)) < 0.02
            st = r2c.refine_state(st, best['mask'], _ch, K, _5g, _1g, _9g, force=None, near_fixture=near, log=self.log)
        if self._lc_on('PART'):
            self._lc_part(img, K, _5g, _1g, st, far=False, tag=part.name)
        st.name = part.name
        if st.part_id != new_id and st.extra.get('lean_fit'):
            self.log(f'[perc] lean fit says {part.name} is {st.part_id}')
            new_id = st.part_id
        if new_id != part.part_id:
            st.extra['retyped_from'] = part.part_id
            for _jh, _kh in self.registry.items():
                if np.linalg.norm(_kh.pos[:2] - part.pos[:2]) < 0.03:
                    _kh.part_id = new_id
            if self.goal_spec:
                self.goal_spec = [(G.PART_SEAT[new_id] if pid == part.part_id and seat in G.SEAT_PART else seat, new_id if pid == part.part_id else pid) for seat, pid in self.goal_spec]
        self.log(f'[perc] refine {part.name}: inst {best['cls']} px {best['px']} at {np.round(best['centroid']).tolist()} cam {np.round(_5g, 3).tolist()}')
        self.log(f'[perc] refine {part.name}: {np.round(part.pos, 3).tolist()} -> {np.round(st.pos, 3).tolist()} pose {st.extra.get('pose')}' + (f' lean fit (tilt deg, iou) {st.extra['lean_fit']}' if 'lean_fit' in st.extra else ''))
        self.debug.setdefault('refine', []).append((img, _ch, st))
        return st
