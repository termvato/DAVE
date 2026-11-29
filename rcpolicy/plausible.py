from __future__ import annotations
import math
import os
import cv2
import numpy as np
from . import geometry as G
TABLE_Z = -0.187
_j = (0.3, 1.02)
_k = (-0.62, 0.32)
_c = 0.28
_f = 1.1
_l = max((k.get('L', 0) + k.get('hh', 0) for k in G.KIT.values() if k['shape'] == 'bolt'))
_m = max([k.get('od', 0) for k in G.KIT.values()] + [k.get('af', 0) * 1.155 for k in G.KIT.values() if k['shape'] == 'nut'])
_d = 2.0 * _l + 0.02
_h = 2.0 * _m + 0.01
_a = 2.2 * _l * _m
_b = 0.00035
_e = 0.015
_g = float(os.environ.get('RCP_SOLID_MIN', '0.55'))
_i = 0.008

def _n(fixture, pts) -> float:
    if fixture is None:
        return 0.0
    from .perception import MM, SPEC
    _q, _r = (0.5 * SPEC['footprint'][0] * MM + 0.01, 0.5 * SPEC['footprint'][1] * MM + 0.01)
    sub = pts[::max(1, len(pts) // 200)]
    _s = np.array([G.to_local(fixture, p_) for p_ in sub])
    return float(np.mean((np.abs(_s[:, 0]) <= _q) & (np.abs(_s[:, 1]) <= _r)))

def _p(lab: np.ndarray) -> np.ndarray:
    return cv2.dilate((lab == 2).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0

def check(inst: dict, K, cam_pos, cam_R, fixture=None, near_robot=None) -> tuple[bool, str]:
    if os.environ.get('RCP_PLAUSIBLE', '1') != '1':
        return (True, 'off')
    from .perception import mask_points
    m = inst['mask']
    if os.environ.get('RCP_PL_BORDER', '0') == '1' and (m[:2].any() or m[:, :2].any() or m[:, -2:].any()):
        return (False, 'touches the image border (partial view; the close look measures it)')
    if near_robot is not None:
        edge = m & ~(cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
        share = float(near_robot[edge].mean()) if edge.any() else 0.0
        if share > 0.25:
            return (False, f'against the gripper/robot ({share:.2f} of its outline)')
    if m[-2:].any():
        return (False, 'touches the bottom edge (robot side)')
    pts = mask_points(inst['mask'], K, cam_pos, cam_R, TABLE_Z + 0.01)
    if len(pts) < 5 or not np.isfinite(pts).all():
        return (False, 'no table projection')
    x, y = (pts[:, 0], pts[:, 1])
    r = np.hypot(x, y)
    on = (x >= _j[0]) & (x <= _j[1]) & (y >= _k[0]) & (y <= _k[1]) & (r >= _c) & (r <= _f)
    if on.mean() < 0.7:
        return (False, f'off the table ({on.mean():.2f} on)')
    _x = cv2.convexHull(pts.astype(np.float32))
    _u = float(cv2.contourArea(_x))
    c = pts.mean(0)
    p = pts - c
    _v, _w = np.linalg.eigh(p.T @ p / len(p))
    s = p @ _w[:, 1]
    t = p @ _w[:, 0]
    length = float(np.ptp(s))
    width = float(np.ptp(t))
    _t = _u * min(1.0, inst['mask'].sum() / max(1.0, _o(inst['mask'])))
    if _n(fixture, pts) > 0.3 and (length > 1.3 * _l or _t > 1.3 * _l * _m):
        return (False, f'too big for one part on the fixture L{length * 1000:.0f} A{_t * 1000000.0:.0f}')
    if os.environ.get('RCP_PL_SINGLE', '1') == '1' and (width > 1.6 * _m or _t > 1.5 * _l * _m):
        return (False, f'too big for one part W{width * 1000:.0f} A{_t * 1000000.0:.0f}')
    if length > _d:
        return (False, f'too long {length * 1000:.0f} mm')
    if width > _h:
        return (False, f'too wide {width * 1000:.0f} mm')
    if _t > _a:
        return (False, f'too big {_t * 1000000.0:.0f} mm2')
    if _t < _b or length < _e or width < _i:
        return (False, f'too small {_t * 1000000.0:.0f} mm2')
    solidity = float(m.sum()) / _o(m)
    if solidity < _g and inst.get('px', 0) >= 40:
        return (False, f'ragged (solidity {solidity:.2f})')
    fill = _t / max(1e-09, length * max(width, 0.001))
    if length > 1.3 * _l and fill < 0.25:
        return (False, f'long and sparse ({fill:.2f})')
    return (True, f'ok L{length * 1000:.0f} W{width * 1000:.0f} A{_t * 1000000.0:.0f} S{solidity:.2f}')

def _o(mask: np.ndarray) -> float:
    _0, _z = np.nonzero(mask)
    if len(_z) < 3:
        return float(len(_z))
    _y = cv2.convexHull(np.stack([_z, _0], 1).astype(np.int32))
    return max(1.0, float(cv2.contourArea(_y)) + 0.5 * cv2.arcLength(_y, True) + 1)

def filter_instances(insts: list, K, cam_pos, cam_R, fixture=None, log=None, lab=None) -> list:
    out = []
    _1 = _p(lab) if lab is not None else None
    for inst in insts:
        ok, why = check(inst, K, cam_pos, cam_R, fixture, _1)
        if ok:
            out.append(inst)
        elif log is not None and inst.get('px', 0) >= 60:
            log(f'[perc] drop blob {inst['cls']} px {inst['px']}: {why}')
    return out
__all__ = ['check', 'filter_instances', 'math']
