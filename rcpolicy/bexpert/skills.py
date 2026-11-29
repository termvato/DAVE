from __future__ import annotations
import math
import os
import sys
import time as _time
from pathlib import Path
_b = Path(__file__).resolve().parent
_a = _b if (_b / 'experts.py').exists() else _b.parent / 'B_data'
if str(_a) not in sys.path:
    sys.path.insert(0, str(_a))
import numpy as np
import experts as X
from expert_lib import Ctl, ExpertFailure, axis_angle_R

def _f(name: str, default: float) -> float:
    return float(os.environ.get(name, default))

def bolt_corner(part) -> float:
    L = round(part.length, 2)
    if L == 0.1:
        return _f('SK_C30', 0.1)
    if L == 0.07:
        return _f('SK_C24', 0.065)
    return _f('SK_C16', 0.04)

def bolt_tip_depth(part) -> float:
    return max(X.BOLT_TIP_DEPTH, bolt_corner(part) - _f('SK_PADM', 0.035))
import mujoco
from expert_lib import STEP_SAFE, rot_angle

def _m(env, name):
    b = env.part_body[name]
    return {g for g in range(env.model.ngeom) if env.model.geom_bodyid[g] == b}

def _ps(ctl: Ctl, key: str, default):
    ps = getattr(ctl, '_ps', None)
    return default if ps is None else ps.get(key, default)

def _k(ctl: Ctl, q) -> bool:
    _2 = ctl.kin
    if not hasattr(_2, '_boxb'):
        return False
    if not -4.450589 <= q[0] <= -1.413467 or not -2.740167 <= q[2] <= -0.575959:
        return True
    _3 = _2._sd
    _3.qpos[:6] = q
    mujoco.mj_kinematics(_2.m, _3)
    pts = _3.xpos[_2._boxb] - _3.xpos[_2._base]
    return bool((pts[:, 2] < -0.185).any() or (pts[:, 1] > 0.435).any() or (pts[:, 1] < -0.585).any() or (pts[:, 0] < -0.485).any() or (pts[:, 0] > 0.935).any())

def _s(ctl: Ctl, name: str, local, q, tol: float=0.0015, robot: bool=True) -> list:
    if _ps(ctl, 'box_safe', False) and _k(ctl, q):
        return [('box', 'safety_box', -0.01)]
    env, _8 = (ctl.env, ctl.kin)
    m, d = (_8.m, _8.d)
    _8.sync()
    d.qpos[:6] = q
    mujoco.mj_kinematics(m, d)
    _ab = d.site_xpos[_8.site].copy()
    _5 = d.site_xmat[_8.site].reshape(3, 3).copy()
    _9, _4 = local
    pos = _ab + _5 @ _9
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, (_5 @ _4).ravel())
    a = env.part_qpos[name]
    d.qpos[a:a + 3] = pos
    d.qpos[a + 3:a + 7] = quat
    mujoco.mj_kinematics(m, d)
    mujoco.mj_collision(m, d)
    _bb = _m(env, name)
    out = []
    for c in d.contact[:d.ncon]:
        _6, _7 = (int(c.geom1), int(c.geom2))
        if c.dist > -tol:
            continue
        _cb, _db = (_8.robot_geom[_6], _8.robot_geom[_7])
        h1, h2 = (_6 in _bb, _7 in _bb)
        if h1 and _db or (h2 and _cb) or (h1 and h2) or (_cb and _db):
            continue
        if h1 or h2:
            out.append(('held', m.geom(_7 if h1 else _6).name, float(c.dist)))
        elif robot and (_cb or _db):
            other = _7 if _cb else _6
            if _8.part_geom[other]:
                continue
            out.append(('robot', m.geom(other).name, float(c.dist)))
    return out

def _z(ctl, name, local, qa, qb, max_dq: float=0.03) -> bool:
    n = max(2, int(math.ceil(float(np.max(np.abs(qb - qa))) / max_dq)))
    return all((not _s(ctl, name, local, qa + t * (qb - qa)) for t in np.linspace(0, 1, n + 1)[1:]))

def _v(ctl, name, local, qs, q0=None) -> bool:
    _eb = ctl.q if q0 is None else q0
    for q in qs:
        if not _z(ctl, name, local, _eb, q):
            return False
        _eb = q
    return True
_i = None

def _r(ctl: Ctl, q) -> float:
    global _i
    m, d = (ctl.kin.m, ctl.kin.d)
    if _i is None:
        _i = [g for g in range(m.ngeom) if ctl.kin.robot_geom[g] and any((k in m.body(m.geom_bodyid[g]).name for k in ('follower', 'spring_link', 'coupler', 'driver'))) and m.geom_contype[g] | m.geom_conaffinity[g]]
    d.qpos[:6] = q
    mujoco.mj_kinematics(m, d)
    low = 1000000000.0
    for g in _i:
        c, h = (m.geom_aabb[g][:3], m.geom_aabb[g][3:])
        _fb = d.geom_xmat[g].reshape(3, 3)
        _gb = d.geom_xpos[g][2] + _fb[2] @ c
        low = min(low, _gb - float(np.abs(_fb[2]) @ h))
    return low

def _w(ctl: Ctl, name: str, local, p_high, Rg, z_ups=(0.32, 0.4, 0.48)):
    z_ups = _ps(ctl, 'z_ups', z_ups)
    _mb, _hb = ctl.cmd_pose()
    _nb, err = ctl.kin.ik(np.asarray(p_high, float), Rg, ctl.q, iters=150)
    seeds = [ctl.q, _nb] if err < 0.002 else [ctl.q]
    for _tb in z_ups:
        _jb = getattr(ctl, '_deadline', None)
        if _jb is not None and _time.perf_counter() >= _jb:
            raise X.EpisodeDone()
        z = max(_tb, _mb[2])
        try:
            up = ctl.plan_line(np.array([_mb[0], _mb[1], z]), _hb)
        except ExpertFailure:
            continue
        if not _v(ctl, name, local, up):
            continue
        _ob = up[-1]
        for s in seeds + [_ob]:
            _qb, e = ctl.kin.ik(np.asarray(p_high, float), Rg, s, iters=150)
            if e > 0.002:
                continue
            _qb[5] = _ob[5] + X.wrap(_qb[5] - _ob[5])
            if not _s(ctl, name, local, _qb) and _z(ctl, name, local, _ob, _qb):
                return [('line', up), ('joint', _qb)]
        _rb, e = ctl.kin.ik(np.array([_mb[0], _mb[1], z]), Rg, _ob, iters=150)
        if e <= 0.002:
            _rb[5] = _ob[5] + X.wrap(_rb[5] - _ob[5])
            if not _s(ctl, name, local, _rb) and _z(ctl, name, local, _ob, _rb):
                try:
                    across = ctl.plan_line(np.array([p_high[0], p_high[1], z]), Rg, q0=_rb)
                    down = ctl.plan_line(np.asarray(p_high, float), Rg, q0=across[-1])
                except ExpertFailure:
                    across = down = None
                if across and down and _v(ctl, name, local, across, _rb) and _v(ctl, name, local, down, across[-1]):
                    return [('line', up), ('joint', _rb), ('line', across), ('line', down)]
        if _ps(ctl, 'box_safe', False):
            try:
                _ib = ctl.plan_line(np.array([p_high[0], p_high[1], z]), _hb, q0=_ob)
            except ExpertFailure:
                _ib = None
            if _ib and _v(ctl, name, local, _ib, _ob):
                _pb = _ib[-1]
                for s in (_pb, _nb):
                    _sb, _lb = ctl.kin.ik(np.array([p_high[0], p_high[1], z]), Rg, s, iters=150)
                    if _lb > 0.002:
                        continue
                    _sb[5] = _pb[5] + X.wrap(_sb[5] - _pb[5])
                    if _s(ctl, name, local, _sb) or not _z(ctl, name, local, _pb, _sb):
                        continue
                    try:
                        _kb = ctl.plan_line(np.asarray(p_high, float), Rg, q0=_sb)
                    except ExpertFailure:
                        continue
                    if _v(ctl, name, local, _kb, _sb):
                        return [('line', up), ('line', _ib), ('joint', _sb), ('line', _kb)]
    return None

def _y(ctl: Ctl, plan, rot_step: float) -> None:
    _ub = int(_ps(ctl, 'corner_max_n', 6))
    for kind, x in plan:
        if kind == 'line':
            ctl.follow(x, vmax=X.P.v_free)
            if os.environ.get('SK_BLEND', '0') != '1' and _ub > 0:
                ctl.settle(tol=X.P.corner_tol, max_n=_ub)
        else:
            ctl.joint_move(x, step=rot_step)

def _1(ctl: Ctl) -> np.ndarray:
    pt, _ = ctl.kin.fk(ctl.env.target)
    _vb, _ = ctl.kin.fk(ctl.env.data.qpos[:6].copy())
    return pt - _vb

def _o(ctl: Ctl, p_goal: np.ndarray, R: np.ndarray, v: float, lag0: np.ndarray, comply: bool=True, z_stop: float | None=None, xy_tol: float | None=None, grip=None):
    z_stop = _f('SK_ZSTOP', 0.0025) if z_stop is None else z_stop
    xy_tol = _f('SK_XYTOL', 0.0006) if xy_tol is None else xy_tol
    _yb, _ = ctl.kin.fk(ctl.env.target)
    shift = np.zeros(3)
    for _ in range(400):
        _xb = _1(ctl) - lag0
        if _xb[2] > z_stop:
            return ('contact', _yb)
        if comply and _xb[2] > _f('SK_COMPLYZ', 0.0008) and (np.linalg.norm(_xb[:2]) > xy_tol):
            _wb = np.array([_xb[0], _xb[1], 0.0]) * _f('SK_COMPLY', 0.8)
            shift -= _wb
            _yb = _yb - _wb
        d = p_goal + shift - _yb
        L = float(np.linalg.norm(d))
        if L < 0.0001:
            return ('reached', _yb)
        _yb = _yb + d * min(1.0, v * 0.05 / L)
        q, err = ctl.kin.ik(_yb, R, ctl.env.target)
        if err > 0.005:
            return ('contact', _yb)
        ctl.step_to(q, grip)
    return ('reached', _yb)

def _q(ctl: Ctl, p_goal: np.ndarray, R: np.ndarray, top_drop: float, final_xy=None, grip=None, v_seat: float | None=None, settle_final: bool=False) -> str:
    _0b = _1(ctl)
    _1b, _ = ctl.kin.fk(ctl.env.target)
    v = _ps(ctl, 'v_seat', _f('SK_VSEAT', X.P.v_contact)) if v_seat is None else v_seat
    st, _2b = _o(ctl, p_goal, R, v, _0b, grip=grip)
    tries = 0
    rings = [(r, k) for r in (0.002, 0.004, 0.006, 0.008, 0.01) for k in range(8 if r > 0.003 else 6)]
    while st == 'contact' and tries < len(rings):
        ctl.phase('seat contact')
        down = _1b[2] - _2b[2]
        if down > top_drop + 0.006:
            break
        r, k = rings[tries]
        tries += 1
        n = 8 if r > 0.003 else 6
        _zb = 2 * math.pi * k / n + (0.5 if r > 0.003 else 0.0)
        up = _2b + np.array([0, 0, 0.002])
        _o(ctl, up, R, 0.05, _0b, comply=False, z_stop=1.0, grip=grip)
        probe = np.array([p_goal[0] + r * math.cos(_zb), p_goal[1] + r * math.sin(_zb), up[2]])
        _o(ctl, probe, R, 0.05, _0b, comply=False, z_stop=1.0, grip=grip)
        st, _2b = _o(ctl, np.array([probe[0], probe[1], p_goal[2]]), R, v, _0b, grip=grip)
    if settle_final:
        ctl.settle(tol=0.001, max_n=6, grip=grip)
        if final_xy is not None and st == 'reached':
            for _ in range(int(_f('SK_FINAL', 3))):
                e = final_xy()
                if np.linalg.norm(e) < 0.00025:
                    break
                e = e * min(1.0, 0.003 / max(1e-09, float(np.linalg.norm(e))))
                _3b, _ = ctl.kin.fk(ctl.env.target)
                _o(ctl, _3b + np.array([e[0], e[1], 0.0]), R, 0.04, _1(ctl), comply=False, z_stop=1.0, grip=grip)
                ctl.settle(tol=0.0008, max_n=4, grip=grip)
        return st
    if final_xy is not None and st == 'reached':
        for _ in range(int(_ps(ctl, 'sk_final', _f('SK_FINAL', 2)))):
            e = final_xy()
            if np.linalg.norm(e) < 0.0003:
                break
            e = e * min(1.0, 0.003 / max(1e-09, float(np.linalg.norm(e))))
            _3b, _ = ctl.kin.fk(ctl.env.target)
            _o(ctl, _3b + np.array([e[0], e[1], 0.0]), R, 0.02, _1(ctl), comply=False, z_stop=1.0, grip=grip)
    _4b = int(_ps(ctl, 'sk_settle', _f('SK_SETTLE', 10)))
    if _4b > 0:
        ctl.settle(tol=0.001, max_n=_4b, grip=grip)
    return st

def soft_release(ctl: Ctl, g_final: float=0.5) -> None:
    n = int(_f('SK_RELN', 0))
    if n <= 0:
        X.release(ctl, g_final)
        return
    _5b = X.gripper_meas(ctl)
    lo, hi = (_5b - _f('SK_RELLO', 0.03), _5b + _f('SK_RELHI', 0.03))
    for k in range(1, n + 1):
        ctl.hold(1, grip=lo + (hi - lo) * k / n)
    ctl.hold(X._real_hold('RCP_REALOPEN', X.P.open_steps), grip=g_final)

def insert_bolt(ctl: Ctl, sc, name: str, seat_id: str, on: str='') -> None:
    seat = sc.seat(seat_id)
    part = sc.part(name)
    if not X.holding(ctl, name):
        raise ExpertFailure(f'{name} not in hand before insertion')
    _vc, _7b = X.in_hand(ctl, sc, name)
    local = (_vc, _7b)
    _uc = sc.part(on).thickness if on else 0.0
    fast = getattr(ctl, 'b1_fast', False)
    direct = getattr(ctl, 'b1_direct', False)
    depth = 0.008 if direct else X.bolt_tip_depth(part)
    _tc = 0.045 if fast else X.P.bolt_high_h
    _nc, _2c = ([], [])
    for k in range(24):
        _9b = X.Rz(k * math.pi / 12) @ X._HEAD_UP
        _bc = _9b @ _7b.T
        _bd = np.array([seat.xy[0], seat.xy[1], seat.top_z + _uc - depth])
        _xc = _bd - _9b @ np.array([part.tip_x, 0, 0])
        _zc = _xc - _bc @ _vc
        _nc.append((_zc, _bc))
        _2c.append(_zc + np.array([0, 0, X.P.bolt_pre_h]))
    _rc = sc.env.mass(name) > 0.02
    _7c = _f('SK_ROTSTEP', 0.049) if _rc else 0.049
    _8c = []
    for i, (_zc, _bc) in enumerate(_nc):
        q = X.feasible(ctl, _zc, _bc)
        if q is None or X.feasible(ctl, _2c[i], _bc, q) is None:
            continue
        _8c.append((float(np.max(np.abs(q - ctl.q))), i))
    _8c.sort()
    _mc = int(_ps(ctl, 'cand_offset', 0))
    _lc = _8c[_mc:] + _8c[:_mc] if _mc and len(_8c) > 1 else _8c
    plan, i = (None, None)
    for _fc, j in _lc[:int(_f('SK_NCAND', 10))]:
        high = _2c[j] + np.array([0, 0, _tc])
        if fast:
            plan = _w(ctl, name, local, high, _nc[j][1], z_ups=(0.27, 0.3, 0.32, 0.4, 0.48))
        else:
            plan = _w(ctl, name, local, high, _nc[j][1])
        if plan is not None:
            i = j
            break
    if plan is None:
        if not _8c:
            raise ExpertFailure('no feasible bolt insertion pose')
        raise ExpertFailure('no clear transit to the insertion pose')
    _zc, _bc = _nc[i]
    pre = _2c[i]
    high = pre + np.array([0, 0, _tc])
    _kc = os.environ.get('RC_B30_AFTER_TOPPLE', '0') == '1' and part.diameter >= 0.029
    _qc = 0.0
    if os.environ.get('SK_AUTODEPTH', '1') == '1':
        _4c = X.feasible(ctl, _zc, _bc)
        if _4c is not None:
            _oc = _ps(ctl, 'hand_clr', _f('SK_HANDCLR', 0.004))
            room = _r(ctl, _4c) - (seat.top_z + _uc + _oc)
            _pc = depth
            dmax = _ps(ctl, 'dmax', _f('SK_DMAX', 0.95 if _kc else 0.75)) * part.length
            _qc = float(np.clip(room, X.BOLT_TIP_DEPTH - _pc, dmax - _pc))
            _zc = _zc - np.array([0, 0, _qc])
            if X.feasible(ctl, _zc, _bc, _4c) is None:
                _zc = _zc + np.array([0, 0, _qc])
                _qc = 0.0
    ctl.depth_adj = _qc
    ctl.phase(f'transit {name}')
    _y(ctl, plan, _7c)
    _3c = ctl.q
    sh = int(_ps(ctl, 'servo_high', 16 if fast else 30))
    if sh > 0:
        ctl.servo(_3c, tol=0.002, max_n=sh)
    for _ in range(int(_ps(ctl, 'str_max', 2))):
        _vc, _7b = X.in_hand(ctl, sc, name)
        _hc, _ec = ctl.tcp()
        _ic = _ec @ _7b[:, 0]
        _jc = math.acos(min(1.0, float(_ic[2])))
        if _jc < math.radians(_f('SK_STRTOL', 0.4)):
            break
        axis = np.cross(_ic, np.array([0, 0, 1.0]))
        ctl.joint_move(_3c)
        _gc, _dc = ctl.kin.fk(_3c)
        _cc = axis_angle_R(axis / np.linalg.norm(axis), _jc) @ _dc
        _9b = _cc @ _7b
        _bd = np.array([seat.xy[0], seat.xy[1], seat.top_z + _uc - depth - _qc])
        _xc = _bd - _9b @ np.array([part.tip_x, 0, 0])
        _0c = _xc - _cc @ _vc
        _1c = _0c + np.array([0, 0, X.P.bolt_pre_h + _qc])
        _sc = _1c + np.array([0, 0, _tc])
        if X.feasible(ctl, _sc, _cc, _3c) is None or X.feasible(ctl, _1c, _cc, _3c) is None:
            break
        _zc, pre, high, _bc = (_0c, _1c, _sc, _cc)
        ctl.phase(f'straighten {name}')
        ctl.line(high, _bc, vmax=X.P.v_near, wmax=X.P.w_bolt)
        _3c = ctl.q
        if sh > 0:
            ctl.servo(_3c, tol=0.002, max_n=sh)
    off = ctl.env.target - _3c
    qs = ctl.plan_line(pre, _bc, q0=_3c)
    ctl.follow([q + off for q in qs], vmax=X.P.v_near)
    _5c = qs[-1]
    if _kc:
        ctl.servo(_5c, tol=0.0025, max_n=8)
    else:
        _9c = int(_ps(ctl, 'servo_pre', 24 if fast else 40))
        if _9c > 0:
            ctl.servo(_5c, tol=0.001, max_n=_9c)
    if not X.holding(ctl, name):
        raise ExpertFailure(f'{name} dropped in transit')
    _wc, _8b = X.in_hand(ctl, sc, name)
    _ad = ctl.tcp()[0] + ctl.tcp()[1] @ (_wc + _8b @ np.array([part.tip_x, 0, 0]))
    err = np.array([seat.xy[0] - _ad[0], seat.xy[1] - _ad[1], 0.0])
    if np.linalg.norm(err) > 0.012:
        err *= 0.012 / np.linalg.norm(err)
    ctl.phase(f'insert {name}')
    if os.environ.get('SK_GUARD', '1') == '1':
        _q(ctl, _zc + err, _bc, top_drop=X.P.bolt_pre_h + _qc, final_xy=lambda: np.array(seat.xy) - 0.5 * (sc.env.bolt_points(name)['tip'][:2] + sc.env.bolt_points(name)['under_head'][:2]), v_seat=0.12 if _kc else None, settle_final=_kc)
    else:
        qs = ctl.plan_line(_zc + err, _bc, q0=_5c)
        off = ctl.env.target - _5c
        ctl.follow([q + off for q in qs], vmax=X.P.v_contact)
        ctl.servo(qs[-1], tol=0.001, max_n=25)
        for _ in range(int(_f('SK_FINAL', 2))):
            pts = sc.env.bolt_points(name)
            e = np.array(seat.xy) - 0.5 * (pts['tip'][:2] + pts['under_head'][:2])
            if np.linalg.norm(e) < 0.0003:
                break
            _yc, _ac = ctl.cmd_pose()
            ctl.line(_yc + np.array([e[0], e[1], 0.0]), _ac, vmax=0.03)
            ctl.servo(ctl.q, tol=0.0008, max_n=10)
    ctl.phase(f'release {name}')
    soft_release(ctl, 0.5)
    _6c = int(_ps(ctl, 'rel_hold', 2))
    if _6c > 0:
        ctl.hold(_6c)
    p, _6b = ctl.cmd_pose()
    try:
        ctl.line(p - _6b[:, 2] * _ps(ctl, 'back_out', 0.04) + np.array([0, 0, 0.02]), _6b, vmax=X.P.v_near)
    except ExpertFailure:
        pass
    X.safe_retreat(ctl, _ps(ctl, 'retreat_z', 0.25))

def _n(sc, name: str, seat) -> float:
    pts = sc.env.bolt_points(name)
    c = np.array(seat.xy)
    return float(max(np.linalg.norm(pts['tip'][:2] - c), np.linalg.norm(pts['under_head'][:2] - c)))

def _x(ctl: Ctl, sc, name: str, seat_id: str) -> None:
    seat = sc.seat(seat_id)
    part = sc.part(name)
    env = sc.env
    pts = env.bolt_points(name)
    if pts['tip'][2] > seat.top_z or pts['axis'][2] < math.cos(math.radians(12)):
        return
    if _n(sc, name, seat) < _ps(ctl, 'rec_tol', _f('SK_RECTOL', 0.0008)):
        return
    _gd = part.across_flats
    _fd = min(1.0, X.g_for_gap(_gd + 0.02))
    _jd = pts['under_head']
    _id = _jd[2] + _f('SK_RECPAD', 0.005)
    yaw = X.cur_yaw(ctl)
    _cd = X.topdown_R(yaw)
    p = np.array([pts['head'][0], pts['head'][1], _id + X.tip_depth(_fd)])
    ctl.phase(f'recentre approach {name}')
    X.approach_from_above(ctl, sc, p + np.array([0, 0, 0.04]), _cd, _fd)
    X.descend_slow(ctl, p, _cd, _fd)
    ctl.settle(tol=0.003, max_n=6)
    ctl.phase(f'recentre close {name}')
    ctl.hold(X._real_hold('RCP_REALCLOSE', X.P.close_steps), grip=0.0)
    if not X.holding(ctl, name):
        raise ExpertFailure(f'recentre: no grip on {name}')
    ctl.phase(f'recentre lift {name}')
    _hd, _dd = ctl.cmd_pose()
    lift = _f('SK_RECLIFT', 0.004)
    ctl.line(_hd + np.array([0, 0, lift]), _dd, vmax=0.05)
    ctl.servo(ctl.q, tol=0.001, max_n=10)
    rec_fine = _ps(ctl, 'rec_fine', 0.0003)
    for _ in range(4 if _ps(ctl, 'recentre', False) else 3):
        pts = env.bolt_points(name)
        mid = 0.5 * (pts['tip'][:2] + pts['under_head'][:2])
        e = np.array(seat.xy) - mid
        if np.linalg.norm(e) < rec_fine:
            break
        _hd, _dd = ctl.cmd_pose()
        ctl.line(_hd + np.array([e[0], e[1], 0.0]), _dd, vmax=0.03)
        ctl.servo(ctl.q, tol=0.0008, max_n=10)
    ctl.phase(f'recentre set down {name}')
    pts = env.bolt_points(name)
    _ed = float(pts['under_head'][2]) - (seat.top_z + _ps(ctl, 'rec_drop', _f('SK_RECDROP', 0.001)))
    _hd, _dd = ctl.cmd_pose()
    ctl.line(_hd - np.array([0, 0, max(0.0, _ed)]), _dd, vmax=0.03)
    ctl.servo(ctl.q, tol=0.0008, max_n=8)
    if getattr(ctl, '_ps', None):
        soft_release(ctl, _fd)
    else:
        X.release(ctl, _fd)
    ctl.hold(2)
    _hd, _dd = ctl.cmd_pose()
    ctl.line(_hd + np.array([0, 0, 0.05]), _dd, vmax=X.P.v_near)

def _u(ctl: Ctl, sc, name: str, seat_id: str, on: str='') -> None:
    insert_bolt(ctl, sc, name, seat_id, on)
    if on or (os.environ.get('SK_RECENTRE', '0') == '0' and (not _ps(ctl, 'recentre', False))):
        return
    b = sc.env.part_body[name]
    for _ in range(25):
        if np.linalg.norm(sc.env.data.cvel[b][3:]) < 0.01:
            break
        ctl.hold(1)
    _x(ctl, sc, name, seat_id)

def topple_nut(ctl: Ctl, sc, name: str) -> None:
    for _md in range(int(_f('SK_TOPN', 3))):
        if not X.is_on_edge(sc, name):
            return
        pos, _kd = sc.pose(name)
        part = sc.part(name)
        n = np.array([_kd[0, 2], _kd[1, 2], 0.0])
        n /= np.linalg.norm(n)
        fp = sc.env.fixture_pose

        def clearance(nn):
            start = pos[:2] - nn[:2] * (0.5 * part.thickness + 0.012)
            _ne = pos[:2] + nn[:2] * (0.5 * part.across_flats + 0.01)
            return min(fp.distance(start) - 0.02, fp.distance(_ne))
        if (clearance(-n) > clearance(n)) != bool(_md % 2):
            n = -n
        yaw = X.yaw_near(math.atan2(n[1], n[0]), X.cur_yaw(ctl))
        _ld = X.topdown_R(yaw)
        top = pos[2] + 0.5 * part.across_flats
        _od = top - _f('SK_TOPH', 0.012)
        start = pos - n * (0.5 * part.thickness + 0.012)
        _nd = _od + X.tip_depth(0.0)
        ctl.phase(f'topple {name}')
        X.approach_from_above(ctl, sc, np.array([start[0], start[1], _nd + 0.03]), _ld, 0.0)
        X.descend_slow(ctl, np.array([start[0], start[1], _nd]), _ld, 0.0)
        end = pos + n * (0.5 * part.thickness + _f('SK_TOPD', 0.03))
        ctl.line(np.array([end[0], end[1], _nd]), _ld, vmax=_ps(ctl, 'topple_v', _f('SK_TOPV', 0.08)), grip=0.0)
        X.lift(ctl, 0.05, v=X.P.v_free)
        ctl.hold(int(_ps(ctl, 'top_hold', 6)), grip=1.0)

def _t(ctl: Ctl, R: np.ndarray, lag0: np.ndarray, amp: float=0.08, n: int=8, grip=None) -> bool:
    p, _ = ctl.kin.fk(ctl.env.target)
    for k in range(n):
        _rd = amp * math.sin(2 * math.pi * (k + 1) / n)
        _pd = X.Rz(_rd) @ R
        q, err = ctl.kin.ik(p - np.array([0, 0, 0.0015]), _pd, ctl.env.target)
        if err > 0.005:
            continue
        ctl.step_to(q, grip)
        if (_1(ctl) - lag0)[2] < 0.001:
            q, _qd = ctl.kin.ik(p - np.array([0, 0, 0.0015]), R, ctl.env.target)
            ctl.step_to(q, grip)
            return True
    q, _qd = ctl.kin.ik(p, R, ctl.env.target)
    ctl.step_to(q, grip)
    return False

def place_nut(ctl: Ctl, sc, name: str, seat_id: str) -> None:
    seat = sc.seat(seat_id)
    part = sc.part(name)
    _zd, _sd = X.in_hand(ctl, sc, name)
    _1d = seat.floor_z + 0.5 * part.thickness + 0.002
    _wd = []
    for k in range(6):
        for flip in (np.eye(3), X._FLIP_X):
            _td = X.Rz(seat.flat_normal_yaw + k * math.pi / 3) @ flip
            _ud = _td @ _sd.T
            _0d = np.array([seat.xy[0], seat.xy[1], _1d]) - _ud @ _zd
            _wd.append((_0d, _ud))
    i = X.choose_tool(ctl, _wd)
    if i is None:
        raise ExpertFailure('no feasible nut placement')
    _0d, _ud = _wd[i]
    above = _f('SK_NUTABOVE', 0.012)
    depth = seat.top_z - seat.floor_z
    pre = _0d + np.array([0, 0, depth + above])
    _2d = max(pre[2] + 0.04, X.BLOCK_TOP + X.P.clear + (_0d[2] - _1d) + 0.5 * part.thickness)
    ctl.phase(f'transit {name}')
    X.transit_to(ctl, pre, _ud, _2d)
    ctl.servo(ctl.q, tol=0.001, max_n=10)
    ctl.phase(f'seat {name}')
    _xd = _1(ctl)
    v = _f('SK_VSEAT', X.P.v_contact)
    st, _yd = _o(ctl, _0d, _ud, v, _xd)
    if st == 'contact':
        ctl.phase('seat contact: hex wiggle')
        if _t(ctl, _ud, _xd):
            st, _yd = _o(ctl, _0d, _ud, v, _xd)
    if st == 'contact':
        rings = [(r, k) for r in (0.002, 0.004, 0.006) for k in range(6)]
        for r, k in rings:
            ctl.phase('seat contact: spiral')
            up = _yd + np.array([0, 0, 0.002])
            _o(ctl, up, _ud, 0.05, _xd, comply=False, z_stop=1.0)
            _vd = 2 * math.pi * k / 6
            probe = np.array([_0d[0] + r * math.cos(_vd), _0d[1] + r * math.sin(_vd), up[2]])
            _o(ctl, probe, _ud, 0.05, _xd, comply=False, z_stop=1.0)
            st, _yd = _o(ctl, np.array([probe[0], probe[1], _0d[2]]), _ud, v, _xd)
            if st == 'contact' and _t(ctl, _ud, _xd):
                st, _yd = _o(ctl, np.array([probe[0], probe[1], _0d[2]]), _ud, v, _xd)
            if st == 'reached':
                break
    ctl.settle(tol=0.001, max_n=int(_f('SK_SETTLE', 10)))
    ctl.phase(f'release {name}')
    X.release(ctl, 0.75)
    X.retreat(ctl, 0.05)

def place_washer(ctl: Ctl, sc, name: str, centre: np.ndarray, guide_top: float | None=None) -> None:
    part = sc.part(name)
    _be, _4d = X.in_hand(ctl, sc, name)
    _8d, _5d = ctl.cmd_pose()
    _9d = _5d @ _4d[:, 2]
    _fe = np.array([0, 0, 1.0]) if _9d[2] >= 0 else np.array([0, 0, -1.0])
    axis = np.cross(_9d, _fe)
    _ee = np.linalg.norm(axis)
    _6d = np.eye(3) if _ee < 1e-06 else axis_angle_R(axis / _ee, math.atan2(_ee, float(_9d @ _fe)))
    _7d = _6d @ _5d
    _de = centre - _7d @ _be
    low = 0.5 * part.thickness
    _ge = max(X.BLOCK_TOP + X.P.clear + low + 0.01, (guide_top or 0) + low + 0.03) + (_de[2] - centre[2])
    ctl.phase(f'transit {name}')
    p, _3d = ctl.cmd_pose()
    if p[2] < _ge:
        ctl.line(np.array([p[0], p[1], _ge]), _3d, vmax=X.P.v_free)
        if os.environ.get('SK_BLEND', '0') != '1':
            ctl.settle(tol=X.P.corner_tol, max_n=6)
    ctl.line(np.array([_de[0], _de[1], _ge]), _7d, vmax=X.P.v_free, wmax=X.P.w_bolt)
    ctl.settle(tol=0.002, max_n=20)
    _be, _4d = X.in_hand(ctl, sc, name)
    _de = centre - _7d @ _be
    ctl.phase(f'seat {name}')
    if guide_top is not None:
        above = np.array([_de[0], _de[1], guide_top + low + 0.01 + (_de[2] - centre[2])])
        ctl.line(above, _7d, vmax=X.P.v_near)
        ctl.settle(tol=0.001, max_n=20)
        _ae = _1(ctl)
        _o(ctl, _de, _7d, X.P.v_contact, _ae)
    else:
        _ce, _ = ctl.cmd_pose()
        d = _de - _ce
        L = float(np.linalg.norm(d))
        if L > X.P.slow_zone:
            ctl.line(_de - d / L * X.P.slow_zone, _7d, vmax=X.P.v_near)
        ctl.settle(tol=0.001, max_n=10)
        _ae = _1(ctl)
        _o(ctl, _de, _7d, X.P.v_contact, _ae)
    ctl.settle(tol=0.001, max_n=10)
    ctl.phase(f'release {name}')
    X.release(ctl, 0.75)
    X.retreat(ctl, 0.05)
_h = X.bolt_grasp_pose

def bolt_grasp_pose(ctl: Ctl, sc, name: str, yaw_ref: float):
    p, _he, w = _h(ctl, sc, name, yaw_ref)
    _je, _ie = sc.pose(name)
    if math.acos(min(1.0, abs(_ie[2, 0]))) > math.radians(55):
        return (p, _he, w)
    part = sc.part(name)
    pts = sc.env.bolt_points(name)
    top_z = max(pts['tip'][2], pts['under_head'][2])
    for _ke in np.arange(0.0, 0.04, 0.003):
        q, err = ctl.kin.ik(p + np.array([0, 0, _ke]), _he, ctl.q, iters=120)
        if err > 0.003:
            break
        _le = [h for h in ctl.kin.contacts(q) if 'fixture' in h[0] or 'fixture' in h[1]]
        if not _le:
            if p[2] + _ke - X.tip_depth(X.g_for_gap(part.diameter)) > top_z - 0.012:
                break
            return (p + np.array([0, 0, _ke]), _he, w)
    return (p, _he, w)
_g = {'place_washer': place_washer, 'bolt_grasp_pose': bolt_grasp_pose, 'bolt_corner': bolt_corner, 'bolt_tip_depth': bolt_tip_depth, 'insert_bolt': _u, 'topple_nut': topple_nut}
_d = {'place_nut': place_nut}

def install(names=None) -> None:
    sel = os.environ.get('SK_SWAPS')
    names = names or (sel.split(',') if sel else list(_g))
    for n in names:
        if n and n != 'none':
            setattr(X, n, _g.get(n) or _d[n])
_j = X.Scene.seat

def _l(self, seat_id):
    import dataclasses
    seat = _j(self, seat_id)
    off = getattr(self.env, '_sk_off', None)
    if off is None:
        return seat
    return dataclasses.replace(seat, xy=(seat.xy[0] + off[0], seat.xy[1] + off[1]))

def _0(env) -> None:
    mm = _f('SK_SEATNOISE', 0.0)
    if mm <= 0:
        env._sk_off = None
        X.Scene.seat = _j
        return
    key = int(abs(float(np.sum(env.data.qpos))) * 1000000.0) % 2 ** 32
    _me = np.random.default_rng(key).uniform(0, 2 * math.pi)
    env._sk_off = (mm / 1000 * math.cos(_me), mm / 1000 * math.sin(_me))
    X.Scene.seat = _l

def run_expert(ctl: Ctl) -> dict:
    install()
    _0(ctl.env)
    return X.run_expert(ctl)
