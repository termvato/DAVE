from __future__ import annotations
import math
import os
import sys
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

def _l(env, name):
    b = env.part_body[name]
    return {g for g in range(env.model.ngeom) if env.model.geom_bodyid[g] == b}

def _r(ctl: Ctl, name: str, local, q, tol: float=0.0015, robot: bool=True) -> list:
    env, _5 = (ctl.env, ctl.kin)
    m, d = (_5.m, _5.d)
    _5.sync()
    d.qpos[:6] = q
    mujoco.mj_kinematics(m, d)
    _7 = d.site_xpos[_5.site].copy()
    _2 = d.site_xmat[_5.site].reshape(3, 3).copy()
    _6, _1 = local
    pos = _7 + _2 @ _6
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, (_2 @ _1).ravel())
    a = env.part_qpos[name]
    d.qpos[a:a + 3] = pos
    d.qpos[a + 3:a + 7] = quat
    mujoco.mj_kinematics(m, d)
    mujoco.mj_collision(m, d)
    _8 = _l(env, name)
    out = []
    for c in d.contact[:d.ncon]:
        _3, _4 = (int(c.geom1), int(c.geom2))
        if c.dist > -tol:
            continue
        _9, _ab = (_5.robot_geom[_3], _5.robot_geom[_4])
        h1, h2 = (_3 in _8, _4 in _8)
        if h1 and _ab or (h2 and _9) or (h1 and h2) or (_9 and _ab):
            continue
        if h1 or h2:
            out.append(('held', m.geom(_4 if h1 else _3).name, float(c.dist)))
        elif robot and (_9 or _ab):
            other = _4 if _9 else _3
            if _5.part_geom[other]:
                continue
            out.append(('robot', m.geom(other).name, float(c.dist)))
    return out

def _y(ctl, name, local, qa, qb, max_dq: float=0.03) -> bool:
    n = max(2, int(math.ceil(float(np.max(np.abs(qb - qa))) / max_dq)))
    return all((not _r(ctl, name, local, qa + t * (qb - qa)) for t in np.linspace(0, 1, n + 1)[1:]))

def _u(ctl, name, local, qs, q0=None) -> bool:
    _bb = ctl.q if q0 is None else q0
    for q in qs:
        if not _y(ctl, name, local, _bb, q):
            return False
        _bb = q
    return True
_i = None

def _q(ctl: Ctl, q) -> float:
    global _i
    m, d = (ctl.kin.m, ctl.kin.d)
    if _i is None:
        _i = [g for g in range(m.ngeom) if ctl.kin.robot_geom[g] and any((k in m.body(m.geom_bodyid[g]).name for k in ('follower', 'spring_link', 'coupler', 'driver'))) and m.geom_contype[g] | m.geom_conaffinity[g]]
    d.qpos[:6] = q
    mujoco.mj_kinematics(m, d)
    low = 1000000000.0
    for g in _i:
        c, h = (m.geom_aabb[g][:3], m.geom_aabb[g][3:])
        _cb = d.geom_xmat[g].reshape(3, 3)
        _db = d.geom_xpos[g][2] + _cb[2] @ c
        low = min(low, _db - float(np.abs(_cb[2]) @ h))
    return low

def _v(ctl: Ctl, name: str, local, p_high, Rg, z_ups=(0.32, 0.4, 0.48)):
    _fb, _eb = ctl.cmd_pose()
    _gb, err = ctl.kin.ik(np.asarray(p_high, float), Rg, ctl.q, iters=150)
    seeds = [ctl.q, _gb] if err < 0.002 else [ctl.q]
    for _kb in z_ups:
        z = max(_kb, _fb[2])
        try:
            up = ctl.plan_line(np.array([_fb[0], _fb[1], z]), _eb)
        except ExpertFailure:
            continue
        if not _u(ctl, name, local, up):
            continue
        _hb = up[-1]
        for s in seeds + [_hb]:
            _ib, e = ctl.kin.ik(np.asarray(p_high, float), Rg, s, iters=150)
            if e > 0.002:
                continue
            _ib[5] = _hb[5] + X.wrap(_ib[5] - _hb[5])
            if not _r(ctl, name, local, _ib) and _y(ctl, name, local, _hb, _ib):
                return [('line', up), ('joint', _ib)]
        _jb, e = ctl.kin.ik(np.array([_fb[0], _fb[1], z]), Rg, _hb, iters=150)
        if e > 0.002:
            continue
        _jb[5] = _hb[5] + X.wrap(_jb[5] - _hb[5])
        if _r(ctl, name, local, _jb) or not _y(ctl, name, local, _hb, _jb):
            continue
        try:
            across = ctl.plan_line(np.array([p_high[0], p_high[1], z]), Rg, q0=_jb)
            down = ctl.plan_line(np.asarray(p_high, float), Rg, q0=across[-1])
        except ExpertFailure:
            continue
        if _u(ctl, name, local, across, _jb) and _u(ctl, name, local, down, across[-1]):
            return [('line', up), ('joint', _jb), ('line', across), ('line', down)]
    return None

def _x(ctl: Ctl, plan, rot_step: float) -> None:
    for kind, x in plan:
        if kind == 'line':
            ctl.follow(x, vmax=X.P.v_free)
            if os.environ.get('SK_BLEND', '0') != '1':
                ctl.settle(tol=X.P.corner_tol, max_n=6)
        else:
            ctl.joint_move(x, step=rot_step)

def _0(ctl: Ctl) -> np.ndarray:
    pt, _ = ctl.kin.fk(ctl.env.target)
    _lb, _ = ctl.kin.fk(ctl.env.data.qpos[:6].copy())
    return pt - _lb

def _n(ctl: Ctl, p_goal: np.ndarray, R: np.ndarray, v: float, lag0: np.ndarray, comply: bool=True, z_stop: float | None=None, xy_tol: float | None=None, grip=None):
    z_stop = _f('SK_ZSTOP', 0.0025) if z_stop is None else z_stop
    xy_tol = _f('SK_XYTOL', 0.0006) if xy_tol is None else xy_tol
    _ob, _ = ctl.kin.fk(ctl.env.target)
    shift = np.zeros(3)
    for _ in range(400):
        _nb = _0(ctl) - lag0
        if _nb[2] > z_stop:
            return ('contact', _ob)
        if comply and _nb[2] > _f('SK_COMPLYZ', 0.0008) and (np.linalg.norm(_nb[:2]) > xy_tol):
            _mb = np.array([_nb[0], _nb[1], 0.0]) * _f('SK_COMPLY', 0.8)
            shift -= _mb
            _ob = _ob - _mb
        d = p_goal + shift - _ob
        L = float(np.linalg.norm(d))
        if L < 0.0001:
            return ('reached', _ob)
        _ob = _ob + d * min(1.0, v * 0.05 / L)
        q, err = ctl.kin.ik(_ob, R, ctl.env.target)
        if err > 0.005:
            return ('contact', _ob)
        ctl.step_to(q, grip)
    return ('reached', _ob)

def _o(ctl: Ctl, p_goal: np.ndarray, R: np.ndarray, top_drop: float, final_xy=None, grip=None) -> str:
    _qb = _0(ctl)
    _rb, _ = ctl.kin.fk(ctl.env.target)
    v = _f('SK_VSEAT', X.P.v_contact)
    st, _sb = _n(ctl, p_goal, R, v, _qb, grip=grip)
    tries = 0
    rings = [(r, k) for r in (0.002, 0.004, 0.006, 0.008, 0.01) for k in range(8 if r > 0.003 else 6)]
    while st == 'contact' and tries < len(rings):
        ctl.phase('seat contact')
        down = _rb[2] - _sb[2]
        if down > top_drop + 0.006:
            break
        r, k = rings[tries]
        tries += 1
        n = 8 if r > 0.003 else 6
        _pb = 2 * math.pi * k / n + (0.5 if r > 0.003 else 0.0)
        up = _sb + np.array([0, 0, 0.002])
        _n(ctl, up, R, 0.05, _qb, comply=False, z_stop=1.0, grip=grip)
        probe = np.array([p_goal[0] + r * math.cos(_pb), p_goal[1] + r * math.sin(_pb), up[2]])
        _n(ctl, probe, R, 0.05, _qb, comply=False, z_stop=1.0, grip=grip)
        st, _sb = _n(ctl, np.array([probe[0], probe[1], p_goal[2]]), R, v, _qb, grip=grip)
    if final_xy is not None and st == 'reached':
        for _ in range(int(_f('SK_FINAL', 2))):
            e = final_xy()
            if np.linalg.norm(e) < 0.0003:
                break
            e = e * min(1.0, 0.003 / max(1e-09, float(np.linalg.norm(e))))
            _tb, _ = ctl.kin.fk(ctl.env.target)
            _n(ctl, _tb + np.array([e[0], e[1], 0.0]), R, 0.02, _0(ctl), comply=False, z_stop=1.0, grip=grip)
    ctl.settle(tol=0.001, max_n=int(_f('SK_SETTLE', 10)), grip=grip)
    return st

def soft_release(ctl: Ctl, g_final: float=0.5) -> None:
    n = int(_f('SK_RELN', 0))
    if n <= 0:
        X.release(ctl, g_final)
        return
    _ub = X.gripper_meas(ctl)
    lo, hi = (_ub - _f('SK_RELLO', 0.03), _ub + _f('SK_RELHI', 0.03))
    for k in range(1, n + 1):
        ctl.hold(1, grip=lo + (hi - lo) * k / n)
    ctl.hold(X._rh('RCP_REALOPEN', X.P.open_steps), grip=g_final)

def insert_bolt(ctl: Ctl, sc, name: str, seat_id: str, on: str='') -> None:
    seat = sc.seat(seat_id)
    part = sc.part(name)
    if not X.holding(ctl, name):
        raise ExpertFailure(f'{name} not in hand before insertion')
    _hc, _wb = X.in_hand(ctl, sc, name)
    local = (_hc, _wb)
    _gc = sc.part(on).thickness if on else 0.0
    _9b, _oc = ([], [])
    for k in range(24):
        _yb = X.Rz(k * math.pi / 12) @ X._HEAD_UP
        _0b = _yb @ _wb.T
        _vc = np.array([seat.xy[0], seat.xy[1], seat.top_z + _gc - X.bolt_tip_depth(part)])
        _jc = _vc - _yb @ np.array([part.tip_x, 0, 0])
        _lc = _jc - _0b @ _hc
        _9b.append((_lc, _0b))
        _oc.append(_lc + np.array([0, 0, X.P.bolt_pre_h]))
    _ec = sc.env.mass(name) > 0.02
    _sc = _f('SK_ROTSTEP', 0.049) if _ec else 0.049
    _tc = []
    for i, (_lc, _0b) in enumerate(_9b):
        q = X.feasible(ctl, _lc, _0b)
        if q is None or X.feasible(ctl, _oc[i], _0b, q) is None:
            continue
        _tc.append((float(np.max(np.abs(q - ctl.q))), i))
    _tc.sort()
    plan, i = (None, None)
    for _4b, j in _tc[:int(_f('SK_NCAND', 10))]:
        high = _oc[j] + np.array([0, 0, X.P.bolt_high_h])
        plan = _v(ctl, name, local, high, _9b[j][1])
        if plan is not None:
            i = j
            break
    if plan is None:
        if not _tc:
            raise ExpertFailure('no feasible bolt insertion pose')
        raise ExpertFailure('no clear transit to the insertion pose')
    _lc, _0b = _9b[i]
    pre = _oc[i]
    high = pre + np.array([0, 0, X.P.bolt_high_h])
    _cc = 0.0
    if os.environ.get('SK_AUTODEPTH', '1') == '1':
        _qc = X.feasible(ctl, _lc, _0b)
        if _qc is not None:
            _ac = _f('SK_HANDCLR', 0.004)
            room = _q(ctl, _qc) - (seat.top_z + _gc + _ac)
            _bc = X.bolt_tip_depth(part)
            _dc = _f('SK_DMAX', 0.75) * part.length
            _cc = float(np.clip(room, X.BOLT_TIP_DEPTH - _bc, _dc - _bc))
            _lc = _lc - np.array([0, 0, _cc])
            if X.feasible(ctl, _lc, _0b, _qc) is None:
                _lc = _lc + np.array([0, 0, _cc])
                _cc = 0.0
    ctl.depth_adj = _cc
    ctl.phase(f'transit {name}')
    _x(ctl, plan, _sc)
    _pc = ctl.q
    ctl.servo(_pc, tol=0.002, max_n=30)
    for _ in range(2):
        _hc, _wb = X.in_hand(ctl, sc, name)
        _6b, _3b = ctl.tcp()
        _7b = _3b @ _wb[:, 0]
        _8b = math.acos(min(1.0, float(_7b[2])))
        if _8b < math.radians(_f('SK_STRTOL', 0.4)):
            break
        axis = np.cross(_7b, np.array([0, 0, 1.0]))
        ctl.joint_move(_pc)
        _5b, _2b = ctl.kin.fk(_pc)
        _1b = axis_angle_R(axis / np.linalg.norm(axis), _8b) @ _2b
        _yb = _1b @ _wb
        _vc = np.array([seat.xy[0], seat.xy[1], seat.top_z + _gc - X.bolt_tip_depth(part) - _cc])
        _jc = _vc - _yb @ np.array([part.tip_x, 0, 0])
        _mc = _jc - _1b @ _hc
        _nc = _mc + np.array([0, 0, X.P.bolt_pre_h + _cc])
        _fc = _nc + np.array([0, 0, X.P.bolt_high_h])
        if X.feasible(ctl, _fc, _1b, _pc) is None or X.feasible(ctl, _nc, _1b, _pc) is None:
            break
        _lc, pre, high, _0b = (_mc, _nc, _fc, _1b)
        ctl.phase(f'straighten {name}')
        ctl.line(high, _0b, vmax=X.P.v_near, wmax=0.6)
        _pc = ctl.q
        ctl.servo(_pc, tol=0.002, max_n=30)
    off = ctl.env.target - _pc
    qs = ctl.plan_line(pre, _0b, q0=_pc)
    ctl.follow([q + off for q in qs], vmax=X.P.v_near)
    _rc = qs[-1]
    ctl.servo(_rc, tol=0.001, max_n=40)
    if not X.holding(ctl, name):
        raise ExpertFailure(f'{name} dropped in transit')
    _ic, _xb = X.in_hand(ctl, sc, name)
    _uc = ctl.tcp()[0] + ctl.tcp()[1] @ (_ic + _xb @ np.array([part.tip_x, 0, 0]))
    err = np.array([seat.xy[0] - _uc[0], seat.xy[1] - _uc[1], 0.0])
    if np.linalg.norm(err) > 0.012:
        err *= 0.012 / np.linalg.norm(err)
    ctl.phase(f'insert {name}')
    if os.environ.get('SK_GUARD', '1') == '1':
        _o(ctl, _lc + err, _0b, top_drop=X.P.bolt_pre_h + _cc, final_xy=lambda: np.array(seat.xy) - 0.5 * (sc.env.bolt_points(name)['tip'][:2] + sc.env.bolt_points(name)['under_head'][:2]))
    else:
        qs = ctl.plan_line(_lc + err, _0b, q0=_rc)
        off = ctl.env.target - _rc
        ctl.follow([q + off for q in qs], vmax=X.P.v_contact)
        ctl.servo(qs[-1], tol=0.001, max_n=25)
        for _ in range(int(_f('SK_FINAL', 2))):
            pts = sc.env.bolt_points(name)
            e = np.array(seat.xy) - 0.5 * (pts['tip'][:2] + pts['under_head'][:2])
            if np.linalg.norm(e) < 0.0003:
                break
            _kc, _zb = ctl.cmd_pose()
            ctl.line(_kc + np.array([e[0], e[1], 0.0]), _zb, vmax=0.03)
            ctl.servo(ctl.q, tol=0.0008, max_n=10)
    ctl.phase(f'release {name}')
    soft_release(ctl, 0.5)
    ctl.hold(2)
    p, _vb = ctl.cmd_pose()
    try:
        ctl.line(p - _vb[:, 2] * 0.04 + np.array([0, 0, 0.02]), _vb, vmax=X.P.v_near)
    except ExpertFailure:
        pass
    X.safe_retreat(ctl, 0.25)

def _m(sc, name: str, seat) -> float:
    pts = sc.env.bolt_points(name)
    c = np.array(seat.xy)
    return float(max(np.linalg.norm(pts['tip'][:2] - c), np.linalg.norm(pts['under_head'][:2] - c)))

def _w(ctl: Ctl, sc, name: str, seat_id: str) -> None:
    seat = sc.seat(seat_id)
    part = sc.part(name)
    env = sc.env
    pts = env.bolt_points(name)
    if pts['tip'][2] > seat.top_z or pts['axis'][2] < math.cos(math.radians(12)):
        return
    if _m(sc, name, seat) < _f('SK_RECTOL', 0.0008):
        return
    _0c = part.across_flats
    _zc = min(1.0, X.g_for_gap(_0c + 0.02))
    _3c = pts['under_head']
    _2c = _3c[2] + _f('SK_RECPAD', 0.005)
    yaw = X.cur_yaw(ctl)
    _wc = X.topdown_R(yaw)
    p = np.array([pts['head'][0], pts['head'][1], _2c + X.tip_depth(_zc)])
    ctl.phase(f'recentre approach {name}')
    X.approach_from_above(ctl, sc, p + np.array([0, 0, 0.04]), _wc, _zc)
    X.descend_slow(ctl, p, _wc, _zc)
    ctl.settle(tol=0.003, max_n=6)
    ctl.phase(f'recentre close {name}')
    ctl.hold(X._rh('RCP_REALCLOSE', X.P.close_steps), grip=0.0)
    if not X.holding(ctl, name):
        raise ExpertFailure(f'recentre: no grip on {name}')
    ctl.phase(f'recentre lift {name}')
    _1c, _xc = ctl.cmd_pose()
    lift = _f('SK_RECLIFT', 0.004)
    ctl.line(_1c + np.array([0, 0, lift]), _xc, vmax=0.05)
    ctl.servo(ctl.q, tol=0.001, max_n=10)
    for _ in range(3):
        pts = env.bolt_points(name)
        mid = 0.5 * (pts['tip'][:2] + pts['under_head'][:2])
        e = np.array(seat.xy) - mid
        if np.linalg.norm(e) < 0.0003:
            break
        _1c, _xc = ctl.cmd_pose()
        ctl.line(_1c + np.array([e[0], e[1], 0.0]), _xc, vmax=0.03)
        ctl.servo(ctl.q, tol=0.0008, max_n=10)
    ctl.phase(f'recentre set down {name}')
    pts = env.bolt_points(name)
    _yc = float(pts['under_head'][2]) - (seat.top_z + _f('SK_RECDROP', 0.001))
    _1c, _xc = ctl.cmd_pose()
    ctl.line(_1c - np.array([0, 0, max(0.0, _yc)]), _xc, vmax=0.03)
    ctl.servo(ctl.q, tol=0.0008, max_n=8)
    X.release(ctl, _zc)
    ctl.hold(2)
    _1c, _xc = ctl.cmd_pose()
    ctl.line(_1c + np.array([0, 0, 0.05]), _xc, vmax=X.P.v_near)

def _t(ctl: Ctl, sc, name: str, seat_id: str, on: str='') -> None:
    insert_bolt(ctl, sc, name, seat_id, on)
    if on or os.environ.get('SK_RECENTRE', '0') == '0':
        return
    b = sc.env.part_body[name]
    for _ in range(25):
        if np.linalg.norm(sc.env.data.cvel[b][3:]) < 0.01:
            break
        ctl.hold(1)
    _w(ctl, sc, name, seat_id)

def topple_nut(ctl: Ctl, sc, name: str) -> None:
    for _6c in range(int(_f('SK_TOPN', 3))):
        if not X.is_on_edge(sc, name):
            return
        pos, _4c = sc.pose(name)
        part = sc.part(name)
        n = np.array([_4c[0, 2], _4c[1, 2], 0.0])
        n /= np.linalg.norm(n)
        fp = sc.env.fixture_pose

        def clearance(nn):
            start = pos[:2] - nn[:2] * (0.5 * part.thickness + 0.012)
            _8d = pos[:2] + nn[:2] * (0.5 * part.across_flats + 0.01)
            return min(fp.distance(start) - 0.02, fp.distance(_8d))
        if (clearance(-n) > clearance(n)) != bool(_6c % 2):
            n = -n
        yaw = X.yaw_near(math.atan2(n[1], n[0]), X.cur_yaw(ctl))
        _5c = X.topdown_R(yaw)
        top = pos[2] + 0.5 * part.across_flats
        _8c = top - _f('SK_TOPH', 0.012)
        start = pos - n * (0.5 * part.thickness + 0.012)
        _7c = _8c + X.tip_depth(0.0)
        ctl.phase(f'topple {name}')
        X.approach_from_above(ctl, sc, np.array([start[0], start[1], _7c + 0.03]), _5c, 0.0)
        X.descend_slow(ctl, np.array([start[0], start[1], _7c]), _5c, 0.0)
        end = pos + n * (0.5 * part.thickness + _f('SK_TOPD', 0.03))
        ctl.line(np.array([end[0], end[1], _7c]), _5c, vmax=_f('SK_TOPV', 0.08), grip=0.0)
        X.lift(ctl, 0.05, v=X.P.v_free)
        ctl.hold(6, grip=1.0)

def _s(ctl: Ctl, R: np.ndarray, lag0: np.ndarray, amp: float=0.08, n: int=8, grip=None) -> bool:
    p, _ = ctl.kin.fk(ctl.env.target)
    for k in range(n):
        _bd = amp * math.sin(2 * math.pi * (k + 1) / n)
        _9c = X.Rz(_bd) @ R
        q, err = ctl.kin.ik(p - np.array([0, 0, 0.0015]), _9c, ctl.env.target)
        if err > 0.005:
            continue
        ctl.step_to(q, grip)
        if (_0(ctl) - lag0)[2] < 0.001:
            q, _ad = ctl.kin.ik(p - np.array([0, 0, 0.0015]), R, ctl.env.target)
            ctl.step_to(q, grip)
            return True
    q, _ad = ctl.kin.ik(p, R, ctl.env.target)
    ctl.step_to(q, grip)
    return False

def place_nut(ctl: Ctl, sc, name: str, seat_id: str) -> None:
    seat = sc.seat(seat_id)
    part = sc.part(name)
    _kd, _cd = X.in_hand(ctl, sc, name)
    _md = seat.floor_z + 0.5 * part.thickness + 0.002
    _gd = []
    for k in range(6):
        for _hd in (np.eye(3), X._FLIP_X):
            _dd = X.Rz(seat.flat_normal_yaw + k * math.pi / 3) @ _hd
            _ed = _dd @ _cd.T
            _ld = np.array([seat.xy[0], seat.xy[1], _md]) - _ed @ _kd
            _gd.append((_ld, _ed))
    i = X.choose_tool(ctl, _gd)
    if i is None:
        raise ExpertFailure('no feasible nut placement')
    _ld, _ed = _gd[i]
    above = _f('SK_NUTABOVE', 0.012)
    depth = seat.top_z - seat.floor_z
    pre = _ld + np.array([0, 0, depth + above])
    _nd = max(pre[2] + 0.04, X.BLOCK_TOP + X.P.clear + (_ld[2] - _md) + 0.5 * part.thickness)
    ctl.phase(f'transit {name}')
    X.transit_to(ctl, pre, _ed, _nd)
    ctl.servo(ctl.q, tol=0.001, max_n=10)
    ctl.phase(f'seat {name}')
    _id = _0(ctl)
    v = _f('SK_VSEAT', X.P.v_contact)
    st, _jd = _n(ctl, _ld, _ed, v, _id)
    if st == 'contact':
        ctl.phase('seat contact: hex wiggle')
        if _s(ctl, _ed, _id):
            st, _jd = _n(ctl, _ld, _ed, v, _id)
    if st == 'contact':
        rings = [(r, k) for r in (0.002, 0.004, 0.006) for k in range(6)]
        for r, k in rings:
            ctl.phase('seat contact: spiral')
            up = _jd + np.array([0, 0, 0.002])
            _n(ctl, up, _ed, 0.05, _id, comply=False, z_stop=1.0)
            _fd = 2 * math.pi * k / 6
            probe = np.array([_ld[0] + r * math.cos(_fd), _ld[1] + r * math.sin(_fd), up[2]])
            _n(ctl, probe, _ed, 0.05, _id, comply=False, z_stop=1.0)
            st, _jd = _n(ctl, np.array([probe[0], probe[1], _ld[2]]), _ed, v, _id)
            if st == 'contact' and _s(ctl, _ed, _id):
                st, _jd = _n(ctl, np.array([probe[0], probe[1], _ld[2]]), _ed, v, _id)
            if st == 'reached':
                break
    ctl.settle(tol=0.001, max_n=int(_f('SK_SETTLE', 10)))
    ctl.phase(f'release {name}')
    X.release(ctl, 0.75)
    X.retreat(ctl, 0.05)

def place_washer(ctl: Ctl, sc, name: str, centre: np.ndarray, guide_top: float | None=None) -> None:
    part = sc.part(name)
    _wd, _pd = X.in_hand(ctl, sc, name)
    _td, _qd = ctl.cmd_pose()
    _ud = _qd @ _pd[:, 2]
    _0d = np.array([0, 0, 1.0]) if _ud[2] >= 0 else np.array([0, 0, -1.0])
    axis = np.cross(_ud, _0d)
    _zd = np.linalg.norm(axis)
    _rd = np.eye(3) if _zd < 1e-06 else axis_angle_R(axis / _zd, math.atan2(_zd, float(_ud @ _0d)))
    _sd = _rd @ _qd
    _yd = centre - _sd @ _wd
    low = 0.5 * part.thickness
    _1d = max(X.BLOCK_TOP + X.P.clear + low + 0.01, (guide_top or 0) + low + 0.03) + (_yd[2] - centre[2])
    ctl.phase(f'transit {name}')
    p, _od = ctl.cmd_pose()
    if p[2] < _1d:
        ctl.line(np.array([p[0], p[1], _1d]), _od, vmax=X.P.v_free)
        if os.environ.get('SK_BLEND', '0') != '1':
            ctl.settle(tol=X.P.corner_tol, max_n=6)
    ctl.line(np.array([_yd[0], _yd[1], _1d]), _sd, vmax=X.P.v_free, wmax=X.P.w_bolt)
    ctl.settle(tol=0.002, max_n=20)
    _wd, _pd = X.in_hand(ctl, sc, name)
    _yd = centre - _sd @ _wd
    ctl.phase(f'seat {name}')
    if guide_top is not None:
        above = np.array([_yd[0], _yd[1], guide_top + low + 0.01 + (_yd[2] - centre[2])])
        ctl.line(above, _sd, vmax=X.P.v_near)
        ctl.settle(tol=0.001, max_n=20)
        _vd = _0(ctl)
        _n(ctl, _yd, _sd, X.P.v_contact, _vd)
    else:
        _xd, _ = ctl.cmd_pose()
        d = _yd - _xd
        L = float(np.linalg.norm(d))
        if L > X.P.slow_zone:
            ctl.line(_yd - d / L * X.P.slow_zone, _sd, vmax=X.P.v_near)
        ctl.settle(tol=0.001, max_n=10)
        _vd = _0(ctl)
        _n(ctl, _yd, _sd, X.P.v_contact, _vd)
    ctl.settle(tol=0.001, max_n=10)
    ctl.phase(f'release {name}')
    X.release(ctl, 0.75)
    X.retreat(ctl, 0.05)
_h = X.bolt_grasp_pose

def bolt_grasp_pose(ctl: Ctl, sc, name: str, yaw_ref: float):
    p, _2d, w = _h(ctl, sc, name, yaw_ref)
    _4d, _3d = sc.pose(name)
    if math.acos(min(1.0, abs(_3d[2, 0]))) > math.radians(55):
        return (p, _2d, w)
    part = sc.part(name)
    pts = sc.env.bolt_points(name)
    top_z = max(pts['tip'][2], pts['under_head'][2])
    for _5d in np.arange(0.0, 0.04, 0.003):
        q, err = ctl.kin.ik(p + np.array([0, 0, _5d]), _2d, ctl.q, iters=120)
        if err > 0.003:
            break
        _6d = [h for h in ctl.kin.contacts(q) if 'fixture' in h[0] or 'fixture' in h[1]]
        if not _6d:
            if p[2] + _5d - X.tip_depth(X.g_for_gap(part.diameter)) > top_z - 0.012:
                break
            return (p + np.array([0, 0, _5d]), _2d, w)
    return (p, _2d, w)
_g = {'place_washer': place_washer, 'bolt_grasp_pose': bolt_grasp_pose, 'bolt_corner': bolt_corner, 'bolt_tip_depth': bolt_tip_depth, 'insert_bolt': _t, 'topple_nut': topple_nut}
_d = {'place_nut': place_nut}

def install(names=None) -> None:
    sel = os.environ.get('SK_SWAPS')
    names = names or (sel.split(',') if sel else list(_g))
    for n in names:
        if n and n != 'none':
            setattr(X, n, _g.get(n) or _d[n])
_j = X.Scene.seat

def _k(self, seat_id):
    import dataclasses
    seat = _j(self, seat_id)
    off = getattr(self.env, '_sk_off', None)
    if off is None:
        return seat
    return dataclasses.replace(seat, xy=(seat.xy[0] + off[0], seat.xy[1] + off[1]))

def _z(env) -> None:
    mm = _f('SK_SEATNOISE', 0.0)
    if mm <= 0:
        env._sk_off = None
        X.Scene.seat = _j
        return
    key = int(abs(float(np.sum(env.data.qpos))) * 1000000.0) % 2 ** 32
    _7d = np.random.default_rng(key).uniform(0, 2 * math.pi)
    env._sk_off = (mm / 1000 * math.cos(_7d), mm / 1000 * math.sin(_7d))
    X.Scene.seat = _k

def run_expert(ctl: Ctl) -> dict:
    install()
    _z(ctl.env)
    return X.run_expert(ctl)
