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

def _q(env, name):
    b = env.part_body[name]
    return {g for g in range(env.model.ngeom) if env.model.geom_bodyid[g] == b}

def _ps(ctl: Ctl, key: str, default):
    ps = getattr(ctl, '_ps', None)
    return default if ps is None else ps.get(key, default)

def _l(ctl: Ctl, q) -> bool:
    _6 = ctl.kin
    if not hasattr(_6, '_boxb'):
        return False
    if not -4.450589 <= q[0] <= -1.413467 or not -2.740167 <= q[2] <= -0.575959:
        return True
    _7 = _6._sd
    _7.qpos[:6] = q
    mujoco.mj_kinematics(_6.m, _7)
    pts = _7.xpos[_6._boxb] - _7.xpos[_6._base]
    return bool((pts[:, 2] < -0.185).any() or (pts[:, 1] > 0.435).any() or (pts[:, 1] < -0.585).any() or (pts[:, 0] < -0.485).any() or (pts[:, 0] > 0.935).any())

def _v(ctl: Ctl, name: str, local, q, tol: float=0.0015, robot: bool=True) -> list:
    if _ps(ctl, 'box_safe', False) and _l(ctl, q):
        return [('box', 'safety_box', -0.01)]
    env, _cb = (ctl.env, ctl.kin)
    m, d = (_cb.m, _cb.d)
    _cb.sync()
    d.qpos[:6] = q
    mujoco.mj_kinematics(m, d)
    _eb = d.site_xpos[_cb.site].copy()
    _9 = d.site_xmat[_cb.site].reshape(3, 3).copy()
    _db, _8 = local
    pos = _eb + _9 @ _db
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, (_9 @ _8).ravel())
    a = env.part_qpos[name]
    d.qpos[a:a + 3] = pos
    d.qpos[a + 3:a + 7] = quat
    mujoco.mj_kinematics(m, d)
    mujoco.mj_collision(m, d)
    _fb = _q(env, name)
    out = []
    for c in d.contact[:d.ncon]:
        _ab, _bb = (int(c.geom1), int(c.geom2))
        if c.dist > -tol:
            continue
        _gb, _hb = (_cb.robot_geom[_ab], _cb.robot_geom[_bb])
        h1, h2 = (_ab in _fb, _bb in _fb)
        if h1 and _hb or (h2 and _gb) or (h1 and h2) or (_gb and _hb):
            continue
        if h1 or h2:
            out.append(('held', m.geom(_bb if h1 else _ab).name, float(c.dist)))
        elif robot and (_gb or _hb):
            other = _bb if _gb else _ab
            if _cb.part_geom[other]:
                continue
            out.append(('robot', m.geom(other).name, float(c.dist)))
    return out

def _2(ctl, name, local, qa, qb, max_dq: float=0.03) -> bool:
    n = max(2, int(math.ceil(float(np.max(np.abs(qb - qa))) / max_dq)))
    return all((not _v(ctl, name, local, qa + t * (qb - qa)) for t in np.linspace(0, 1, n + 1)[1:]))

def _y(ctl, name, local, qs, q0=None) -> bool:
    _ib = ctl.q if q0 is None else q0
    for q in qs:
        if not _2(ctl, name, local, _ib, q):
            return False
        _ib = q
    return True
_j = None

def _u(ctl: Ctl, q) -> float:
    global _j
    m, d = (ctl.kin.m, ctl.kin.d)
    if _j is None:
        _j = [g for g in range(m.ngeom) if ctl.kin.robot_geom[g] and any((k in m.body(m.geom_bodyid[g]).name for k in ('follower', 'spring_link', 'coupler', 'driver'))) and m.geom_contype[g] | m.geom_conaffinity[g]]
    d.qpos[:6] = q
    mujoco.mj_kinematics(m, d)
    low = 1000000000.0
    for g in _j:
        c, h = (m.geom_aabb[g][:3], m.geom_aabb[g][3:])
        _jb = d.geom_xmat[g].reshape(3, 3)
        _kb = d.geom_xpos[g][2] + _jb[2] @ c
        low = min(low, _kb - float(np.abs(_jb[2]) @ h))
    return low

def _m(ctl, msg: str) -> None:
    if os.environ.get('RCP_CARRYDBG', '0') == '1':
        print(f'[carrydbg] step {ctl.env.step_count} {msg}', file=sys.stderr, flush=True)

def _5(part, p_l):
    """RCP_ZCAP=1: lowest carry height to try first for a held bolt: fixture top +
    clearance + the farthest the bolt can reach below the tool + margin. None = off."""
    if os.environ.get('RCP_ZCAP', '0') != '1':
        return None
    reach = float(np.linalg.norm(p_l)) + max(abs(part.tip_x), 0.5 * (part.length + part.head_height))
    return X.BLOCK_TOP + X.P.clear + reach + _f('RCP_ZCAP_MARGIN', 0.04)
_h = [True]

def _z(ctl: Ctl, name: str, local, p_high, Rg, z_ups=(0.32, 0.4, 0.48), z_cap=None):
    z_ups = _ps(ctl, 'z_ups', z_ups)
    if z_cap is not None and z_cap < z_ups[0]:
        z_ups = (float(z_cap),) + tuple(z_ups)
    _rb, _lb = ctl.cmd_pose()
    _sb, err = ctl.kin.ik(np.asarray(p_high, float), Rg, ctl.q, iters=150)
    seeds = [ctl.q, _sb] if err < 0.002 else [ctl.q]
    for _wb in z_ups:
        _ob = getattr(ctl, '_deadline', None)
        if _ob is not None and _time.perf_counter() >= _ob:
            raise X.EpisodeDone()
        z = max(_wb, _rb[2])
        try:
            up = ctl.plan_line(np.array([_rb[0], _rb[1], z]), _lb)
        except ExpertFailure:
            continue
        if not _y(ctl, name, local, up):
            continue
        q_up = up[-1]
        for s in seeds + [q_up]:
            qh, e = ctl.kin.ik(np.asarray(p_high, float), Rg, s, iters=150)
            if e > 0.002:
                continue
            qh[5] = q_up[5] + X.wrap(qh[5] - q_up[5])
            if not _v(ctl, name, local, qh) and _2(ctl, name, local, q_up, qh):
                return [('line', up), ('joint', qh)]
            if os.environ.get('RCP_CARRYDBG', '0') == '1':
                hh = _v(ctl, name, local, qh)
                bad = [(round(float(t), 2), _v(ctl, name, local, q_up + t * (qh - q_up))[:1]) for t in np.linspace(0, 1, 21)[1:]]
                _m(ctl, f'direct z {z:.3f} fail: end {hh[:2]} dq {np.round(qh - q_up, 2).tolist()} path {[b for b in bad if b[1]][:3]}')
        if os.environ.get('RCP_CARRY_BLEND', '0') == '1' and (_h[0] or os.environ.get('RCP_CARRY_BLEND_HEAVY', '0') == '1'):
            try:
                bl = ctl.plan_line(np.asarray(p_high, float), Rg, q0=q_up)
            except ExpertFailure:
                bl = None
            if bl:
                jump = max((float(np.max(np.abs(b - a))) for a, b in zip([q_up] + bl[:-1], bl)))
                ok = jump <= 0.2 and _y(ctl, name, local, bl, q_up)
                _m(ctl, f'blend z {z:.3f} n {len(bl)} jump {jump:.3f} ok {ok} dq {np.round(bl[-1] - q_up, 2).tolist()}')
                if ok:
                    sub = max(1, int(_f('RCP_CARRY_BLEND_SUB', 4)))
                    _nb, prev = ([], q_up)
                    for qb in bl:
                        _nb += [prev + (qb - prev) * k / sub for k in range(1, sub + 1)]
                        prev = qb
                    return [('line', up), ('line', _nb)]
        _ub, e = ctl.kin.ik(np.array([_rb[0], _rb[1], z]), Rg, q_up, iters=150)
        if e <= 0.002:
            _ub[5] = q_up[5] + X.wrap(_ub[5] - q_up[5])
            if not _v(ctl, name, local, _ub) and _2(ctl, name, local, q_up, _ub):
                try:
                    across = ctl.plan_line(np.array([p_high[0], p_high[1], z]), Rg, q0=_ub)
                    down = ctl.plan_line(np.asarray(p_high, float), Rg, q0=across[-1])
                except ExpertFailure:
                    across = down = None
                if across and down and _y(ctl, name, local, across, _ub) and _y(ctl, name, local, down, across[-1]):
                    return [('line', up), ('joint', _ub), ('line', across), ('line', down)]
        if _ps(ctl, 'box_safe', False):
            try:
                _mb = ctl.plan_line(np.array([p_high[0], p_high[1], z]), _lb, q0=q_up)
            except ExpertFailure:
                _mb = None
            if _mb and _y(ctl, name, local, _mb, q_up):
                _tb = _mb[-1]
                for s in (_tb, _sb):
                    _vb, _qb = ctl.kin.ik(np.array([p_high[0], p_high[1], z]), Rg, s, iters=150)
                    if _qb > 0.002:
                        continue
                    _vb[5] = _tb[5] + X.wrap(_vb[5] - _tb[5])
                    if _v(ctl, name, local, _vb) or not _2(ctl, name, local, _tb, _vb):
                        continue
                    try:
                        _pb = ctl.plan_line(np.asarray(p_high, float), Rg, q0=_vb)
                    except ExpertFailure:
                        continue
                    if _y(ctl, name, local, _pb, _vb):
                        return [('line', up), ('line', _mb), ('joint', _vb), ('line', _pb)]
    return None

def _1(ctl: Ctl, plan, rot_step: float) -> None:
    _xb = int(_ps(ctl, 'corner_max_n', 6))
    for kind, x in plan:
        _m(ctl, f'{kind} start z {ctl.cmd_pose()[0][2]:.3f}')
        if kind == 'line':
            ctl.follow(x, vmax=X.P.v_free)
            _m(ctl, f'line done z {ctl.cmd_pose()[0][2]:.3f}')
            if os.environ.get('SK_BLEND', '0') != '1' and _xb > 0:
                ctl.settle(tol=X.P.corner_tol, max_n=_xb)
        else:
            ctl.joint_move(x, step=rot_step)
    _m(ctl, f'transit moves done z {ctl.cmd_pose()[0][2]:.3f} rot_step {rot_step}')

def _4(ctl: Ctl) -> np.ndarray:
    pt, _ = ctl.kin.fk(ctl.env.target)
    _yb, _ = ctl.kin.fk(ctl.env.data.qpos[:6].copy())
    return pt - _yb

def _s(ctl: Ctl, p_goal: np.ndarray, R: np.ndarray, v: float, lag0: np.ndarray, comply: bool=True, z_stop: float | None=None, xy_tol: float | None=None, grip=None):
    z_stop = _f('SK_ZSTOP', 0.0025) if z_stop is None else z_stop
    xy_tol = _f('SK_XYTOL', 0.0006) if xy_tol is None else xy_tol
    _1b, _ = ctl.kin.fk(ctl.env.target)
    shift = np.zeros(3)
    for _ in range(400):
        _0b = _4(ctl) - lag0
        if _0b[2] > z_stop:
            return ('contact', _1b)
        if comply and _0b[2] > _f('SK_COMPLYZ', 0.0008) and (np.linalg.norm(_0b[:2]) > xy_tol):
            _zb = np.array([_0b[0], _0b[1], 0.0]) * _f('SK_COMPLY', 0.8)
            shift -= _zb
            _1b = _1b - _zb
        d = p_goal + shift - _1b
        L = float(np.linalg.norm(d))
        if L < 0.0001:
            return ('reached', _1b)
        _1b = _1b + d * min(1.0, v * 0.05 / L)
        q, err = ctl.kin.ik(_1b, R, ctl.env.target)
        if err > 0.005:
            return ('contact', _1b)
        ctl.step_to(q, grip)
    return ('reached', _1b)

def _t(ctl: Ctl, p_goal: np.ndarray, R: np.ndarray, top_drop: float, final_xy=None, grip=None, v_seat: float | None=None, settle_final: bool=False) -> str:
    _2b = _4(ctl)
    _3b, _ = ctl.kin.fk(ctl.env.target)
    v = _ps(ctl, 'v_seat', _f('SK_VSEAT', X.P.v_contact)) if v_seat is None else v_seat
    st, _4b = _s(ctl, p_goal, R, v, _2b, grip=grip)
    tries = 0
    rings = [(r, k) for r in (0.002, 0.004, 0.006, 0.008, 0.01) for k in range(8 if r > 0.003 else 6)]
    while st == 'contact' and tries < len(rings):
        ctl.phase('seat contact')
        down = _3b[2] - _4b[2]
        if down > top_drop + 0.006:
            break
        r, k = rings[tries]
        tries += 1
        n = 8 if r > 0.003 else 6
        ang = 2 * math.pi * k / n + (0.5 if r > 0.003 else 0.0)
        up = _4b + np.array([0, 0, 0.002])
        _s(ctl, up, R, 0.05, _2b, comply=False, z_stop=1.0, grip=grip)
        probe = np.array([p_goal[0] + r * math.cos(ang), p_goal[1] + r * math.sin(ang), up[2]])
        _s(ctl, probe, R, 0.05, _2b, comply=False, z_stop=1.0, grip=grip)
        st, _4b = _s(ctl, np.array([probe[0], probe[1], p_goal[2]]), R, v, _2b, grip=grip)
    if settle_final:
        ctl.settle(tol=0.001, max_n=6, grip=grip)
        if final_xy is not None and st == 'reached':
            for _ in range(int(_f('SK_FINAL', 3))):
                e = final_xy()
                if np.linalg.norm(e) < 0.00025:
                    break
                e = e * min(1.0, 0.003 / max(1e-09, float(np.linalg.norm(e))))
                _5b, _ = ctl.kin.fk(ctl.env.target)
                _s(ctl, _5b + np.array([e[0], e[1], 0.0]), R, 0.04, _4(ctl), comply=False, z_stop=1.0, grip=grip)
                ctl.settle(tol=0.0008, max_n=4, grip=grip)
        return st
    if final_xy is not None and st == 'reached':
        for _ in range(int(_ps(ctl, 'sk_final', _f('SK_FINAL', 2)))):
            e = final_xy()
            if np.linalg.norm(e) < 0.0003:
                break
            e = e * min(1.0, 0.003 / max(1e-09, float(np.linalg.norm(e))))
            _5b, _ = ctl.kin.fk(ctl.env.target)
            _s(ctl, _5b + np.array([e[0], e[1], 0.0]), R, 0.02, _4(ctl), comply=False, z_stop=1.0, grip=grip)
    _6b = int(_ps(ctl, 'sk_settle', _f('SK_SETTLE', 10)))
    if _6b > 0:
        ctl.settle(tol=0.001, max_n=_6b, grip=grip)
    return st

def soft_release(ctl: Ctl, g_final: float=0.5) -> None:
    n = int(_f('SK_RELN', 0))
    if n <= 0:
        X.release(ctl, g_final)
        return
    _7b = X.gripper_meas(ctl)
    lo, hi = (_7b - _f('SK_RELLO', 0.03), _7b + _f('SK_RELHI', 0.03))
    for k in range(1, n + 1):
        ctl.hold(1, grip=lo + (hi - lo) * k / n)
    ctl.hold(X._real_hold('RCP_REALOPEN', X.P.open_steps), grip=g_final)

def insert_bolt(ctl: Ctl, sc, name: str, seat_id: str, on: str='') -> None:
    seat = sc.seat(seat_id)
    part = sc.part(name)
    if not X.holding(ctl, name):
        raise ExpertFailure(f'{name} not in hand before insertion')
    _wc, _9b = X.in_hand(ctl, sc, name)
    local = (_wc, _9b)
    _vc = sc.part(on).thickness if on else 0.0
    fast = getattr(ctl, 'b1_fast', False)
    direct = getattr(ctl, 'b1_direct', False)
    depth = 0.008 if direct else X.bolt_tip_depth(part)
    _uc = 0.045 if fast else X.P.bolt_high_h
    _oc, _3c = ([], [])
    for k in range(24):
        _bc = X.Rz(k * math.pi / 12) @ X._HEAD_UP
        _dc = _bc @ _9b.T
        _bd = np.array([seat.xy[0], seat.xy[1], seat.top_z + _vc - depth])
        _yc = _bd - _bc @ np.array([part.tip_x, 0, 0])
        _0c = _yc - _dc @ _wc
        _oc.append((_0c, _dc))
        _3c.append(_0c + np.array([0, 0, X.P.bolt_pre_h]))
    _sc = sc.env.mass(name) > 0.02
    _h[0] = not _sc
    rot_step = _f('SK_ROTSTEP', 0.049) if _sc else 0.049
    _8c = []
    for i, (_0c, _dc) in enumerate(_oc):
        q = X.feasible(ctl, _0c, _dc)
        if q is None or X.feasible(ctl, _3c[i], _dc, q) is None:
            continue
        _8c.append((float(np.max(np.abs(q - ctl.q))), i))
    _8c.sort()
    _nc = int(_ps(ctl, 'cand_offset', 0))
    _mc = _8c[_nc:] + _8c[:_nc] if _nc and len(_8c) > 1 else _8c
    plan, i = (None, None)
    for _hc, j in _mc[:int(_f('SK_NCAND', 10))]:
        high = _3c[j] + np.array([0, 0, _uc])
        if fast:
            plan = _z(ctl, name, local, high, _oc[j][1], z_ups=(0.27, 0.3, 0.32, 0.4, 0.48), z_cap=_5(part, _wc))
        else:
            plan = _z(ctl, name, local, high, _oc[j][1], z_cap=_5(part, _wc))
        if plan is not None:
            i = j
            break
    if plan is None:
        if not _8c:
            raise ExpertFailure('no feasible bolt insertion pose')
        raise ExpertFailure('no clear transit to the insertion pose')
    _0c, _dc = _oc[i]
    pre = _3c[i]
    high = pre + np.array([0, 0, _uc])
    _lc = os.environ.get('RC_B30_AFTER_TOPPLE', '0') == '1' and part.diameter >= 0.029
    _rc = 0.0
    if os.environ.get('SK_AUTODEPTH', '1') == '1':
        _5c = X.feasible(ctl, _0c, _dc)
        if _5c is not None:
            _pc = _ps(ctl, 'hand_clr', _f('SK_HANDCLR', 0.004))
            room = _u(ctl, _5c) - (seat.top_z + _vc + _pc)
            _qc = depth
            dmax = _ps(ctl, 'dmax', _f('SK_DMAX', 0.95 if _lc else 0.75)) * part.length
            _rc = float(np.clip(room, X.BOLT_TIP_DEPTH - _qc, dmax - _qc))
            _0c = _0c - np.array([0, 0, _rc])
            if X.feasible(ctl, _0c, _dc, _5c) is None:
                _0c = _0c + np.array([0, 0, _rc])
                _rc = 0.0
    ctl.depth_adj = _rc
    ctl.phase(f'transit {name}')
    _1(ctl, plan, rot_step)
    _4c = ctl.q
    sh = int(_ps(ctl, 'servo_high', 16 if fast else 30))
    if sh > 0:
        ctl.servo(_4c, tol=0.002, max_n=sh)
    _m(ctl, f'servo high done (max {sh})')
    for _ in range(int(_ps(ctl, 'str_max', 2))):
        _wc, _9b = X.in_hand(ctl, sc, name)
        _jc, _gc = ctl.tcp()
        _kc = _gc @ _9b[:, 0]
        ang = math.acos(min(1.0, float(_kc[2])))
        if ang < math.radians(_f('SK_STRTOL', 0.4)):
            break
        axis = np.cross(_kc, np.array([0, 0, 1.0]))
        ctl.joint_move(_4c)
        _ic, _fc = ctl.kin.fk(_4c)
        _ec = axis_angle_R(axis / np.linalg.norm(axis), ang) @ _fc
        _bc = _ec @ _9b
        _bd = np.array([seat.xy[0], seat.xy[1], seat.top_z + _vc - depth - _rc])
        _yc = _bd - _bc @ np.array([part.tip_x, 0, 0])
        _1c = _yc - _ec @ _wc
        _2c = _1c + np.array([0, 0, X.P.bolt_pre_h + _rc])
        _tc = _2c + np.array([0, 0, _uc])
        if X.feasible(ctl, _tc, _ec, _4c) is None or X.feasible(ctl, _2c, _ec, _4c) is None:
            break
        _0c, pre, high, _dc = (_1c, _2c, _tc, _ec)
        ctl.phase(f'straighten {name}')
        _m(ctl, f'straighten start ang {math.degrees(ang):.2f} deg')
        ctl.line(high, _dc, vmax=X.P.v_near, wmax=X.P.w_bolt)
        _4c = ctl.q
        _m(ctl, 'straighten line done')
        if sh > 0:
            ctl.servo(_4c, tol=0.002, max_n=sh)
        _m(ctl, 'straighten servo done')
    off = ctl.env.target - _4c
    qs = ctl.plan_line(pre, _dc, q0=_4c)
    _m(ctl, 'pre line start')
    ctl.follow([q + off for q in qs], vmax=X.P.v_near)
    _m(ctl, 'pre line done')
    _6c = qs[-1]
    if _lc:
        ctl.servo(_6c, tol=0.0025, max_n=8)
    else:
        _9c = int(_ps(ctl, 'servo_pre', 24 if fast else 40))
        if _9c > 0:
            ctl.servo(_6c, tol=0.001, max_n=_9c)
    if not X.holding(ctl, name):
        raise ExpertFailure(f'{name} dropped in transit')
    _xc, _ac = X.in_hand(ctl, sc, name)
    _ad = ctl.tcp()[0] + ctl.tcp()[1] @ (_xc + _ac @ np.array([part.tip_x, 0, 0]))
    err = np.array([seat.xy[0] - _ad[0], seat.xy[1] - _ad[1], 0.0])
    if np.linalg.norm(err) > 0.012:
        err *= 0.012 / np.linalg.norm(err)
    ctl.phase(f'insert {name}')
    if os.environ.get('SK_GUARD', '1') == '1':
        _t(ctl, _0c + err, _dc, top_drop=X.P.bolt_pre_h + _rc, final_xy=lambda: np.array(seat.xy) - 0.5 * (sc.env.bolt_points(name)['tip'][:2] + sc.env.bolt_points(name)['under_head'][:2]), v_seat=0.12 if _lc else None, settle_final=_lc)
    else:
        qs = ctl.plan_line(_0c + err, _dc, q0=_6c)
        off = ctl.env.target - _6c
        ctl.follow([q + off for q in qs], vmax=X.P.v_contact)
        ctl.servo(qs[-1], tol=0.001, max_n=25)
        for _ in range(int(_f('SK_FINAL', 2))):
            pts = sc.env.bolt_points(name)
            e = np.array(seat.xy) - 0.5 * (pts['tip'][:2] + pts['under_head'][:2])
            if np.linalg.norm(e) < 0.0003:
                break
            _zc, _cc = ctl.cmd_pose()
            ctl.line(_zc + np.array([e[0], e[1], 0.0]), _cc, vmax=0.03)
            ctl.servo(ctl.q, tol=0.0008, max_n=10)
    ctl.phase(f'release {name}')
    _m(ctl, 'release start')
    soft_release(ctl, 0.5)
    _7c = int(_ps(ctl, 'rel_hold', 2))
    if _7c > 0:
        ctl.hold(_7c)
    p, _8b = ctl.cmd_pose()
    _m(ctl, f'release open done z {p[2]:.3f}')
    try:
        ctl.line(p - _8b[:, 2] * _ps(ctl, 'back_out', 0.04) + np.array([0, 0, 0.02]), _8b, vmax=X.P.v_near)
    except ExpertFailure:
        pass
    _m(ctl, f'release back-out done z {ctl.cmd_pose()[0][2]:.3f}')
    X.safe_retreat(ctl, _ps(ctl, 'retreat_z', 0.25))
    _m(ctl, f'release retreat done z {ctl.cmd_pose()[0][2]:.3f}')

def _r(sc, name: str, seat) -> float:
    pts = sc.env.bolt_points(name)
    c = np.array(seat.xy)
    return float(max(np.linalg.norm(pts['tip'][:2] - c), np.linalg.norm(pts['under_head'][:2] - c)))

def _0(ctl: Ctl, sc, name: str, seat_id: str) -> None:
    seat = sc.seat(seat_id)
    part = sc.part(name)
    env = sc.env
    pts = env.bolt_points(name)
    if pts['tip'][2] > seat.top_z or pts['axis'][2] < math.cos(math.radians(12)):
        return
    if _r(sc, name, seat) < _ps(ctl, 'rec_tol', _f('SK_RECTOL', 0.0008)):
        return
    _fd = part.across_flats
    _ed = min(1.0, X.g_for_gap(_fd + 0.02))
    _id = pts['under_head']
    _hd = _id[2] + _f('SK_RECPAD', 0.005)
    yaw = X.cur_yaw(ctl)
    _cd = X.topdown_R(yaw)
    p = np.array([pts['head'][0], pts['head'][1], _hd + X.tip_depth(_ed)])
    ctl.phase(f'recentre approach {name}')
    X.approach_from_above(ctl, sc, p + np.array([0, 0, 0.04]), _cd, _ed)
    X.descend_slow(ctl, p, _cd, _ed)
    ctl.settle(tol=0.003, max_n=6)
    ctl.phase(f'recentre close {name}')
    ctl.hold(X._real_hold('RCP_REALCLOSE', X.P.close_steps), grip=0.0)
    if not X.holding(ctl, name):
        raise ExpertFailure(f'recentre: no grip on {name}')
    ctl.phase(f'recentre lift {name}')
    _gd, _dd = ctl.cmd_pose()
    lift = _f('SK_RECLIFT', 0.004)
    ctl.line(_gd + np.array([0, 0, lift]), _dd, vmax=0.05)
    ctl.servo(ctl.q, tol=0.001, max_n=10)
    rec_fine = _ps(ctl, 'rec_fine', 0.0003)
    for _ in range(4 if _ps(ctl, 'recentre', False) else 3):
        pts = env.bolt_points(name)
        mid = 0.5 * (pts['tip'][:2] + pts['under_head'][:2])
        e = np.array(seat.xy) - mid
        if np.linalg.norm(e) < rec_fine:
            break
        _gd, _dd = ctl.cmd_pose()
        ctl.line(_gd + np.array([e[0], e[1], 0.0]), _dd, vmax=0.03)
        ctl.servo(ctl.q, tol=0.0008, max_n=10)
    ctl.phase(f'recentre set down {name}')
    pts = env.bolt_points(name)
    dz = float(pts['under_head'][2]) - (seat.top_z + _ps(ctl, 'rec_drop', _f('SK_RECDROP', 0.001)))
    _gd, _dd = ctl.cmd_pose()
    ctl.line(_gd - np.array([0, 0, max(0.0, dz)]), _dd, vmax=0.03)
    ctl.servo(ctl.q, tol=0.0008, max_n=8)
    if getattr(ctl, '_ps', None):
        soft_release(ctl, _ed)
    else:
        X.release(ctl, _ed)
    ctl.hold(2)
    _gd, _dd = ctl.cmd_pose()
    ctl.line(_gd + np.array([0, 0, 0.05]), _dd, vmax=X.P.v_near)

def _x(ctl: Ctl, sc, name: str, seat_id: str, on: str='') -> None:
    insert_bolt(ctl, sc, name, seat_id, on)
    if on or (os.environ.get('SK_RECENTRE', '0') == '0' and (not _ps(ctl, 'recentre', False))):
        return
    b = sc.env.part_body[name]
    for _ in range(25):
        if np.linalg.norm(sc.env.data.cvel[b][3:]) < 0.01:
            break
        ctl.hold(1)
    _0(ctl, sc, name, seat_id)

def _o() -> bool:
    """RCP_NUT_SKEW (sim only, only when the knock and the pick are one plan): knock the on-edge nut with the tool
    turned 60 degrees off the knock direction. The pick keeps the nearest flat pair, so it closes 60 degrees off the
    knock direction and centres half of the sideways landing error, which the twin cannot predict (it comes from the
    error in the seen axis direction of the standing nut). No extra motion: the turn replaces the turn to the knock."""
    return bool(getattr(X, '_c_nut_nock', False)) and bool(getattr(X, '_c_nut_skew', False))

def topple_nut(ctl: Ctl, sc, name: str) -> None:
    for _ld in range(int(_f('SK_TOPN', 3))):
        if not X.is_on_edge(sc, name):
            return
        pos, _jd = sc.pose(name)
        part = sc.part(name)
        n = np.array([_jd[0, 2], _jd[1, 2], 0.0])
        n /= np.linalg.norm(n)
        fp = sc.env.fixture_pose

        def clearance(nn):
            start = pos[:2] - nn[:2] * (0.5 * part.thickness + 0.012)
            _je = pos[:2] + nn[:2] * (0.5 * part.across_flats + 0.01)
            return min(fp.distance(start) - 0.02, fp.distance(_je))
        if (clearance(-n) > clearance(n)) != bool(_ld % 2):
            n = -n
        yaw = X.yaw_near(math.atan2(n[1], n[0]), X.cur_yaw(ctl))
        _nd = _ld == 0 and _o()
        back = 0.012
        if _nd:
            yaw = min((X.yaw_near(math.atan2(n[1], n[0]) + sg * math.pi / 3, X.cur_yaw(ctl)) for sg in (1, -1)), key=lambda y_: abs(y_ - X.cur_yaw(ctl)))
            back += _f('SK_SKEWCL', 0.008)
        _kd = X.topdown_R(yaw)
        top = pos[2] + 0.5 * part.across_flats
        _od = top - _f('SK_TOPH', 0.012)
        start = pos - n * (0.5 * part.thickness + back)
        _md = _od + X.tip_depth(0.0)
        ctl.phase(f'topple {name}')
        X.approach_from_above(ctl, sc, np.array([start[0], start[1], _md + 0.03]), _kd, 0.0)
        X.descend_slow(ctl, np.array([start[0], start[1], _md]), _kd, 0.0)
        end = pos + n * (0.5 * part.thickness + _f('SK_TOPD', 0.03))
        ctl.line(np.array([end[0], end[1], _md]), _kd, vmax=_ps(ctl, 'topple_v', _f('SK_TOPV', 0.08)), grip=0.0)
        X.lift(ctl, 0.05, v=X.P.v_free)
        ctl.hold(int(_ps(ctl, 'top_hold', 6)), grip=1.0)

def _w(ctl: Ctl, R: np.ndarray, lag0: np.ndarray, amp: float=0.08, n: int=8, grip=None) -> bool:
    p, _ = ctl.kin.fk(ctl.env.target)
    for k in range(n):
        ang = amp * math.sin(2 * math.pi * (k + 1) / n)
        _pd = X.Rz(ang) @ R
        q, err = ctl.kin.ik(p - np.array([0, 0, 0.0015]), _pd, ctl.env.target)
        if err > 0.005:
            continue
        ctl.step_to(q, grip)
        if (_4(ctl) - lag0)[2] < 0.001:
            q, _qd = ctl.kin.ik(p - np.array([0, 0, 0.0015]), R, ctl.env.target)
            ctl.step_to(q, grip)
            return True
    q, _qd = ctl.kin.ik(p, R, ctl.env.target)
    ctl.step_to(q, grip)
    return False

def place_nut(ctl: Ctl, sc, name: str, seat_id: str) -> None:
    seat = sc.seat(seat_id)
    part = sc.part(name)
    _xd, _rd = X.in_hand(ctl, sc, name)
    _zd = seat.floor_z + 0.5 * part.thickness + 0.002
    _ud = []
    for k in range(6):
        for flip in (np.eye(3), X._FLIP_X):
            _sd = X.Rz(seat.flat_normal_yaw + k * math.pi / 3) @ flip
            _td = _sd @ _rd.T
            _yd = np.array([seat.xy[0], seat.xy[1], _zd]) - _td @ _xd
            _ud.append((_yd, _td))
    i = X.choose_tool(ctl, _ud)
    if i is None:
        raise ExpertFailure('no feasible nut placement')
    _yd, _td = _ud[i]
    above = _f('SK_NUTABOVE', 0.012)
    depth = seat.top_z - seat.floor_z
    pre = _yd + np.array([0, 0, depth + above])
    _0d = max(pre[2] + 0.04, X.BLOCK_TOP + X.P.clear + (_yd[2] - _zd) + 0.5 * part.thickness)
    ctl.phase(f'transit {name}')
    X.transit_to(ctl, pre, _td, _0d)
    ctl.servo(ctl.q, tol=0.001, max_n=10)
    ctl.phase(f'seat {name}')
    _vd = _4(ctl)
    v = _f('SK_VSEAT', X.P.v_contact)
    st, _wd = _s(ctl, _yd, _td, v, _vd)
    if st == 'contact':
        ctl.phase('seat contact: hex wiggle')
        if _w(ctl, _td, _vd):
            st, _wd = _s(ctl, _yd, _td, v, _vd)
    if st == 'contact':
        rings = [(r, k) for r in (0.002, 0.004, 0.006) for k in range(6)]
        for r, k in rings:
            ctl.phase('seat contact: spiral')
            up = _wd + np.array([0, 0, 0.002])
            _s(ctl, up, _td, 0.05, _vd, comply=False, z_stop=1.0)
            ang = 2 * math.pi * k / 6
            probe = np.array([_yd[0] + r * math.cos(ang), _yd[1] + r * math.sin(ang), up[2]])
            _s(ctl, probe, _td, 0.05, _vd, comply=False, z_stop=1.0)
            st, _wd = _s(ctl, np.array([probe[0], probe[1], _yd[2]]), _td, v, _vd)
            if st == 'contact' and _w(ctl, _td, _vd):
                st, _wd = _s(ctl, np.array([probe[0], probe[1], _yd[2]]), _td, v, _vd)
            if st == 'reached':
                break
    ctl.settle(tol=0.001, max_n=int(_f('SK_SETTLE', 10)))
    ctl.phase(f'release {name}')
    X.release(ctl, 0.75)
    X.retreat(ctl, 0.05)

def place_washer(ctl: Ctl, sc, name: str, centre: np.ndarray, guide_top: float | None=None) -> None:
    part = sc.part(name)
    _9d, _2d = X.in_hand(ctl, sc, name)
    _6d, _3d = ctl.cmd_pose()
    _7d = _3d @ _2d[:, 2]
    _de = np.array([0, 0, 1.0]) if _7d[2] >= 0 else np.array([0, 0, -1.0])
    axis = np.cross(_7d, _de)
    _ce = np.linalg.norm(axis)
    _4d = np.eye(3) if _ce < 1e-06 else axis_angle_R(axis / _ce, math.atan2(_ce, float(_7d @ _de)))
    _5d = _4d @ _3d
    _be = centre - _5d @ _9d
    low = 0.5 * part.thickness
    _ee = max(X.BLOCK_TOP + X.P.clear + low + 0.01, (guide_top or 0) + low + 0.03) + (_be[2] - centre[2])
    ctl.phase(f'transit {name}')
    p, _1d = ctl.cmd_pose()
    if p[2] < _ee:
        ctl.line(np.array([p[0], p[1], _ee]), _1d, vmax=X.P.v_free)
        if os.environ.get('SK_BLEND', '0') != '1':
            ctl.settle(tol=X.P.corner_tol, max_n=6)
    ctl.line(np.array([_be[0], _be[1], _ee]), _5d, vmax=X.P.v_free, wmax=X.P.w_bolt)
    ctl.settle(tol=0.002, max_n=20)
    _9d, _2d = X.in_hand(ctl, sc, name)
    _be = centre - _5d @ _9d
    ctl.phase(f'seat {name}')
    if guide_top is not None:
        above = np.array([_be[0], _be[1], guide_top + low + 0.01 + (_be[2] - centre[2])])
        ctl.line(above, _5d, vmax=X.P.v_near)
        ctl.settle(tol=0.001, max_n=20)
        _8d = _4(ctl)
        _s(ctl, _be, _5d, X.P.v_contact, _8d)
    else:
        _ae, _ = ctl.cmd_pose()
        d = _be - _ae
        L = float(np.linalg.norm(d))
        if L > X.P.slow_zone:
            ctl.line(_be - d / L * X.P.slow_zone, _5d, vmax=X.P.v_near)
        ctl.settle(tol=0.001, max_n=10)
        _8d = _4(ctl)
        _s(ctl, _be, _5d, X.P.v_contact, _8d)
    ctl.settle(tol=0.001, max_n=10)
    ctl.phase(f'release {name}')
    X.release(ctl, 0.75)
    X.retreat(ctl, 0.05)
_i = X.bolt_grasp_pose

def bolt_grasp_pose(ctl: Ctl, sc, name: str, yaw_ref: float):
    p, _fe, w = _i(ctl, sc, name, yaw_ref)
    _he, _ge = sc.pose(name)
    if math.acos(min(1.0, abs(_ge[2, 0]))) > math.radians(55):
        return (p, _fe, w)
    part = sc.part(name)
    pts = sc.env.bolt_points(name)
    top_z = max(pts['tip'][2], pts['under_head'][2])
    for dz in np.arange(0.0, 0.04, 0.003):
        q, err = ctl.kin.ik(p + np.array([0, 0, dz]), _fe, ctl.q, iters=120)
        if err > 0.003:
            break
        _ie = [h for h in ctl.kin.contacts(q) if 'fixture' in h[0] or 'fixture' in h[1]]
        if not _ie:
            if p[2] + dz - X.tip_depth(X.g_for_gap(part.diameter)) > top_z - 0.012:
                break
            return (p + np.array([0, 0, dz]), _fe, w)
    return (p, _fe, w)
_g = {'place_washer': place_washer, 'bolt_grasp_pose': bolt_grasp_pose, 'bolt_corner': bolt_corner, 'bolt_tip_depth': bolt_tip_depth, 'insert_bolt': _x, 'topple_nut': topple_nut}
_d = {'place_nut': place_nut}

def install(names=None) -> None:
    sel = os.environ.get('SK_SWAPS')
    names = names or (sel.split(',') if sel else list(_g))
    for n in names:
        if n and n != 'none':
            setattr(X, n, _g.get(n) or _d[n])
_k = X.Scene.seat

def _n(self, seat_id):
    import dataclasses
    seat = _k(self, seat_id)
    off = getattr(self.env, '_sk_off', None)
    if off is None:
        return seat
    return dataclasses.replace(seat, xy=(seat.xy[0] + off[0], seat.xy[1] + off[1]))

def _3(env) -> None:
    mm = _f('SK_SEATNOISE', 0.0)
    if mm <= 0:
        env._sk_off = None
        X.Scene.seat = _k
        return
    key = int(abs(float(np.sum(env.data.qpos))) * 1000000.0) % 2 ** 32
    ang = np.random.default_rng(key).uniform(0, 2 * math.pi)
    env._sk_off = (mm / 1000 * math.cos(ang), mm / 1000 * math.sin(ang))
    X.Scene.seat = _n

def run_expert(ctl: Ctl) -> dict:
    install()
    _3(ctl.env)
    return X.run_expert(ctl)
