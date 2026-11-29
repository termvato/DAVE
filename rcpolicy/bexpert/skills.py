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

def _n(env, name):
    b = env.part_body[name]
    return {g for g in range(env.model.ngeom) if env.model.geom_bodyid[g] == b}

def _ps(ctl: Ctl, key: str, default):
    ps = getattr(ctl, '_ps', None)
    return default if ps is None else ps.get(key, default)

def _k(ctl: Ctl, q) -> bool:
    _4 = ctl.kin
    if not hasattr(_4, '_boxb'):
        return False
    if not -4.450589 <= q[0] <= -1.413467 or not -2.740167 <= q[2] <= -0.575959:
        return True
    _5 = _4._sd
    _5.qpos[:6] = q
    mujoco.mj_kinematics(_4.m, _5)
    pts = _5.xpos[_4._boxb] - _5.xpos[_4._base]
    return bool((pts[:, 2] < -0.185).any() or (pts[:, 1] > 0.435).any() or (pts[:, 1] < -0.585).any() or (pts[:, 0] < -0.485).any() or (pts[:, 0] > 0.935).any())

def _t(ctl: Ctl, name: str, local, q, tol: float=0.0015, robot: bool=True) -> list:
    if _ps(ctl, 'box_safe', False) and _k(ctl, q):
        return [('box', 'safety_box', -0.01)]
    env, _ab = (ctl.env, ctl.kin)
    m, d = (_ab.m, _ab.d)
    _ab.sync()
    d.qpos[:6] = q
    mujoco.mj_kinematics(m, d)
    _cb = d.site_xpos[_ab.site].copy()
    _7 = d.site_xmat[_ab.site].reshape(3, 3).copy()
    _bb, _6 = local
    pos = _cb + _7 @ _bb
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, (_7 @ _6).ravel())
    a = env.part_qpos[name]
    d.qpos[a:a + 3] = pos
    d.qpos[a + 3:a + 7] = quat
    mujoco.mj_kinematics(m, d)
    mujoco.mj_collision(m, d)
    _db = _n(env, name)
    out = []
    for c in d.contact[:d.ncon]:
        _8, _9 = (int(c.geom1), int(c.geom2))
        if c.dist > -tol:
            continue
        _eb, _fb = (_ab.robot_geom[_8], _ab.robot_geom[_9])
        h1, h2 = (_8 in _db, _9 in _db)
        if h1 and _fb or (h2 and _eb) or (h1 and h2) or (_eb and _fb):
            continue
        if h1 or h2:
            out.append(('held', m.geom(_9 if h1 else _8).name, float(c.dist)))
        elif robot and (_eb or _fb):
            other = _9 if _eb else _8
            if _ab.part_geom[other]:
                continue
            out.append(('robot', m.geom(other).name, float(c.dist)))
    return out

def _0(ctl, name, local, qa, qb, max_dq: float=0.03) -> bool:
    n = max(2, int(math.ceil(float(np.max(np.abs(qb - qa))) / max_dq)))
    return all((not _t(ctl, name, local, qa + t * (qb - qa)) for t in np.linspace(0, 1, n + 1)[1:]))

def _w(ctl, name, local, qs, q0=None) -> bool:
    _gb = ctl.q if q0 is None else q0
    for q in qs:
        if not _0(ctl, name, local, _gb, q):
            return False
        _gb = q
    return True
_i = None

def _s(ctl: Ctl, q) -> float:
    global _i
    m, d = (ctl.kin.m, ctl.kin.d)
    if _i is None:
        _i = [g for g in range(m.ngeom) if ctl.kin.robot_geom[g] and any((k in m.body(m.geom_bodyid[g]).name for k in ('follower', 'spring_link', 'coupler', 'driver'))) and m.geom_contype[g] | m.geom_conaffinity[g]]
    d.qpos[:6] = q
    mujoco.mj_kinematics(m, d)
    low = 1000000000.0
    for g in _i:
        c, h = (m.geom_aabb[g][:3], m.geom_aabb[g][3:])
        _hb = d.geom_xmat[g].reshape(3, 3)
        _ib = d.geom_xpos[g][2] + _hb[2] @ c
        low = min(low, _ib - float(np.abs(_hb[2]) @ h))
    return low

def _l(ctl, msg: str) -> None:
    if os.environ.get('RCP_CARRYDBG', '0') == '1':
        print(f'[carrydbg] step {ctl.env.step_count} {msg}', file=sys.stderr, flush=True)

def _3(part, p_l):
    """RCP_ZCAP=1: lowest carry height to try first for a held bolt: fixture top +
    clearance + the farthest the bolt can reach below the tool + margin. None = off."""
    if os.environ.get('RCP_ZCAP', '0') != '1':
        return None
    reach = float(np.linalg.norm(p_l)) + max(abs(part.tip_x), 0.5 * (part.length + part.head_height))
    return X.BLOCK_TOP + X.P.clear + reach + _f('RCP_ZCAP_MARGIN', 0.04)

def _x(ctl: Ctl, name: str, local, p_high, Rg, z_ups=(0.32, 0.4, 0.48), z_cap=None):
    z_ups = _ps(ctl, 'z_ups', z_ups)
    if z_cap is not None and z_cap < z_ups[0]:
        z_ups = (float(z_cap),) + tuple(z_ups)
    _pb, _jb = ctl.cmd_pose()
    _qb, err = ctl.kin.ik(np.asarray(p_high, float), Rg, ctl.q, iters=150)
    seeds = [ctl.q, _qb] if err < 0.002 else [ctl.q]
    for _ub in z_ups:
        _mb = getattr(ctl, '_deadline', None)
        if _mb is not None and _time.perf_counter() >= _mb:
            raise X.EpisodeDone()
        z = max(_ub, _pb[2])
        try:
            up = ctl.plan_line(np.array([_pb[0], _pb[1], z]), _jb)
        except ExpertFailure:
            continue
        if not _w(ctl, name, local, up):
            continue
        q_up = up[-1]
        for s in seeds + [q_up]:
            qh, e = ctl.kin.ik(np.asarray(p_high, float), Rg, s, iters=150)
            if e > 0.002:
                continue
            qh[5] = q_up[5] + X.wrap(qh[5] - q_up[5])
            if not _t(ctl, name, local, qh) and _0(ctl, name, local, q_up, qh):
                return [('line', up), ('joint', qh)]
            if os.environ.get('RCP_CARRYDBG', '0') == '1':
                hh = _t(ctl, name, local, qh)
                bad = [(round(float(t), 2), _t(ctl, name, local, q_up + t * (qh - q_up))[:1]) for t in np.linspace(0, 1, 21)[1:]]
                _l(ctl, f'direct z {z:.3f} fail: end {hh[:2]} dq {np.round(qh - q_up, 2).tolist()} path {[b for b in bad if b[1]][:3]}')
        if os.environ.get('RCP_CARRY_BLEND', '0') == '1':
            try:
                bl = ctl.plan_line(np.asarray(p_high, float), Rg, q0=q_up)
            except ExpertFailure:
                bl = None
            if bl:
                jump = max((float(np.max(np.abs(b - a))) for a, b in zip([q_up] + bl[:-1], bl)))
                ok = jump <= 0.2 and _w(ctl, name, local, bl, q_up)
                _l(ctl, f'blend z {z:.3f} n {len(bl)} jump {jump:.3f} ok {ok} dq {np.round(bl[-1] - q_up, 2).tolist()}')
                if ok:
                    sub = max(1, int(_f('RCP_CARRY_BLEND_SUB', 4)))
                    _lb, prev = ([], q_up)
                    for qb in bl:
                        _lb += [prev + (qb - prev) * k / sub for k in range(1, sub + 1)]
                        prev = qb
                    return [('line', up), ('line', _lb)]
        _sb, e = ctl.kin.ik(np.array([_pb[0], _pb[1], z]), Rg, q_up, iters=150)
        if e <= 0.002:
            _sb[5] = q_up[5] + X.wrap(_sb[5] - q_up[5])
            if not _t(ctl, name, local, _sb) and _0(ctl, name, local, q_up, _sb):
                try:
                    across = ctl.plan_line(np.array([p_high[0], p_high[1], z]), Rg, q0=_sb)
                    down = ctl.plan_line(np.asarray(p_high, float), Rg, q0=across[-1])
                except ExpertFailure:
                    across = down = None
                if across and down and _w(ctl, name, local, across, _sb) and _w(ctl, name, local, down, across[-1]):
                    return [('line', up), ('joint', _sb), ('line', across), ('line', down)]
        if _ps(ctl, 'box_safe', False):
            try:
                _kb = ctl.plan_line(np.array([p_high[0], p_high[1], z]), _jb, q0=q_up)
            except ExpertFailure:
                _kb = None
            if _kb and _w(ctl, name, local, _kb, q_up):
                _rb = _kb[-1]
                for s in (_rb, _qb):
                    _tb, _ob = ctl.kin.ik(np.array([p_high[0], p_high[1], z]), Rg, s, iters=150)
                    if _ob > 0.002:
                        continue
                    _tb[5] = _rb[5] + X.wrap(_tb[5] - _rb[5])
                    if _t(ctl, name, local, _tb) or not _0(ctl, name, local, _rb, _tb):
                        continue
                    try:
                        _nb = ctl.plan_line(np.asarray(p_high, float), Rg, q0=_tb)
                    except ExpertFailure:
                        continue
                    if _w(ctl, name, local, _nb, _tb):
                        return [('line', up), ('line', _kb), ('joint', _tb), ('line', _nb)]
    return None

def _z(ctl: Ctl, plan, rot_step: float) -> None:
    _vb = int(_ps(ctl, 'corner_max_n', 6))
    for kind, x in plan:
        _l(ctl, f'{kind} start z {ctl.cmd_pose()[0][2]:.3f}')
        if kind == 'line':
            ctl.follow(x, vmax=X.P.v_free)
            _l(ctl, f'line done z {ctl.cmd_pose()[0][2]:.3f}')
            if os.environ.get('SK_BLEND', '0') != '1' and _vb > 0:
                ctl.settle(tol=X.P.corner_tol, max_n=_vb)
        else:
            ctl.joint_move(x, step=rot_step)
    _l(ctl, f'transit moves done z {ctl.cmd_pose()[0][2]:.3f} rot_step {rot_step}')

def _2(ctl: Ctl) -> np.ndarray:
    pt, _ = ctl.kin.fk(ctl.env.target)
    _wb, _ = ctl.kin.fk(ctl.env.data.qpos[:6].copy())
    return pt - _wb

def _q(ctl: Ctl, p_goal: np.ndarray, R: np.ndarray, v: float, lag0: np.ndarray, comply: bool=True, z_stop: float | None=None, xy_tol: float | None=None, grip=None):
    z_stop = _f('SK_ZSTOP', 0.0025) if z_stop is None else z_stop
    xy_tol = _f('SK_XYTOL', 0.0006) if xy_tol is None else xy_tol
    _zb, _ = ctl.kin.fk(ctl.env.target)
    shift = np.zeros(3)
    for _ in range(400):
        _yb = _2(ctl) - lag0
        if _yb[2] > z_stop:
            return ('contact', _zb)
        if comply and _yb[2] > _f('SK_COMPLYZ', 0.0008) and (np.linalg.norm(_yb[:2]) > xy_tol):
            _xb = np.array([_yb[0], _yb[1], 0.0]) * _f('SK_COMPLY', 0.8)
            shift -= _xb
            _zb = _zb - _xb
        d = p_goal + shift - _zb
        L = float(np.linalg.norm(d))
        if L < 0.0001:
            return ('reached', _zb)
        _zb = _zb + d * min(1.0, v * 0.05 / L)
        q, err = ctl.kin.ik(_zb, R, ctl.env.target)
        if err > 0.005:
            return ('contact', _zb)
        ctl.step_to(q, grip)
    return ('reached', _zb)

def _r(ctl: Ctl, p_goal: np.ndarray, R: np.ndarray, top_drop: float, final_xy=None, grip=None, v_seat: float | None=None, settle_final: bool=False) -> str:
    _0b = _2(ctl)
    _1b, _ = ctl.kin.fk(ctl.env.target)
    v = _ps(ctl, 'v_seat', _f('SK_VSEAT', X.P.v_contact)) if v_seat is None else v_seat
    st, _2b = _q(ctl, p_goal, R, v, _0b, grip=grip)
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
        ang = 2 * math.pi * k / n + (0.5 if r > 0.003 else 0.0)
        up = _2b + np.array([0, 0, 0.002])
        _q(ctl, up, R, 0.05, _0b, comply=False, z_stop=1.0, grip=grip)
        probe = np.array([p_goal[0] + r * math.cos(ang), p_goal[1] + r * math.sin(ang), up[2]])
        _q(ctl, probe, R, 0.05, _0b, comply=False, z_stop=1.0, grip=grip)
        st, _2b = _q(ctl, np.array([probe[0], probe[1], p_goal[2]]), R, v, _0b, grip=grip)
    if settle_final:
        ctl.settle(tol=0.001, max_n=6, grip=grip)
        if final_xy is not None and st == 'reached':
            for _ in range(int(_f('SK_FINAL', 3))):
                e = final_xy()
                if np.linalg.norm(e) < 0.00025:
                    break
                e = e * min(1.0, 0.003 / max(1e-09, float(np.linalg.norm(e))))
                _3b, _ = ctl.kin.fk(ctl.env.target)
                _q(ctl, _3b + np.array([e[0], e[1], 0.0]), R, 0.04, _2(ctl), comply=False, z_stop=1.0, grip=grip)
                ctl.settle(tol=0.0008, max_n=4, grip=grip)
        return st
    if final_xy is not None and st == 'reached':
        for _ in range(int(_ps(ctl, 'sk_final', _f('SK_FINAL', 2)))):
            e = final_xy()
            if np.linalg.norm(e) < 0.0003:
                break
            e = e * min(1.0, 0.003 / max(1e-09, float(np.linalg.norm(e))))
            _3b, _ = ctl.kin.fk(ctl.env.target)
            _q(ctl, _3b + np.array([e[0], e[1], 0.0]), R, 0.02, _2(ctl), comply=False, z_stop=1.0, grip=grip)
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
    _uc, _7b = X.in_hand(ctl, sc, name)
    local = (_uc, _7b)
    _tc = sc.part(on).thickness if on else 0.0
    fast = getattr(ctl, 'b1_fast', False)
    direct = getattr(ctl, 'b1_direct', False)
    depth = 0.008 if direct else X.bolt_tip_depth(part)
    _sc = 0.045 if fast else X.P.bolt_high_h
    _mc, _1c = ([], [])
    for k in range(24):
        _9b = X.Rz(k * math.pi / 12) @ X._HEAD_UP
        _bc = _9b @ _7b.T
        _9c = np.array([seat.xy[0], seat.xy[1], seat.top_z + _tc - depth])
        _wc = _9c - _9b @ np.array([part.tip_x, 0, 0])
        _yc = _wc - _bc @ _uc
        _mc.append((_yc, _bc))
        _1c.append(_yc + np.array([0, 0, X.P.bolt_pre_h]))
    _qc = sc.env.mass(name) > 0.02
    rot_step = _f('SK_ROTSTEP', 0.049) if _qc else 0.049
    _6c = []
    for i, (_yc, _bc) in enumerate(_mc):
        q = X.feasible(ctl, _yc, _bc)
        if q is None or X.feasible(ctl, _1c[i], _bc, q) is None:
            continue
        _6c.append((float(np.max(np.abs(q - ctl.q))), i))
    _6c.sort()
    _lc = int(_ps(ctl, 'cand_offset', 0))
    _kc = _6c[_lc:] + _6c[:_lc] if _lc and len(_6c) > 1 else _6c
    plan, i = (None, None)
    for _fc, j in _kc[:int(_f('SK_NCAND', 10))]:
        high = _1c[j] + np.array([0, 0, _sc])
        if fast:
            plan = _x(ctl, name, local, high, _mc[j][1], z_ups=(0.27, 0.3, 0.32, 0.4, 0.48), z_cap=_3(part, _uc))
        else:
            plan = _x(ctl, name, local, high, _mc[j][1], z_cap=_3(part, _uc))
        if plan is not None:
            i = j
            break
    if plan is None:
        if not _6c:
            raise ExpertFailure('no feasible bolt insertion pose')
        raise ExpertFailure('no clear transit to the insertion pose')
    _yc, _bc = _mc[i]
    pre = _1c[i]
    high = pre + np.array([0, 0, _sc])
    _jc = os.environ.get('RC_B30_AFTER_TOPPLE', '0') == '1' and part.diameter >= 0.029
    _pc = 0.0
    if os.environ.get('SK_AUTODEPTH', '1') == '1':
        _3c = X.feasible(ctl, _yc, _bc)
        if _3c is not None:
            _nc = _ps(ctl, 'hand_clr', _f('SK_HANDCLR', 0.004))
            room = _s(ctl, _3c) - (seat.top_z + _tc + _nc)
            _oc = depth
            dmax = _ps(ctl, 'dmax', _f('SK_DMAX', 0.95 if _jc else 0.75)) * part.length
            _pc = float(np.clip(room, X.BOLT_TIP_DEPTH - _oc, dmax - _oc))
            _yc = _yc - np.array([0, 0, _pc])
            if X.feasible(ctl, _yc, _bc, _3c) is None:
                _yc = _yc + np.array([0, 0, _pc])
                _pc = 0.0
    ctl.depth_adj = _pc
    ctl.phase(f'transit {name}')
    _z(ctl, plan, rot_step)
    _2c = ctl.q
    sh = int(_ps(ctl, 'servo_high', 16 if fast else 30))
    if sh > 0:
        ctl.servo(_2c, tol=0.002, max_n=sh)
    _l(ctl, f'servo high done (max {sh})')
    for _ in range(int(_ps(ctl, 'str_max', 2))):
        _uc, _7b = X.in_hand(ctl, sc, name)
        _hc, _ec = ctl.tcp()
        _ic = _ec @ _7b[:, 0]
        ang = math.acos(min(1.0, float(_ic[2])))
        if ang < math.radians(_f('SK_STRTOL', 0.4)):
            break
        axis = np.cross(_ic, np.array([0, 0, 1.0]))
        ctl.joint_move(_2c)
        _gc, _dc = ctl.kin.fk(_2c)
        _cc = axis_angle_R(axis / np.linalg.norm(axis), ang) @ _dc
        _9b = _cc @ _7b
        _9c = np.array([seat.xy[0], seat.xy[1], seat.top_z + _tc - depth - _pc])
        _wc = _9c - _9b @ np.array([part.tip_x, 0, 0])
        _zc = _wc - _cc @ _uc
        _0c = _zc + np.array([0, 0, X.P.bolt_pre_h + _pc])
        _rc = _0c + np.array([0, 0, _sc])
        if X.feasible(ctl, _rc, _cc, _2c) is None or X.feasible(ctl, _0c, _cc, _2c) is None:
            break
        _yc, pre, high, _bc = (_zc, _0c, _rc, _cc)
        ctl.phase(f'straighten {name}')
        _l(ctl, f'straighten start ang {math.degrees(ang):.2f} deg')
        ctl.line(high, _bc, vmax=X.P.v_near, wmax=X.P.w_bolt)
        _2c = ctl.q
        _l(ctl, 'straighten line done')
        if sh > 0:
            ctl.servo(_2c, tol=0.002, max_n=sh)
        _l(ctl, 'straighten servo done')
    off = ctl.env.target - _2c
    qs = ctl.plan_line(pre, _bc, q0=_2c)
    _l(ctl, 'pre line start')
    ctl.follow([q + off for q in qs], vmax=X.P.v_near)
    _l(ctl, 'pre line done')
    _4c = qs[-1]
    if _jc:
        ctl.servo(_4c, tol=0.0025, max_n=8)
    else:
        _7c = int(_ps(ctl, 'servo_pre', 24 if fast else 40))
        if _7c > 0:
            ctl.servo(_4c, tol=0.001, max_n=_7c)
    if not X.holding(ctl, name):
        raise ExpertFailure(f'{name} dropped in transit')
    _vc, _8b = X.in_hand(ctl, sc, name)
    _8c = ctl.tcp()[0] + ctl.tcp()[1] @ (_vc + _8b @ np.array([part.tip_x, 0, 0]))
    err = np.array([seat.xy[0] - _8c[0], seat.xy[1] - _8c[1], 0.0])
    if np.linalg.norm(err) > 0.012:
        err *= 0.012 / np.linalg.norm(err)
    ctl.phase(f'insert {name}')
    if os.environ.get('SK_GUARD', '1') == '1':
        _r(ctl, _yc + err, _bc, top_drop=X.P.bolt_pre_h + _pc, final_xy=lambda: np.array(seat.xy) - 0.5 * (sc.env.bolt_points(name)['tip'][:2] + sc.env.bolt_points(name)['under_head'][:2]), v_seat=0.12 if _jc else None, settle_final=_jc)
    else:
        qs = ctl.plan_line(_yc + err, _bc, q0=_4c)
        off = ctl.env.target - _4c
        ctl.follow([q + off for q in qs], vmax=X.P.v_contact)
        ctl.servo(qs[-1], tol=0.001, max_n=25)
        for _ in range(int(_f('SK_FINAL', 2))):
            pts = sc.env.bolt_points(name)
            e = np.array(seat.xy) - 0.5 * (pts['tip'][:2] + pts['under_head'][:2])
            if np.linalg.norm(e) < 0.0003:
                break
            _xc, _ac = ctl.cmd_pose()
            ctl.line(_xc + np.array([e[0], e[1], 0.0]), _ac, vmax=0.03)
            ctl.servo(ctl.q, tol=0.0008, max_n=10)
    ctl.phase(f'release {name}')
    _l(ctl, 'release start')
    soft_release(ctl, 0.5)
    _5c = int(_ps(ctl, 'rel_hold', 2))
    if _5c > 0:
        ctl.hold(_5c)
    p, _6b = ctl.cmd_pose()
    _l(ctl, f'release open done z {p[2]:.3f}')
    try:
        ctl.line(p - _6b[:, 2] * _ps(ctl, 'back_out', 0.04) + np.array([0, 0, 0.02]), _6b, vmax=X.P.v_near)
    except ExpertFailure:
        pass
    _l(ctl, f'release back-out done z {ctl.cmd_pose()[0][2]:.3f}')
    X.safe_retreat(ctl, _ps(ctl, 'retreat_z', 0.25))
    _l(ctl, f'release retreat done z {ctl.cmd_pose()[0][2]:.3f}')

def _o(sc, name: str, seat) -> float:
    pts = sc.env.bolt_points(name)
    c = np.array(seat.xy)
    return float(max(np.linalg.norm(pts['tip'][:2] - c), np.linalg.norm(pts['under_head'][:2] - c)))

def _y(ctl: Ctl, sc, name: str, seat_id: str) -> None:
    seat = sc.seat(seat_id)
    part = sc.part(name)
    env = sc.env
    pts = env.bolt_points(name)
    if pts['tip'][2] > seat.top_z or pts['axis'][2] < math.cos(math.radians(12)):
        return
    if _o(sc, name, seat) < _ps(ctl, 'rec_tol', _f('SK_RECTOL', 0.0008)):
        return
    _ed = part.across_flats
    _dd = min(1.0, X.g_for_gap(_ed + 0.02))
    _hd = pts['under_head']
    _gd = _hd[2] + _f('SK_RECPAD', 0.005)
    yaw = X.cur_yaw(ctl)
    _ad = X.topdown_R(yaw)
    p = np.array([pts['head'][0], pts['head'][1], _gd + X.tip_depth(_dd)])
    ctl.phase(f'recentre approach {name}')
    X.approach_from_above(ctl, sc, p + np.array([0, 0, 0.04]), _ad, _dd)
    X.descend_slow(ctl, p, _ad, _dd)
    ctl.settle(tol=0.003, max_n=6)
    ctl.phase(f'recentre close {name}')
    ctl.hold(X._real_hold('RCP_REALCLOSE', X.P.close_steps), grip=0.0)
    if not X.holding(ctl, name):
        raise ExpertFailure(f'recentre: no grip on {name}')
    ctl.phase(f'recentre lift {name}')
    _fd, _bd = ctl.cmd_pose()
    lift = _f('SK_RECLIFT', 0.004)
    ctl.line(_fd + np.array([0, 0, lift]), _bd, vmax=0.05)
    ctl.servo(ctl.q, tol=0.001, max_n=10)
    rec_fine = _ps(ctl, 'rec_fine', 0.0003)
    for _ in range(4 if _ps(ctl, 'recentre', False) else 3):
        pts = env.bolt_points(name)
        mid = 0.5 * (pts['tip'][:2] + pts['under_head'][:2])
        e = np.array(seat.xy) - mid
        if np.linalg.norm(e) < rec_fine:
            break
        _fd, _bd = ctl.cmd_pose()
        ctl.line(_fd + np.array([e[0], e[1], 0.0]), _bd, vmax=0.03)
        ctl.servo(ctl.q, tol=0.0008, max_n=10)
    ctl.phase(f'recentre set down {name}')
    pts = env.bolt_points(name)
    _cd = float(pts['under_head'][2]) - (seat.top_z + _ps(ctl, 'rec_drop', _f('SK_RECDROP', 0.001)))
    _fd, _bd = ctl.cmd_pose()
    ctl.line(_fd - np.array([0, 0, max(0.0, _cd)]), _bd, vmax=0.03)
    ctl.servo(ctl.q, tol=0.0008, max_n=8)
    if getattr(ctl, '_ps', None):
        soft_release(ctl, _dd)
    else:
        X.release(ctl, _dd)
    ctl.hold(2)
    _fd, _bd = ctl.cmd_pose()
    ctl.line(_fd + np.array([0, 0, 0.05]), _bd, vmax=X.P.v_near)

def _v(ctl: Ctl, sc, name: str, seat_id: str, on: str='') -> None:
    insert_bolt(ctl, sc, name, seat_id, on)
    if on or (os.environ.get('SK_RECENTRE', '0') == '0' and (not _ps(ctl, 'recentre', False))):
        return
    b = sc.env.part_body[name]
    for _ in range(25):
        if np.linalg.norm(sc.env.data.cvel[b][3:]) < 0.01:
            break
        ctl.hold(1)
    _y(ctl, sc, name, seat_id)

def topple_nut(ctl: Ctl, sc, name: str) -> None:
    for _kd in range(int(_f('SK_TOPN', 3))):
        if not X.is_on_edge(sc, name):
            return
        pos, _id = sc.pose(name)
        part = sc.part(name)
        n = np.array([_id[0, 2], _id[1, 2], 0.0])
        n /= np.linalg.norm(n)
        fp = sc.env.fixture_pose

        def clearance(nn):
            start = pos[:2] - nn[:2] * (0.5 * part.thickness + 0.012)
            _ie = pos[:2] + nn[:2] * (0.5 * part.across_flats + 0.01)
            return min(fp.distance(start) - 0.02, fp.distance(_ie))
        if (clearance(-n) > clearance(n)) != bool(_kd % 2):
            n = -n
        yaw = X.yaw_near(math.atan2(n[1], n[0]), X.cur_yaw(ctl))
        _jd = X.topdown_R(yaw)
        top = pos[2] + 0.5 * part.across_flats
        _md = top - _f('SK_TOPH', 0.012)
        start = pos - n * (0.5 * part.thickness + 0.012)
        _ld = _md + X.tip_depth(0.0)
        ctl.phase(f'topple {name}')
        X.approach_from_above(ctl, sc, np.array([start[0], start[1], _ld + 0.03]), _jd, 0.0)
        X.descend_slow(ctl, np.array([start[0], start[1], _ld]), _jd, 0.0)
        end = pos + n * (0.5 * part.thickness + _f('SK_TOPD', 0.03))
        ctl.line(np.array([end[0], end[1], _ld]), _jd, vmax=_ps(ctl, 'topple_v', _f('SK_TOPV', 0.08)), grip=0.0)
        X.lift(ctl, 0.05, v=X.P.v_free)
        ctl.hold(int(_ps(ctl, 'top_hold', 6)), grip=1.0)

def _u(ctl: Ctl, R: np.ndarray, lag0: np.ndarray, amp: float=0.08, n: int=8, grip=None) -> bool:
    p, _ = ctl.kin.fk(ctl.env.target)
    for k in range(n):
        ang = amp * math.sin(2 * math.pi * (k + 1) / n)
        _nd = X.Rz(ang) @ R
        q, err = ctl.kin.ik(p - np.array([0, 0, 0.0015]), _nd, ctl.env.target)
        if err > 0.005:
            continue
        ctl.step_to(q, grip)
        if (_2(ctl) - lag0)[2] < 0.001:
            q, _od = ctl.kin.ik(p - np.array([0, 0, 0.0015]), R, ctl.env.target)
            ctl.step_to(q, grip)
            return True
    q, _od = ctl.kin.ik(p, R, ctl.env.target)
    ctl.step_to(q, grip)
    return False

def place_nut(ctl: Ctl, sc, name: str, seat_id: str) -> None:
    seat = sc.seat(seat_id)
    part = sc.part(name)
    _vd, _pd = X.in_hand(ctl, sc, name)
    _xd = seat.floor_z + 0.5 * part.thickness + 0.002
    _sd = []
    for k in range(6):
        for flip in (np.eye(3), X._FLIP_X):
            _qd = X.Rz(seat.flat_normal_yaw + k * math.pi / 3) @ flip
            _rd = _qd @ _pd.T
            _wd = np.array([seat.xy[0], seat.xy[1], _xd]) - _rd @ _vd
            _sd.append((_wd, _rd))
    i = X.choose_tool(ctl, _sd)
    if i is None:
        raise ExpertFailure('no feasible nut placement')
    _wd, _rd = _sd[i]
    above = _f('SK_NUTABOVE', 0.012)
    depth = seat.top_z - seat.floor_z
    pre = _wd + np.array([0, 0, depth + above])
    _yd = max(pre[2] + 0.04, X.BLOCK_TOP + X.P.clear + (_wd[2] - _xd) + 0.5 * part.thickness)
    ctl.phase(f'transit {name}')
    X.transit_to(ctl, pre, _rd, _yd)
    ctl.servo(ctl.q, tol=0.001, max_n=10)
    ctl.phase(f'seat {name}')
    _td = _2(ctl)
    v = _f('SK_VSEAT', X.P.v_contact)
    st, _ud = _q(ctl, _wd, _rd, v, _td)
    if st == 'contact':
        ctl.phase('seat contact: hex wiggle')
        if _u(ctl, _rd, _td):
            st, _ud = _q(ctl, _wd, _rd, v, _td)
    if st == 'contact':
        rings = [(r, k) for r in (0.002, 0.004, 0.006) for k in range(6)]
        for r, k in rings:
            ctl.phase('seat contact: spiral')
            up = _ud + np.array([0, 0, 0.002])
            _q(ctl, up, _rd, 0.05, _td, comply=False, z_stop=1.0)
            ang = 2 * math.pi * k / 6
            probe = np.array([_wd[0] + r * math.cos(ang), _wd[1] + r * math.sin(ang), up[2]])
            _q(ctl, probe, _rd, 0.05, _td, comply=False, z_stop=1.0)
            st, _ud = _q(ctl, np.array([probe[0], probe[1], _wd[2]]), _rd, v, _td)
            if st == 'contact' and _u(ctl, _rd, _td):
                st, _ud = _q(ctl, np.array([probe[0], probe[1], _wd[2]]), _rd, v, _td)
            if st == 'reached':
                break
    ctl.settle(tol=0.001, max_n=int(_f('SK_SETTLE', 10)))
    ctl.phase(f'release {name}')
    X.release(ctl, 0.75)
    X.retreat(ctl, 0.05)

def place_washer(ctl: Ctl, sc, name: str, centre: np.ndarray, guide_top: float | None=None) -> None:
    part = sc.part(name)
    _7d, _0d = X.in_hand(ctl, sc, name)
    _4d, _1d = ctl.cmd_pose()
    _5d = _1d @ _0d[:, 2]
    _be = np.array([0, 0, 1.0]) if _5d[2] >= 0 else np.array([0, 0, -1.0])
    axis = np.cross(_5d, _be)
    _ae = np.linalg.norm(axis)
    _2d = np.eye(3) if _ae < 1e-06 else axis_angle_R(axis / _ae, math.atan2(_ae, float(_5d @ _be)))
    _3d = _2d @ _1d
    _9d = centre - _3d @ _7d
    low = 0.5 * part.thickness
    _ce = max(X.BLOCK_TOP + X.P.clear + low + 0.01, (guide_top or 0) + low + 0.03) + (_9d[2] - centre[2])
    ctl.phase(f'transit {name}')
    p, _zd = ctl.cmd_pose()
    if p[2] < _ce:
        ctl.line(np.array([p[0], p[1], _ce]), _zd, vmax=X.P.v_free)
        if os.environ.get('SK_BLEND', '0') != '1':
            ctl.settle(tol=X.P.corner_tol, max_n=6)
    ctl.line(np.array([_9d[0], _9d[1], _ce]), _3d, vmax=X.P.v_free, wmax=X.P.w_bolt)
    ctl.settle(tol=0.002, max_n=20)
    _7d, _0d = X.in_hand(ctl, sc, name)
    _9d = centre - _3d @ _7d
    ctl.phase(f'seat {name}')
    if guide_top is not None:
        above = np.array([_9d[0], _9d[1], guide_top + low + 0.01 + (_9d[2] - centre[2])])
        ctl.line(above, _3d, vmax=X.P.v_near)
        ctl.settle(tol=0.001, max_n=20)
        _6d = _2(ctl)
        _q(ctl, _9d, _3d, X.P.v_contact, _6d)
    else:
        _8d, _ = ctl.cmd_pose()
        d = _9d - _8d
        L = float(np.linalg.norm(d))
        if L > X.P.slow_zone:
            ctl.line(_9d - d / L * X.P.slow_zone, _3d, vmax=X.P.v_near)
        ctl.settle(tol=0.001, max_n=10)
        _6d = _2(ctl)
        _q(ctl, _9d, _3d, X.P.v_contact, _6d)
    ctl.settle(tol=0.001, max_n=10)
    ctl.phase(f'release {name}')
    X.release(ctl, 0.75)
    X.retreat(ctl, 0.05)
_h = X.bolt_grasp_pose

def bolt_grasp_pose(ctl: Ctl, sc, name: str, yaw_ref: float):
    p, _de, w = _h(ctl, sc, name, yaw_ref)
    _fe, _ee = sc.pose(name)
    if math.acos(min(1.0, abs(_ee[2, 0]))) > math.radians(55):
        return (p, _de, w)
    part = sc.part(name)
    pts = sc.env.bolt_points(name)
    top_z = max(pts['tip'][2], pts['under_head'][2])
    for _ge in np.arange(0.0, 0.04, 0.003):
        q, err = ctl.kin.ik(p + np.array([0, 0, _ge]), _de, ctl.q, iters=120)
        if err > 0.003:
            break
        _he = [h for h in ctl.kin.contacts(q) if 'fixture' in h[0] or 'fixture' in h[1]]
        if not _he:
            if p[2] + _ge - X.tip_depth(X.g_for_gap(part.diameter)) > top_z - 0.012:
                break
            return (p + np.array([0, 0, _ge]), _de, w)
    return (p, _de, w)
_g = {'place_washer': place_washer, 'bolt_grasp_pose': bolt_grasp_pose, 'bolt_corner': bolt_corner, 'bolt_tip_depth': bolt_tip_depth, 'insert_bolt': _v, 'topple_nut': topple_nut}
_d = {'place_nut': place_nut}

def install(names=None) -> None:
    sel = os.environ.get('SK_SWAPS')
    names = names or (sel.split(',') if sel else list(_g))
    for n in names:
        if n and n != 'none':
            setattr(X, n, _g.get(n) or _d[n])
_j = X.Scene.seat

def _m(self, seat_id):
    import dataclasses
    seat = _j(self, seat_id)
    off = getattr(self.env, '_sk_off', None)
    if off is None:
        return seat
    return dataclasses.replace(seat, xy=(seat.xy[0] + off[0], seat.xy[1] + off[1]))

def _1(env) -> None:
    mm = _f('SK_SEATNOISE', 0.0)
    if mm <= 0:
        env._sk_off = None
        X.Scene.seat = _j
        return
    key = int(abs(float(np.sum(env.data.qpos))) * 1000000.0) % 2 ** 32
    ang = np.random.default_rng(key).uniform(0, 2 * math.pi)
    env._sk_off = (mm / 1000 * math.cos(ang), mm / 1000 * math.sin(ang))
    X.Scene.seat = _m

def run_expert(ctl: Ctl) -> dict:
    install()
    _1(ctl.env)
    return X.run_expert(ctl)
