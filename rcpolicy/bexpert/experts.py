from __future__ import annotations
import math
import os
import sys
import numpy as np
from expert_lib import Ctl, EpisodeDone, ExpertFailure, axis_angle_R, rot_angle, topdown_R, wrap
TABLE_Z = 0.0
BLOCK_TOP = 0.115
_f = np.array([0.0, 0.2, 0.4, 0.6, 1.0])
_g = np.array([0.0, 0.0106, 0.0421, 0.0725, 0.1272])
_i = np.array([0.1381, 0.1379, 0.1357, 0.131, 0.1144])

def g_for_gap(w: float) -> float:
    return float(np.interp(w, _g, _f))

def tip_depth(g: float) -> float:
    return float(np.interp(g, _f, _i))

class P:
    v_free = 1.2
    v_near = 0.25
    v_place = 0.2
    approach_h = 0.06
    close_steps = 7
    open_steps = 4
    lift_h = 0.08
    clear = 0.05
    corner_tol = 0.03
    w_bolt = float(os.environ.get('RC_WBOLT', '0.6'))
    bolt_pre_h = 0.03
    bolt_high_h = 0.06
    z_safe = 0.32
    nut_first = 0
    servo_tol_high = 0.005
    servo_max_high = 12
    servo_tol_pre = 0.001
    servo_max_pre = 40
    servo_max_ins = 25
    pad_margin = 0.025
    reseat = 1
    topple_frac = 0.6
    washer_drop = 0.007
    topple_stroke = 0.06
    topple_v = 0.2
    straighten_all = 1
    pad_clear = 0.03
    slow_zone = 0.02
    v_contact = 0.08

class Scene:

    def __init__(self, env):
        self.env = env

    def pose(self, name):
        return self.env.part_pose(name)

    def part(self, name):
        return self.env._parts[name].part

    def com(self, name):
        pos, _ug = self.pose(name)
        b = self.env.part_body[name]
        return pos + _ug @ self.env.model.body_ipos[b]

    def seat(self, seat_id):
        return self.env.seats[seat_id]

    def lowest_z(self, name) -> float:
        pos, _vg = self.pose(name)
        part = self.part(name)
        if part.shape == 'bolt':
            a = _vg[:, 0]
            pts = [pos + a * part.tip_x, pos + a * (0.5 * (part.length + part.head_height))]
            r = 0.5 * part.across_flats / math.cos(math.pi / 6)
            _xg = math.sqrt(max(0.0, 1 - a[2] ** 2))
            return min((p[2] for p in pts)) - r * _xg
        _wg = _vg[:, 2]
        rad = part.across_flats / math.sqrt(3.0) if part.shape == 'nut' else 0.5 * part.outer_diameter
        _xg = math.sqrt(max(0.0, 1 - _wg[2] ** 2))
        return pos[2] - 0.5 * part.thickness * abs(_wg[2]) - rad * _xg

def yaw_near(yaw: float, ref: float, period: float=math.pi) -> float:
    k = round((ref - yaw) / period)
    return yaw + k * period

def cur_yaw(ctl: Ctl) -> float:
    _z, _y = ctl.cmd_pose()
    y = _y[:, 1]
    return math.atan2(y[1], y[0])

def _l(sc: Scene, p0: np.ndarray, p1: np.ndarray, margin: float=0.08) -> bool:
    fp = sc.env.fixture_pose
    return any((fp.distance(p0[:2] + t * (p1[:2] - p0[:2])) < margin for t in np.linspace(0, 1, 9)))

def approach_from_above(ctl: Ctl, sc: Scene, p_target: np.ndarray, R: np.ndarray, grip: float) -> None:
    _1, _0 = ctl.cmd_pose()
    _2 = BLOCK_TOP + P.pad_clear + tip_depth(grip)
    high = p_target.copy()
    if _l(sc, _1, p_target):
        high[2] = max(p_target[2] + 0.03, _2)
    else:
        high[2] = p_target[2] + 0.03
    if _1[2] < high[2] - 0.01 and _l(sc, _1, _1):
        ctl.line(np.array([_1[0], _1[1], high[2]]), _0, vmax=P.v_free, grip=grip)
    if not ctl.goto(high, R, grip=grip):
        safe_retreat(ctl, max(0.3, high[2]))
        if not ctl.goto(high, R, grip=grip):
            ctl.line(high, R, vmax=P.v_free, grip=grip)
    if _l(sc, high, high, 0.03):
        ctl.settle(tol=P.corner_tol, max_n=8)
    ctl.line(p_target, R, vmax=P.v_free, grip=grip)

def descend_slow(ctl: Ctl, p_goal: np.ndarray, R: np.ndarray, grip: float | None=None) -> None:
    _4, _3 = ctl.cmd_pose()
    d = p_goal - _4
    L = float(np.linalg.norm(d))
    if L > P.slow_zone:
        ctl.line(p_goal - d / L * P.slow_zone, R, vmax=P.v_near, grip=grip)
    ctl.line(p_goal, R, vmax=P.v_contact, grip=grip)

def grasp(ctl: Ctl, sc: Scene, name: str, p_grasp: np.ndarray, R_grasp: np.ndarray, width: float, pre_open: float=0.025) -> None:
    _6 = min(1.0, g_for_gap(width + pre_open))
    approach = R_grasp[:, 2]
    _7 = p_grasp - approach * P.approach_h
    ctl.phase(f'approach {name}')
    approach_from_above(ctl, sc, _7, R_grasp, _6)
    ctl.phase(f'descend {name}')
    descend_slow(ctl, p_grasp, R_grasp, _6)
    ctl.settle(tol=0.003, max_n=6)
    ctl.phase(f'close {name}')
    ctl.hold(_rh('RCP_REALCLOSE', P.close_steps), grip=0.0)
    _5 = ctl.env._obs().gripper if False else gripper_meas(ctl)
    if _5 < 0.08:
        raise ExpertFailure(f'empty grasp on {name} (gripper {_5:.3f})')

def gripper_meas(ctl: Ctl) -> float:
    env = ctl.env
    d = env.data
    return float(np.clip((d.qpos[env.grip_qadr] - env.grip_closed_q) / (env.grip_open_q - env.grip_closed_q), 0, 1))

def in_hand(ctl: Ctl, sc: Scene, name: str) -> tuple[np.ndarray, np.ndarray]:
    _ab, _9 = ctl.tcp()
    pos, _8 = sc.pose(name)
    return (_9.T @ (pos - _ab), _9.T @ _8)

def holding(ctl: Ctl, name: str) -> bool:
    return name in ctl.env._contact_parts() and gripper_meas(ctl) > 0.08

def lift(ctl: Ctl, dz: float, v: float | None=None) -> None:
    p, _bb = ctl.cmd_pose()
    ctl.line(p + np.array([0, 0, dz]), _bb, vmax=v or P.v_near)

def _r(p_part_target: np.ndarray, R_part_target: np.ndarray, local: tuple[np.ndarray, np.ndarray]):
    _eb, _cb = local
    _db = R_part_target @ _cb.T
    _fb = p_part_target - _db @ _eb
    return (_fb, _db)

def transit_to(ctl: Ctl, p_goal: np.ndarray, R_goal: np.ndarray, z_travel: float, grip=None) -> None:
    p, _gb = ctl.cmd_pose()
    if p[2] < z_travel - 0.001:
        ctl.line(np.array([p[0], p[1], z_travel]), _gb, vmax=P.v_free, grip=grip)
        if os.environ.get('SK_BLEND', '0') != '1':
            ctl.settle(tol=P.corner_tol, max_n=6)
    ctl.line(np.array([p_goal[0], p_goal[1], max(z_travel, p_goal[2])]), R_goal, vmax=P.v_free, grip=grip)
    if p_goal[2] < z_travel - 0.001:
        if os.environ.get('SK_BLEND', '0') != '1':
            ctl.settle(tol=P.corner_tol, max_n=6)
        descend_slow(ctl, p_goal, R_goal, grip)

def safe_retreat(ctl: Ctl, z: float=0.3) -> None:
    ctl.kin.held = None
    p, _hb = ctl.cmd_pose()
    try:
        ctl.line(np.array([p[0], p[1], max(z, p[2])]), _hb, vmax=P.v_free)
    except ExpertFailure:
        q, err = ctl.kin.ik(np.array([p[0], p[1], max(z, p[2])]), topdown_R(cur_yaw(ctl)), ctl.q, iters=200)
        ctl.joint_move(q)

def _rf(key: str) -> float:
    try:
        return max(0.0, float(os.environ.get(key, '0') or 0))
    except ValueError:
        return 0.0

def _rh(key: str, base: int) -> int:
    try:
        return max(int(base), int(os.environ.get(key, '0') or 0))
    except ValueError:
        return int(base)

def release(ctl: Ctl, width_open: float=0.6) -> None:
    ctl.hold(_rh('RCP_REALOPEN', P.open_steps), grip=width_open)

def retreat(ctl: Ctl, dz: float=0.06) -> None:
    p, _ib = ctl.cmd_pose()
    ctl.line(p + np.array([0, 0, dz]), _ib, vmax=P.v_free)

def bolt_grasp_pose(ctl: Ctl, sc: Scene, name: str, yaw_ref: float):
    pos, _jb = sc.pose(name)
    part = sc.part(name)
    a = _jb[:, 0]
    _mb = math.acos(min(1.0, abs(a[2])))
    _lb = float(sc.env.model.body_ipos[sc.env.part_body[name]][0])
    if _mb > math.radians(55):
        _pb = float(np.clip(_lb, part.tip_x + 0.0145, part.under_head_x - 0.0145))
        c = pos + a * _pb
        _kb = np.array([a[0], a[1], 0.0])
        _kb /= np.linalg.norm(_kb)
        y = np.cross(np.array([0, 0, 1.0]), _kb)
        yaw = yaw_near(math.atan2(y[1], y[0]), yaw_ref)
        g = g_for_gap(part.diameter)
        _nb = 0.004
        z = _nb + tip_depth(g)
        return (np.array([c[0], c[1], z]), topdown_R(yaw), part.diameter)
    tip = pos + a * part.tip_x
    up = -a if a[2] < 0 else a
    if np.linalg.norm(a[:2]) > 0.05:
        _kb = np.array([a[0], a[1], 0.0]) / np.linalg.norm(a[:2])
        y = np.cross(np.array([0, 0, 1.0]), _kb)
        yaw = yaw_near(math.atan2(y[1], y[0]), yaw_ref)
    else:
        yaw = yaw_ref
    top = max(tip, pos + a * part.under_head_x, key=lambda p: p[2])
    along = 0.03
    c = top - up * along
    g = g_for_gap(part.diameter)
    _ob = max(top[2] - 0.045, 0.008)
    z = _ob + tip_depth(g)
    return (np.array([c[0], c[1], z]), topdown_R(yaw), part.diameter)

def place_washer(ctl: Ctl, sc: Scene, name: str, centre: np.ndarray, guide_top: float | None=None) -> None:
    part = sc.part(name)
    _xb, _rb = in_hand(ctl, sc, name)
    _vb, _sb = ctl.cmd_pose()
    _wb = _sb @ _rb[:, 2]
    _0b = np.array([0, 0, 1.0]) if _wb[2] >= 0 else np.array([0, 0, -1.0])
    axis = np.cross(_wb, _0b)
    _zb = np.linalg.norm(axis)
    _tb = np.eye(3) if _zb < 1e-06 else axis_angle_R(axis / _zb, math.atan2(_zb, float(_wb @ _0b)))
    _ub = _tb @ _sb
    _yb = centre - _ub @ _xb
    low = 0.5 * part.thickness
    _1b = max(BLOCK_TOP + P.clear + low + 0.01, (guide_top or 0) + low + 0.03) + (_yb[2] - centre[2])
    ctl.phase(f'transit {name}')
    p, _qb = ctl.cmd_pose()
    if p[2] < _1b:
        ctl.line(np.array([p[0], p[1], _1b]), _qb, vmax=P.v_free)
        if os.environ.get('SK_BLEND', '0') != '1':
            ctl.settle(tol=P.corner_tol, max_n=6)
    ctl.line(np.array([_yb[0], _yb[1], _1b]), _ub, vmax=P.v_free, wmax=P.w_bolt)
    ctl.settle(tol=0.002, max_n=20)
    _xb, _rb = in_hand(ctl, sc, name)
    _yb = centre - _ub @ _xb
    if guide_top is not None:
        above = np.array([_yb[0], _yb[1], guide_top + low + 0.01 + (_yb[2] - centre[2])])
        ctl.line(above, _ub, vmax=P.v_near)
        ctl.servo(ctl.q, tol=0.001, max_n=20)
        ctl.line(_yb, _ub, vmax=P.v_contact)
    else:
        descend_slow(ctl, _yb, _ub)
    ctl.servo(ctl.q, tol=0.001, max_n=15)
    ctl.phase(f'release {name}')
    release(ctl, 0.75)
    retreat(ctl, 0.05)

def tray_place(ctl: Ctl, sc: Scene, name: str) -> None:
    tray = sc.seat('tray')
    part = sc.part(name)
    local = in_hand(ctl, sc, name)
    _gc, _2b = local
    _ec = tray.yaw + math.pi / 2
    _fc = np.array([math.cos(_ec), math.sin(_ec), 0.0])
    _8b, _3b = ctl.cmd_pose()
    _ic = cur_yaw(ctl)
    if part.shape == 'bolt':
        _9b = _2b[:, 0]
        _ac = abs(_9b[2]) > 0.7
    else:
        _ac = True
    best = None
    for k in range(8):
        yaw = _ic + k * math.pi / 4 - math.pi
        _6b = topdown_R(yaw)
        _4b = _6b @ _2b
        _dc = abs(wrap(yaw - _ic))
        if part.shape == 'bolt' and (not _ac):
            _dc += 3.0 * abs(float(_4b[:, 0] @ _fc)) ** 0 - 3.0 * abs(float(_4b[:, 0] @ _fc))
        if best is None or _dc < best[0]:
            best = (_dc, yaw, _6b, _4b)
    _7b, yaw, _6b, _4b = best
    drop = 0.025 if part.shape == 'washer' else 0.012
    if part.shape == 'bolt' and _ac:
        _bc = _3b @ _2b[:, 0]
        target = np.array([0.0, 0.0, -1.0]) if _bc[2] < 0 else np.array([0.0, 0.0, 1.0])
        axis = np.cross(_bc, target)
        s = np.linalg.norm(axis)
        _5b = np.eye(3) if s < 1e-06 else axis_angle_R(axis / s, math.atan2(s, float(_bc @ target)))
        _6b = _5b @ _3b
        _4b = _6b @ _2b
        drop = 0.008
    drop += _rf('RCP_TRAYDROP')
    _cc = _gc
    if part.shape == 'bolt':
        _cc = _gc
    _hc = np.array([tray.xy[0], tray.xy[1], 0.0]) - _6b @ _cc
    pts = _t(part, _4b)
    low = min((float(q[2]) for q in pts)) + float((_6b @ _cc)[2])
    _hc[2] = tray.floor_z + drop - low
    _jc = BLOCK_TOP + P.clear - low
    ctl.phase(f'transit {name}')
    transit_to(ctl, _hc, _6b, _jc)
    ctl.phase(f'release {name}')
    release(ctl)

def _t(part, R_part) -> list[np.ndarray]:
    out = []
    if part.shape == 'bolt':
        a = R_part[:, 0]
        _lc = R_part[:, 1]
        _mc = R_part[:, 2]
        _nc = 0.5 * part.across_flats / math.cos(math.pi / 6)
        _oc = 0.5 * part.diameter
        for x, r in ((part.tip_x, _oc), (0.5 * (part.length + part.head_height), _nc), (part.under_head_x, _nc)):
            for t in np.linspace(0, 2 * math.pi, 12, endpoint=False):
                out.append(a * x + r * (math.cos(t) * _lc + math.sin(t) * _mc))
    else:
        _kc = R_part[:, 2]
        _lc, _mc = (R_part[:, 0], R_part[:, 1])
        rad = part.across_flats / math.sqrt(3.0) if part.shape == 'nut' else 0.5 * part.outer_diameter
        for h in (-0.5 * part.thickness, 0.5 * part.thickness):
            for t in np.linspace(0, 2 * math.pi, 12, endpoint=False):
                out.append(_kc * h + rad * (math.cos(t) * _lc + math.sin(t) * _mc))
    return out

def pick_bolt(ctl: Ctl, sc: Scene, name: str) -> None:
    p, _pc, w = bolt_grasp_pose(ctl, sc, name, cur_yaw(ctl))
    grasp(ctl, sc, name, p, _pc, w)
    lift(ctl, P.lift_h)
    if not holding(ctl, name):
        raise ExpertFailure(f'{name} dropped on lift')

def pick_washer(ctl: Ctl, sc: Scene, name: str) -> None:
    pos, _qc = sc.pose(name)
    part = sc.part(name)
    yaw = cur_yaw(ctl)
    g = g_for_gap(part.outer_diameter)
    z = 0.0012 + tip_depth(g)
    grasp(ctl, sc, name, np.array([pos[0], pos[1], z]), topdown_R(yaw), part.outer_diameter, pre_open=0.02)
    lift(ctl, P.lift_h)
    if not holding(ctl, name):
        raise ExpertFailure(f'{name} dropped on lift')

def _q(ctl: Ctl) -> None:
    env = ctl.env
    sc = Scene(env)
    name = env.task.goals[0].part
    shape = sc.part(name).shape
    for _rc in range(3):
        try:
            if shape == 'bolt':
                pick_bolt(ctl, sc, name)
            else:
                pick_washer(ctl, sc, name)
            tray_place(ctl, sc, name)
            retreat(ctl)
            ctl.hold(12)
            return
        except ExpertFailure as exc:
            ctl.phase(f'retry after: {exc}')
            ctl.hold(2, grip=1.0)
            retreat(ctl, 0.08)
    raise ExpertFailure('bolt_to_tray: out of attempts')

def Rz(t: float) -> np.ndarray:
    c, s = (math.cos(t), math.sin(t))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
_HEAD_UP = np.array([[0, 0, -1.0], [0, 1.0, 0], [1.0, 0, 0]])
_FLIP_X = np.diag([1.0, -1.0, -1.0])

def feasible(ctl: Ctl, pg: np.ndarray, Rg: np.ndarray, q_seed: np.ndarray | None=None):
    q_seed = ctl.q if q_seed is None else q_seed
    q, err = ctl.kin.ik(pg, Rg, q_seed, iters=120)
    if err > 0.003:
        return None
    if ctl.kin.contacts(q):
        return None
    return q

def choose_tool(ctl: Ctl, candidates: list[tuple[np.ndarray, np.ndarray]], check_also=None, by_joint: bool=False):
    _uc, R_now = ctl.cmd_pose()
    if not by_joint:
        order = sorted(range(len(candidates)), key=lambda i: rot_angle(candidates[i][1], R_now))
        for i in order:
            _vc, _sc = candidates[i]
            q = feasible(ctl, _vc, _sc)
            if q is None:
                continue
            if check_also is not None and (not check_also(i, q)):
                continue
            return i
        return None
    _wc = []
    for i, (_vc, _sc) in enumerate(candidates):
        q = feasible(ctl, _vc, _sc)
        if q is None:
            continue
        _wc.append((float(np.max(np.abs(q - ctl.q))), i, q))
    for _tc, i, q in sorted(_wc, key=lambda t: t[0]):
        if check_also is None or check_also(i, q):
            return i
    return None

def is_on_edge(sc: Scene, name: str) -> bool:
    _yc, _xc = sc.pose(name)
    return abs(_xc[2, 2]) < 0.6

def topple_nut(ctl: Ctl, sc: Scene, name: str) -> None:
    pos, _zc = sc.pose(name)
    part = sc.part(name)
    n = np.array([_zc[0, 2], _zc[1, 2], 0.0])
    n /= np.linalg.norm(n)
    fp = sc.env.fixture_pose

    def clearance(nn):
        start = pos[:2] - nn[:2] * (0.5 * part.thickness + 0.012)
        _yg = pos[:2] + nn[:2] * (0.5 * part.across_flats + 0.01)
        return min(fp.distance(start) - 0.02, fp.distance(_yg))
    if clearance(-n) > clearance(n):
        n = -n
    yaw = yaw_near(math.atan2(n[1], n[0]), cur_yaw(ctl))
    _0c = topdown_R(yaw)
    _2c = pos[2] + 0.5 * part.across_flats - P.topple_frac * part.across_flats
    start = pos - n * (0.5 * part.thickness + 0.012)
    _1c = _2c + tip_depth(0.0)
    ctl.phase(f'topple {name}')
    approach_from_above(ctl, sc, np.array([start[0], start[1], _1c + 0.03]), _0c, 0.0)
    descend_slow(ctl, np.array([start[0], start[1], _1c]), _0c, 0.0)
    end = pos + n * (0.5 * part.thickness + P.topple_stroke)
    ctl.line(np.array([end[0], end[1], _1c]), _0c, vmax=P.topple_v, grip=0.0)
    lift(ctl, 0.05, v=P.v_free)
    ctl.hold(6, grip=1.0)

def pick_nut(ctl: Ctl, sc: Scene, name: str) -> None:
    pos, _3c = sc.pose(name)
    part = sc.part(name)
    _5c = math.atan2(_3c[1, 0], _3c[0, 0])
    yaw = yaw_near(_5c, cur_yaw(ctl), math.pi / 3)
    g = g_for_gap(part.across_flats)
    top = pos[2] + 0.5 * part.thickness
    _4c = top - 0.011
    p = np.array([pos[0], pos[1], _4c + tip_depth(g)])
    grasp(ctl, sc, name, p, topdown_R(yaw), part.across_flats, pre_open=0.022)
    lift(ctl, 0.05, v=P.v_free)
    if not holding(ctl, name):
        raise ExpertFailure(f'{name} dropped on lift')

def _u(ctl: Ctl, sc: Scene, name: str) -> None:
    pos, _6c = sc.pose(name)
    part = sc.part(name)
    _7c = _6c[:, 2]
    yaw = yaw_near(math.atan2(_7c[1], _7c[0]), cur_yaw(ctl))
    g = g_for_gap(part.thickness)
    _8c = pos[2] - float(os.environ.get('RC_NUT_EDGE_TIPDOWN', '0.004'))
    p = np.array([pos[0], pos[1], _8c + tip_depth(g)])
    grasp(ctl, sc, name, p, topdown_R(yaw), part.thickness, pre_open=0.022)
    lift(ctl, 0.05, v=P.v_free)
    if not holding(ctl, name):
        raise ExpertFailure(f'{name} dropped on lift')

def _k(sc: Scene, name: str):
    import copy
    import dataclasses
    try:
        tray = sc.seat('tray')
        part = sc.part(name)
        _9c = tray.yaw + math.pi / 2
        ld = np.array([math.cos(_9c), math.sin(_9c)])
        c = np.asarray(tray.xy, float)[:2]
        end = max(0.0, float(tray.half[1]) - part.across_flats / math.sqrt(3.0) - 0.012)
        others = [np.asarray(sc.pose(n)[0], float)[:2] for n in sc.env._parts if n != name and tray.in_tray(sc.pose(n)[0])]
        if not others:
            return sc
        best = max((0.0, end, -end), key=lambda o: min((np.linalg.norm(q - (c + ld * o)) for q in others)))
        xy = c + ld * best
        seat2 = dataclasses.replace(tray, xy=type(tray.xy)(xy) if isinstance(tray.xy, tuple) else xy)
        _ad = copy.copy(sc)
        _ad.seat = lambda sid, _s=sc.seat: seat2 if sid == 'tray' else _s(sid)
        return _ad
    except Exception:
        return sc

def place_nut(ctl: Ctl, sc: Scene, name: str, seat_id: str) -> None:
    seat = sc.seat(seat_id)
    part = sc.part(name)
    _gd, _bd = in_hand(ctl, sc, name)
    _id = seat.floor_z + 0.5 * part.thickness + 0.002
    _ed = []
    for k in range(6):
        for _fd in (np.eye(3), _FLIP_X):
            _cd = Rz(seat.flat_normal_yaw + k * math.pi / 3) @ _fd
            _dd = _cd @ _bd.T
            _hd = np.array([seat.xy[0], seat.xy[1], _id]) - _dd @ _gd
            _ed.append((_hd, _dd))
    i = choose_tool(ctl, _ed)
    if i is None:
        raise ExpertFailure('no feasible nut placement')
    _hd, _dd = _ed[i]
    _jd = max(_hd[2] + 0.04, BLOCK_TOP + P.clear + (_hd[2] - _id) + 0.5 * part.thickness)
    ctl.phase(f'transit {name}')
    transit_to(ctl, _hd, _dd, _jd)
    ctl.settle(tol=0.002, max_n=8)
    ctl.phase(f'release {name}')
    release(ctl, 0.75)
    retreat(ctl, 0.05)

def lay_down_leaning_bolt(ctl: Ctl, sc: Scene, name: str) -> None:
    pos, _kd = sc.pose(name)
    part = sc.part(name)
    p, _qd, w = bolt_grasp_pose(ctl, sc, name, cur_yaw(ctl))
    grasp(ctl, sc, name, p, _qd, w)
    lift(ctl, 0.03, v=P.v_near)
    if not holding(ctl, name):
        raise ExpertFailure(f'{name} dropped while lifting to lay it down')
    _2d, _ld = in_hand(ctl, sc, name)
    _0d = sc.pose(name)[0] + sc.pose(name)[1][:, 0] * part.head_local_x
    fix = np.array([sc.env.fixture_pose.x, sc.env.fixture_pose.y])
    others = [sc.pose(n)[0][:2] for n in sc.env.part_body if n != name and (not n.startswith('clutter') or n in sc.env.active_clutter)]
    L = part.length + part.head_height
    away = (_0d[:2] - fix) / max(1e-06, np.linalg.norm(_0d[:2] - fix))
    side = np.array([-away[1], away[0]])
    best = None
    for r in (0.06, 0.1, 0.14):
        for _1d in (0.0, -0.06, 0.06):
            head = _0d[:2] + away * r + side * _1d
            for k in range(12):
                _wd = k * math.pi / 6
                d = np.array([math.cos(_wd), math.sin(_wd), 0.0])
                seg = [head + d[:2] * t for t in np.linspace(0, L + 0.01, 6)]
                clear = min((sc.env.fixture_pose.distance(q) for q in seg))
                _xd = min([min((np.linalg.norm(q - o) for q in seg)) for o in others] or [1.0])
                reach = max((np.linalg.norm(q) for q in seg))
                if clear < 0.05 or _xd < 0.05 or reach > 0.92:
                    continue
                ok = tilted_grasp_feasible(ctl, part, head, d)
                score = min(clear, 0.12) + min(_xd, 0.12) - 0.3 * r + (1.0 if ok else 0.0)
                if best is None or score > best[0]:
                    best = (score, d, head)
    if best is None:
        raise ExpertFailure('no free place to lay the bolt down')
    _td, d, head = best
    ctl.laydown_plan = (head.copy(), d.copy())
    theta = math.radians(float(os.environ.get('SK_LAYTHETA', '50')))
    _ud = -math.cos(theta) * np.array([0, 0, 1.0]) - math.sin(theta) * d
    _nd = None
    _sd, _md = ctl.cmd_pose()
    _vd = _md @ _ld[:, 0]
    axis = np.cross(_vd, _ud)
    _5d = np.linalg.norm(axis)
    _pd = np.eye(3) if _5d < 1e-06 else axis_angle_R(axis / _5d, math.atan2(_5d, float(_vd @ _ud)))
    _rd = _pd @ _md
    _nd = _rd @ _ld
    _zd = _2d + _ld @ np.array([part.head_local_x, 0, 0])
    _4d = 0.5 * part.across_flats
    _yd = np.array([head[0], head[1], _4d + 0.004])
    _3d = _yd - _rd @ _zd
    ctl.phase(f'laydown {name}')
    if not ctl.goto(_3d + np.array([0, 0, 0.03]), _rd, check_parts=False):
        ctl.line(_3d + np.array([0, 0, 0.03]), _rd, vmax=P.v_near)
    ctl.line(_3d, _rd, vmax=P.v_near)
    ctl.hold(4, grip=1.0)
    lift(ctl, 0.05, v=P.v_free)
    ctl.hold(6)
    _sd, _od = sc.pose(name)
    if abs(_od[2, 0]) > 0.3:
        push_over(ctl, sc, name, d)

def push_over(ctl: Ctl, sc: Scene, name: str, d: np.ndarray) -> None:
    pos, _6d = sc.pose(name)
    part = sc.part(name)
    a = _6d[:, 0]
    ends = [pos + a * part.tip_x, pos + a * part.head_local_x]
    top = max(ends, key=lambda p: p[2])
    yaw = yaw_near(math.atan2(d[1], d[0]), cur_yaw(ctl))
    _7d = topdown_R(yaw)
    z = max(top[2] - 0.012, 0.012) - 0.006 + tip_depth(0.0)
    start = top - d * 0.03
    ctl.phase(f'push over {name}')
    if not ctl.goto(np.array([start[0], start[1], z + 0.05]), _7d, grip=0.0):
        ctl.line(np.array([start[0], start[1], z + 0.05]), _7d, vmax=P.v_free, grip=0.0)
    ctl.line(np.array([start[0], start[1], z]), _7d, vmax=P.v_near, grip=0.0)
    end = top + d * 0.05
    ctl.line(np.array([end[0], end[1], z]), _7d, vmax=0.2, grip=0.0)
    lift(ctl, 0.05, v=P.v_free)
    ctl.hold(8, grip=1.0)

def tilted_grasp_feasible(ctl: Ctl, part, head_xy: np.ndarray, d: np.ndarray) -> bool:
    _8d = _d
    h = -d
    _9d = np.array([0, 0, 1.0])
    y = np.cross(_9d, h)
    approach = -math.cos(_8d) * _9d - math.sin(_8d) * h
    x = np.cross(y, approach)
    Rg = np.column_stack([x, y, approach])
    L = part.length + part.head_height
    tip = np.array([head_xy[0], head_xy[1], 0.0]) + d * L
    T = tip + h * bolt_corner(part)
    T[2] = _b + 0.0135 * math.sin(_8d)
    pg = T - approach * tip_depth(g_for_gap(part.diameter))
    return any((feasible(ctl, pg, R) is not None for R in (Rg, Rg @ np.diag([-1.0, -1.0, 1.0]))))
_d = math.radians(float(__import__('os').environ.get('RC_BOLT_PHI', '15')))
_a = float(__import__('os').environ.get('RC_BOLT_CORNER', '0.033'))
_b = 0.004
BOLT_TIP_DEPTH = 0.005

def bolt_corner(part) -> float:
    return {0.05: _a, 0.07: float(os.environ.get('RC_C24', '0.033')), 0.1: float(os.environ.get('RC_C30', '0.033'))}.get(round(part.length, 2), _a * part.length / 0.05)

def bolt_tip_depth(part) -> float:
    return max(BOLT_TIP_DEPTH, bolt_corner(part) - P.pad_margin)

def pick_bolt_tilted(ctl: Ctl, sc: Scene, name: str, phi: float=None, corner_s: float=None, toward_head: bool=False, flip: int | None=None) -> None:
    phi = _d if phi is None else phi
    corner_s = bolt_corner(sc.part(name)) if corner_s is None else corner_s
    pos, _ae = sc.pose(name)
    part = sc.part(name)
    _fe = _ae[:, 0]
    h = np.array([_fe[0], _fe[1], 0.0])
    h /= np.linalg.norm(h)
    _oe = np.array([0, 0, 1.0])
    y = np.cross(_oe, h)
    _me = 1.0 if toward_head else -1.0
    approach = -math.cos(phi) * _oe + _me * math.sin(phi) * h
    x = np.cross(y, approach)
    _ce = np.column_stack([x, y, approach])
    tip = pos + _fe * part.tip_x
    T = tip + _fe * corner_s
    T[2] = _b + 0.0135 * math.sin(phi)
    g = g_for_gap(part.diameter)
    _ke = T - approach * tip_depth(g)
    _he = [(_ke, _ce), (_ke, _ce @ np.diag([-1.0, -1.0, 1.0]))]
    if flip is not None:
        _he = [_he[flip]]
    i = choose_tool(ctl, _he)
    if i is None:
        for _je in (math.radians(5), -math.radians(5), math.radians(10), -math.radians(10)):
            for _ie in (0.0, -0.004, 0.004):
                _le = phi + _je
                _ge = -math.cos(_le) * _oe + _me * math.sin(_le) * h
                _ne = np.cross(y, _ge)
                _be = np.column_stack([_ne, y, _ge])
                _ee = tip + _fe * (corner_s + _ie)
                _ee[2] = _b + 0.0135 * math.sin(_le)
                p2 = _ee - _ge * tip_depth(g)
                _he = [(p2, _be), (p2, _be @ np.diag([-1.0, -1.0, 1.0]))]
                if flip is not None:
                    _he = [_he[flip]]
                i = choose_tool(ctl, _he)
                if i is not None:
                    break
            if i is not None:
                break
    if i is None:
        raise ExpertFailure('no feasible tilted bolt grasp')
    _ke, _ce = _he[i]
    grasp(ctl, sc, name, _ke, _ce, part.diameter, pre_open=0.02)
    p, _de = ctl.cmd_pose()
    ctl.line(p + np.array([0, 0, 0.05]), _de, vmax=P.v_near)
    if not holding(ctl, name):
        raise ExpertFailure(f'{name} dropped on lift')

def _w(ctl: Ctl, sc: Scene, name: str, seat_id: str, on: str='') -> None:
    env = sc.env
    seat = sc.seat(seat_id)
    part = sc.part(name)
    b = env.part_body[name]
    for _ in range(20):
        if np.linalg.norm(env.data.cvel[b][3:]) < 0.005:
            break
        ctl.hold(1)
    pts = env.bolt_points(name)
    if not env._occupies(name, seat) or math.degrees(math.acos(min(1.0, float(pts['axis'][2])))) > 12:
        raise ExpertFailure('bolt not standing in its hole')
    face = seat.top_z + (sc.part(on).thickness if on else 0.0)
    rest = face if on else seat.top_z - env.head_sink(part, seat)
    _0e = float(pts['under_head'][2]) + part.head_height
    _we, _pe = sc.pose(name)
    y = np.array([_pe[0, 1], _pe[1, 1], 0.0])
    if np.linalg.norm(y) < 0.001:
        y = np.array([1.0, 0, 0])
    yaw = yaw_near(math.atan2(y[1], y[0]), cur_yaw(ctl), math.pi / 3)
    _te = topdown_R(yaw)
    g = g_for_gap(part.across_flats)
    _7e = max(_0e - part.head_height + 0.0005, face + 0.0015)
    if _0e - _7e < 0.0035:
        raise ExpertFailure('head too low to grip')
    c = pts['head']
    _4e = np.array([c[0], c[1], _7e + tip_depth(g)])
    ctl.phase(f'reseat {name}')
    grasp(ctl, sc, name, _4e, _te, part.across_flats, pre_open=0.02)
    _2e, _re = ctl.cmd_pose()
    ctl.line(_2e + np.array([0, 0, 0.003]), _re, vmax=P.v_contact)
    ctl.settle(tol=0.002, max_n=8)
    _1e, _qe = in_hand(ctl, sc, name)
    _xe, _ve = ctl.tcp()
    _ye = _ve @ _qe[:, 0]
    _ze = math.acos(min(1.0, float(_ye[2])))
    _ue = _re
    if _ze > math.radians(0.3):
        axis = np.cross(_ye, np.array([0, 0, 1.0]))
        _ue = axis_angle_R(axis / np.linalg.norm(axis), _ze) @ _re
    _se = _ue @ _qe
    _6e = np.array([seat.xy[0], seat.xy[1], rest + 0.001])
    _3e = _6e - _se @ np.array([part.under_head_x, 0, 0])
    _5e = _3e - _ue @ _1e
    ctl.line(_5e + np.array([0, 0, 0.002]), _ue, vmax=P.v_contact)
    ctl.servo(ctl.q, tol=0.001, max_n=15)
    ctl.line(_5e, _ue, vmax=0.03)
    ctl.settle(tol=0.001, max_n=6)
    ctl.phase(f'release {name}')
    release(ctl, 0.6)
    retreat(ctl, 0.05)

def insert_bolt(ctl: Ctl, sc: Scene, name: str, seat_id: str, on: str='') -> None:
    seat = sc.seat(seat_id)
    part = sc.part(name)
    if not holding(ctl, name):
        raise ExpertFailure(f'{name} not in hand before insertion')
    _of, _9e = in_hand(ctl, sc, name)
    ctl.kin.held = (name, _of, _9e)
    ctl.kin.held_ok = {sc.env.part_body[on]} if on else set()
    cands, pres = ([], [])
    for k in range(24):
        _cf = Rz(k * math.pi / 12) @ _HEAD_UP
        _df = _cf @ _9e.T
        _nf = sc.part(on).thickness if on else 0.0
        _zf = np.array([seat.xy[0], seat.xy[1], seat.top_z + _nf - bolt_tip_depth(part)])
        _rf = _zf - _cf @ np.array([part.tip_x, 0, 0])
        _sf = _rf - _df @ _of
        cands.append((_sf, _df))
        pres.append(_sf + np.array([0, 0, P.bolt_pre_h]))

    def pre_ok(i, q):
        return feasible(ctl, pres[i], cands[i][1], q) is not None
    i = choose_tool(ctl, cands, pre_ok, by_joint=True)
    if i is None:
        raise ExpertFailure('no feasible bolt insertion pose')
    _sf, _df = cands[i]
    pre = pres[i]
    ctl.phase(f'transit {name}')
    _qf, _bf = ctl.cmd_pose()
    high = pre + np.array([0, 0, P.bolt_high_h])
    ctl.line(np.array([_qf[0], _qf[1], max(_qf[2], P.z_safe)]), _bf, vmax=P.v_free)
    if os.environ.get('SK_BLEND', '0') != '1':
        ctl.settle(tol=P.corner_tol, max_n=6)
    _lf = sc.env.mass(name) > 0.02
    _xf = float(os.environ.get('RC_ROTSTEP', '0.02')) if _lf else 0.049
    if not ctl.goto(high, _df, check_parts=False, ignore=('pad',), step=_xf):
        if not ctl.goto(high, _df, check_parts=False, ignore=('pad',), n_check=20, step=_xf):
            top = np.array([high[0], high[1], max(high[2], P.z_safe)])
            if not ctl.goto(top, _df, check_parts=False, ignore=('pad',), n_check=20, step=_xf):
                raise ExpertFailure('no collision-free path to the insertion pose')
            ctl.line(high, _df, vmax=P.v_free)
    _vf = ctl.q
    ctl.servo(_vf, tol=P.servo_tol_high, max_n=P.servo_max_high)
    for _ in range(int(os.environ.get('RC_STRAIGHTEN', '2')) if _lf or P.straighten_all else 0):
        _of, _9e = in_hand(ctl, sc, name)
        _if, _gf = ctl.tcp()
        _jf = _gf @ _9e[:, 0]
        _kf = math.acos(min(1.0, float(_jf[2])))
        if _kf < math.radians(1.5):
            break
        axis = np.cross(_jf, np.array([0, 0, 1.0]))
        ctl.joint_move(_vf)
        _hf, _ff = ctl.kin.fk(_vf)
        _ef = axis_angle_R(axis / np.linalg.norm(axis), _kf) @ _ff
        _cf = _ef @ _9e
        _zf = np.array([seat.xy[0], seat.xy[1], seat.top_z + _nf - bolt_tip_depth(part)])
        _rf = _zf - _cf @ np.array([part.tip_x, 0, 0])
        _tf = _rf - _ef @ _of
        _uf = _tf + np.array([0, 0, P.bolt_pre_h])
        _mf = _uf + np.array([0, 0, P.bolt_high_h])
        if feasible(ctl, _mf, _ef, _vf) is None or feasible(ctl, _uf, _ef, _vf) is None:
            break
        pre, high, _df, _sf = (_uf, _mf, _ef, _tf)
        ctl.phase(f'straighten {name}')
        ctl.line(high, _df, vmax=P.v_near, wmax=0.6)
        _vf = ctl.q
        ctl.servo(_vf, tol=P.servo_tol_high, max_n=P.servo_max_high)
    off = ctl.env.target - _vf
    qs = ctl.plan_line(pre, _df, q0=_vf)
    ctl.follow([q + off for q in qs], vmax=P.v_near)
    _wf = qs[-1]
    ctl.servo(_wf, tol=P.servo_tol_pre, max_n=P.servo_max_pre)
    if not holding(ctl, name):
        raise ExpertFailure(f'{name} dropped in transit')
    _pf, _af = in_hand(ctl, sc, name)
    _cf = _df @ _af
    _yf = ctl.tcp()[0] + ctl.tcp()[1] @ (_pf + _af @ np.array([part.tip_x, 0, 0]))
    err = np.array([seat.xy[0] - _yf[0], seat.xy[1] - _yf[1], 0.0])
    if np.linalg.norm(err) > 0.012:
        err *= 0.012 / np.linalg.norm(err)
    ctl.phase(f'insert {name}')
    qs = ctl.plan_line(_sf + err, _df, q0=_wf)
    off = ctl.env.target - _wf
    ctl.follow([q + off for q in qs], vmax=P.v_contact)
    ctl.servo(qs[-1], tol=P.servo_tol_pre, max_n=P.servo_max_ins)
    ctl.kin.held = None
    ctl.phase(f'release {name}')
    release(ctl, 0.5)
    ctl.hold(2)
    p, _8e = ctl.cmd_pose()
    try:
        ctl.line(p - _8e[:, 2] * 0.04 + np.array([0, 0, 0.02]), _8e, vmax=P.v_near)
    except ExpertFailure:
        pass
    safe_retreat(ctl, 0.25)
    if P.reseat:
        try:
            _w(ctl, sc, name, seat_id, on)
        except ExpertFailure as exc:
            ctl.phase(f'reseat skipped: {exc}')
            safe_retreat(ctl, 0.25)

def _o(ctl: Ctl) -> None:
    env = ctl.env
    sc = Scene(env)
    goals = {g.part: g.seat for g in env.task.goals}
    bolt = next((n for n in goals if sc.part(n).shape == 'bolt'))
    nut = next((n for n in goals if sc.part(n).shape == 'nut'))
    goal_of = {g.part: g for g in env.task.goals}

    def met(n):
        return env._goal_ok(goal_of[n])
    if P.nut_first:
        _m(ctl, sc, nut, goals[nut], met)
    for _2f in range(3):
        if met(bolt):
            break
        try:
            _1f, _0f = sc.pose(bolt)
            if abs(_0f[2, 0]) > math.sin(math.radians(45)):
                lay_down_leaning_bolt(ctl, sc, bolt)
            pick_bolt_tilted(ctl, sc, bolt)
            insert_bolt(ctl, sc, bolt, goals[bolt])
            break
        except ExpertFailure as exc:
            ctl.phase(f'retry bolt after: {exc}')
            ctl.hold(2, grip=1.0)
            safe_retreat(ctl)
    if not P.nut_first:
        _m(ctl, sc, nut, goals[nut], met)
    ctl.hold(10)

def _m(ctl: Ctl, sc: Scene, nut: str, seat_id: str, met) -> None:
    for _3f in range(3):
        if met(nut):
            break
        try:
            if is_on_edge(sc, nut):
                topple_nut(ctl, sc, nut)
            pick_nut(ctl, sc, nut)
            place_nut(ctl, sc, nut, seat_id)
            break
        except ExpertFailure as exc:
            ctl.phase(f'retry nut after: {exc}')
            ctl.hold(2, grip=1.0)
            safe_retreat(ctl)
_h = np.array([[0, 0, 1.0], [0, 1.0, 0], [-1.0, 0, 0]])

def _x(ctl: Ctl, sc: Scene, name: str) -> None:
    part = sc.part(name)
    _ag, _4f = sc.pose(name)
    if abs(_4f[2, 0]) > math.sin(math.radians(45)):
        pick_bolt(ctl, sc, name)
        tray_place(ctl, sc, name)
        retreat(ctl)
        return
    try:
        pick_bolt_tilted(ctl, sc, name, toward_head=True, flip=1)
    except ExpertFailure:
        pick_bolt_tilted(ctl, sc, name, toward_head=True)
    tray = sc.seat('tray')
    _cg, _5f = in_hand(ctl, sc, name)
    ctl.kin.held = (name, _cg, _5f)
    _gg = tray.floor_z + 0.5 * (part.length + part.head_height) + 0.006
    _bg = []
    for k in range(24):
        _7f = Rz(k * math.pi / 12) @ _h
        _8f = _7f @ _5f.T
        _eg = np.array([tray.xy[0], tray.xy[1], _gg]) - _8f @ _cg
        _bg.append((_eg, _8f))
    i = choose_tool(ctl, _bg, by_joint=True)
    if i is None:
        ctl.kin.held = None
        raise ExpertFailure('no feasible pose to stand the bolt in the tray')
    _eg, _8f = _bg[i]
    ctl.phase(f'transit {name}')
    _dg, _6f = ctl.cmd_pose()
    ctl.line(np.array([_dg[0], _dg[1], max(_dg[2], P.z_safe)]), _6f, vmax=P.v_free)
    high = _eg + np.array([0, 0, 0.06])
    _fg = float(os.environ.get('SK_STANDSTEP', '0.02'))
    if not ctl.goto(high, _8f, check_parts=False, ignore=('pad',), step=_fg):
        top = np.array([high[0], high[1], max(0.4, high[2])])
        if not ctl.goto(top, _8f, check_parts=False, ignore=('pad',), step=_fg):
            ctl.line(top, _8f, vmax=P.v_free, wmax=0.6)
        ctl.line(high, _8f, vmax=P.v_near)
    ctl.settle(tol=0.003, max_n=12)
    descend_slow(ctl, _eg, _8f)
    ctl.settle(tol=0.002, max_n=10)
    ctl.kin.held = None
    ctl.phase(f'release {name}')
    release(ctl, 0.6)
    p, _9f = ctl.cmd_pose()
    try:
        ctl.line(p - _9f[:, 2] * 0.04 + np.array([0, 0, 0.02]), _9f, vmax=P.v_near)
    except ExpertFailure:
        pass
    safe_retreat(ctl, 0.25)

def _v(ctl, sc, name):
    tilt = math.radians(25)
    part = sc.part(name)
    pos, rot = sc.pose(name)
    axis = rot[:, 0]
    centre = pos + axis * (part.under_head_x + 0.5 * (part.tip_x - part.under_head_x))
    _hg = []
    for yaw in np.arange(12) * math.pi / 6:
        approach = np.array([math.cos(tilt) * math.cos(yaw), math.cos(tilt) * math.sin(yaw), -math.sin(tilt)])
        _ig = np.cross(axis, approach)
        _jg = np.linalg.norm(_ig)
        if _jg < 1e-08:
            continue
        _ig /= _jg
        _mg = np.column_stack((np.cross(_ig, approach), _ig, approach))
        _kg = centre - approach * (tip_depth(g_for_gap(part.diameter)) - 0.01)
        for tool in (_mg, _mg @ np.diag([-1.0, -1.0, 1.0])):
            pre = _kg - approach * P.approach_h
            q0 = feasible(ctl, pre, tool)
            if q0 is None:
                continue
            q = feasible(ctl, _kg, tool, q_seed=q0)
            if q is not None:
                _hg.append((float(np.max(np.abs(q0 - ctl.q))), _kg, tool))
    if not _hg:
        return False
    _, _kg, _lg = min(_hg, key=lambda c: c[0])
    ctl.phase(f'side shank {name}')
    grasp(ctl, sc, name, _kg, _lg, part.diameter, pre_open=0.02)
    lift(ctl, 0.07, v=P.v_near)
    if not holding(ctl, name):
        raise ExpertFailure(f'side grip lost {name}')
    return True

def do_goal(ctl: Ctl, sc: Scene, goal) -> None:
    name = goal.part
    part = sc.part(name)
    seat = sc.seat(goal.seat) if goal.seat else None
    if goal.pose == 'standing' and seat is not None and (seat.kind == 'tray') and (part.shape == 'bolt'):
        _x(ctl, sc, name)
        return
    if goal.pose:
        raise ExpertFailure(f'goal kind not supported: {goal}')
    if seat is None:
        if part.shape != 'washer' or not goal.on:
            raise ExpertFailure(f'goal kind not supported: {goal}')
        pick_washer(ctl, sc, name)
        pts = sc.env.bolt_points(goal.on)
        c = pts['under_head'] + np.array([0, 0, 0.5 * part.thickness + 0.006])
        place_washer(ctl, sc, name, c, guide_top=float(pts['tip'][2]))
        return
    _pg = part.shape == 'nut' and seat.kind == 'tray' and (os.environ.get('RC_NUT_EDGE_DIRECT') == '1') and is_on_edge(sc, name)
    if part.shape == 'nut' and is_on_edge(sc, name) and (not _pg):
        topple_nut(ctl, sc, name)
    if _pg:
        _u(ctl, sc, name)
        tray_place(ctl, _k(sc, name), name)
        retreat(ctl)
    elif seat.kind == 'tray':
        if part.shape == 'bolt':
            pick_bolt(ctl, sc, name)
        elif part.shape == 'washer':
            pick_washer(ctl, sc, name)
        else:
            pick_nut(ctl, sc, name)
        tray_place(ctl, sc, name)
        retreat(ctl)
    elif seat.kind == 'hole_vertical' and part.shape == 'bolt':
        _og, _ng = sc.pose(name)
        side = False
        if abs(_ng[2, 0]) > math.sin(math.radians(45)):
            if getattr(ctl, 'try_side_grasp', False) and part.diameter <= 0.0161:
                side = _v(ctl, sc, name)
            if not side:
                lay_down_leaning_bolt(ctl, sc, name)
        if not side:
            pick_bolt_tilted(ctl, sc, name)
        insert_bolt(ctl, sc, name, goal.seat, on=goal.on)
    elif seat.kind == 'hole_vertical' and part.shape == 'washer':
        pick_washer(ctl, sc, name)
        place_washer(ctl, sc, name, np.array([seat.xy[0], seat.xy[1], seat.top_z + 0.5 * part.thickness + P.washer_drop]))
    elif seat.kind == 'hex_pocket' and part.shape == 'nut':
        pick_nut(ctl, sc, name)
        place_nut(ctl, sc, name, goal.seat)
    else:
        raise ExpertFailure(f'no skill for {part.shape} -> {seat.kind}')

def _n(env, sc: Scene, g) -> tuple:
    seat = env.seats.get(g.seat) if g.seat else None
    kind = seat.kind if seat is not None else 'stack'
    _qg = {'hole_vertical': 0, 'hex_pocket': 1, 'tray': 2, 'stack': 3}[kind]
    return (_qg, bool(g.on), sc.part(g.part).shape != 'washer')

def expert_generic(ctl: Ctl, ordered: bool | None=None, goal_order: list[str] | None=None) -> None:
    env = ctl.env
    sc = Scene(env)
    goals = list(env.task.goals)
    ordered = env.task.ordered if ordered is None else ordered
    if goal_order:
        rank = {n: i for i, n in enumerate(goal_order)}
        goals.sort(key=lambda g: rank.get(g.part, len(rank)))
    elif not ordered:
        goals.sort(key=lambda g: _n(env, sc, g))
    for goal in goals:
        for _rg in range(3):
            if env._goal_ok(goal):
                break
            try:
                do_goal(ctl, sc, goal)
                b = env.part_body[goal.part]
                for _ in range(25):
                    if np.linalg.norm(env.data.cvel[b][3:]) < 0.01:
                        break
                    ctl.hold(1)
                seat = env.seats.get(goal.seat) if goal.seat else None
                if env._goal_ok(goal) or (seat is not None and env._occupies(goal.part, seat)):
                    break
                ctl.phase(f'retry {goal.part} after: goal not met')
                safe_retreat(ctl)
            except ExpertFailure as exc:
                ctl.phase(f'retry {goal.part} after: {exc}')
                ctl.hold(2, grip=1.0)
                safe_retreat(ctl)
    ctl.hold(10)
_j = do_goal
_e = {'bolt_to_tray': _q, 'bolt_and_nut_to_fixture': _o}

def run_expert(ctl: Ctl) -> dict:
    task_id = ctl.env.task.task_id
    _sg = _e.get(task_id, expert_generic)
    err = None
    try:
        _sg(ctl)
        while True:
            ctl.hold(1)
    except EpisodeDone:
        pass
    except ExpertFailure as exc:
        err = str(exc)
    except Exception as exc:
        err = f'{type(exc).__name__}: {exc}'
    _tg = ctl.last
    return {'success': bool(_tg.success) if _tg else False, 'score': float(_tg.score) if _tg else 0.0, 'quality': float(_tg.quality) if _tg else 0.0, 'quality_limit': _tg.quality_limit if _tg else None, 'steps': ctl.env.step_count, 'error': err, 'phases': ctl.log.phases}
if not os.environ.get('RC_NO_SKILLS'):
    try:
        import skills as _skills
        _skills.install()
    except ImportError:
        print('[experts] WARNING: skills.py not found next to experts.py; running the pre-merge expert', file=sys.stderr, flush=True)
