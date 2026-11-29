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
        pos, _mg = self.pose(name)
        b = self.env.part_body[name]
        return pos + _mg @ self.env.model.body_ipos[b]

    def seat(self, seat_id):
        return self.env.seats[seat_id]

    def lowest_z(self, name) -> float:
        pos, _ng = self.pose(name)
        part = self.part(name)
        if part.shape == 'bolt':
            a = _ng[:, 0]
            pts = [pos + a * part.tip_x, pos + a * (0.5 * (part.length + part.head_height))]
            r = 0.5 * part.across_flats / math.cos(math.pi / 6)
            _pg = math.sqrt(max(0.0, 1 - a[2] ** 2))
            return min((p[2] for p in pts)) - r * _pg
        _og = _ng[:, 2]
        rad = part.across_flats / math.sqrt(3.0) if part.shape == 'nut' else 0.5 * part.outer_diameter
        _pg = math.sqrt(max(0.0, 1 - _og[2] ** 2))
        return pos[2] - 0.5 * part.thickness * abs(_og[2]) - rad * _pg

def yaw_near(yaw: float, ref: float, period: float=math.pi) -> float:
    k = round((ref - yaw) / period)
    return yaw + k * period

def cur_yaw(ctl: Ctl) -> float:
    _x, _w = ctl.cmd_pose()
    y = _w[:, 1]
    return math.atan2(y[1], y[0])

def _k(sc: Scene, p0: np.ndarray, p1: np.ndarray, margin: float=0.08) -> bool:
    fp = sc.env.fixture_pose
    return any((fp.distance(p0[:2] + t * (p1[:2] - p0[:2])) < margin for t in np.linspace(0, 1, 9)))

def approach_from_above(ctl: Ctl, sc: Scene, p_target: np.ndarray, R: np.ndarray, grip: float) -> None:
    _z, _y = ctl.cmd_pose()
    _0 = BLOCK_TOP + P.pad_clear + tip_depth(grip)
    high = p_target.copy()
    if _k(sc, _z, p_target):
        high[2] = max(p_target[2] + 0.03, _0)
    else:
        high[2] = p_target[2] + 0.03
    if _z[2] < high[2] - 0.01 and _k(sc, _z, _z):
        ctl.line(np.array([_z[0], _z[1], high[2]]), _y, vmax=P.v_free, grip=grip)
    if not ctl.goto(high, R, grip=grip):
        safe_retreat(ctl, max(0.3, high[2]))
        if not ctl.goto(high, R, grip=grip):
            ctl.line(high, R, vmax=P.v_free, grip=grip)
    if _k(sc, high, high, 0.03):
        ctl.settle(tol=P.corner_tol, max_n=8)
    ctl.line(p_target, R, vmax=P.v_free, grip=grip)

def descend_slow(ctl: Ctl, p_goal: np.ndarray, R: np.ndarray, grip: float | None=None) -> None:
    _2, _1 = ctl.cmd_pose()
    d = p_goal - _2
    L = float(np.linalg.norm(d))
    if L > P.slow_zone:
        ctl.line(p_goal - d / L * P.slow_zone, R, vmax=P.v_near, grip=grip)
    ctl.line(p_goal, R, vmax=P.v_contact, grip=grip)

def grasp(ctl: Ctl, sc: Scene, name: str, p_grasp: np.ndarray, R_grasp: np.ndarray, width: float, pre_open: float=0.025) -> None:
    _4 = min(1.0, g_for_gap(width + pre_open))
    approach = R_grasp[:, 2]
    _5 = p_grasp - approach * P.approach_h
    ctl.phase(f'approach {name}')
    approach_from_above(ctl, sc, _5, R_grasp, _4)
    ctl.phase(f'descend {name}')
    descend_slow(ctl, p_grasp, R_grasp, _4)
    ctl.settle(tol=0.003, max_n=6)
    ctl.phase(f'close {name}')
    ctl.hold(P.close_steps, grip=0.0)
    _3 = ctl.env._obs().gripper if False else gripper_meas(ctl)
    if _3 < 0.08:
        raise ExpertFailure(f'empty grasp on {name} (gripper {_3:.3f})')

def gripper_meas(ctl: Ctl) -> float:
    env = ctl.env
    d = env.data
    return float(np.clip((d.qpos[env.grip_qadr] - env.grip_closed_q) / (env.grip_open_q - env.grip_closed_q), 0, 1))

def in_hand(ctl: Ctl, sc: Scene, name: str) -> tuple[np.ndarray, np.ndarray]:
    _8, _7 = ctl.tcp()
    pos, _6 = sc.pose(name)
    return (_7.T @ (pos - _8), _7.T @ _6)

def holding(ctl: Ctl, name: str) -> bool:
    return name in ctl.env._contact_parts() and gripper_meas(ctl) > 0.08

def lift(ctl: Ctl, dz: float, v: float | None=None) -> None:
    p, _9 = ctl.cmd_pose()
    ctl.line(p + np.array([0, 0, dz]), _9, vmax=v or P.v_near)

def _q(p_part_target: np.ndarray, R_part_target: np.ndarray, local: tuple[np.ndarray, np.ndarray]):
    _cb, _ab = local
    _bb = R_part_target @ _ab.T
    _db = p_part_target - _bb @ _cb
    return (_db, _bb)

def transit_to(ctl: Ctl, p_goal: np.ndarray, R_goal: np.ndarray, z_travel: float, grip=None) -> None:
    p, _eb = ctl.cmd_pose()
    if p[2] < z_travel - 0.001:
        ctl.line(np.array([p[0], p[1], z_travel]), _eb, vmax=P.v_free, grip=grip)
        if os.environ.get('SK_BLEND', '0') != '1':
            ctl.settle(tol=P.corner_tol, max_n=6)
    ctl.line(np.array([p_goal[0], p_goal[1], max(z_travel, p_goal[2])]), R_goal, vmax=P.v_free, grip=grip)
    if p_goal[2] < z_travel - 0.001:
        if os.environ.get('SK_BLEND', '0') != '1':
            ctl.settle(tol=P.corner_tol, max_n=6)
        descend_slow(ctl, p_goal, R_goal, grip)

def safe_retreat(ctl: Ctl, z: float=0.3) -> None:
    ctl.kin.held = None
    p, _fb = ctl.cmd_pose()
    try:
        ctl.line(np.array([p[0], p[1], max(z, p[2])]), _fb, vmax=P.v_free)
    except ExpertFailure:
        q, err = ctl.kin.ik(np.array([p[0], p[1], max(z, p[2])]), topdown_R(cur_yaw(ctl)), ctl.q, iters=200)
        ctl.joint_move(q)

def release(ctl: Ctl, width_open: float=0.6) -> None:
    ctl.hold(P.open_steps, grip=width_open)

def retreat(ctl: Ctl, dz: float=0.06) -> None:
    p, _gb = ctl.cmd_pose()
    ctl.line(p + np.array([0, 0, dz]), _gb, vmax=P.v_free)

def bolt_grasp_pose(ctl: Ctl, sc: Scene, name: str, yaw_ref: float):
    pos, _hb = sc.pose(name)
    part = sc.part(name)
    a = _hb[:, 0]
    _kb = math.acos(min(1.0, abs(a[2])))
    _jb = float(sc.env.model.body_ipos[sc.env.part_body[name]][0])
    if _kb > math.radians(55):
        _nb = float(np.clip(_jb, part.tip_x + 0.0145, part.under_head_x - 0.0145))
        c = pos + a * _nb
        _ib = np.array([a[0], a[1], 0.0])
        _ib /= np.linalg.norm(_ib)
        y = np.cross(np.array([0, 0, 1.0]), _ib)
        yaw = yaw_near(math.atan2(y[1], y[0]), yaw_ref)
        g = g_for_gap(part.diameter)
        _lb = 0.004
        z = _lb + tip_depth(g)
        return (np.array([c[0], c[1], z]), topdown_R(yaw), part.diameter)
    tip = pos + a * part.tip_x
    up = -a if a[2] < 0 else a
    if np.linalg.norm(a[:2]) > 0.05:
        _ib = np.array([a[0], a[1], 0.0]) / np.linalg.norm(a[:2])
        y = np.cross(np.array([0, 0, 1.0]), _ib)
        yaw = yaw_near(math.atan2(y[1], y[0]), yaw_ref)
    else:
        yaw = yaw_ref
    top = max(tip, pos + a * part.under_head_x, key=lambda p: p[2])
    along = 0.03
    c = top - up * along
    g = g_for_gap(part.diameter)
    _mb = max(top[2] - 0.045, 0.008)
    z = _mb + tip_depth(g)
    return (np.array([c[0], c[1], z]), topdown_R(yaw), part.diameter)

def place_washer(ctl: Ctl, sc: Scene, name: str, centre: np.ndarray, guide_top: float | None=None) -> None:
    part = sc.part(name)
    _vb, _pb = in_hand(ctl, sc, name)
    _tb, _qb = ctl.cmd_pose()
    _ub = _qb @ _pb[:, 2]
    _yb = np.array([0, 0, 1.0]) if _ub[2] >= 0 else np.array([0, 0, -1.0])
    axis = np.cross(_ub, _yb)
    _xb = np.linalg.norm(axis)
    _rb = np.eye(3) if _xb < 1e-06 else axis_angle_R(axis / _xb, math.atan2(_xb, float(_ub @ _yb)))
    _sb = _rb @ _qb
    _wb = centre - _sb @ _vb
    low = 0.5 * part.thickness
    _zb = max(BLOCK_TOP + P.clear + low + 0.01, (guide_top or 0) + low + 0.03) + (_wb[2] - centre[2])
    ctl.phase(f'transit {name}')
    p, _ob = ctl.cmd_pose()
    if p[2] < _zb:
        ctl.line(np.array([p[0], p[1], _zb]), _ob, vmax=P.v_free)
        if os.environ.get('SK_BLEND', '0') != '1':
            ctl.settle(tol=P.corner_tol, max_n=6)
    ctl.line(np.array([_wb[0], _wb[1], _zb]), _sb, vmax=P.v_free, wmax=P.w_bolt)
    ctl.settle(tol=0.002, max_n=20)
    _vb, _pb = in_hand(ctl, sc, name)
    _wb = centre - _sb @ _vb
    if guide_top is not None:
        above = np.array([_wb[0], _wb[1], guide_top + low + 0.01 + (_wb[2] - centre[2])])
        ctl.line(above, _sb, vmax=P.v_near)
        ctl.servo(ctl.q, tol=0.001, max_n=20)
        ctl.line(_wb, _sb, vmax=P.v_contact)
    else:
        descend_slow(ctl, _wb, _sb)
    ctl.servo(ctl.q, tol=0.001, max_n=15)
    ctl.phase(f'release {name}')
    release(ctl, 0.75)
    retreat(ctl, 0.05)

def tray_place(ctl: Ctl, sc: Scene, name: str) -> None:
    tray = sc.seat('tray')
    part = sc.part(name)
    local = in_hand(ctl, sc, name)
    _ec, _0b = local
    _cc = tray.yaw + math.pi / 2
    _dc = np.array([math.cos(_cc), math.sin(_cc), 0.0])
    _6b, _1b = ctl.cmd_pose()
    _gc = cur_yaw(ctl)
    if part.shape == 'bolt':
        _7b = _0b[:, 0]
        _8b = abs(_7b[2]) > 0.7
    else:
        _8b = True
    best = None
    for k in range(8):
        yaw = _gc + k * math.pi / 4 - math.pi
        _4b = topdown_R(yaw)
        _2b = _4b @ _0b
        _bc = abs(wrap(yaw - _gc))
        if part.shape == 'bolt' and (not _8b):
            _bc += 3.0 * abs(float(_2b[:, 0] @ _dc)) ** 0 - 3.0 * abs(float(_2b[:, 0] @ _dc))
        if best is None or _bc < best[0]:
            best = (_bc, yaw, _4b, _2b)
    _5b, yaw, _4b, _2b = best
    drop = 0.025 if part.shape == 'washer' else 0.012
    if part.shape == 'bolt' and _8b:
        _9b = _1b @ _0b[:, 0]
        target = np.array([0.0, 0.0, -1.0]) if _9b[2] < 0 else np.array([0.0, 0.0, 1.0])
        axis = np.cross(_9b, target)
        s = np.linalg.norm(axis)
        _3b = np.eye(3) if s < 1e-06 else axis_angle_R(axis / s, math.atan2(s, float(_9b @ target)))
        _4b = _3b @ _1b
        _2b = _4b @ _0b
        drop = 0.008
    _ac = _ec
    if part.shape == 'bolt':
        _ac = _ec
    _fc = np.array([tray.xy[0], tray.xy[1], 0.0]) - _4b @ _ac
    pts = _r(part, _2b)
    low = min((float(q[2]) for q in pts)) + float((_4b @ _ac)[2])
    _fc[2] = tray.floor_z + drop - low
    _hc = BLOCK_TOP + P.clear - low
    ctl.phase(f'transit {name}')
    transit_to(ctl, _fc, _4b, _hc)
    ctl.phase(f'release {name}')
    release(ctl)

def _r(part, R_part) -> list[np.ndarray]:
    out = []
    if part.shape == 'bolt':
        a = R_part[:, 0]
        _jc = R_part[:, 1]
        _kc = R_part[:, 2]
        _lc = 0.5 * part.across_flats / math.cos(math.pi / 6)
        _mc = 0.5 * part.diameter
        for x, r in ((part.tip_x, _mc), (0.5 * (part.length + part.head_height), _lc), (part.under_head_x, _lc)):
            for t in np.linspace(0, 2 * math.pi, 12, endpoint=False):
                out.append(a * x + r * (math.cos(t) * _jc + math.sin(t) * _kc))
    else:
        _ic = R_part[:, 2]
        _jc, _kc = (R_part[:, 0], R_part[:, 1])
        rad = part.across_flats / math.sqrt(3.0) if part.shape == 'nut' else 0.5 * part.outer_diameter
        for h in (-0.5 * part.thickness, 0.5 * part.thickness):
            for t in np.linspace(0, 2 * math.pi, 12, endpoint=False):
                out.append(_ic * h + rad * (math.cos(t) * _jc + math.sin(t) * _kc))
    return out

def pick_bolt(ctl: Ctl, sc: Scene, name: str) -> None:
    p, _nc, w = bolt_grasp_pose(ctl, sc, name, cur_yaw(ctl))
    grasp(ctl, sc, name, p, _nc, w)
    lift(ctl, P.lift_h)
    if not holding(ctl, name):
        raise ExpertFailure(f'{name} dropped on lift')

def pick_washer(ctl: Ctl, sc: Scene, name: str) -> None:
    pos, _oc = sc.pose(name)
    part = sc.part(name)
    yaw = cur_yaw(ctl)
    g = g_for_gap(part.outer_diameter)
    z = 0.0012 + tip_depth(g)
    grasp(ctl, sc, name, np.array([pos[0], pos[1], z]), topdown_R(yaw), part.outer_diameter, pre_open=0.02)
    lift(ctl, P.lift_h)
    if not holding(ctl, name):
        raise ExpertFailure(f'{name} dropped on lift')

def _o(ctl: Ctl) -> None:
    env = ctl.env
    sc = Scene(env)
    name = env.task.goals[0].part
    shape = sc.part(name).shape
    for _pc in range(3):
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
    _sc, R_now = ctl.cmd_pose()
    if not by_joint:
        order = sorted(range(len(candidates)), key=lambda i: rot_angle(candidates[i][1], R_now))
        for i in order:
            _tc, _qc = candidates[i]
            q = feasible(ctl, _tc, _qc)
            if q is None:
                continue
            if check_also is not None and (not check_also(i, q)):
                continue
            return i
        return None
    _uc = []
    for i, (_tc, _qc) in enumerate(candidates):
        q = feasible(ctl, _tc, _qc)
        if q is None:
            continue
        _uc.append((float(np.max(np.abs(q - ctl.q))), i, q))
    for _rc, i, q in sorted(_uc, key=lambda t: t[0]):
        if check_also is None or check_also(i, q):
            return i
    return None

def is_on_edge(sc: Scene, name: str) -> bool:
    _wc, _vc = sc.pose(name)
    return abs(_vc[2, 2]) < 0.6

def topple_nut(ctl: Ctl, sc: Scene, name: str) -> None:
    pos, _xc = sc.pose(name)
    part = sc.part(name)
    n = np.array([_xc[0, 2], _xc[1, 2], 0.0])
    n /= np.linalg.norm(n)
    fp = sc.env.fixture_pose

    def clearance(nn):
        start = pos[:2] - nn[:2] * (0.5 * part.thickness + 0.012)
        _qg = pos[:2] + nn[:2] * (0.5 * part.across_flats + 0.01)
        return min(fp.distance(start) - 0.02, fp.distance(_qg))
    if clearance(-n) > clearance(n):
        n = -n
    yaw = yaw_near(math.atan2(n[1], n[0]), cur_yaw(ctl))
    _yc = topdown_R(yaw)
    _0c = pos[2] + 0.5 * part.across_flats - P.topple_frac * part.across_flats
    start = pos - n * (0.5 * part.thickness + 0.012)
    _zc = _0c + tip_depth(0.0)
    ctl.phase(f'topple {name}')
    approach_from_above(ctl, sc, np.array([start[0], start[1], _zc + 0.03]), _yc, 0.0)
    descend_slow(ctl, np.array([start[0], start[1], _zc]), _yc, 0.0)
    end = pos + n * (0.5 * part.thickness + P.topple_stroke)
    ctl.line(np.array([end[0], end[1], _zc]), _yc, vmax=P.topple_v, grip=0.0)
    lift(ctl, 0.05, v=P.v_free)
    ctl.hold(6, grip=1.0)

def pick_nut(ctl: Ctl, sc: Scene, name: str) -> None:
    pos, _1c = sc.pose(name)
    part = sc.part(name)
    _3c = math.atan2(_1c[1, 0], _1c[0, 0])
    yaw = yaw_near(_3c, cur_yaw(ctl), math.pi / 3)
    g = g_for_gap(part.across_flats)
    top = pos[2] + 0.5 * part.thickness
    _2c = top - 0.011
    p = np.array([pos[0], pos[1], _2c + tip_depth(g)])
    grasp(ctl, sc, name, p, topdown_R(yaw), part.across_flats, pre_open=0.022)
    lift(ctl, 0.05, v=P.v_free)
    if not holding(ctl, name):
        raise ExpertFailure(f'{name} dropped on lift')

def place_nut(ctl: Ctl, sc: Scene, name: str, seat_id: str) -> None:
    seat = sc.seat(seat_id)
    part = sc.part(name)
    _9c, _4c = in_hand(ctl, sc, name)
    _bd = seat.floor_z + 0.5 * part.thickness + 0.002
    _7c = []
    for k in range(6):
        for _8c in (np.eye(3), _FLIP_X):
            _5c = Rz(seat.flat_normal_yaw + k * math.pi / 3) @ _8c
            _6c = _5c @ _4c.T
            _ad = np.array([seat.xy[0], seat.xy[1], _bd]) - _6c @ _9c
            _7c.append((_ad, _6c))
    i = choose_tool(ctl, _7c)
    if i is None:
        raise ExpertFailure('no feasible nut placement')
    _ad, _6c = _7c[i]
    _cd = max(_ad[2] + 0.04, BLOCK_TOP + P.clear + (_ad[2] - _bd) + 0.5 * part.thickness)
    ctl.phase(f'transit {name}')
    transit_to(ctl, _ad, _6c, _cd)
    ctl.settle(tol=0.002, max_n=8)
    ctl.phase(f'release {name}')
    release(ctl, 0.75)
    retreat(ctl, 0.05)

def lay_down_leaning_bolt(ctl: Ctl, sc: Scene, name: str) -> None:
    pos, _dd = sc.pose(name)
    part = sc.part(name)
    p, _jd, w = bolt_grasp_pose(ctl, sc, name, cur_yaw(ctl))
    grasp(ctl, sc, name, p, _jd, w)
    lift(ctl, 0.03, v=P.v_near)
    if not holding(ctl, name):
        raise ExpertFailure(f'{name} dropped while lifting to lay it down')
    _vd, _ed = in_hand(ctl, sc, name)
    _td = sc.pose(name)[0] + sc.pose(name)[1][:, 0] * part.head_local_x
    fix = np.array([sc.env.fixture_pose.x, sc.env.fixture_pose.y])
    others = [sc.pose(n)[0][:2] for n in sc.env.part_body if n != name and (not n.startswith('clutter') or n in sc.env.active_clutter)]
    L = part.length + part.head_height
    away = (_td[:2] - fix) / max(1e-06, np.linalg.norm(_td[:2] - fix))
    side = np.array([-away[1], away[0]])
    best = None
    for r in (0.06, 0.1, 0.14):
        for _ud in (0.0, -0.06, 0.06):
            head = _td[:2] + away * r + side * _ud
            for k in range(12):
                _pd = k * math.pi / 6
                d = np.array([math.cos(_pd), math.sin(_pd), 0.0])
                seg = [head + d[:2] * t for t in np.linspace(0, L + 0.01, 6)]
                clear = min((sc.env.fixture_pose.distance(q) for q in seg))
                _qd = min([min((np.linalg.norm(q - o) for q in seg)) for o in others] or [1.0])
                reach = max((np.linalg.norm(q) for q in seg))
                if clear < 0.05 or _qd < 0.05 or reach > 0.92:
                    continue
                ok = tilted_grasp_feasible(ctl, part, head, d)
                score = min(clear, 0.12) + min(_qd, 0.12) - 0.3 * r + (1.0 if ok else 0.0)
                if best is None or score > best[0]:
                    best = (score, d, head)
    if best is None:
        raise ExpertFailure('no free place to lay the bolt down')
    _md, d, head = best
    ctl.laydown_plan = (head.copy(), d.copy())
    theta = math.radians(float(os.environ.get('SK_LAYTHETA', '50')))
    _nd = -math.cos(theta) * np.array([0, 0, 1.0]) - math.sin(theta) * d
    _gd = None
    _ld, _fd = ctl.cmd_pose()
    _od = _fd @ _ed[:, 0]
    axis = np.cross(_od, _nd)
    _yd = np.linalg.norm(axis)
    _id = np.eye(3) if _yd < 1e-06 else axis_angle_R(axis / _yd, math.atan2(_yd, float(_od @ _nd)))
    _kd = _id @ _fd
    _gd = _kd @ _ed
    _sd = _vd + _ed @ np.array([part.head_local_x, 0, 0])
    _xd = 0.5 * part.across_flats
    _rd = np.array([head[0], head[1], _xd + 0.004])
    _wd = _rd - _kd @ _sd
    ctl.phase(f'laydown {name}')
    if not ctl.goto(_wd + np.array([0, 0, 0.03]), _kd, check_parts=False):
        ctl.line(_wd + np.array([0, 0, 0.03]), _kd, vmax=P.v_near)
    ctl.line(_wd, _kd, vmax=P.v_near)
    ctl.hold(4, grip=1.0)
    lift(ctl, 0.05, v=P.v_free)
    ctl.hold(6)
    _ld, _hd = sc.pose(name)
    if abs(_hd[2, 0]) > 0.3:
        push_over(ctl, sc, name, d)

def push_over(ctl: Ctl, sc: Scene, name: str, d: np.ndarray) -> None:
    pos, _zd = sc.pose(name)
    part = sc.part(name)
    a = _zd[:, 0]
    ends = [pos + a * part.tip_x, pos + a * part.head_local_x]
    top = max(ends, key=lambda p: p[2])
    yaw = yaw_near(math.atan2(d[1], d[0]), cur_yaw(ctl))
    _0d = topdown_R(yaw)
    z = max(top[2] - 0.012, 0.012) - 0.006 + tip_depth(0.0)
    start = top - d * 0.03
    ctl.phase(f'push over {name}')
    if not ctl.goto(np.array([start[0], start[1], z + 0.05]), _0d, grip=0.0):
        ctl.line(np.array([start[0], start[1], z + 0.05]), _0d, vmax=P.v_free, grip=0.0)
    ctl.line(np.array([start[0], start[1], z]), _0d, vmax=P.v_near, grip=0.0)
    end = top + d * 0.05
    ctl.line(np.array([end[0], end[1], z]), _0d, vmax=0.2, grip=0.0)
    lift(ctl, 0.05, v=P.v_free)
    ctl.hold(8, grip=1.0)

def tilted_grasp_feasible(ctl: Ctl, part, head_xy: np.ndarray, d: np.ndarray) -> bool:
    _1d = _d
    h = -d
    _2d = np.array([0, 0, 1.0])
    y = np.cross(_2d, h)
    approach = -math.cos(_1d) * _2d - math.sin(_1d) * h
    x = np.cross(y, approach)
    Rg = np.column_stack([x, y, approach])
    L = part.length + part.head_height
    tip = np.array([head_xy[0], head_xy[1], 0.0]) + d * L
    T = tip + h * bolt_corner(part)
    T[2] = _b + 0.0135 * math.sin(_1d)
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
    pos, _3d = sc.pose(name)
    part = sc.part(name)
    _8d = _3d[:, 0]
    h = np.array([_8d[0], _8d[1], 0.0])
    h /= np.linalg.norm(h)
    _he = np.array([0, 0, 1.0])
    y = np.cross(_he, h)
    _fe = 1.0 if toward_head else -1.0
    approach = -math.cos(phi) * _he + _fe * math.sin(phi) * h
    x = np.cross(y, approach)
    _5d = np.column_stack([x, y, approach])
    tip = pos + _8d * part.tip_x
    T = tip + _8d * corner_s
    T[2] = _b + 0.0135 * math.sin(phi)
    g = g_for_gap(part.diameter)
    _de = T - approach * tip_depth(g)
    _ae = [(_de, _5d), (_de, _5d @ np.diag([-1.0, -1.0, 1.0]))]
    if flip is not None:
        _ae = [_ae[flip]]
    i = choose_tool(ctl, _ae)
    if i is None:
        for _ce in (math.radians(5), -math.radians(5), math.radians(10), -math.radians(10)):
            for _be in (0.0, -0.004, 0.004):
                _ee = phi + _ce
                _9d = -math.cos(_ee) * _he + _fe * math.sin(_ee) * h
                _ge = np.cross(y, _9d)
                _4d = np.column_stack([_ge, y, _9d])
                _7d = tip + _8d * (corner_s + _be)
                _7d[2] = _b + 0.0135 * math.sin(_ee)
                p2 = _7d - _9d * tip_depth(g)
                _ae = [(p2, _4d), (p2, _4d @ np.diag([-1.0, -1.0, 1.0]))]
                if flip is not None:
                    _ae = [_ae[flip]]
                i = choose_tool(ctl, _ae)
                if i is not None:
                    break
            if i is not None:
                break
    if i is None:
        raise ExpertFailure('no feasible tilted bolt grasp')
    _de, _5d = _ae[i]
    grasp(ctl, sc, name, _de, _5d, part.diameter, pre_open=0.02)
    p, _6d = ctl.cmd_pose()
    ctl.line(p + np.array([0, 0, 0.05]), _6d, vmax=P.v_near)
    if not holding(ctl, name):
        raise ExpertFailure(f'{name} dropped on lift')

def _u(ctl: Ctl, sc: Scene, name: str, seat_id: str, on: str='') -> None:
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
    _te = float(pts['under_head'][2]) + part.head_height
    _pe, _ie = sc.pose(name)
    y = np.array([_ie[0, 1], _ie[1, 1], 0.0])
    if np.linalg.norm(y) < 0.001:
        y = np.array([1.0, 0, 0])
    yaw = yaw_near(math.atan2(y[1], y[0]), cur_yaw(ctl), math.pi / 3)
    _me = topdown_R(yaw)
    g = g_for_gap(part.across_flats)
    _0e = max(_te - part.head_height + 0.0005, face + 0.0015)
    if _te - _0e < 0.0035:
        raise ExpertFailure('head too low to grip')
    c = pts['head']
    _xe = np.array([c[0], c[1], _0e + tip_depth(g)])
    ctl.phase(f'reseat {name}')
    grasp(ctl, sc, name, _xe, _me, part.across_flats, pre_open=0.02)
    _ve, _ke = ctl.cmd_pose()
    ctl.line(_ve + np.array([0, 0, 0.003]), _ke, vmax=P.v_contact)
    ctl.settle(tol=0.002, max_n=8)
    _ue, _je = in_hand(ctl, sc, name)
    _qe, _oe = ctl.tcp()
    _re = _oe @ _je[:, 0]
    _se = math.acos(min(1.0, float(_re[2])))
    _ne = _ke
    if _se > math.radians(0.3):
        axis = np.cross(_re, np.array([0, 0, 1.0]))
        _ne = axis_angle_R(axis / np.linalg.norm(axis), _se) @ _ke
    _le = _ne @ _je
    _ze = np.array([seat.xy[0], seat.xy[1], rest + 0.001])
    _we = _ze - _le @ np.array([part.under_head_x, 0, 0])
    _ye = _we - _ne @ _ue
    ctl.line(_ye + np.array([0, 0, 0.002]), _ne, vmax=P.v_contact)
    ctl.servo(ctl.q, tol=0.001, max_n=15)
    ctl.line(_ye, _ne, vmax=0.03)
    ctl.settle(tol=0.001, max_n=6)
    ctl.phase(f'release {name}')
    release(ctl, 0.6)
    retreat(ctl, 0.05)

def insert_bolt(ctl: Ctl, sc: Scene, name: str, seat_id: str, on: str='') -> None:
    seat = sc.seat(seat_id)
    part = sc.part(name)
    if not holding(ctl, name):
        raise ExpertFailure(f'{name} not in hand before insertion')
    _hf, _2e = in_hand(ctl, sc, name)
    ctl.kin.held = (name, _hf, _2e)
    ctl.kin.held_ok = {sc.env.part_body[on]} if on else set()
    cands, pres = ([], [])
    for k in range(24):
        _5e = Rz(k * math.pi / 12) @ _HEAD_UP
        _6e = _5e @ _2e.T
        _gf = sc.part(on).thickness if on else 0.0
        _sf = np.array([seat.xy[0], seat.xy[1], seat.top_z + _gf - bolt_tip_depth(part)])
        _kf = _sf - _5e @ np.array([part.tip_x, 0, 0])
        _lf = _kf - _6e @ _hf
        cands.append((_lf, _6e))
        pres.append(_lf + np.array([0, 0, P.bolt_pre_h]))

    def pre_ok(i, q):
        return feasible(ctl, pres[i], cands[i][1], q) is not None
    i = choose_tool(ctl, cands, pre_ok, by_joint=True)
    if i is None:
        raise ExpertFailure('no feasible bolt insertion pose')
    _lf, _6e = cands[i]
    pre = pres[i]
    ctl.phase(f'transit {name}')
    _jf, _4e = ctl.cmd_pose()
    high = pre + np.array([0, 0, P.bolt_high_h])
    ctl.line(np.array([_jf[0], _jf[1], max(_jf[2], P.z_safe)]), _4e, vmax=P.v_free)
    if os.environ.get('SK_BLEND', '0') != '1':
        ctl.settle(tol=P.corner_tol, max_n=6)
    _ef = sc.env.mass(name) > 0.02
    _qf = float(os.environ.get('RC_ROTSTEP', '0.02')) if _ef else 0.049
    if not ctl.goto(high, _6e, check_parts=False, ignore=('pad',), step=_qf):
        if not ctl.goto(high, _6e, check_parts=False, ignore=('pad',), n_check=20, step=_qf):
            top = np.array([high[0], high[1], max(high[2], P.z_safe)])
            if not ctl.goto(top, _6e, check_parts=False, ignore=('pad',), n_check=20, step=_qf):
                raise ExpertFailure('no collision-free path to the insertion pose')
            ctl.line(high, _6e, vmax=P.v_free)
    _of = ctl.q
    ctl.servo(_of, tol=P.servo_tol_high, max_n=P.servo_max_high)
    for _ in range(int(os.environ.get('RC_STRAIGHTEN', '2')) if _ef or P.straighten_all else 0):
        _hf, _2e = in_hand(ctl, sc, name)
        _bf, _9e = ctl.tcp()
        _cf = _9e @ _2e[:, 0]
        _df = math.acos(min(1.0, float(_cf[2])))
        if _df < math.radians(1.5):
            break
        axis = np.cross(_cf, np.array([0, 0, 1.0]))
        ctl.joint_move(_of)
        _af, _8e = ctl.kin.fk(_of)
        _7e = axis_angle_R(axis / np.linalg.norm(axis), _df) @ _8e
        _5e = _7e @ _2e
        _sf = np.array([seat.xy[0], seat.xy[1], seat.top_z + _gf - bolt_tip_depth(part)])
        _kf = _sf - _5e @ np.array([part.tip_x, 0, 0])
        _mf = _kf - _7e @ _hf
        _nf = _mf + np.array([0, 0, P.bolt_pre_h])
        _ff = _nf + np.array([0, 0, P.bolt_high_h])
        if feasible(ctl, _ff, _7e, _of) is None or feasible(ctl, _nf, _7e, _of) is None:
            break
        pre, high, _6e, _lf = (_nf, _ff, _7e, _mf)
        ctl.phase(f'straighten {name}')
        ctl.line(high, _6e, vmax=P.v_near, wmax=0.6)
        _of = ctl.q
        ctl.servo(_of, tol=P.servo_tol_high, max_n=P.servo_max_high)
    off = ctl.env.target - _of
    qs = ctl.plan_line(pre, _6e, q0=_of)
    ctl.follow([q + off for q in qs], vmax=P.v_near)
    _pf = qs[-1]
    ctl.servo(_pf, tol=P.servo_tol_pre, max_n=P.servo_max_pre)
    if not holding(ctl, name):
        raise ExpertFailure(f'{name} dropped in transit')
    _if, _3e = in_hand(ctl, sc, name)
    _5e = _6e @ _3e
    _rf = ctl.tcp()[0] + ctl.tcp()[1] @ (_if + _3e @ np.array([part.tip_x, 0, 0]))
    err = np.array([seat.xy[0] - _rf[0], seat.xy[1] - _rf[1], 0.0])
    if np.linalg.norm(err) > 0.012:
        err *= 0.012 / np.linalg.norm(err)
    ctl.phase(f'insert {name}')
    qs = ctl.plan_line(_lf + err, _6e, q0=_pf)
    off = ctl.env.target - _pf
    ctl.follow([q + off for q in qs], vmax=P.v_contact)
    ctl.servo(qs[-1], tol=P.servo_tol_pre, max_n=P.servo_max_ins)
    ctl.kin.held = None
    ctl.phase(f'release {name}')
    release(ctl, 0.5)
    ctl.hold(2)
    p, _1e = ctl.cmd_pose()
    try:
        ctl.line(p - _1e[:, 2] * 0.04 + np.array([0, 0, 0.02]), _1e, vmax=P.v_near)
    except ExpertFailure:
        pass
    safe_retreat(ctl, 0.25)
    if P.reseat:
        try:
            _u(ctl, sc, name, seat_id, on)
        except ExpertFailure as exc:
            ctl.phase(f'reseat skipped: {exc}')
            safe_retreat(ctl, 0.25)

def _n(ctl: Ctl) -> None:
    env = ctl.env
    sc = Scene(env)
    goals = {g.part: g.seat for g in env.task.goals}
    bolt = next((n for n in goals if sc.part(n).shape == 'bolt'))
    nut = next((n for n in goals if sc.part(n).shape == 'nut'))
    goal_of = {g.part: g for g in env.task.goals}

    def met(n):
        return env._goal_ok(goal_of[n])
    if P.nut_first:
        _l(ctl, sc, nut, goals[nut], met)
    for _vf in range(3):
        if met(bolt):
            break
        try:
            _uf, _tf = sc.pose(bolt)
            if abs(_tf[2, 0]) > math.sin(math.radians(45)):
                lay_down_leaning_bolt(ctl, sc, bolt)
            pick_bolt_tilted(ctl, sc, bolt)
            insert_bolt(ctl, sc, bolt, goals[bolt])
            break
        except ExpertFailure as exc:
            ctl.phase(f'retry bolt after: {exc}')
            ctl.hold(2, grip=1.0)
            safe_retreat(ctl)
    if not P.nut_first:
        _l(ctl, sc, nut, goals[nut], met)
    ctl.hold(10)

def _l(ctl: Ctl, sc: Scene, nut: str, seat_id: str, met) -> None:
    for _wf in range(3):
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

def _v(ctl: Ctl, sc: Scene, name: str) -> None:
    part = sc.part(name)
    _3f, _xf = sc.pose(name)
    if abs(_xf[2, 0]) > math.sin(math.radians(45)):
        pick_bolt(ctl, sc, name)
        tray_place(ctl, sc, name)
        retreat(ctl)
        return
    try:
        pick_bolt_tilted(ctl, sc, name, toward_head=True, flip=1)
    except ExpertFailure:
        pick_bolt_tilted(ctl, sc, name, toward_head=True)
    tray = sc.seat('tray')
    _5f, _yf = in_hand(ctl, sc, name)
    ctl.kin.held = (name, _5f, _yf)
    _9f = tray.floor_z + 0.5 * (part.length + part.head_height) + 0.006
    _4f = []
    for k in range(24):
        _0f = Rz(k * math.pi / 12) @ _h
        _1f = _0f @ _yf.T
        _7f = np.array([tray.xy[0], tray.xy[1], _9f]) - _1f @ _5f
        _4f.append((_7f, _1f))
    i = choose_tool(ctl, _4f, by_joint=True)
    if i is None:
        ctl.kin.held = None
        raise ExpertFailure('no feasible pose to stand the bolt in the tray')
    _7f, _1f = _4f[i]
    ctl.phase(f'transit {name}')
    _6f, _zf = ctl.cmd_pose()
    ctl.line(np.array([_6f[0], _6f[1], max(_6f[2], P.z_safe)]), _zf, vmax=P.v_free)
    high = _7f + np.array([0, 0, 0.06])
    _8f = float(os.environ.get('SK_STANDSTEP', '0.02'))
    if not ctl.goto(high, _1f, check_parts=False, ignore=('pad',), step=_8f):
        top = np.array([high[0], high[1], max(0.4, high[2])])
        if not ctl.goto(top, _1f, check_parts=False, ignore=('pad',), step=_8f):
            ctl.line(top, _1f, vmax=P.v_free, wmax=0.6)
        ctl.line(high, _1f, vmax=P.v_near)
    ctl.settle(tol=0.003, max_n=12)
    descend_slow(ctl, _7f, _1f)
    ctl.settle(tol=0.002, max_n=10)
    ctl.kin.held = None
    ctl.phase(f'release {name}')
    release(ctl, 0.6)
    p, _2f = ctl.cmd_pose()
    try:
        ctl.line(p - _2f[:, 2] * 0.04 + np.array([0, 0, 0.02]), _2f, vmax=P.v_near)
    except ExpertFailure:
        pass
    safe_retreat(ctl, 0.25)

def _t(ctl, sc, name):
    tilt = math.radians(25)
    part = sc.part(name)
    pos, rot = sc.pose(name)
    axis = rot[:, 0]
    centre = pos + axis * (part.under_head_x + 0.5 * (part.tip_x - part.under_head_x))
    _ag = []
    for yaw in np.arange(12) * math.pi / 6:
        approach = np.array([math.cos(tilt) * math.cos(yaw), math.cos(tilt) * math.sin(yaw), -math.sin(tilt)])
        _bg = np.cross(axis, approach)
        _cg = np.linalg.norm(_bg)
        if _cg < 1e-08:
            continue
        _bg /= _cg
        _fg = np.column_stack((np.cross(_bg, approach), _bg, approach))
        _dg = centre - approach * (tip_depth(g_for_gap(part.diameter)) - 0.01)
        for tool in (_fg, _fg @ np.diag([-1.0, -1.0, 1.0])):
            pre = _dg - approach * P.approach_h
            q0 = feasible(ctl, pre, tool)
            if q0 is None:
                continue
            q = feasible(ctl, _dg, tool, q_seed=q0)
            if q is not None:
                _ag.append((float(np.max(np.abs(q0 - ctl.q))), _dg, tool))
    if not _ag:
        return False
    _, _dg, _eg = min(_ag, key=lambda c: c[0])
    ctl.phase(f'side shank {name}')
    grasp(ctl, sc, name, _dg, _eg, part.diameter, pre_open=0.02)
    lift(ctl, 0.07, v=P.v_near)
    if not holding(ctl, name):
        raise ExpertFailure(f'side grip lost {name}')
    return True

def do_goal(ctl: Ctl, sc: Scene, goal) -> None:
    name = goal.part
    part = sc.part(name)
    seat = sc.seat(goal.seat) if goal.seat else None
    if goal.pose == 'standing' and seat is not None and (seat.kind == 'tray') and (part.shape == 'bolt'):
        _v(ctl, sc, name)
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
    if part.shape == 'nut' and is_on_edge(sc, name):
        topple_nut(ctl, sc, name)
    if seat.kind == 'tray':
        if part.shape == 'bolt':
            pick_bolt(ctl, sc, name)
        elif part.shape == 'washer':
            pick_washer(ctl, sc, name)
        else:
            pick_nut(ctl, sc, name)
        tray_place(ctl, sc, name)
        retreat(ctl)
    elif seat.kind == 'hole_vertical' and part.shape == 'bolt':
        _hg, _gg = sc.pose(name)
        side = False
        if abs(_gg[2, 0]) > math.sin(math.radians(45)):
            if getattr(ctl, 'try_side_grasp', False) and part.diameter <= 0.0161:
                side = _t(ctl, sc, name)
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

def _m(env, sc: Scene, g) -> tuple:
    seat = env.seats.get(g.seat) if g.seat else None
    kind = seat.kind if seat is not None else 'stack'
    _ig = {'hole_vertical': 0, 'hex_pocket': 1, 'tray': 2, 'stack': 3}[kind]
    return (_ig, bool(g.on), sc.part(g.part).shape != 'washer')

def expert_generic(ctl: Ctl, ordered: bool | None=None, goal_order: list[str] | None=None) -> None:
    env = ctl.env
    sc = Scene(env)
    goals = list(env.task.goals)
    ordered = env.task.ordered if ordered is None else ordered
    if goal_order:
        rank = {n: i for i, n in enumerate(goal_order)}
        goals.sort(key=lambda g: rank.get(g.part, len(rank)))
    elif not ordered:
        goals.sort(key=lambda g: _m(env, sc, g))
    for goal in goals:
        for _jg in range(3):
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
_e = {'bolt_to_tray': _o, 'bolt_and_nut_to_fixture': _n}

def run_expert(ctl: Ctl) -> dict:
    task_id = ctl.env.task.task_id
    _kg = _e.get(task_id, expert_generic)
    err = None
    try:
        _kg(ctl)
        while True:
            ctl.hold(1)
    except EpisodeDone:
        pass
    except ExpertFailure as exc:
        err = str(exc)
    except Exception as exc:
        err = f'{type(exc).__name__}: {exc}'
    _lg = ctl.last
    return {'success': bool(_lg.success) if _lg else False, 'score': float(_lg.score) if _lg else 0.0, 'quality': float(_lg.quality) if _lg else 0.0, 'quality_limit': _lg.quality_limit if _lg else None, 'steps': ctl.env.step_count, 'error': err, 'phases': ctl.log.phases}
if not os.environ.get('RC_NO_SKILLS'):
    try:
        import skills as _skills
        _skills.install()
    except ImportError:
        print('[experts] WARNING: skills.py not found next to experts.py; running the pre-merge expert', file=sys.stderr, flush=True)
