from __future__ import annotations
import math
import os
import sys
import numpy as np
from expert_lib import Ctl, EpisodeDone, ExpertFailure, axis_angle_R, rot_angle, topdown_R, wrap
TABLE_Z = 0.0
BLOCK_TOP = 0.115
_g = np.array([0.0, 0.2, 0.4, 0.6, 1.0])
_h = np.array([0.0, 0.0106, 0.0421, 0.0725, 0.1272])
_n = np.array([0.1381, 0.1379, 0.1357, 0.131, 0.1144])

def g_for_gap(w: float) -> float:
    return float(np.interp(w, _h, _g))

def tip_depth(g: float) -> float:
    return float(np.interp(g, _g, _n))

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
        pos, _2j = self.pose(name)
        b = self.env.part_body[name]
        return pos + _2j @ self.env.model.body_ipos[b]

    def seat(self, seat_id):
        return self.env.seats[seat_id]

    def lowest_z(self, name) -> float:
        pos, _3j = self.pose(name)
        part = self.part(name)
        if part.shape == 'bolt':
            a = _3j[:, 0]
            pts = [pos + a * part.tip_x, pos + a * (0.5 * (part.length + part.head_height))]
            r = 0.5 * part.across_flats / math.cos(math.pi / 6)
            _5j = math.sqrt(max(0.0, 1 - a[2] ** 2))
            return min((p[2] for p in pts)) - r * _5j
        _4j = _3j[:, 2]
        rad = part.across_flats / math.sqrt(3.0) if part.shape == 'nut' else 0.5 * part.outer_diameter
        _5j = math.sqrt(max(0.0, 1 - _4j[2] ** 2))
        return pos[2] - 0.5 * part.thickness * abs(_4j[2]) - rad * _5j

def yaw_near(yaw: float, ref: float, period: float=math.pi) -> float:
    k = round((ref - yaw) / period)
    return yaw + k * period

def cur_yaw(ctl: Ctl) -> float:
    _ub, _tb = ctl.cmd_pose()
    y = _tb[:, 1]
    return math.atan2(y[1], y[0])

def _z(sc: Scene, p0: np.ndarray, p1: np.ndarray, margin: float=0.08) -> bool:
    fp = sc.env.fixture_pose
    return any((fp.distance(p0[:2] + t * (p1[:2] - p0[:2])) < margin for t in np.linspace(0, 1, 9)))

def _ps(ctl: Ctl, key: str, default):
    ps = getattr(ctl, '_ps', None)
    return default if ps is None else ps.get(key, default)

def approach_from_above(ctl: Ctl, sc: Scene, p_target: np.ndarray, R: np.ndarray, grip: float) -> None:
    _yb, _vb = ctl.cmd_pose()
    _zb = BLOCK_TOP + P.pad_clear + tip_depth(grip)
    _wb = _ps(ctl, 'approach_above_dz', 0.03)
    high = p_target.copy()
    if _z(sc, _yb, p_target):
        high[2] = max(p_target[2] + _wb, _zb)
    else:
        high[2] = p_target[2] + _wb
    if _yb[2] < high[2] - 0.01 and _z(sc, _yb, _yb):
        ctl.line(np.array([_yb[0], _yb[1], high[2]]), _vb, vmax=P.v_free, grip=grip)
    if not ctl.goto(high, R, grip=grip):
        safe_retreat(ctl, max(0.3, high[2]))
        if not ctl.goto(high, R, grip=grip):
            ctl.line(high, R, vmax=P.v_free, grip=grip)
    _xb = int(_ps(ctl, 'corner_max_n', 8))
    if _xb > 0 and _z(sc, high, high, 0.03):
        ctl.settle(tol=P.corner_tol, max_n=_xb)
    ctl.line(p_target, R, vmax=P.v_free, grip=grip)

def descend_slow(ctl: Ctl, p_goal: np.ndarray, R: np.ndarray, grip: float | None=None) -> None:
    _1b, _0b = ctl.cmd_pose()
    d = p_goal - _1b
    L = float(np.linalg.norm(d))
    if L > P.slow_zone:
        ctl.line(p_goal - d / L * P.slow_zone, R, vmax=P.v_near, grip=grip)
    ctl.line(p_goal, R, vmax=P.v_contact, grip=grip)

def grasp(ctl: Ctl, sc: Scene, name: str, p_grasp: np.ndarray, R_grasp: np.ndarray, width: float, pre_open: float=0.025) -> None:
    _3b = min(1.0, g_for_gap(width + pre_open * _ps(ctl, 'pre_open_scale', 1.0)))
    approach = R_grasp[:, 2]
    _4b = p_grasp - approach * P.approach_h
    ctl.phase(f'approach {name}')
    approach_from_above(ctl, sc, _4b, R_grasp, _3b)
    ctl.phase(f'descend {name}')
    descend_slow(ctl, p_grasp, R_grasp, _3b)
    gs = int(_ps(ctl, 'grasp_settle', 6))
    if gs > 0:
        ctl.settle(tol=0.003, max_n=gs)
    ctl.phase(f'close {name}')
    ctl.hold(_real_hold('RCP_REALCLOSE', P.close_steps), grip=0.0)
    _2b = ctl.env._obs().gripper if False else gripper_meas(ctl)
    if _2b < 0.08:
        raise ExpertFailure(f'empty grasp on {name} (gripper {_2b:.3f})')

def gripper_meas(ctl: Ctl) -> float:
    env = ctl.env
    d = env.data
    return float(np.clip((d.qpos[env.grip_qadr] - env.grip_closed_q) / (env.grip_open_q - env.grip_closed_q), 0, 1))

def in_hand(ctl: Ctl, sc: Scene, name: str) -> tuple[np.ndarray, np.ndarray]:
    _7b, _6b = ctl.tcp()
    pos, _5b = sc.pose(name)
    return (_6b.T @ (pos - _7b), _6b.T @ _5b)

def holding(ctl: Ctl, name: str) -> bool:
    return name in ctl.env._contact_parts() and gripper_meas(ctl) > 0.08

def lift(ctl: Ctl, dz: float, v: float | None=None) -> None:
    p, _8b = ctl.cmd_pose()
    ctl.line(p + np.array([0, 0, dz]), _8b, vmax=v or P.v_near)

def _kb(p_part_target: np.ndarray, R_part_target: np.ndarray, local: tuple[np.ndarray, np.ndarray]):
    _bc, _9b = local
    _ac = R_part_target @ _9b.T
    _cc = p_part_target - _ac @ _bc
    return (_cc, _ac)

def transit_to(ctl: Ctl, p_goal: np.ndarray, R_goal: np.ndarray, z_travel: float, grip=None) -> None:
    p, _dc = ctl.cmd_pose()
    _ec = int(_ps(ctl, 'corner_max_n', 6))
    if p[2] < z_travel - 0.001:
        ctl.line(np.array([p[0], p[1], z_travel]), _dc, vmax=P.v_free, grip=grip)
        if os.environ.get('SK_BLEND', '0') != '1' and _ec > 0:
            ctl.settle(tol=P.corner_tol, max_n=_ec)
    ctl.line(np.array([p_goal[0], p_goal[1], max(z_travel, p_goal[2])]), R_goal, vmax=P.v_free, grip=grip)
    if p_goal[2] < z_travel - 0.001:
        if os.environ.get('SK_BLEND', '0') != '1' and _ec > 0:
            ctl.settle(tol=P.corner_tol, max_n=_ec)
        descend_slow(ctl, p_goal, R_goal, grip)

def safe_retreat(ctl: Ctl, z: float=0.3) -> None:
    ctl.kin.held = None
    p, _fc = ctl.cmd_pose()
    try:
        ctl.line(np.array([p[0], p[1], max(z, p[2])]), _fc, vmax=P.v_free)
    except ExpertFailure:
        q, err = ctl.kin.ik(np.array([p[0], p[1], max(z, p[2])]), topdown_R(cur_yaw(ctl)), ctl.q, iters=200)
        ctl.joint_move(q)

def _real_extra(key: str) -> float:
    try:
        return max(0.0, float(os.environ.get(key, '0') or 0))
    except ValueError:
        return 0.0

def _real_hold(key: str, base: int) -> int:
    try:
        return max(int(base), int(os.environ.get(key, '0') or 0))
    except ValueError:
        return int(base)

def release(ctl: Ctl, width_open: float=0.6) -> None:
    ctl.hold(_real_hold('RCP_REALOPEN', P.open_steps), grip=width_open)

def retreat(ctl: Ctl, dz: float=0.06) -> None:
    p, _gc = ctl.cmd_pose()
    dz = _ps(ctl, 'retreat_dz', dz)
    ctl.line(p + np.array([0, 0, dz]), _gc, vmax=P.v_free)

def bolt_grasp_pose(ctl: Ctl, sc: Scene, name: str, yaw_ref: float):
    pos, _hc = sc.pose(name)
    part = sc.part(name)
    a = _hc[:, 0]
    _kc = math.acos(min(1.0, abs(a[2])))
    _jc = float(sc.env.model.body_ipos[sc.env.part_body[name]][0])
    if _kc > math.radians(55):
        _nc = float(np.clip(_jc, part.tip_x + 0.0145, part.under_head_x - 0.0145))
        if os.environ.get('RC_THREADGRASP', '0') == '1':
            _nc = float(np.clip(part.tip_x + 0.0145, part.tip_x + 0.0145, part.under_head_x - 0.0145))
        c = pos + a * _nc
        _ic = np.array([a[0], a[1], 0.0])
        _ic /= np.linalg.norm(_ic)
        y = np.cross(np.array([0, 0, 1.0]), _ic)
        yaw = yaw_near(math.atan2(y[1], y[0]), yaw_ref)
        g = g_for_gap(part.diameter)
        _lc = 0.004
        z = _lc + tip_depth(g)
        return (np.array([c[0], c[1], z]), topdown_R(yaw), part.diameter)
    tip = pos + a * part.tip_x
    up = -a if a[2] < 0 else a
    if np.linalg.norm(a[:2]) > 0.05:
        _ic = np.array([a[0], a[1], 0.0]) / np.linalg.norm(a[:2])
        y = np.cross(np.array([0, 0, 1.0]), _ic)
        yaw = yaw_near(math.atan2(y[1], y[0]), yaw_ref)
    else:
        yaw = yaw_ref
    top = max(tip, pos + a * part.under_head_x, key=lambda p: p[2])
    along = 0.03
    c = top - up * along
    g = g_for_gap(part.diameter)
    _mc = max(top[2] - 0.045, 0.008)
    z = _mc + tip_depth(g)
    return (np.array([c[0], c[1], z]), topdown_R(yaw), part.diameter)

def place_washer(ctl: Ctl, sc: Scene, name: str, centre: np.ndarray, guide_top: float | None=None) -> None:
    part = sc.part(name)
    _vc, _pc = in_hand(ctl, sc, name)
    _tc, _qc = ctl.cmd_pose()
    _uc = _qc @ _pc[:, 2]
    _yc = np.array([0, 0, 1.0]) if _uc[2] >= 0 else np.array([0, 0, -1.0])
    axis = np.cross(_uc, _yc)
    _xc = np.linalg.norm(axis)
    _rc = np.eye(3) if _xc < 1e-06 else axis_angle_R(axis / _xc, math.atan2(_xc, float(_uc @ _yc)))
    _sc = _rc @ _qc
    _wc = centre - _sc @ _vc
    low = 0.5 * part.thickness
    _zc = max(BLOCK_TOP + P.clear + low + 0.01, (guide_top or 0) + low + 0.03) + (_wc[2] - centre[2])
    ctl.phase(f'transit {name}')
    p, _oc = ctl.cmd_pose()
    if p[2] < _zc:
        ctl.line(np.array([p[0], p[1], _zc]), _oc, vmax=P.v_free)
        if os.environ.get('SK_BLEND', '0') != '1':
            ctl.settle(tol=P.corner_tol, max_n=6)
    ctl.line(np.array([_wc[0], _wc[1], _zc]), _sc, vmax=P.v_free, wmax=P.w_bolt)
    ctl.settle(tol=0.002, max_n=20)
    _vc, _pc = in_hand(ctl, sc, name)
    _wc = centre - _sc @ _vc
    if guide_top is not None:
        above = np.array([_wc[0], _wc[1], guide_top + low + 0.01 + (_wc[2] - centre[2])])
        ctl.line(above, _sc, vmax=P.v_near)
        ctl.servo(ctl.q, tol=0.001, max_n=20)
        ctl.line(_wc, _sc, vmax=P.v_contact)
    else:
        descend_slow(ctl, _wc, _sc)
    ctl.servo(ctl.q, tol=0.001, max_n=15)
    ctl.phase(f'release {name}')
    release(ctl, 0.75)
    retreat(ctl, 0.05)

def tray_place(ctl: Ctl, sc: Scene, name: str) -> None:
    tray = sc.seat('tray')
    part = sc.part(name)
    local = in_hand(ctl, sc, name)
    _dd, _0c = local
    _bd = tray.yaw + math.pi / 2
    _cd = np.array([math.cos(_bd), math.sin(_bd), 0.0])
    _6c, _1c = ctl.cmd_pose()
    _fd = cur_yaw(ctl)
    if part.shape == 'bolt':
        _7c = _0c[:, 0]
        _8c = abs(_7c[2]) > 0.7
    else:
        _8c = True
    best = None
    for k in range(8):
        yaw = _fd + k * math.pi / 4 - math.pi
        _4c = topdown_R(yaw)
        _2c = _4c @ _0c
        cost = abs(wrap(yaw - _fd))
        if part.shape == 'bolt' and (not _8c):
            cost += 3.0 * abs(float(_2c[:, 0] @ _cd)) ** 0 - 3.0 * abs(float(_2c[:, 0] @ _cd))
        if best is None or cost < best[0]:
            best = (cost, yaw, _4c, _2c)
    _5c, yaw, _4c, _2c = best
    drop = _ps(ctl, 'tray_drop_w', 0.025) if part.shape == 'washer' else _ps(ctl, 'tray_drop', 0.012)
    if part.shape == 'bolt' and _8c:
        _9c = _1c @ _0c[:, 0]
        target = np.array([0.0, 0.0, -1.0]) if _9c[2] < 0 else np.array([0.0, 0.0, 1.0])
        axis = np.cross(_9c, target)
        s = np.linalg.norm(axis)
        _3c = np.eye(3) if s < 1e-06 else axis_angle_R(axis / s, math.atan2(s, float(_9c @ target)))
        _4c = _3c @ _1c
        _2c = _4c @ _0c
        drop = 0.008
    drop += _real_extra('RCP_TRAYDROP')
    _ad = _dd
    if part.shape == 'bolt':
        _ad = _dd
    _ed = np.array([tray.xy[0], tray.xy[1], 0.0]) - _4c @ _ad
    pts = _lb(part, _2c)
    low = min((float(q[2]) for q in pts)) + float((_4c @ _ad)[2])
    _ed[2] = tray.floor_z + drop - low
    _gd = BLOCK_TOP + P.clear - low
    ctl.phase(f'transit {name}')
    transit_to(ctl, _ed, _4c, _gd)
    ctl.phase(f'release {name}')
    release(ctl)

def _lb(part, R_part) -> list[np.ndarray]:
    out = []
    if part.shape == 'bolt':
        a = R_part[:, 0]
        _id = R_part[:, 1]
        _jd = R_part[:, 2]
        _kd = 0.5 * part.across_flats / math.cos(math.pi / 6)
        _ld = 0.5 * part.diameter
        for x, r in ((part.tip_x, _ld), (0.5 * (part.length + part.head_height), _kd), (part.under_head_x, _kd)):
            for t in np.linspace(0, 2 * math.pi, 12, endpoint=False):
                out.append(a * x + r * (math.cos(t) * _id + math.sin(t) * _jd))
    else:
        _hd = R_part[:, 2]
        _id, _jd = (R_part[:, 0], R_part[:, 1])
        rad = part.across_flats / math.sqrt(3.0) if part.shape == 'nut' else 0.5 * part.outer_diameter
        for h in (-0.5 * part.thickness, 0.5 * part.thickness):
            for t in np.linspace(0, 2 * math.pi, 12, endpoint=False):
                out.append(_hd * h + rad * (math.cos(t) * _id + math.sin(t) * _jd))
    return out

def pick_bolt(ctl: Ctl, sc: Scene, name: str) -> None:
    p, _md, w = bolt_grasp_pose(ctl, sc, name, cur_yaw(ctl))
    grasp(ctl, sc, name, p, _md, w)
    lift(ctl, P.lift_h)
    if not holding(ctl, name):
        raise ExpertFailure(f'{name} dropped on lift')

def pick_washer(ctl: Ctl, sc: Scene, name: str) -> None:
    pos, _nd = sc.pose(name)
    part = sc.part(name)
    yaw = cur_yaw(ctl)
    g = g_for_gap(part.outer_diameter)
    z = 0.0012 + tip_depth(g)
    grasp(ctl, sc, name, np.array([pos[0], pos[1], z]), topdown_R(yaw), part.outer_diameter, pre_open=0.02)
    lift(ctl, P.lift_h)
    if not holding(ctl, name):
        raise ExpertFailure(f'{name} dropped on lift')

def _jb(ctl: Ctl) -> None:
    env = ctl.env
    sc = Scene(env)
    name = env.task.goals[0].part
    shape = sc.part(name).shape
    for _od in range(3):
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
    _rd, R_now = ctl.cmd_pose()
    if not by_joint:
        order = sorted(range(len(candidates)), key=lambda i: rot_angle(candidates[i][1], R_now))
        for i in order:
            _sd, _pd = candidates[i]
            q = feasible(ctl, _sd, _pd)
            if q is None:
                continue
            if check_also is not None and (not check_also(i, q)):
                continue
            return i
        return None
    _td = []
    for i, (_sd, _pd) in enumerate(candidates):
        q = feasible(ctl, _sd, _pd)
        if q is None:
            continue
        _td.append((float(np.max(np.abs(q - ctl.q))), i, q))
    for _qd, i, q in sorted(_td, key=lambda t: t[0]):
        if check_also is None or check_also(i, q):
            return i
    return None

def is_on_edge(sc: Scene, name: str) -> bool:
    _vd, _ud = sc.pose(name)
    return abs(_ud[2, 2]) < 0.6

def topple_nut(ctl: Ctl, sc: Scene, name: str) -> None:
    pos, _wd = sc.pose(name)
    part = sc.part(name)
    n = np.array([_wd[0, 2], _wd[1, 2], 0.0])
    n /= np.linalg.norm(n)
    fp = sc.env.fixture_pose

    def clearance(nn):
        start = pos[:2] - nn[:2] * (0.5 * part.thickness + 0.012)
        _6j = pos[:2] + nn[:2] * (0.5 * part.across_flats + 0.01)
        return min(fp.distance(start) - 0.02, fp.distance(_6j))
    if clearance(-n) > clearance(n):
        n = -n
    yaw = yaw_near(math.atan2(n[1], n[0]), cur_yaw(ctl))
    _xd = topdown_R(yaw)
    _zd = pos[2] + 0.5 * part.across_flats - P.topple_frac * part.across_flats
    start = pos - n * (0.5 * part.thickness + 0.012)
    _yd = _zd + tip_depth(0.0)
    ctl.phase(f'topple {name}')
    approach_from_above(ctl, sc, np.array([start[0], start[1], _yd + 0.03]), _xd, 0.0)
    descend_slow(ctl, np.array([start[0], start[1], _yd]), _xd, 0.0)
    end = pos + n * (0.5 * part.thickness + P.topple_stroke)
    ctl.line(np.array([end[0], end[1], _yd]), _xd, vmax=P.topple_v, grip=0.0)
    lift(ctl, 0.05, v=P.v_free)
    ctl.hold(6, grip=1.0)

def pick_nut(ctl: Ctl, sc: Scene, name: str) -> None:
    pos, _0d = sc.pose(name)
    part = sc.part(name)
    _2d = math.atan2(_0d[1, 0], _0d[0, 0])
    yaw = yaw_near(_2d, cur_yaw(ctl), math.pi / 3)
    g = g_for_gap(part.across_flats)
    top = pos[2] + 0.5 * part.thickness
    _1d = top - 0.011
    p = np.array([pos[0], pos[1], _1d + tip_depth(g)])
    grasp(ctl, sc, name, p, topdown_R(yaw), part.across_flats, pre_open=0.022)
    lift(ctl, _ps(ctl, 'lift_nut', 0.05), v=P.v_free)
    if not holding(ctl, name):
        raise ExpertFailure(f'{name} dropped on lift')

def _nb(ctl: Ctl, sc: Scene, name: str) -> None:
    pos, _3d = sc.pose(name)
    part = sc.part(name)
    _4d = _3d[:, 2]
    yaw = yaw_near(math.atan2(_4d[1], _4d[0]), cur_yaw(ctl))
    g = g_for_gap(part.thickness)
    _5d = pos[2] - float(os.environ.get('RC_NUT_EDGE_TIPDOWN', '0.004'))
    p = np.array([pos[0], pos[1], _5d + tip_depth(g)])
    grasp(ctl, sc, name, p, topdown_R(yaw), part.thickness, pre_open=0.022)
    lift(ctl, 0.05, v=P.v_free)
    if not holding(ctl, name):
        raise ExpertFailure(f'{name} dropped on lift')

def _v(sc: Scene, name: str):
    import copy
    import dataclasses
    try:
        tray = sc.seat('tray')
        part = sc.part(name)
        _6d = tray.yaw + math.pi / 2
        ld = np.array([math.cos(_6d), math.sin(_6d)])
        c = np.asarray(tray.xy, float)[:2]
        end = max(0.0, float(tray.half[1]) - part.across_flats / math.sqrt(3.0) - 0.012)
        others = [np.asarray(sc.pose(n)[0], float)[:2] for n in sc.env._parts if n != name and tray.in_tray(sc.pose(n)[0])]
        if not others:
            return sc
        best = max((0.0, end, -end), key=lambda o: min((np.linalg.norm(q - (c + ld * o)) for q in others)))
        xy = c + ld * best
        seat2 = dataclasses.replace(tray, xy=type(tray.xy)(xy) if isinstance(tray.xy, tuple) else xy)
        _7d = copy.copy(sc)
        _7d.seat = lambda sid, _s=sc.seat: seat2 if sid == 'tray' else _s(sid)
        return _7d
    except Exception:
        return sc

def place_nut(ctl: Ctl, sc: Scene, name: str, seat_id: str) -> None:
    seat = sc.seat(seat_id)
    part = sc.part(name)
    _de, _8d = in_hand(ctl, sc, name)
    _fe = seat.floor_z + 0.5 * part.thickness + _ps(ctl, 'nut_release_z', 0.002)
    _be = []
    for k in range(6):
        for flip in (np.eye(3), _FLIP_X):
            _9d = Rz(seat.flat_normal_yaw + k * math.pi / 3) @ flip
            _ae = _9d @ _8d.T
            _ee = np.array([seat.xy[0], seat.xy[1], _fe]) - _ae @ _de
            _be.append((_ee, _ae))
    i = choose_tool(ctl, _be)
    if i is None:
        raise ExpertFailure('no feasible nut placement')
    _ee, _ae = _be[i]
    _ge = max(_ee[2] + _ps(ctl, 'nut_z_pad', 0.04), BLOCK_TOP + P.clear + (_ee[2] - _fe) + 0.5 * part.thickness)
    ctl.phase(f'transit {name}')
    transit_to(ctl, _ee, _ae, _ge)
    _ce = int(_ps(ctl, 'nut_settle', 8))
    if _ce > 0:
        ctl.settle(tol=0.002, max_n=_ce)
    ctl.phase(f'release {name}')
    release(ctl, 0.75)
    retreat(ctl, 0.05)

def lay_down_leaning_bolt(ctl: Ctl, sc: Scene, name: str) -> None:
    pos, _he = sc.pose(name)
    part = sc.part(name)
    p, _ne, w = bolt_grasp_pose(ctl, sc, name, cur_yaw(ctl))
    grasp(ctl, sc, name, p, _ne, w)
    lift(ctl, 0.03, v=P.v_near)
    if not holding(ctl, name):
        raise ExpertFailure(f'{name} dropped while lifting to lay it down')
    _ze, _ie = in_hand(ctl, sc, name)
    _xe = sc.pose(name)[0] + sc.pose(name)[1][:, 0] * part.head_local_x
    fix = np.array([sc.env.fixture_pose.x, sc.env.fixture_pose.y])
    others = [sc.pose(n)[0][:2] for n in sc.env.part_body if n != name and (not n.startswith('clutter') or n in sc.env.active_clutter)]
    L = part.length + part.head_height
    away = (_xe[:2] - fix) / max(1e-06, np.linalg.norm(_xe[:2] - fix))
    side = np.array([-away[1], away[0]])
    best = None
    for r in (0.06, 0.1, 0.14):
        for _ye in (0.0, -0.06, 0.06):
            head = _xe[:2] + away * r + side * _ye
            for k in range(12):
                _te = k * math.pi / 6
                d = np.array([math.cos(_te), math.sin(_te), 0.0])
                seg = [head + d[:2] * t for t in np.linspace(0, L + 0.01, 6)]
                clear = min((sc.env.fixture_pose.distance(q) for q in seg))
                _ue = min([min((np.linalg.norm(q - o) for q in seg)) for o in others] or [1.0])
                reach = max((np.linalg.norm(q) for q in seg))
                if clear < 0.05 or _ue < 0.05 or reach > 0.92:
                    continue
                ok = tilted_grasp_feasible(ctl, part, head, d)
                score = min(clear, 0.12) + min(_ue, 0.12) - 0.3 * r + (1.0 if ok else 0.0)
                if best is None or score > best[0]:
                    best = (score, d, head)
    if best is None:
        raise ExpertFailure('no free place to lay the bolt down')
    _qe, d, head = best
    ctl.laydown_plan = (head.copy(), d.copy())
    theta = math.radians(float(os.environ.get('SK_LAYTHETA', '50')))
    _re = -math.cos(theta) * np.array([0, 0, 1.0]) - math.sin(theta) * d
    _ke = None
    _pe, _je = ctl.cmd_pose()
    _se = _je @ _ie[:, 0]
    axis = np.cross(_se, _re)
    _2e = np.linalg.norm(axis)
    _me = np.eye(3) if _2e < 1e-06 else axis_angle_R(axis / _2e, math.atan2(_2e, float(_se @ _re)))
    _oe = _me @ _je
    _ke = _oe @ _ie
    _we = _ze + _ie @ np.array([part.head_local_x, 0, 0])
    _1e = 0.5 * part.across_flats
    _ve = np.array([head[0], head[1], _1e + 0.004])
    _0e = _ve - _oe @ _we
    ctl.phase(f'laydown {name}')
    if not ctl.goto(_0e + np.array([0, 0, 0.03]), _oe, check_parts=False):
        ctl.line(_0e + np.array([0, 0, 0.03]), _oe, vmax=P.v_near)
    ctl.line(_0e, _oe, vmax=P.v_near)
    ctl.hold(4, grip=1.0)
    lift(ctl, 0.05, v=P.v_free)
    ctl.hold(6)
    _pe, _le = sc.pose(name)
    if abs(_le[2, 0]) > 0.3:
        push_over(ctl, sc, name, d)

def push_over(ctl: Ctl, sc: Scene, name: str, d: np.ndarray) -> None:
    pos, _3e = sc.pose(name)
    part = sc.part(name)
    a = _3e[:, 0]
    ends = [pos + a * part.tip_x, pos + a * part.head_local_x]
    top = max(ends, key=lambda p: p[2])
    yaw = yaw_near(math.atan2(d[1], d[0]), cur_yaw(ctl))
    _4e = topdown_R(yaw)
    z = max(top[2] - 0.012, 0.012) - 0.006 + tip_depth(0.0)
    start = top - d * 0.03
    ctl.phase(f'push over {name}')
    if not ctl.goto(np.array([start[0], start[1], z + 0.05]), _4e, grip=0.0):
        ctl.line(np.array([start[0], start[1], z + 0.05]), _4e, vmax=P.v_free, grip=0.0)
    ctl.line(np.array([start[0], start[1], z]), _4e, vmax=P.v_near, grip=0.0)
    end = top + d * 0.05
    ctl.line(np.array([end[0], end[1], z]), _4e, vmax=0.2, grip=0.0)
    lift(ctl, 0.05, v=P.v_free)
    ctl.hold(8, grip=1.0)

def tilted_grasp_feasible(ctl: Ctl, part, head_xy: np.ndarray, d: np.ndarray) -> bool:
    _5e = _e
    h = -d
    _6e = np.array([0, 0, 1.0])
    y = np.cross(_6e, h)
    approach = -math.cos(_5e) * _6e - math.sin(_5e) * h
    x = np.cross(y, approach)
    Rg = np.column_stack([x, y, approach])
    L = part.length + part.head_height
    tip = np.array([head_xy[0], head_xy[1], 0.0]) + d * L
    T = tip + h * bolt_corner(part)
    T[2] = _b + 0.0135 * math.sin(_5e)
    pg = T - approach * tip_depth(g_for_gap(part.diameter))
    return any((feasible(ctl, pg, R) is not None for R in (Rg, Rg @ np.diag([-1.0, -1.0, 1.0]))))
_e = math.radians(float(__import__('os').environ.get('RC_BOLT_PHI', '15')))
_a = float(__import__('os').environ.get('RC_BOLT_CORNER', '0.033'))
_b = 0.004
BOLT_TIP_DEPTH = 0.005

def bolt_corner(part) -> float:
    return {0.05: _a, 0.07: float(os.environ.get('RC_C24', '0.033')), 0.1: float(os.environ.get('RC_C30', '0.033'))}.get(round(part.length, 2), _a * part.length / 0.05)

def bolt_tip_depth(part) -> float:
    return max(BOLT_TIP_DEPTH, bolt_corner(part) - P.pad_margin)

def pick_bolt_tilted(ctl: Ctl, sc: Scene, name: str, phi: float=None, corner_s: float=None, toward_head: bool=False, flip: int | None=None) -> None:
    phi = _e if phi is None else phi
    corner_s = bolt_corner(sc.part(name)) if corner_s is None else corner_s
    pos, _7e = sc.pose(name)
    part = sc.part(name)
    _cf = _7e[:, 0]
    h = np.array([_cf[0], _cf[1], 0.0])
    h /= np.linalg.norm(h)
    _lf = np.array([0, 0, 1.0])
    y = np.cross(_lf, h)
    _jf = 1.0 if toward_head else -1.0
    approach = -math.cos(phi) * _lf + _jf * math.sin(phi) * h
    x = np.cross(y, approach)
    _9e = np.column_stack([x, y, approach])
    tip = pos + _cf * part.tip_x
    T = tip + _cf * corner_s
    T[2] = _b + 0.0135 * math.sin(phi)
    g = g_for_gap(part.diameter)
    _hf = T - approach * tip_depth(g)
    _ef = [(_hf, _9e), (_hf, _9e @ np.diag([-1.0, -1.0, 1.0]))]
    if flip is not None:
        _ef = [_ef[flip]]
    i = choose_tool(ctl, _ef)
    if i is None:
        for _gf in (math.radians(5), -math.radians(5), math.radians(10), -math.radians(10)):
            for _ff in (0.0, -0.004, 0.004):
                _if = phi + _gf
                _df = -math.cos(_if) * _lf + _jf * math.sin(_if) * h
                _kf = np.cross(y, _df)
                _8e = np.column_stack([_kf, y, _df])
                _bf = tip + _cf * (corner_s + _ff)
                _bf[2] = _b + 0.0135 * math.sin(_if)
                p2 = _bf - _df * tip_depth(g)
                _ef = [(p2, _8e), (p2, _8e @ np.diag([-1.0, -1.0, 1.0]))]
                if flip is not None:
                    _ef = [_ef[flip]]
                i = choose_tool(ctl, _ef)
                if i is not None:
                    break
            if i is not None:
                break
    if i is None:
        raise ExpertFailure('no feasible tilted bolt grasp')
    _hf, _9e = _ef[i]
    grasp(ctl, sc, name, _hf, _9e, part.diameter, pre_open=0.02)
    p, _af = ctl.cmd_pose()
    ctl.line(p + np.array([0, 0, _ps(ctl, 'lift_bolt', 0.05)]), _af, vmax=P.v_near)
    if not holding(ctl, name):
        raise ExpertFailure(f'{name} dropped on lift')

def _pb(ctl: Ctl, sc: Scene, name: str, seat_id: str, on: str='') -> None:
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
    _xf = float(pts['under_head'][2]) + part.head_height
    _tf, _mf = sc.pose(name)
    y = np.array([_mf[0, 1], _mf[1, 1], 0.0])
    if np.linalg.norm(y) < 0.001:
        y = np.array([1.0, 0, 0])
    yaw = yaw_near(math.atan2(y[1], y[0]), cur_yaw(ctl), math.pi / 3)
    _qf = topdown_R(yaw)
    g = g_for_gap(part.across_flats)
    _4f = max(_xf - part.head_height + 0.0005, face + 0.0015)
    if _xf - _4f < 0.0035:
        raise ExpertFailure('head too low to grip')
    c = pts['head']
    _1f = np.array([c[0], c[1], _4f + tip_depth(g)])
    ctl.phase(f'reseat {name}')
    grasp(ctl, sc, name, _1f, _qf, part.across_flats, pre_open=0.02)
    _zf, _of = ctl.cmd_pose()
    ctl.line(_zf + np.array([0, 0, 0.003]), _of, vmax=P.v_contact)
    ctl.settle(tol=0.002, max_n=8)
    _yf, _nf = in_hand(ctl, sc, name)
    _uf, _sf = ctl.tcp()
    _vf = _sf @ _nf[:, 0]
    _wf = math.acos(min(1.0, float(_vf[2])))
    _rf = _of
    if _wf > math.radians(0.3):
        axis = np.cross(_vf, np.array([0, 0, 1.0]))
        _rf = axis_angle_R(axis / np.linalg.norm(axis), _wf) @ _of
    _pf = _rf @ _nf
    _3f = np.array([seat.xy[0], seat.xy[1], rest + 0.001])
    _0f = _3f - _pf @ np.array([part.under_head_x, 0, 0])
    _2f = _0f - _rf @ _yf
    ctl.line(_2f + np.array([0, 0, 0.002]), _rf, vmax=P.v_contact)
    ctl.servo(ctl.q, tol=0.001, max_n=15)
    ctl.line(_2f, _rf, vmax=0.03)
    ctl.settle(tol=0.001, max_n=6)
    ctl.phase(f'release {name}')
    release(ctl, 0.6)
    retreat(ctl, 0.05)

def insert_bolt(ctl: Ctl, sc: Scene, name: str, seat_id: str, on: str='') -> None:
    seat = sc.seat(seat_id)
    part = sc.part(name)
    if not holding(ctl, name):
        raise ExpertFailure(f'{name} not in hand before insertion')
    _lg, _6f = in_hand(ctl, sc, name)
    ctl.kin.held = (name, _lg, _6f)
    ctl.kin.held_ok = {sc.env.part_body[on]} if on else set()
    cands, pres = ([], [])
    for k in range(24):
        _9f = Rz(k * math.pi / 12) @ _HEAD_UP
        _ag = _9f @ _6f.T
        _kg = sc.part(on).thickness if on else 0.0
        _wg = np.array([seat.xy[0], seat.xy[1], seat.top_z + _kg - bolt_tip_depth(part)])
        _og = _wg - _9f @ np.array([part.tip_x, 0, 0])
        _pg = _og - _ag @ _lg
        cands.append((_pg, _ag))
        pres.append(_pg + np.array([0, 0, P.bolt_pre_h]))

    def pre_ok(i, q):
        return feasible(ctl, pres[i], cands[i][1], q) is not None
    i = choose_tool(ctl, cands, pre_ok, by_joint=True)
    if i is None:
        raise ExpertFailure('no feasible bolt insertion pose')
    _pg, _ag = cands[i]
    pre = pres[i]
    ctl.phase(f'transit {name}')
    _ng, _8f = ctl.cmd_pose()
    high = pre + np.array([0, 0, P.bolt_high_h])
    ctl.line(np.array([_ng[0], _ng[1], max(_ng[2], P.z_safe)]), _8f, vmax=P.v_free)
    if os.environ.get('SK_BLEND', '0') != '1':
        ctl.settle(tol=P.corner_tol, max_n=6)
    _ig = sc.env.mass(name) > 0.02
    _ug = float(os.environ.get('RC_ROTSTEP', '0.02')) if _ig else 0.049
    if not ctl.goto(high, _ag, check_parts=False, ignore=('pad',), step=_ug):
        if not ctl.goto(high, _ag, check_parts=False, ignore=('pad',), n_check=20, step=_ug):
            top = np.array([high[0], high[1], max(high[2], P.z_safe)])
            if not ctl.goto(top, _ag, check_parts=False, ignore=('pad',), n_check=20, step=_ug):
                raise ExpertFailure('no collision-free path to the insertion pose')
            ctl.line(high, _ag, vmax=P.v_free)
    _sg = ctl.q
    ctl.servo(_sg, tol=P.servo_tol_high, max_n=P.servo_max_high)
    for _ in range(int(os.environ.get('RC_STRAIGHTEN', '2')) if _ig or P.straighten_all else 0):
        _lg, _6f = in_hand(ctl, sc, name)
        _fg, _dg = ctl.tcp()
        _gg = _dg @ _6f[:, 0]
        _hg = math.acos(min(1.0, float(_gg[2])))
        if _hg < math.radians(1.5):
            break
        axis = np.cross(_gg, np.array([0, 0, 1.0]))
        ctl.joint_move(_sg)
        _eg, _cg = ctl.kin.fk(_sg)
        _bg = axis_angle_R(axis / np.linalg.norm(axis), _hg) @ _cg
        _9f = _bg @ _6f
        _wg = np.array([seat.xy[0], seat.xy[1], seat.top_z + _kg - bolt_tip_depth(part)])
        _og = _wg - _9f @ np.array([part.tip_x, 0, 0])
        _qg = _og - _bg @ _lg
        _rg = _qg + np.array([0, 0, P.bolt_pre_h])
        _jg = _rg + np.array([0, 0, P.bolt_high_h])
        if feasible(ctl, _jg, _bg, _sg) is None or feasible(ctl, _rg, _bg, _sg) is None:
            break
        pre, high, _ag, _pg = (_rg, _jg, _bg, _qg)
        ctl.phase(f'straighten {name}')
        ctl.line(high, _ag, vmax=P.v_near, wmax=0.6)
        _sg = ctl.q
        ctl.servo(_sg, tol=P.servo_tol_high, max_n=P.servo_max_high)
    off = ctl.env.target - _sg
    qs = ctl.plan_line(pre, _ag, q0=_sg)
    ctl.follow([q + off for q in qs], vmax=P.v_near)
    _tg = qs[-1]
    ctl.servo(_tg, tol=P.servo_tol_pre, max_n=P.servo_max_pre)
    if not holding(ctl, name):
        raise ExpertFailure(f'{name} dropped in transit')
    _mg, _7f = in_hand(ctl, sc, name)
    _9f = _ag @ _7f
    _vg = ctl.tcp()[0] + ctl.tcp()[1] @ (_mg + _7f @ np.array([part.tip_x, 0, 0]))
    err = np.array([seat.xy[0] - _vg[0], seat.xy[1] - _vg[1], 0.0])
    if np.linalg.norm(err) > 0.012:
        err *= 0.012 / np.linalg.norm(err)
    ctl.phase(f'insert {name}')
    qs = ctl.plan_line(_pg + err, _ag, q0=_tg)
    off = ctl.env.target - _tg
    ctl.follow([q + off for q in qs], vmax=P.v_contact)
    ctl.servo(qs[-1], tol=P.servo_tol_pre, max_n=P.servo_max_ins)
    ctl.kin.held = None
    ctl.phase(f'release {name}')
    release(ctl, 0.5)
    ctl.hold(2)
    p, _5f = ctl.cmd_pose()
    try:
        ctl.line(p - _5f[:, 2] * 0.04 + np.array([0, 0, 0.02]), _5f, vmax=P.v_near)
    except ExpertFailure:
        pass
    safe_retreat(ctl, 0.25)
    if P.reseat:
        try:
            _pb(ctl, sc, name, seat_id, on)
        except ExpertFailure as exc:
            ctl.phase(f'reseat skipped: {exc}')
            safe_retreat(ctl, 0.25)

def _ib(ctl: Ctl) -> None:
    env = ctl.env
    sc = Scene(env)
    goals = {g.part: g.seat for g in env.task.goals}
    bolt = next((n for n in goals if sc.part(n).shape == 'bolt'))
    nut = next((n for n in goals if sc.part(n).shape == 'nut'))
    goal_of = {g.part: g for g in env.task.goals}

    def met(n):
        return env._goal_ok(goal_of[n])
    if P.nut_first:
        _0(ctl, sc, nut, goals[nut], met)
    for _zg in range(3):
        if met(bolt):
            break
        try:
            _yg, _xg = sc.pose(bolt)
            if abs(_xg[2, 0]) > math.sin(math.radians(45)):
                lay_down_leaning_bolt(ctl, sc, bolt)
            pick_bolt_tilted(ctl, sc, bolt)
            insert_bolt(ctl, sc, bolt, goals[bolt])
            break
        except ExpertFailure as exc:
            ctl.phase(f'retry bolt after: {exc}')
            ctl.hold(2, grip=1.0)
            safe_retreat(ctl)
    if not P.nut_first:
        _0(ctl, sc, nut, goals[nut], met)
    ctl.hold(10)

def _0(ctl: Ctl, sc: Scene, nut: str, seat_id: str, met) -> None:
    for _0g in range(3):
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
_i = np.array([[0, 0, 1.0], [0, 1.0, 0], [-1.0, 0, 0]])

def _qb(ctl: Ctl, sc: Scene, name: str) -> None:
    part = sc.part(name)
    _7g, _1g = sc.pose(name)
    if abs(_1g[2, 0]) > math.sin(math.radians(45)):
        pick_bolt(ctl, sc, name)
        tray_place(ctl, sc, name)
        retreat(ctl)
        return
    try:
        pick_bolt_tilted(ctl, sc, name, toward_head=True, flip=1)
    except ExpertFailure:
        pick_bolt_tilted(ctl, sc, name, toward_head=True)
    tray = sc.seat('tray')
    _9g, _2g = in_hand(ctl, sc, name)
    ctl.kin.held = (name, _9g, _2g)
    _dh = tray.floor_z + 0.5 * (part.length + part.head_height) + 0.006
    _8g = []
    for k in range(24):
        _4g = Rz(k * math.pi / 12) @ _i
        _5g = _4g @ _2g.T
        _bh = np.array([tray.xy[0], tray.xy[1], _dh]) - _5g @ _9g
        _8g.append((_bh, _5g))
    i = choose_tool(ctl, _8g, by_joint=True)
    if i is None:
        ctl.kin.held = None
        raise ExpertFailure('no feasible pose to stand the bolt in the tray')
    _bh, _5g = _8g[i]
    ctl.phase(f'transit {name}')
    _ah, _3g = ctl.cmd_pose()
    ctl.line(np.array([_ah[0], _ah[1], max(_ah[2], P.z_safe)]), _3g, vmax=P.v_free)
    high = _bh + np.array([0, 0, 0.06])
    _ch = float(os.environ.get('SK_STANDSTEP', '0.02'))
    if not ctl.goto(high, _5g, check_parts=False, ignore=('pad',), step=_ch):
        top = np.array([high[0], high[1], max(0.4, high[2])])
        if not ctl.goto(top, _5g, check_parts=False, ignore=('pad',), step=_ch):
            ctl.line(top, _5g, vmax=P.v_free, wmax=0.6)
        ctl.line(high, _5g, vmax=P.v_near)
    ctl.settle(tol=0.003, max_n=12)
    descend_slow(ctl, _bh, _5g)
    ctl.settle(tol=0.002, max_n=10)
    ctl.kin.held = None
    ctl.phase(f'release {name}')
    release(ctl, 0.6)
    p, _6g = ctl.cmd_pose()
    try:
        ctl.line(p - _6g[:, 2] * 0.04 + np.array([0, 0, 0.02]), _6g, vmax=P.v_near)
    except ExpertFailure:
        pass
    safe_retreat(ctl, 0.25)

def _ob(ctl, sc, name):
    tilt = math.radians(25)
    part = sc.part(name)
    pos, rot = sc.pose(name)
    axis = rot[:, 0]
    centre = pos + axis * (part.under_head_x + 0.5 * (part.tip_x - part.under_head_x))
    _eh = []
    for yaw in np.arange(12) * math.pi / 6:
        approach = np.array([math.cos(tilt) * math.cos(yaw), math.cos(tilt) * math.sin(yaw), -math.sin(tilt)])
        _fh = np.cross(axis, approach)
        _gh = np.linalg.norm(_fh)
        if _gh < 1e-08:
            continue
        _fh /= _gh
        _jh = np.column_stack((np.cross(_fh, approach), _fh, approach))
        _hh = centre - approach * (tip_depth(g_for_gap(part.diameter)) - 0.01)
        for tool in (_jh, _jh @ np.diag([-1.0, -1.0, 1.0])):
            pre = _hh - approach * P.approach_h
            q0 = feasible(ctl, pre, tool)
            if q0 is None:
                continue
            q = feasible(ctl, _hh, tool, q_seed=q0)
            if q is not None:
                _eh.append((float(np.max(np.abs(q0 - ctl.q))), _hh, tool))
    if not _eh:
        return False
    _, _hh, _ih = min(_eh, key=lambda c: c[0])
    ctl.phase(f'side shank {name}')
    grasp(ctl, sc, name, _hh, _ih, part.diameter, pre_open=0.02)
    lift(ctl, 0.07, v=P.v_near)
    if not holding(ctl, name):
        raise ExpertFailure(f'side grip lost {name}')
    return True

def _mb(ctl, sc, name, candidate):
    _lh, tool, _kh = candidate
    part = sc.part(name)
    grasp(ctl, sc, name, _lh, tool, part.diameter, pre_open=0.02)
    ctl.line(_lh + _kh, tool, vmax=P.v_near)
    if not holding(ctl, name):
        raise ExpertFailure(f'{name} dropped on direct lift')

def _eb(ctl, sc, goal):
    name = goal.part
    part = sc.part(name)
    pos, rot = sc.pose(name)
    axis = rot[:, 0]
    seat = sc.seat(goal.seat)
    up = np.array([0.0, 0.0, 1.0])
    candidates = []
    for fraction in (0.55, 0.72, 0.36):
        centre = pos + axis * (part.under_head_x + fraction * (part.tip_x - part.under_head_x))
        for tilt in (25, 10, 40, 55):
            angle = math.radians(tilt)
            for yaw in np.arange(12) * math.pi / 6:
                approach = np.array([math.cos(angle) * math.cos(yaw), math.cos(angle) * math.sin(yaw), -math.sin(angle)])
                _nh = np.cross(axis, approach)
                n = np.linalg.norm(_nh)
                if n < 0.53 or axis @ approach < -0.55:
                    continue
                _nh /= n
                _th = centre - approach * (tip_depth(g_for_gap(part.diameter)) - 0.01)
                _ph = -0.04 * approach + 0.035 * up
                pre = _th - P.approach_h * approach
                for y in (_nh, -_nh):
                    tool = np.column_stack((np.cross(y, approach), y, approach))
                    _vh = feasible(ctl, pre, tool)
                    if _vh is None:
                        continue
                    q = feasible(ctl, _th, tool, _vh)
                    _uh = feasible(ctl, _th + _ph, tool, q) if q is not None else None
                    if _uh is None:
                        continue
                    _sh = tool.T @ (pos + axis * part.tip_x - _th)
                    _xh = np.array([*seat.xy, seat.top_z + 0.04])
                    _rh = math.inf
                    for k in range(8):
                        _qh = Rz(k * math.pi / 4) @ _HEAD_UP
                        _wh = _qh @ rot.T @ tool
                        dest = feasible(ctl, _xh - _wh @ _sh, _wh, _uh)
                        if dest is not None:
                            _oh = dest - _uh
                            _oh[5] = wrap(_oh[5])
                            _rh = min(_rh, np.max(np.abs(_oh)))
                    if math.isfinite(_rh):
                        _mh = np.max(np.abs(_vh - ctl.q))
                        candidates.append((_mh + _rh, _th, tool, _ph))
    candidates.sort(key=lambda c: c[0])
    return [c[1:] for c in candidates]

def _fb(ctl, sc, goal, side=None, flip=None, fast=False):
    ctl.b1_fast = fast
    ctl.b1_direct = side is not None
    try:
        if side is None:
            pick_bolt_tilted(ctl, sc, goal.part, flip=flip)
        else:
            _mb(ctl, sc, goal.part, side)
        insert_bolt(ctl, sc, goal.part, goal.seat, on=goal.on)
    finally:
        ctl.b1_fast = False
        ctl.b1_direct = False

def _db(ctl, goal, **route):
    wrist_turn = 0.0

    def count_turn(kind, action):
        nonlocal wrist_turn
        if kind == 'pre' and (not any((p.startswith('release ') for _, p in preview.log.phases))):
            wrist_turn += abs(action.values[5])
    preview = ctl.b1_preview(count_turn)
    try:
        _fb(preview, Scene(preview.env), goal, **route)
        preview.hold(16 if len(preview.env.task.goals) == 1 else 6)
    except ExpertFailure:
        return None
    except EpisodeDone:
        pass
    finally:
        preview.on_step = None
    env = preview.env
    if env.protective_stop or env.safety_peaks['tcp_force_n'] >= 135:
        return None
    if len(env.task.goals) == 1:
        return (preview.last.quality, env.step_count, wrist_turn) if preview.last and preview.last.success else None
    state = next((s for s in env.last_eval.goals if s.goal == goal))
    return (state.quality, env.step_count, wrist_turn) if state.met else None

def _rb(ctl, sc, goal):
    best = None
    for _yh in _eb(ctl, sc, goal)[:4]:
        result = _db(ctl, goal, side=_yh, fast=True)
        if result and result[0] == 1 and (result[1] - ctl.env.step_count <= 275):
            cost = (result[2], result[1])
            if best is None or cost < best[0]:
                best = (cost, _yh)
    if best is None:
        return False
    _fb(ctl, sc, goal, side=best[1], fast=True)
    return True

def _sb(ctl, sc, goal):
    _zh = _db(ctl, goal)
    if not _zh:
        return False
    _0h, _1h, _ = _zh
    best = None
    for flip in (None, 0, 1):
        result = _db(ctl, goal, flip=flip, fast=True)
        if result and result[0] >= _0h and (result[1] < _1h):
            cost = (result[2], result[1])
            if best is None or cost < best[0]:
                best = (cost, flip)
    if best is None:
        return False
    _fb(ctl, sc, goal, flip=best[1], fast=True)
    return True

def _gb(sc, goal):
    task = sc.env.task
    if len(task.goals) == 1:
        return True
    if task.ordered or len(task.goals) != 2 or goal.seat != 'bore_m16':
        return False
    other = next((g for g in task.goals if g != goal))
    return other.seat == 'hex_m30' and (not other.on) and (sc.part(other.part).shape == 'nut')

def do_goal(ctl: Ctl, sc: Scene, goal) -> None:
    split = getattr(ctl, '_ps_split', None)
    if split is not None:
        if split == 'pick':
            ctl._ps_needs_place = _3(ctl, sc, goal)
        else:
            _4(ctl, sc, goal)
        return
    name = goal.part
    part = sc.part(name)
    seat = sc.seat(goal.seat) if goal.seat else None
    if goal.pose == 'standing' and seat is not None and (seat.kind == 'tray') and (part.shape == 'bolt'):
        _qb(ctl, sc, name)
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
    _4h = part.shape == 'nut' and seat.kind == 'tray' and (os.environ.get('RC_NUT_EDGE_DIRECT') == '1') and is_on_edge(sc, name)
    if part.shape == 'nut' and is_on_edge(sc, name) and (not _4h):
        topple_nut(ctl, sc, name)
    if _4h:
        _nb(ctl, sc, name)
        tray_place(ctl, _v(sc, name), name)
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
        _3h, _2h = sc.pose(name)
        fast = os.environ.get('RC_B1_FAST') == '1' and (not goal.on) and _gb(sc, goal)
        if fast and os.environ.get('RC_B1_DIRECT', '1') == '1' and (_2h[2, 0] < -math.sin(math.radians(45))) and _rb(ctl, sc, goal):
            return
        side = False
        if abs(_2h[2, 0]) > math.sin(math.radians(45)):
            if getattr(ctl, 'try_side_grasp', False) and part.diameter <= 0.0161:
                side = _ob(ctl, sc, name)
            if not side:
                lay_down_leaning_bolt(ctl, sc, name)
        if not side:
            if fast and _sb(ctl, sc, goal):
                return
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

def _3(ctl: Ctl, sc: Scene, goal) -> bool:
    name = goal.part
    part = sc.part(name)
    seat = sc.seat(goal.seat) if goal.seat else None
    if goal.pose == 'standing' and seat is not None and (seat.kind == 'tray') and (part.shape == 'bolt'):
        _qb(ctl, sc, name)
        return False
    if goal.pose:
        raise ExpertFailure(f'goal kind not supported: {goal}')
    if seat is None:
        if part.shape != 'washer' or not goal.on:
            raise ExpertFailure(f'goal kind not supported: {goal}')
        pick_washer(ctl, sc, name)
        return True
    _7h = part.shape == 'nut' and seat.kind == 'tray' and (os.environ.get('RC_NUT_EDGE_DIRECT') == '1') and is_on_edge(sc, name)
    if part.shape == 'nut' and is_on_edge(sc, name) and (not _7h):
        topple_nut(ctl, sc, name)
    if _7h:
        _nb(ctl, sc, name)
        tray_place(ctl, _v(sc, name), name)
        retreat(ctl)
        return False
    if seat.kind == 'tray':
        if part.shape == 'bolt':
            pick_bolt(ctl, sc, name)
        elif part.shape == 'washer':
            pick_washer(ctl, sc, name)
        else:
            pick_nut(ctl, sc, name)
    elif seat.kind == 'hole_vertical' and part.shape == 'bolt':
        _6h, _5h = sc.pose(name)
        side = False
        if abs(_5h[2, 0]) > math.sin(math.radians(45)):
            if getattr(ctl, 'try_side_grasp', False) and part.diameter <= 0.0161:
                side = _ob(ctl, sc, name)
            if not side:
                lay_down_leaning_bolt(ctl, sc, name)
        if not side:
            pick_bolt_tilted(ctl, sc, name)
    elif seat.kind == 'hole_vertical' and part.shape == 'washer':
        pick_washer(ctl, sc, name)
    elif seat.kind == 'hex_pocket' and part.shape == 'nut':
        pick_nut(ctl, sc, name)
    else:
        raise ExpertFailure(f'no skill for {part.shape} -> {seat.kind}')
    return True

def _4(ctl: Ctl, sc: Scene, goal) -> None:
    name = goal.part
    part = sc.part(name)
    seat = sc.seat(goal.seat) if goal.seat else None
    if seat is None:
        pts = sc.env.bolt_points(goal.on)
        c = pts['under_head'] + np.array([0, 0, 0.5 * part.thickness + 0.006])
        place_washer(ctl, sc, name, c, guide_top=float(pts['tip'][2]))
    elif seat.kind == 'tray':
        tray_place(ctl, sc, name)
        retreat(ctl)
    elif seat.kind == 'hole_vertical' and part.shape == 'bolt':
        insert_bolt(ctl, sc, name, goal.seat, on=goal.on)
    elif seat.kind == 'hole_vertical' and part.shape == 'washer':
        place_washer(ctl, sc, name, np.array([seat.xy[0], seat.xy[1], seat.top_z + 0.5 * part.thickness + P.washer_drop]))
    elif seat.kind == 'hex_pocket' and part.shape == 'nut':
        place_nut(ctl, sc, name, goal.seat)
    else:
        raise ExpertFailure(f'no skill for {part.shape} -> {seat.kind}')

def _hb(env, sc: Scene, g) -> tuple:
    seat = env.seats.get(g.seat) if g.seat else None
    kind = seat.kind if seat is not None else 'stack'
    _8h = {'hole_vertical': 0, 'hex_pocket': 1, 'tray': 2, 'stack': 3}[kind]
    return (_8h, bool(g.on), sc.part(g.part).shape != 'washer')
_l = (('clean_fast', dict(v_free=0.52, v_near=0.45, w_bolt=1.8, topple_v=0.14, approach_h=0.035, approach_above_dz=0.015, lift_h=0.045, lift_nut=0.035, lift_bolt=0.04, clear=0.025, pad_clear=0.02, bolt_pre_h=0.018, bolt_high_h=0.035, z_ups=(0.28, 0.36, 0.44), open_steps=2, corner_tol=0.05, corner_max_n=2, rel_hold=1, back_out=0.03, retreat_dz=0.035, retreat_z=0.2, goal_settle=4, end_hold=1, top_hold=4, box_safe=True)), ('speed_only', dict(v_free=0.54, v_near=0.48, w_bolt=2.0, topple_v=0.16, open_steps=2, corner_tol=0.06, corner_max_n=1, rel_hold=1, goal_settle=3, end_hold=1, top_hold=3, box_safe=True)), ('fast_prec', dict(v_free=0.52, v_near=0.45, w_bolt=1.8, topple_v=0.14, approach_h=0.035, approach_above_dz=0.015, lift_h=0.045, lift_nut=0.035, lift_bolt=0.04, clear=0.025, pad_clear=0.02, bolt_pre_h=0.018, bolt_high_h=0.035, z_ups=(0.28, 0.36, 0.44), open_steps=2, corner_tol=0.05, corner_max_n=2, sk_final=4, sk_settle=10, rel_hold=1, back_out=0.03, retreat_dz=0.035, retreat_z=0.2, goal_settle=4, end_hold=1, top_hold=4, box_safe=True, recentre=True, rec_tol=0.0003, rec_fine=0.00012, rec_drop=0.0005)), ('safe_prec', dict(v_free=0.5, v_near=0.4, w_bolt=1.5, sk_final=4, sk_settle=10, open_steps=2, corner_max_n=2, rel_hold=1, end_hold=1, goal_settle=6, box_safe=True, recentre=True, rec_tol=0.0003, rec_fine=0.00012, rec_drop=0.0005)), ('gentle_tray', dict(v_free=0.52, v_near=0.4, v_contact=0.1, v_seat=0.08, tray_drop=0.012, tray_drop_w=0.018, open_steps=2, corner_max_n=2, goal_settle=4, end_hold=1, box_safe=True)))
_j = dict(_l)

def _2() -> bool:
    return os.environ.get('RC_PHASE_SEARCH', '0') == '1'

def _6(ctl: Ctl) -> bool:
    env = ctl.env
    _9h = int(os.environ.get('RC_PS_MAXGOALS', '0'))
    if _9h > 0 and len(env.task.goals) > _9h:
        return False
    ms = int(os.environ.get('RC_PS_MAXSTEP', '0'))
    if ms > 0 and env.step_count > ms:
        return False
    if os.environ.get('RC_PS_TRAYONLY', '0') != '1':
        return True
    sc = Scene(env)
    for g in env.task.goals:
        seat = env.seats.get(g.seat) if g.seat else None
        if seat is None:
            continue
        shape = sc.part(g.part).shape
        if seat.kind == 'hole_vertical' and shape == 'bolt' or (seat.kind == 'hex_pocket' and shape == 'nut'):
            return False
    return True

def _ab(ctl: Ctl, sc: Scene, goal, which: str):
    ctl._ps_split = which
    ctl._ps_needs_place = True
    try:
        do_goal(ctl, sc, goal)
    finally:
        ctl._ps_split = None
    return ctl._ps_needs_place
_k = {'step': -1, 'used': 0.0}

def _5(env) -> float:
    st = int(env.step_count)
    if st < _k['step']:
        _k['used'] = 0.0
    _k['step'] = st
    return float(os.environ.get('RC_PHASE_SEARCH_EP_BUDGET', '1e9')) - _k['used']

class _o:

    def __init__(self, ctl: Ctl, params: dict | None):
        self.ctl = ctl
        self.params = params
        self._saved_p = {}
        self._saved_ps = None

    def __enter__(self):
        self._saved_ps = getattr(self.ctl, '_ps', None)
        self.ctl._ps = self.params
        if self.params:
            for k, v in self.params.items():
                if hasattr(P, k):
                    self._saved_p[k] = getattr(P, k)
                    setattr(P, k, v)
        return self

    def __exit__(self, *exc):
        self.ctl._ps = self._saved_ps
        for k, v in self._saved_p.items():
            setattr(P, k, v)
_m = {}

def _y(ctl: Ctl):
    _ai = getattr(ctl, '_search_env', None)
    if _ai is not None:
        return _ai
    from rc_engine.tasks.tabletop import TabletopEnv
    env = ctl.env
    hit = _m.get(id(env))
    if hit is not None and hit[0] is env and (getattr(hit[1], 'variant', 0) == getattr(env, 'variant', 0)) and (hit[1].model.ngeom == env.model.ngeom):
        ctl._search_env = hit[1]
        return hit[1]
    _ai = TabletopEnv(env.task_def)
    _ai.render = False
    _ai.profile = env.profile
    _ai.reset(int(getattr(env, 'variant', 0)))
    _ai.enforce_safety_stop = True
    ctl._search_env = _ai
    if len(_m) > 16:
        _m.clear()
    _m[id(env)] = (env, _ai)
    return _ai

def _7(quat: np.ndarray, dyaw: float) -> np.ndarray:
    c, s = (math.cos(0.5 * dyaw), math.sin(0.5 * dyaw))
    w, x, y, z = quat
    return np.array([c * w - s * z, c * x - s * y, c * y + s * x, c * z + s * w], dtype=float)

def _r(env, sim, perturb_rng=None, held_part: str | None=None) -> None:
    import mujoco
    from rc_engine.tasks.fixture import FIXTURE_SPEC, FixturePose, seats_for
    sim.episode = env.episode
    sim.fixture_pose = env.fixture_pose
    sim.seats = env.seats
    sim.active_clutter = env.active_clutter
    sim._clutter_decoys = env._clutter_decoys
    sim.model.body_mass[:] = env.model.body_mass
    sim.model.geom_friction[:] = env.model.geom_friction
    _fi, _ei = (env.data, sim.data)
    mujoco.mj_resetData(sim.model, _ei)
    spec = mujoco.mjtState.mjSTATE_FULLPHYSICS
    _ci = np.empty(mujoco.mj_stateSize(env.model, spec))
    mujoco.mj_getState(env.model, _fi, _ci, spec)
    mujoco.mj_setState(sim.model, _ei, _ci, spec)
    _ei.ctrl[:] = _fi.ctrl
    _ei.mocap_pos[:] = _fi.mocap_pos
    _ei.mocap_quat[:] = _fi.mocap_quat
    sim.target = env.target.copy()
    sim.q_cmd = env.q_cmd.copy()
    sim.step_count = int(env.step_count)
    sim.hold = int(env.hold)
    sim.hold_quality = float(env.hold_quality)
    sim.hold_quality_limit = env.hold_quality_limit
    sim.safety_peaks = dict.fromkeys(sim.safety_peaks, 0.0)
    sim.protective_stop = None
    sim._first_met = list(env._first_met)
    sim._start_xy = {k: v.copy() for k, v in env._start_xy.items()}
    sim._start_dist = list(env._start_dist)
    sim.last_eval = None
    sim.enforce_safety_stop = True
    if perturb_rng is not None:
        _ji = env.fixture_pose
        _gi = float(np.clip(perturb_rng.normal(0.0, 0.0007), -0.0012, 0.0012))
        _hi = float(np.clip(perturb_rng.normal(0.0, 0.0007), -0.0012, 0.0012))
        _ii = float(np.clip(perturb_rng.normal(0.0, math.radians(0.8)), -math.radians(1.5), math.radians(1.5)))
        _ki = FixturePose(_ji.x + _gi, _ji.y + _hi, _ji.yaw + _ii)
        sim.fixture_pose = _ki
        sim.seats = seats_for(sim.task.fixture_spec or FIXTURE_SPEC, _ki)
        _ei.mocap_pos[sim.fixture_mocap] = [_ki.x, _ki.y, 0.0]
        _ei.mocap_quat[sim.fixture_mocap] = _ki.quat()
        seated = {g.part for g in env.task.goals if env._goal_ok(g)}
        _di, _oi = (math.cos(_ii), math.sin(_ii))
        for name, _bi in sim.part_qpos.items():
            if name.startswith('clutter') or name == held_part:
                continue
            if name in seated:
                px, py = (_ei.qpos[_bi] - _ji.x, _ei.qpos[_bi + 1] - _ji.y)
                _ei.qpos[_bi] = _ki.x + _di * px - _oi * py
                _ei.qpos[_bi + 1] = _ki.y + _oi * px + _di * py
                _ei.qpos[_bi + 3:_bi + 7] = _7(_ei.qpos[_bi + 3:_bi + 7], _ii)
            else:
                _li = float(np.clip(perturb_rng.normal(0.0, 0.001), -0.0015, 0.0015))
                _mi = float(np.clip(perturb_rng.normal(0.0, 0.001), -0.0015, 0.0015))
                _ni = float(np.clip(perturb_rng.normal(0.0, math.radians(1.0)), -math.radians(1.8), math.radians(1.8)))
                _ei.qpos[_bi] += _li
                _ei.qpos[_bi + 1] += _mi
                _ei.qpos[_bi + 3:_bi + 7] = _7(_ei.qpos[_bi + 3:_bi + 7], _ni)
    mujoco.mj_forward(sim.model, _ei)
    sim._refresh_scene_kinematics()

def _8(ctl: Ctl, sc: Scene, mode: str, cur_goal, rest_goals: list) -> None:
    env = ctl.env
    _ri = int(_ps(ctl, 'goal_settle', 25))
    if mode == 'place' and cur_goal is not None:
        _ab(ctl, sc, cur_goal, 'place')
        b = env.part_body[cur_goal.part]
        for _ in range(_ri):
            if np.linalg.norm(env.data.cvel[b][3:]) < 0.01:
                break
            ctl.hold(1)
    for goal in rest_goals:
        for _pi in range(2):
            if env._goal_ok(goal):
                break
            try:
                do_goal(ctl, sc, goal)
                b = env.part_body[goal.part]
                for _ in range(_ri):
                    if np.linalg.norm(env.data.cvel[b][3:]) < 0.01:
                        break
                    ctl.hold(1)
                seat = env.seats.get(goal.seat) if goal.seat else None
                if env._goal_ok(goal) or (seat is not None and env._occupies(goal.part, seat)):
                    break
                safe_retreat(ctl)
            except ExpertFailure:
                ctl.hold(2, grip=1.0)
                safe_retreat(ctl)
    _qi = int(_ps(ctl, 'end_hold', 10))
    ctl.hold(_qi)
    while True:
        ctl.hold(1)

def _w(ctl: Ctl, sim, mode: str, cur_goal, rest_goals: list, params: dict | None, max_steps: int, perturb_rng=None, held_part: str | None=None, deadline: float | None=None) -> dict:
    import time as _t
    if deadline is not None and _t.perf_counter() >= deadline:
        return dict(ok=False, steps=max_steps, quality=0.0, peak_force=999.0, peak_flange=9.9, timed_out=True)
    _r(ctl.env, sim, perturb_rng=perturb_rng, held_part=held_part)
    orig_step = sim.step
    peak_v = [0.0]
    timed_out = [False]

    def _step(action):
        if deadline is not None and _t.perf_counter() >= deadline:
            timed_out[0] = True
            raise EpisodeDone()
        _7j = orig_step(action)
        v = sim._box.speed(sim.data)
        if v > peak_v[0]:
            peak_v[0] = v
        if not _7j.done and (sim.step_count >= max_steps or peak_v[0] >= 0.52 or sim.safety_peaks.get('tcp_force_n', 0.0) >= 135.0):
            raise EpisodeDone()
        return _7j
    sim.step = _step
    sim_ctl = Ctl(sim, max_steps=max_steps)
    sim_ctl.grip = ctl.grip
    sim_ctl._in_search = True
    sim_ctl._deadline = deadline
    g = globals()
    had_ck, saved_ck = ('_c_checkpoints' in g, g.get('_c_checkpoints'))
    g['_c_checkpoints'] = False
    try:
        with _o(sim_ctl, params):
            _8(sim_ctl, Scene(sim), mode, cur_goal, rest_goals)
    except EpisodeDone:
        pass
    except Exception:
        pass
    finally:
        sim.__dict__.pop('step', None)
        if had_ck:
            g['_c_checkpoints'] = saved_ck
        else:
            g.pop('_c_checkpoints', None)
    res = sim_ctl.last
    stop = (getattr(res, 'limits', None) or {}).get('protective_stop') if res is not None else None
    ok = bool(not timed_out[0] and res is not None and res.success and (stop is None))
    return dict(ok=ok, steps=int(sim.step_count), quality=float(res.quality) if res is not None else 0.0, peak_force=float(sim.safety_peaks.get('tcp_force_n', 0.0)), peak_flange=float(peak_v[0]), timed_out=timed_out[0])

def _bb(sc: Scene, order: list) -> bool:
    seen = set()
    for g in order:
        if g.on and g.on not in seen and any((x.part == g.on for x in order)):
            return False
        if g.seat and sc.part(g.part).shape == 'bolt':
            if any((x.seat == g.seat and sc.part(x.part).shape == 'washer' and (x.part not in seen) for x in order)):
                return False
        seen.add(g.part)
    return True

def _q(ctl: Ctl, sc: Scene, rem_goals: list, ordered: bool) -> list[list]:
    import itertools
    if ordered or len(rem_goals) <= 1:
        return [list(rem_goals)]
    if len(rem_goals) == 2:
        orders = [list(rem_goals), [rem_goals[1], rem_goals[0]]]
        return [o for o in orders if _bb(sc, o)]
    _zi = ctl.cmd_pose()[0][:2]
    _vi = {g.part: sc.pose(g.part)[0][:2] for g in rem_goals}
    _xi = {}
    for g in rem_goals:
        if g.seat and g.seat in sc.env.seats:
            _xi[g.part] = np.array(sc.seat(g.seat).xy, float)
        elif g.on:
            _xi[g.part] = sc.pose(g.on)[0][:2]
        else:
            _xi[g.part] = _vi[g.part]
    _wi = []
    for perm in itertools.permutations(rem_goals):
        if not _bb(sc, perm):
            continue
        cur = _zi
        _ti = 0.0
        for g in perm:
            p = _vi[g.part]
            s = _xi[g.part]
            _ti += float(np.linalg.norm(p - cur) + np.linalg.norm(s - p))
            cur = s
        _wi.append((_ti, list(perm)))
    _wi.sort(key=lambda x: x[0])
    out = []
    _yi = set()
    for _si, perm in _wi[:2]:
        k = tuple((g.part for g in perm))
        if k not in _yi:
            _yi.add(k)
            out.append(perm)
    _ui = tuple((g.part for g in rem_goals))
    if _ui not in _yi:
        out.append(list(rem_goals))
    return out

def _1(r: dict, q_req: float) -> bool:
    return r['ok'] and r['quality'] >= q_req and (r['peak_force'] < 135.0) and (r['peak_flange'] < 0.52)

def _cb(ctl: Ctl, sim, mode: str, cur_goal, rest_goals: list, params: dict | None, best_steps: int, q_req: float, held_part: str | None, deadline: float) -> dict | None:
    import time as _t
    if _t.perf_counter() >= deadline:
        return None
    _1i = _w(ctl, sim, mode, cur_goal, rest_goals, params, max_steps=min(1200, best_steps), perturb_rng=None, held_part=held_part, deadline=deadline)
    if not _1(_1i, q_req) or _1i['steps'] >= best_steps:
        return None
    _3i = min(1200, max(_1i['steps'] + 60, best_steps + 30))
    _0i = 1009 + int(ctl.env.step_count) * 31
    for k in range(3):
        if _t.perf_counter() >= deadline:
            return None
        rng = np.random.default_rng(_0i + k * 7)
        _2i = _w(ctl, sim, mode, cur_goal, rest_goals, params, max_steps=_3i, perturb_rng=rng, held_part=held_part, deadline=deadline)
        if not _1(_2i, q_req):
            return None
    return _1i

def _9(ctl: Ctl, sc: Scene, mode: str, cur_goal, rem_goals: list, ordered: bool, cur_params: dict | None, rem_boundaries: int) -> tuple[list, dict | None]:
    import time as _t
    _aj = float(os.environ.get('RC_PHASE_SEARCH_BUDGET', '26.0'))
    used = float(getattr(ctl, 'search_time_s', 0.0))
    left = min(_aj - used, _5(ctl.env))
    if mode == 'place' and os.environ.get('RC_PS_PRESETS_ONLY', '0') == '1':
        return (list(rem_goals), cur_params)
    if left < 1.5:
        return (list(rem_goals), cur_params)
    _sj = _t.perf_counter()
    _dj = _sj + left
    if ctl.env.step_count == 0:
        _5i = min(left, 16.0)
    else:
        _5i = min(left, max(5.5, left / max(1, rem_boundaries) * 1.8))
    _cj = _sj + _5i
    try:
        _qj = _y(ctl)
        _ej = cur_goal.part if mode == 'place' and cur_goal is not None else None
        if _t.perf_counter() >= _cj:
            return (list(rem_goals), cur_params)
        base = _w(ctl, _qj, mode, cur_goal, rem_goals, cur_params, max_steps=1200, perturb_rng=None, held_part=_ej, deadline=_cj)
        if base.get('timed_out'):
            return (list(rem_goals), cur_params)
        _oj = 0.999
        base_ok = _1(base, _oj)
        best_order = list(rem_goals)
        best_params = cur_params
        _9i = base['steps'] if base_ok else 1200
        if mode == 'full':
            _hj = [list(rem_goals)] if os.environ.get('RC_PS_PRESETS_ONLY', '0') == '1' else _q(ctl, sc, rem_goals, ordered)
            if base_ok:
                _mj = ('clean_fast', 'speed_only', 'fast_prec')
            elif base['ok'] and base['quality'] < _oj:
                _mj = ('fast_prec', 'safe_prec', 'speed_only', 'clean_fast')
            else:
                _mj = ('fast_prec', 'speed_only', 'gentle_tray', 'safe_prec', 'clean_fast')
            for _kj in _mj:
                if _t.perf_counter() >= _cj:
                    break
                _ij = _j[_kj]
                if cur_params is _ij and len(_hj) <= 1:
                    continue
                _8i = None
                for _gj in _hj:
                    if _t.perf_counter() >= _cj:
                        break
                    cap = _9i if _8i is None else min(_9i, _8i[0]['steps'])
                    _fj = _w(ctl, _qj, 'full', None, _gj, _ij, max_steps=min(1200, cap), perturb_rng=None, held_part=None, deadline=_cj)
                    if _1(_fj, _oj) and _fj['steps'] < cap:
                        _8i = (_fj, _gj)
                if _8i is not None:
                    _fj, _gj = _8i
                    _rj = min(1200, max(_fj['steps'] + 60, _9i + 30))
                    _7i = 1009 + int(ctl.env.step_count) * 31
                    _4i = True
                    for k in range(3):
                        if _t.perf_counter() >= _dj:
                            _4i = False
                            break
                        rng = np.random.default_rng(_7i + k * 7)
                        _lj = _w(ctl, _qj, 'full', None, _gj, _ij, max_steps=_rj, perturb_rng=rng, held_part=None, deadline=_dj)
                        if not _1(_lj, _oj):
                            _4i = False
                            break
                    if _4i:
                        _9i = _fj['steps']
                        best_order = _gj
                        best_params = _ij
                        break
        else:
            _bj = []
            _nj = os.environ.get('RC_PS_PRESETS_ONLY', '0') == '1'
            _6i = dict(cur_params) if cur_params else dict(_j['speed_only'])
            part = sc.part(cur_goal.part)
            seat = sc.seat(cur_goal.seat) if cur_goal.seat else None
            if seat is not None and seat.kind == 'hole_vertical' and (part.shape == 'bolt'):
                if base_ok:
                    _bj.append(dict(_6i, v_free=0.54, v_near=0.48, w_bolt=2.0, bolt_high_h=0.025, bolt_pre_h=0.015, z_ups=(0.24, 0.3, 0.38, 0.46), open_steps=1, rel_hold=0, back_out=0.025, retreat_z=0.18, goal_settle=2, box_safe=True))
                else:
                    _bj.append(dict(_6i, recentre=True, rec_tol=0.0003, box_safe=True, z_ups=(0.28, 0.36, 0.44, 0.5), goal_settle=4))
                    _bj.append(_j['safe_prec'])
            elif seat is not None and seat.kind == 'hex_pocket':
                _bj.append(dict(_6i, clear=0.016, v_near=0.52, v_contact=0.2, slow_zone=0.006, nut_release_z=0.005, nut_z_pad=0.018, nut_settle=2, corner_max_n=0, open_steps=1, retreat_dz=0.025, goal_settle=2, box_safe=True))
            elif seat is not None and seat.kind == 'tray':
                if base_ok:
                    _bj.append(dict(_6i, v_free=0.54, v_near=0.5, v_contact=0.2, tray_drop=0.02, tray_drop_w=0.024, corner_max_n=0, open_steps=1, retreat_dz=0.025, goal_settle=2, box_safe=True))
                else:
                    _bj.append(_j['gentle_tray'])
            if _nj:
                _bj = []
            if not base_ok:
                for _jj in ('fast_prec', 'speed_only', 'safe_prec', 'gentle_tray', 'clean_fast'):
                    _bj.append(_j[_jj])
            for _ij in _bj:
                if _t.perf_counter() >= _cj:
                    break
                _pj = _cb(ctl, _qj, 'place', cur_goal, rem_goals, _ij, _9i, _oj, _ej, _dj)
                if _pj is not None:
                    _9i = _pj['steps']
                    best_params = _ij
                    break
        if os.environ.get('RC_PS_LOG', '0') == '1':
            name = next((k for k, v in _l if v is best_params), 'custom' if best_params else 'default')
            print(f'[ps] step {ctl.env.step_count} {mode} base ok {base_ok} steps {base['steps']} q {base['quality']:.3f} -> {name} steps {_9i} order {[g.part for g in best_order]} ({_t.perf_counter() - _sj:.1f}s)', file=sys.stderr, flush=True)
        return (best_order, best_params)
    finally:
        ctl.search_time_s = float(getattr(ctl, 'search_time_s', 0.0)) + (_t.perf_counter() - _sj)
        _k['used'] += _t.perf_counter() - _sj

def _x(ctl: Ctl, ordered: bool | None=None, goal_order: list[str] | None=None) -> None:
    env = ctl.env
    sc = Scene(env)
    goals = list(env.task.goals)
    ordered = env.task.ordered if ordered is None else ordered
    if goal_order:
        rank = {n: i for i, n in enumerate(goal_order)}
        goals.sort(key=lambda g: rank.get(g.part, len(rank)))
    elif not ordered:
        goals.sort(key=lambda g: _hb(env, sc, g))
    ctl.search_time_s = 0.0
    rem = [g for g in goals if not env._goal_ok(g)]
    _uj = None
    rem, _uj = _9(ctl, sc, 'full', None, rem, ordered, _uj, max(1, 2 * len(rem)))
    while rem:
        goal = rem.pop(0)
        for _tj in range(3):
            if env._goal_ok(goal):
                break
            try:
                with _o(ctl, _uj):
                    _xj = _ab(ctl, sc, goal, 'pick')
                if _xj:
                    _, _yj = _9(ctl, sc, 'place', goal, rem, ordered, _uj, max(1, 2 * len(rem) + 1))
                    with _o(ctl, _yj):
                        _ab(ctl, sc, goal, 'place')
                        _wj = int(_ps(ctl, 'goal_settle', 25))
                        b = env.part_body[goal.part]
                        for _ in range(_wj):
                            if np.linalg.norm(env.data.cvel[b][3:]) < 0.01:
                                break
                            ctl.hold(1)
                else:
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
        rem = [g for g in rem if not env._goal_ok(g)]
        if rem:
            rem, _uj = _9(ctl, sc, 'full', None, rem, ordered, _uj, max(1, 2 * len(rem)))
    _vj = int(_uj.get('end_hold', 10)) if _uj else 10
    ctl.hold(_vj)

def expert_generic(ctl: Ctl, ordered: bool | None=None, goal_order: list[str] | None=None) -> None:
    if _2() and (not getattr(ctl, '_in_search', False)) and _6(ctl):
        _x(ctl, ordered=ordered, goal_order=goal_order)
        return
    env = ctl.env
    sc = Scene(env)
    goals = list(env.task.goals)
    ordered = env.task.ordered if ordered is None else ordered
    if goal_order:
        rank = {n: i for i, n in enumerate(goal_order)}
        goals.sort(key=lambda g: rank.get(g.part, len(rank)))
    elif not ordered:
        goals.sort(key=lambda g: _hb(env, sc, g))
    for goal in goals:
        for _zj in range(3):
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
_u = do_goal
_f = {'bolt_to_tray': _jb, 'bolt_and_nut_to_fixture': _ib}

def run_expert(ctl: Ctl) -> dict:
    task_id = ctl.env.task.task_id
    _0j = expert_generic if _2() and (not getattr(ctl, '_in_search', False)) and _6(ctl) else _f.get(task_id, expert_generic)
    err = None
    try:
        _0j(ctl)
        while True:
            ctl.hold(1)
    except EpisodeDone:
        pass
    except ExpertFailure as exc:
        err = str(exc)
    except Exception as exc:
        err = f'{type(exc).__name__}: {exc}'
    _1j = ctl.last
    return {'success': bool(_1j.success) if _1j else False, 'score': float(_1j.score) if _1j else 0.0, 'quality': float(_1j.quality) if _1j else 0.0, 'quality_limit': _1j.quality_limit if _1j else None, 'steps': ctl.env.step_count, 'error': err, 'phases': ctl.log.phases}
if not os.environ.get('RC_NO_SKILLS'):
    try:
        import skills as _skills
        _skills.install()
    except ImportError:
        print('[experts] WARNING: skills.py not found next to experts.py; running the pre-merge expert', file=sys.stderr, flush=True)
