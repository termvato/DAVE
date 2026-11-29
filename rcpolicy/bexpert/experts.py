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
        pos, _4j = self.pose(name)
        b = self.env.part_body[name]
        return pos + _4j @ self.env.model.body_ipos[b]

    def seat(self, seat_id):
        return self.env.seats[seat_id]

    def lowest_z(self, name) -> float:
        pos, _5j = self.pose(name)
        part = self.part(name)
        if part.shape == 'bolt':
            a = _5j[:, 0]
            pts = [pos + a * part.tip_x, pos + a * (0.5 * (part.length + part.head_height))]
            r = 0.5 * part.across_flats / math.cos(math.pi / 6)
            _7j = math.sqrt(max(0.0, 1 - a[2] ** 2))
            return min((p[2] for p in pts)) - r * _7j
        _6j = _5j[:, 2]
        rad = part.across_flats / math.sqrt(3.0) if part.shape == 'nut' else 0.5 * part.outer_diameter
        _7j = math.sqrt(max(0.0, 1 - _6j[2] ** 2))
        return pos[2] - 0.5 * part.thickness * abs(_6j[2]) - rad * _7j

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

def _pick_flag(name: str) -> bool:
    """Pick speed-ups (RCP_PICK_*): off unless the env flag is '1', and always off on the real arm."""
    if os.environ.get(name, '0') != '1':
        return False
    for _vb, m in list(sys.modules.items()):
        if _vb.endswith('c2plan') and getattr(m, 'REAL', False):
            return False
    return True

def approach_from_above(ctl: Ctl, sc: Scene, p_target: np.ndarray, R: np.ndarray, grip: float, p_final: np.ndarray | None=None) -> None:
    _zb, _wb = ctl.cmd_pose()
    _0b = BLOCK_TOP + P.pad_clear + tip_depth(grip)
    _xb = _ps(ctl, 'approach_above_dz', 0.03)
    high = p_target.copy()
    if _z(sc, _zb, p_target):
        high[2] = max(p_target[2] + _xb, _0b)
    else:
        high[2] = p_target[2] + _xb
    if _zb[2] < high[2] - 0.01 and _z(sc, _zb, _zb):
        ctl.line(np.array([_zb[0], _zb[1], high[2]]), _wb, vmax=P.v_free, grip=grip)
    if not ctl.goto(high, R, grip=grip):
        safe_retreat(ctl, max(0.3, high[2]))
        if not ctl.goto(high, R, grip=grip):
            ctl.line(high, R, vmax=P.v_free, grip=grip)
    _yb = int(_ps(ctl, 'corner_max_n', 8))
    if _yb > 0 and _z(sc, high, high, 0.03):
        ctl.settle(tol=P.corner_tol, max_n=_yb)
    ctl.line(p_target if p_final is None else p_final, R, vmax=P.v_free, grip=grip)

def descend_slow(ctl: Ctl, p_goal: np.ndarray, R: np.ndarray, grip: float | None=None) -> None:
    _2b, _1b = ctl.cmd_pose()
    d = p_goal - _2b
    L = float(np.linalg.norm(d))
    if L > P.slow_zone:
        ctl.line(p_goal - d / L * P.slow_zone, R, vmax=P.v_near, grip=grip)
    ctl.line(p_goal, R, vmax=P.v_contact, grip=grip)

def grasp(ctl: Ctl, sc: Scene, name: str, p_grasp: np.ndarray, R_grasp: np.ndarray, width: float, pre_open: float=0.025) -> None:
    _7b = min(1.0, g_for_gap(width + pre_open * _ps(ctl, 'pre_open_scale', 1.0)))
    approach = R_grasp[:, 2]
    _ac = p_grasp - approach * P.approach_h
    ctl.phase(f'approach {name}')
    if os.environ.get('RCP_PICKDBG', '0') == '1' and 'step_to' not in ctl.__dict__:
        _orig_step = ctl.step_to

        def _dbg_step(q_des, grip=None):
            _orig_step(q_des, grip)
            pt, _bk = ctl.tcp()
            _ck, _ak = ctl.cmd_pose()
            e = pt - p_grasp
            print('pickdbg %s s=%d ph=%s dxy=%.1f dz=%.1f lag=%.1f jerr=%.4f g=%.3f gc=%.2f' % (name, ctl.env.step_count, ctl.log.phases[-1][1].split()[0], 1000 * float(np.linalg.norm(e[:2])), 1000 * e[2], 1000 * float(np.linalg.norm(pt - _ck)), float(np.max(np.abs(ctl.env.data.qpos[:6] - ctl.env.target))), gripper_meas(ctl), ctl.grip), file=sys.stderr, flush=True)
        ctl.step_to = _dbg_step
    blend = _pick_flag('RCP_PICK_BLEND')
    _4b = _7b
    if _pick_flag('RCP_PICK_PRECLOSE'):
        _4b = min(_7b, g_for_gap(width + float(os.environ.get('RCP_PICK_PRE_MARGIN', '0.010'))))
    if blend:
        _dc = float(os.environ.get('RCP_PICK_SLOW', str(P.slow_zone)))
        _bc = p_grasp - approach * min(_dc, P.approach_h)
        if approach[2] < -0.98:
            approach_from_above(ctl, sc, _ac, R_grasp, _7b, p_final=_bc)
        else:
            approach_from_above(ctl, sc, _ac, R_grasp, _7b)
            ctl.line(_bc, R_grasp, vmax=P.v_free, grip=_7b)
        ctl.phase(f'descend {name}')
        ctl.line(p_grasp, R_grasp, vmax=float(os.environ.get('RCP_PICK_VTOUCH', str(P.v_contact))), grip=_4b)
    else:
        approach_from_above(ctl, sc, _ac, R_grasp, _7b)
        ctl.phase(f'descend {name}')
        if _4b != _7b:
            d = p_grasp - _ac
            L = float(np.linalg.norm(d))
            if L > P.slow_zone:
                ctl.line(p_grasp - d / L * P.slow_zone, R_grasp, vmax=P.v_near, grip=_7b)
            ctl.line(p_grasp, R_grasp, vmax=P.v_contact, grip=_4b)
        else:
            descend_slow(ctl, p_grasp, R_grasp, _7b)
    gs = int(_ps(ctl, 'grasp_settle', 6))
    if gs > 0:
        _cc = float(os.environ.get('RCP_PICK_SETTLE_TOL', '0.0045')) if _pick_flag('RCP_PICK_SETTLE') else 0.003
        ctl.settle(tol=_cc, max_n=gs)
    ctl.phase(f'close {name}')
    if _pick_flag('RCP_PICK_CLOSE'):
        _9b = int(os.environ.get('RCP_PICK_CLOSE_MIN', '3'))
        _3b = _8b = gripper_meas(ctl)
        still = 0
        for k in range(P.close_steps):
            ctl.hold(1, grip=0.0)
            _6b = gripper_meas(ctl)
            still = still + 1 if abs(_6b - _8b) < 0.004 and _6b < _3b - 0.01 else 0
            _8b = _6b
            if k + 1 >= _9b and still >= 2 and (_6b > 0.08) and (name in ctl.env._contact_parts()):
                break
    else:
        ctl.hold(_real_hold('RCP_REALCLOSE', P.close_steps), grip=0.0)
    _5b = ctl.env._obs().gripper if False else gripper_meas(ctl)
    if _5b < 0.08:
        raise ExpertFailure(f'empty grasp on {name} (gripper {_5b:.3f})')

def gripper_meas(ctl: Ctl) -> float:
    env = ctl.env
    d = env.data
    return float(np.clip((d.qpos[env.grip_qadr] - env.grip_closed_q) / (env.grip_open_q - env.grip_closed_q), 0, 1))

def in_hand(ctl: Ctl, sc: Scene, name: str) -> tuple[np.ndarray, np.ndarray]:
    _gc, _fc = ctl.tcp()
    pos, _ec = sc.pose(name)
    return (_fc.T @ (pos - _gc), _fc.T @ _ec)

def holding(ctl: Ctl, name: str) -> bool:
    return name in ctl.env._contact_parts() and gripper_meas(ctl) > 0.08

def lift(ctl: Ctl, dz: float, v: float | None=None) -> None:
    p, _hc = ctl.cmd_pose()
    ctl.line(p + np.array([0, 0, dz]), _hc, vmax=v or P.v_near)

def _kb(p_part_target: np.ndarray, R_part_target: np.ndarray, local: tuple[np.ndarray, np.ndarray]):
    _kc, _ic = local
    _jc = R_part_target @ _ic.T
    _lc = p_part_target - _jc @ _kc
    return (_lc, _jc)

def transit_to(ctl: Ctl, p_goal: np.ndarray, R_goal: np.ndarray, z_travel: float, grip=None) -> None:
    p, _mc = ctl.cmd_pose()
    _nc = int(_ps(ctl, 'corner_max_n', 6))
    if p[2] < z_travel - 0.001:
        ctl.line(np.array([p[0], p[1], z_travel]), _mc, vmax=P.v_free, grip=grip)
        if os.environ.get('SK_BLEND', '0') != '1' and _nc > 0:
            ctl.settle(tol=P.corner_tol, max_n=_nc)
    ctl.line(np.array([p_goal[0], p_goal[1], max(z_travel, p_goal[2])]), R_goal, vmax=P.v_free, grip=grip)
    if p_goal[2] < z_travel - 0.001:
        if os.environ.get('SK_BLEND', '0') != '1' and _nc > 0:
            ctl.settle(tol=P.corner_tol, max_n=_nc)
        descend_slow(ctl, p_goal, R_goal, grip)

def safe_retreat(ctl: Ctl, z: float=0.3) -> None:
    ctl.kin.held = None
    p, _oc = ctl.cmd_pose()
    try:
        ctl.line(np.array([p[0], p[1], max(z, p[2])]), _oc, vmax=P.v_free)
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
    p, _pc = ctl.cmd_pose()
    dz = _ps(ctl, 'retreat_dz', dz)
    ctl.line(p + np.array([0, 0, dz]), _pc, vmax=P.v_free)

def bolt_grasp_pose(ctl: Ctl, sc: Scene, name: str, yaw_ref: float):
    pos, _qc = sc.pose(name)
    part = sc.part(name)
    a = _qc[:, 0]
    _tc = math.acos(min(1.0, abs(a[2])))
    _sc = float(sc.env.model.body_ipos[sc.env.part_body[name]][0])
    if _tc > math.radians(55):
        _wc = float(np.clip(_sc, part.tip_x + 0.0145, part.under_head_x - 0.0145))
        if os.environ.get('RC_THREADGRASP', '0') == '1':
            _wc = float(np.clip(part.tip_x + 0.0145, part.tip_x + 0.0145, part.under_head_x - 0.0145))
        c = pos + a * _wc
        _rc = np.array([a[0], a[1], 0.0])
        _rc /= np.linalg.norm(_rc)
        y = np.cross(np.array([0, 0, 1.0]), _rc)
        yaw = yaw_near(math.atan2(y[1], y[0]), yaw_ref)
        g = g_for_gap(part.diameter)
        _uc = 0.004
        z = _uc + tip_depth(g)
        return (np.array([c[0], c[1], z]), topdown_R(yaw), part.diameter)
    tip = pos + a * part.tip_x
    up = -a if a[2] < 0 else a
    if np.linalg.norm(a[:2]) > 0.05:
        _rc = np.array([a[0], a[1], 0.0]) / np.linalg.norm(a[:2])
        y = np.cross(np.array([0, 0, 1.0]), _rc)
        yaw = yaw_near(math.atan2(y[1], y[0]), yaw_ref)
    else:
        yaw = yaw_ref
    top = max(tip, pos + a * part.under_head_x, key=lambda p: p[2])
    along = 0.03
    c = top - up * along
    g = g_for_gap(part.diameter)
    _vc = max(top[2] - 0.045, 0.008)
    z = _vc + tip_depth(g)
    return (np.array([c[0], c[1], z]), topdown_R(yaw), part.diameter)

def place_washer(ctl: Ctl, sc: Scene, name: str, centre: np.ndarray, guide_top: float | None=None) -> None:
    part = sc.part(name)
    _4c, _yc = in_hand(ctl, sc, name)
    _2c, _zc = ctl.cmd_pose()
    _3c = _zc @ _yc[:, 2]
    _7c = np.array([0, 0, 1.0]) if _3c[2] >= 0 else np.array([0, 0, -1.0])
    axis = np.cross(_3c, _7c)
    _6c = np.linalg.norm(axis)
    _0c = np.eye(3) if _6c < 1e-06 else axis_angle_R(axis / _6c, math.atan2(_6c, float(_3c @ _7c)))
    _1c = _0c @ _zc
    _5c = centre - _1c @ _4c
    low = 0.5 * part.thickness
    _8c = max(BLOCK_TOP + P.clear + low + 0.01, (guide_top or 0) + low + 0.03) + (_5c[2] - centre[2])
    ctl.phase(f'transit {name}')
    p, _xc = ctl.cmd_pose()
    if p[2] < _8c:
        ctl.line(np.array([p[0], p[1], _8c]), _xc, vmax=P.v_free)
        if os.environ.get('SK_BLEND', '0') != '1':
            ctl.settle(tol=P.corner_tol, max_n=6)
    ctl.line(np.array([_5c[0], _5c[1], _8c]), _1c, vmax=P.v_free, wmax=P.w_bolt)
    ctl.settle(tol=0.002, max_n=20)
    _4c, _yc = in_hand(ctl, sc, name)
    _5c = centre - _1c @ _4c
    if guide_top is not None:
        above = np.array([_5c[0], _5c[1], guide_top + low + 0.01 + (_5c[2] - centre[2])])
        ctl.line(above, _1c, vmax=P.v_near)
        ctl.servo(ctl.q, tol=0.001, max_n=20)
        ctl.line(_5c, _1c, vmax=P.v_contact)
    else:
        descend_slow(ctl, _5c, _1c)
    ctl.servo(ctl.q, tol=0.001, max_n=15)
    ctl.phase(f'release {name}')
    release(ctl, 0.75)
    retreat(ctl, 0.05)

def tray_place(ctl: Ctl, sc: Scene, name: str) -> None:
    tray = sc.seat('tray')
    part = sc.part(name)
    local = in_hand(ctl, sc, name)
    _md, _9c = local
    _kd = tray.yaw + math.pi / 2
    _ld = np.array([math.cos(_kd), math.sin(_kd), 0.0])
    _fd, _ad = ctl.cmd_pose()
    _od = cur_yaw(ctl)
    if part.shape == 'bolt':
        _gd = _9c[:, 0]
        _hd = abs(_gd[2]) > 0.7
    else:
        _hd = True
    best = None
    for k in range(8):
        yaw = _od + k * math.pi / 4 - math.pi
        _dd = topdown_R(yaw)
        _bd = _dd @ _9c
        cost = abs(wrap(yaw - _od))
        if part.shape == 'bolt' and (not _hd):
            cost += 3.0 * abs(float(_bd[:, 0] @ _ld)) ** 0 - 3.0 * abs(float(_bd[:, 0] @ _ld))
        if best is None or cost < best[0]:
            best = (cost, yaw, _dd, _bd)
    _ed, yaw, _dd, _bd = best
    drop = _ps(ctl, 'tray_drop_w', 0.025) if part.shape == 'washer' else _ps(ctl, 'tray_drop', 0.012)
    if part.shape == 'bolt' and _hd:
        _id = _ad @ _9c[:, 0]
        target = np.array([0.0, 0.0, -1.0]) if _id[2] < 0 else np.array([0.0, 0.0, 1.0])
        axis = np.cross(_id, target)
        s = np.linalg.norm(axis)
        _cd = np.eye(3) if s < 1e-06 else axis_angle_R(axis / s, math.atan2(s, float(_id @ target)))
        _dd = _cd @ _ad
        _bd = _dd @ _9c
        drop = 0.008
    drop += _real_extra('RCP_TRAYDROP')
    _jd = _md
    if part.shape == 'bolt':
        _jd = _md
    _nd = np.array([tray.xy[0], tray.xy[1], 0.0]) - _dd @ _jd
    pts = _lb(part, _bd)
    low = min((float(q[2]) for q in pts)) + float((_dd @ _jd)[2])
    _nd[2] = tray.floor_z + drop - low
    _pd = BLOCK_TOP + P.clear - low
    ctl.phase(f'transit {name}')
    transit_to(ctl, _nd, _dd, _pd)
    ctl.phase(f'release {name}')
    release(ctl)

def _lb(part, R_part) -> list[np.ndarray]:
    out = []
    if part.shape == 'bolt':
        a = R_part[:, 0]
        _rd = R_part[:, 1]
        _sd = R_part[:, 2]
        _td = 0.5 * part.across_flats / math.cos(math.pi / 6)
        _ud = 0.5 * part.diameter
        for x, r in ((part.tip_x, _ud), (0.5 * (part.length + part.head_height), _td), (part.under_head_x, _td)):
            for t in np.linspace(0, 2 * math.pi, 12, endpoint=False):
                out.append(a * x + r * (math.cos(t) * _rd + math.sin(t) * _sd))
    else:
        _qd = R_part[:, 2]
        _rd, _sd = (R_part[:, 0], R_part[:, 1])
        rad = part.across_flats / math.sqrt(3.0) if part.shape == 'nut' else 0.5 * part.outer_diameter
        for h in (-0.5 * part.thickness, 0.5 * part.thickness):
            for t in np.linspace(0, 2 * math.pi, 12, endpoint=False):
                out.append(_qd * h + rad * (math.cos(t) * _rd + math.sin(t) * _sd))
    return out

def pick_bolt(ctl: Ctl, sc: Scene, name: str) -> None:
    p, _vd, w = bolt_grasp_pose(ctl, sc, name, cur_yaw(ctl))
    grasp(ctl, sc, name, p, _vd, w)
    lift(ctl, P.lift_h)
    if not holding(ctl, name):
        raise ExpertFailure(f'{name} dropped on lift')

def pick_washer(ctl: Ctl, sc: Scene, name: str) -> None:
    pos, _wd = sc.pose(name)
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
    for _xd in range(3):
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
    _0d, R_now = ctl.cmd_pose()
    if not by_joint:
        order = sorted(range(len(candidates)), key=lambda i: rot_angle(candidates[i][1], R_now))
        for i in order:
            _1d, _yd = candidates[i]
            q = feasible(ctl, _1d, _yd)
            if q is None:
                continue
            if check_also is not None and (not check_also(i, q)):
                continue
            return i
        return None
    _2d = []
    for i, (_1d, _yd) in enumerate(candidates):
        q = feasible(ctl, _1d, _yd)
        if q is None:
            continue
        _2d.append((float(np.max(np.abs(q - ctl.q))), i, q))
    for _zd, i, q in sorted(_2d, key=lambda t: t[0]):
        if check_also is None or check_also(i, q):
            return i
    return None

def is_on_edge(sc: Scene, name: str) -> bool:
    _4d, _3d = sc.pose(name)
    return abs(_3d[2, 2]) < 0.6

def topple_nut(ctl: Ctl, sc: Scene, name: str) -> None:
    pos, _5d = sc.pose(name)
    part = sc.part(name)
    n = np.array([_5d[0, 2], _5d[1, 2], 0.0])
    n /= np.linalg.norm(n)
    fp = sc.env.fixture_pose

    def clearance(nn):
        start = pos[:2] - nn[:2] * (0.5 * part.thickness + 0.012)
        _8j = pos[:2] + nn[:2] * (0.5 * part.across_flats + 0.01)
        return min(fp.distance(start) - 0.02, fp.distance(_8j))
    if clearance(-n) > clearance(n):
        n = -n
    yaw = yaw_near(math.atan2(n[1], n[0]), cur_yaw(ctl))
    _6d = topdown_R(yaw)
    _8d = pos[2] + 0.5 * part.across_flats - P.topple_frac * part.across_flats
    start = pos - n * (0.5 * part.thickness + 0.012)
    _7d = _8d + tip_depth(0.0)
    ctl.phase(f'topple {name}')
    approach_from_above(ctl, sc, np.array([start[0], start[1], _7d + 0.03]), _6d, 0.0)
    descend_slow(ctl, np.array([start[0], start[1], _7d]), _6d, 0.0)
    end = pos + n * (0.5 * part.thickness + P.topple_stroke)
    ctl.line(np.array([end[0], end[1], _7d]), _6d, vmax=P.topple_v, grip=0.0)
    lift(ctl, 0.05, v=P.v_free)
    ctl.hold(6, grip=1.0)

def pick_nut(ctl: Ctl, sc: Scene, name: str) -> None:
    pos, _9d = sc.pose(name)
    part = sc.part(name)
    _be = math.atan2(_9d[1, 0], _9d[0, 0])
    yaw = yaw_near(_be, cur_yaw(ctl), math.pi / 3)
    g = g_for_gap(part.across_flats)
    top = pos[2] + 0.5 * part.thickness
    _ae = top - 0.011
    p = np.array([pos[0], pos[1], _ae + tip_depth(g)])
    grasp(ctl, sc, name, p, topdown_R(yaw), part.across_flats, pre_open=0.022)
    lift(ctl, _ps(ctl, 'lift_nut', 0.05), v=P.v_free)
    if not holding(ctl, name):
        raise ExpertFailure(f'{name} dropped on lift')

def _nb(ctl: Ctl, sc: Scene, name: str) -> None:
    pos, _ce = sc.pose(name)
    part = sc.part(name)
    _de = _ce[:, 2]
    yaw = yaw_near(math.atan2(_de[1], _de[0]), cur_yaw(ctl))
    g = g_for_gap(part.thickness)
    _ee = pos[2] - float(os.environ.get('RC_NUT_EDGE_TIPDOWN', '0.004'))
    p = np.array([pos[0], pos[1], _ee + tip_depth(g)])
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
        _fe = tray.yaw + math.pi / 2
        ld = np.array([math.cos(_fe), math.sin(_fe)])
        c = np.asarray(tray.xy, float)[:2]
        end = max(0.0, float(tray.half[1]) - part.across_flats / math.sqrt(3.0) - 0.012)
        others = [np.asarray(sc.pose(n)[0], float)[:2] for n in sc.env._parts if n != name and tray.in_tray(sc.pose(n)[0])]
        if not others:
            return sc
        best = max((0.0, end, -end), key=lambda o: min((np.linalg.norm(q - (c + ld * o)) for q in others)))
        xy = c + ld * best
        seat2 = dataclasses.replace(tray, xy=type(tray.xy)(xy) if isinstance(tray.xy, tuple) else xy)
        _ge = copy.copy(sc)
        _ge.seat = lambda sid, _s=sc.seat: seat2 if sid == 'tray' else _s(sid)
        return _ge
    except Exception:
        return sc

def place_nut(ctl: Ctl, sc: Scene, name: str, seat_id: str) -> None:
    seat = sc.seat(seat_id)
    part = sc.part(name)
    _me, _he = in_hand(ctl, sc, name)
    _oe = seat.floor_z + 0.5 * part.thickness + _ps(ctl, 'nut_release_z', 0.002)
    _ke = []
    for k in range(6):
        for flip in (np.eye(3), _FLIP_X):
            _ie = Rz(seat.flat_normal_yaw + k * math.pi / 3) @ flip
            _je = _ie @ _he.T
            _ne = np.array([seat.xy[0], seat.xy[1], _oe]) - _je @ _me
            _ke.append((_ne, _je))
    i = choose_tool(ctl, _ke)
    if i is None:
        raise ExpertFailure('no feasible nut placement')
    _ne, _je = _ke[i]
    _pe = max(_ne[2] + _ps(ctl, 'nut_z_pad', 0.04), BLOCK_TOP + P.clear + (_ne[2] - _oe) + 0.5 * part.thickness)
    ctl.phase(f'transit {name}')
    transit_to(ctl, _ne, _je, _pe)
    _le = int(_ps(ctl, 'nut_settle', 8))
    if _le > 0:
        ctl.settle(tol=0.002, max_n=_le)
    ctl.phase(f'release {name}')
    release(ctl, 0.75)
    retreat(ctl, 0.05)

def lay_down_leaning_bolt(ctl: Ctl, sc: Scene, name: str) -> None:
    pos, _qe = sc.pose(name)
    part = sc.part(name)
    p, _we, w = bolt_grasp_pose(ctl, sc, name, cur_yaw(ctl))
    grasp(ctl, sc, name, p, _we, w)
    lift(ctl, 0.03, v=P.v_near)
    if not holding(ctl, name):
        raise ExpertFailure(f'{name} dropped while lifting to lay it down')
    _7e, _re = in_hand(ctl, sc, name)
    _5e = sc.pose(name)[0] + sc.pose(name)[1][:, 0] * part.head_local_x
    fix = np.array([sc.env.fixture_pose.x, sc.env.fixture_pose.y])
    others = [sc.pose(n)[0][:2] for n in sc.env.part_body if n != name and (not n.startswith('clutter') or n in sc.env.active_clutter)]
    L = part.length + part.head_height
    away = (_5e[:2] - fix) / max(1e-06, np.linalg.norm(_5e[:2] - fix))
    side = np.array([-away[1], away[0]])
    best = None
    for r in (0.06, 0.1, 0.14):
        for _6e in (0.0, -0.06, 0.06):
            head = _5e[:2] + away * r + side * _6e
            for k in range(12):
                ang = k * math.pi / 6
                d = np.array([math.cos(ang), math.sin(ang), 0.0])
                seg = [head + d[:2] * t for t in np.linspace(0, L + 0.01, 6)]
                clear = min((sc.env.fixture_pose.distance(q) for q in seg))
                _2e = min([min((np.linalg.norm(q - o) for q in seg)) for o in others] or [1.0])
                reach = max((np.linalg.norm(q) for q in seg))
                if clear < 0.05 or _2e < 0.05 or reach > 0.92:
                    continue
                ok = tilted_grasp_feasible(ctl, part, head, d)
                score = min(clear, 0.12) + min(_2e, 0.12) - 0.3 * r + (1.0 if ok else 0.0)
                if best is None or score > best[0]:
                    best = (score, d, head)
    if best is None:
        raise ExpertFailure('no free place to lay the bolt down')
    _ze, d, head = best
    ctl.laydown_plan = (head.copy(), d.copy())
    theta = math.radians(float(os.environ.get('SK_LAYTHETA', '50')))
    _0e = -math.cos(theta) * np.array([0, 0, 1.0]) - math.sin(theta) * d
    _te = None
    _ye, _se = ctl.cmd_pose()
    _1e = _se @ _re[:, 0]
    axis = np.cross(_1e, _0e)
    _af = np.linalg.norm(axis)
    _ve = np.eye(3) if _af < 1e-06 else axis_angle_R(axis / _af, math.atan2(_af, float(_1e @ _0e)))
    _xe = _ve @ _se
    _te = _xe @ _re
    _4e = _7e + _re @ np.array([part.head_local_x, 0, 0])
    _9e = 0.5 * part.across_flats
    _3e = np.array([head[0], head[1], _9e + 0.004])
    _8e = _3e - _xe @ _4e
    ctl.phase(f'laydown {name}')
    if not ctl.goto(_8e + np.array([0, 0, 0.03]), _xe, check_parts=False):
        ctl.line(_8e + np.array([0, 0, 0.03]), _xe, vmax=P.v_near)
    ctl.line(_8e, _xe, vmax=P.v_near)
    ctl.hold(4, grip=1.0)
    lift(ctl, 0.05, v=P.v_free)
    ctl.hold(6)
    _ye, _ue = sc.pose(name)
    if abs(_ue[2, 0]) > 0.3:
        push_over(ctl, sc, name, d)

def push_over(ctl: Ctl, sc: Scene, name: str, d: np.ndarray) -> None:
    pos, _bf = sc.pose(name)
    part = sc.part(name)
    a = _bf[:, 0]
    ends = [pos + a * part.tip_x, pos + a * part.head_local_x]
    top = max(ends, key=lambda p: p[2])
    yaw = yaw_near(math.atan2(d[1], d[0]), cur_yaw(ctl))
    _cf = topdown_R(yaw)
    z = max(top[2] - 0.012, 0.012) - 0.006 + tip_depth(0.0)
    start = top - d * 0.03
    ctl.phase(f'push over {name}')
    if not ctl.goto(np.array([start[0], start[1], z + 0.05]), _cf, grip=0.0):
        ctl.line(np.array([start[0], start[1], z + 0.05]), _cf, vmax=P.v_free, grip=0.0)
    ctl.line(np.array([start[0], start[1], z]), _cf, vmax=P.v_near, grip=0.0)
    end = top + d * 0.05
    ctl.line(np.array([end[0], end[1], z]), _cf, vmax=0.2, grip=0.0)
    lift(ctl, 0.05, v=P.v_free)
    ctl.hold(8, grip=1.0)

def tilted_grasp_feasible(ctl: Ctl, part, head_xy: np.ndarray, d: np.ndarray) -> bool:
    _df = _e
    h = -d
    _ef = np.array([0, 0, 1.0])
    y = np.cross(_ef, h)
    approach = -math.cos(_df) * _ef - math.sin(_df) * h
    x = np.cross(y, approach)
    Rg = np.column_stack([x, y, approach])
    L = part.length + part.head_height
    tip = np.array([head_xy[0], head_xy[1], 0.0]) + d * L
    T = tip + h * bolt_corner(part)
    T[2] = _b + 0.0135 * math.sin(_df)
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
    pos, _ff = sc.pose(name)
    part = sc.part(name)
    _kf = _ff[:, 0]
    h = np.array([_kf[0], _kf[1], 0.0])
    h /= np.linalg.norm(h)
    _sf = np.array([0, 0, 1.0])
    y = np.cross(_sf, h)
    _qf = 1.0 if toward_head else -1.0
    approach = -math.cos(phi) * _sf + _qf * math.sin(phi) * h
    x = np.cross(y, approach)
    _hf = np.column_stack([x, y, approach])
    tip = pos + _kf * part.tip_x
    T = tip + _kf * corner_s
    T[2] = _b + 0.0135 * math.sin(phi)
    g = g_for_gap(part.diameter)
    _pf = T - approach * tip_depth(g)
    _mf = [(_pf, _hf), (_pf, _hf @ np.diag([-1.0, -1.0, 1.0]))]
    if flip is not None:
        _mf = [_mf[flip]]
    i = choose_tool(ctl, _mf)
    if i is None:
        for _of in (math.radians(5), -math.radians(5), math.radians(10), -math.radians(10)):
            for _nf in (0.0, -0.004, 0.004):
                ph = phi + _of
                _lf = -math.cos(ph) * _sf + _qf * math.sin(ph) * h
                _rf = np.cross(y, _lf)
                _gf = np.column_stack([_rf, y, _lf])
                _jf = tip + _kf * (corner_s + _nf)
                _jf[2] = _b + 0.0135 * math.sin(ph)
                p2 = _jf - _lf * tip_depth(g)
                _mf = [(p2, _gf), (p2, _gf @ np.diag([-1.0, -1.0, 1.0]))]
                if flip is not None:
                    _mf = [_mf[flip]]
                i = choose_tool(ctl, _mf)
                if i is not None:
                    break
            if i is not None:
                break
    if i is None:
        raise ExpertFailure('no feasible tilted bolt grasp')
    _pf, _hf = _mf[i]
    grasp(ctl, sc, name, _pf, _hf, part.diameter, pre_open=0.02)
    p, _if = ctl.cmd_pose()
    ctl.line(p + np.array([0, 0, _ps(ctl, 'lift_bolt', 0.05)]), _if, vmax=P.v_near)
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
    _3f = float(pts['under_head'][2]) + part.head_height
    _0f, _tf = sc.pose(name)
    y = np.array([_tf[0, 1], _tf[1, 1], 0.0])
    if np.linalg.norm(y) < 0.001:
        y = np.array([1.0, 0, 0])
    yaw = yaw_near(math.atan2(y[1], y[0]), cur_yaw(ctl), math.pi / 3)
    _xf = topdown_R(yaw)
    g = g_for_gap(part.across_flats)
    _ag = max(_3f - part.head_height + 0.0005, face + 0.0015)
    if _3f - _ag < 0.0035:
        raise ExpertFailure('head too low to grip')
    c = pts['head']
    _7f = np.array([c[0], c[1], _ag + tip_depth(g)])
    ctl.phase(f'reseat {name}')
    grasp(ctl, sc, name, _7f, _xf, part.across_flats, pre_open=0.02)
    _5f, _vf = ctl.cmd_pose()
    ctl.line(_5f + np.array([0, 0, 0.003]), _vf, vmax=P.v_contact)
    ctl.settle(tol=0.002, max_n=8)
    _4f, _uf = in_hand(ctl, sc, name)
    _1f, _zf = ctl.tcp()
    _2f = _zf @ _uf[:, 0]
    ang = math.acos(min(1.0, float(_2f[2])))
    _yf = _vf
    if ang > math.radians(0.3):
        axis = np.cross(_2f, np.array([0, 0, 1.0]))
        _yf = axis_angle_R(axis / np.linalg.norm(axis), ang) @ _vf
    _wf = _yf @ _uf
    _9f = np.array([seat.xy[0], seat.xy[1], rest + 0.001])
    _6f = _9f - _wf @ np.array([part.under_head_x, 0, 0])
    _8f = _6f - _yf @ _4f
    ctl.line(_8f + np.array([0, 0, 0.002]), _yf, vmax=P.v_contact)
    ctl.servo(ctl.q, tol=0.001, max_n=15)
    ctl.line(_8f, _yf, vmax=0.03)
    ctl.settle(tol=0.001, max_n=6)
    ctl.phase(f'release {name}')
    release(ctl, 0.6)
    retreat(ctl, 0.05)

def insert_bolt(ctl: Ctl, sc: Scene, name: str, seat_id: str, on: str='') -> None:
    seat = sc.seat(seat_id)
    part = sc.part(name)
    if not holding(ctl, name):
        raise ExpertFailure(f'{name} not in hand before insertion')
    _qg, _cg = in_hand(ctl, sc, name)
    ctl.kin.held = (name, _qg, _cg)
    ctl.kin.held_ok = {sc.env.part_body[on]} if on else set()
    cands, pres = ([], [])
    for k in range(24):
        _fg = Rz(k * math.pi / 12) @ _HEAD_UP
        _gg = _fg @ _cg.T
        _pg = sc.part(on).thickness if on else 0.0
        _0g = np.array([seat.xy[0], seat.xy[1], seat.top_z + _pg - bolt_tip_depth(part)])
        _tg = _0g - _fg @ np.array([part.tip_x, 0, 0])
        _ug = _tg - _gg @ _qg
        cands.append((_ug, _gg))
        pres.append(_ug + np.array([0, 0, P.bolt_pre_h]))

    def pre_ok(i, q):
        return feasible(ctl, pres[i], cands[i][1], q) is not None
    i = choose_tool(ctl, cands, pre_ok, by_joint=True)
    if i is None:
        raise ExpertFailure('no feasible bolt insertion pose')
    _ug, _gg = cands[i]
    pre = pres[i]
    ctl.phase(f'transit {name}')
    _sg, _eg = ctl.cmd_pose()
    high = pre + np.array([0, 0, P.bolt_high_h])
    ctl.line(np.array([_sg[0], _sg[1], max(_sg[2], P.z_safe)]), _eg, vmax=P.v_free)
    if os.environ.get('SK_BLEND', '0') != '1':
        ctl.settle(tol=P.corner_tol, max_n=6)
    _ng = sc.env.mass(name) > 0.02
    rot_step = float(os.environ.get('RC_ROTSTEP', '0.02')) if _ng else 0.049
    if not ctl.goto(high, _gg, check_parts=False, ignore=('pad',), step=rot_step):
        if not ctl.goto(high, _gg, check_parts=False, ignore=('pad',), n_check=20, step=rot_step):
            top = np.array([high[0], high[1], max(high[2], P.z_safe)])
            if not ctl.goto(top, _gg, check_parts=False, ignore=('pad',), n_check=20, step=rot_step):
                raise ExpertFailure('no collision-free path to the insertion pose')
            ctl.line(high, _gg, vmax=P.v_free)
    _xg = ctl.q
    ctl.servo(_xg, tol=P.servo_tol_high, max_n=P.servo_max_high)
    for _ in range(int(os.environ.get('RC_STRAIGHTEN', '2')) if _ng or P.straighten_all else 0):
        _qg, _cg = in_hand(ctl, sc, name)
        _lg, _jg = ctl.tcp()
        _mg = _jg @ _cg[:, 0]
        ang = math.acos(min(1.0, float(_mg[2])))
        if ang < math.radians(1.5):
            break
        axis = np.cross(_mg, np.array([0, 0, 1.0]))
        ctl.joint_move(_xg)
        _kg, _ig = ctl.kin.fk(_xg)
        _hg = axis_angle_R(axis / np.linalg.norm(axis), ang) @ _ig
        _fg = _hg @ _cg
        _0g = np.array([seat.xy[0], seat.xy[1], seat.top_z + _pg - bolt_tip_depth(part)])
        _tg = _0g - _fg @ np.array([part.tip_x, 0, 0])
        _vg = _tg - _hg @ _qg
        _wg = _vg + np.array([0, 0, P.bolt_pre_h])
        _og = _wg + np.array([0, 0, P.bolt_high_h])
        if feasible(ctl, _og, _hg, _xg) is None or feasible(ctl, _wg, _hg, _xg) is None:
            break
        pre, high, _gg, _ug = (_wg, _og, _hg, _vg)
        ctl.phase(f'straighten {name}')
        ctl.line(high, _gg, vmax=P.v_near, wmax=0.6)
        _xg = ctl.q
        ctl.servo(_xg, tol=P.servo_tol_high, max_n=P.servo_max_high)
    off = ctl.env.target - _xg
    qs = ctl.plan_line(pre, _gg, q0=_xg)
    ctl.follow([q + off for q in qs], vmax=P.v_near)
    _yg = qs[-1]
    ctl.servo(_yg, tol=P.servo_tol_pre, max_n=P.servo_max_pre)
    if not holding(ctl, name):
        raise ExpertFailure(f'{name} dropped in transit')
    _rg, _dg = in_hand(ctl, sc, name)
    _fg = _gg @ _dg
    _zg = ctl.tcp()[0] + ctl.tcp()[1] @ (_rg + _dg @ np.array([part.tip_x, 0, 0]))
    err = np.array([seat.xy[0] - _zg[0], seat.xy[1] - _zg[1], 0.0])
    if np.linalg.norm(err) > 0.012:
        err *= 0.012 / np.linalg.norm(err)
    ctl.phase(f'insert {name}')
    qs = ctl.plan_line(_ug + err, _gg, q0=_yg)
    off = ctl.env.target - _yg
    ctl.follow([q + off for q in qs], vmax=P.v_contact)
    ctl.servo(qs[-1], tol=P.servo_tol_pre, max_n=P.servo_max_ins)
    ctl.kin.held = None
    ctl.phase(f'release {name}')
    release(ctl, 0.5)
    ctl.hold(2)
    p, _bg = ctl.cmd_pose()
    try:
        ctl.line(p - _bg[:, 2] * 0.04 + np.array([0, 0, 0.02]), _bg, vmax=P.v_near)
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
    for _3g in range(3):
        if met(bolt):
            break
        try:
            _2g, _1g = sc.pose(bolt)
            if abs(_1g[2, 0]) > math.sin(math.radians(45)):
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
    for _4g in range(3):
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
    _bh, _5g = sc.pose(name)
    if abs(_5g[2, 0]) > math.sin(math.radians(45)):
        pick_bolt(ctl, sc, name)
        tray_place(ctl, sc, name)
        retreat(ctl)
        return
    try:
        pick_bolt_tilted(ctl, sc, name, toward_head=True, flip=1)
    except ExpertFailure:
        pick_bolt_tilted(ctl, sc, name, toward_head=True)
    tray = sc.seat('tray')
    _dh, _6g = in_hand(ctl, sc, name)
    ctl.kin.held = (name, _dh, _6g)
    _hh = tray.floor_z + 0.5 * (part.length + part.head_height) + 0.006
    _ch = []
    for k in range(24):
        _8g = Rz(k * math.pi / 12) @ _i
        _9g = _8g @ _6g.T
        _fh = np.array([tray.xy[0], tray.xy[1], _hh]) - _9g @ _dh
        _ch.append((_fh, _9g))
    i = choose_tool(ctl, _ch, by_joint=True)
    if i is None:
        ctl.kin.held = None
        raise ExpertFailure('no feasible pose to stand the bolt in the tray')
    _fh, _9g = _ch[i]
    ctl.phase(f'transit {name}')
    _eh, _7g = ctl.cmd_pose()
    ctl.line(np.array([_eh[0], _eh[1], max(_eh[2], P.z_safe)]), _7g, vmax=P.v_free)
    high = _fh + np.array([0, 0, 0.06])
    _gh = float(os.environ.get('SK_STANDSTEP', '0.02'))
    if not ctl.goto(high, _9g, check_parts=False, ignore=('pad',), step=_gh):
        top = np.array([high[0], high[1], max(0.4, high[2])])
        if not ctl.goto(top, _9g, check_parts=False, ignore=('pad',), step=_gh):
            ctl.line(top, _9g, vmax=P.v_free, wmax=0.6)
        ctl.line(high, _9g, vmax=P.v_near)
    ctl.settle(tol=0.003, max_n=12)
    descend_slow(ctl, _fh, _9g)
    ctl.settle(tol=0.002, max_n=10)
    ctl.kin.held = None
    ctl.phase(f'release {name}')
    release(ctl, 0.6)
    p, _ah = ctl.cmd_pose()
    try:
        ctl.line(p - _ah[:, 2] * 0.04 + np.array([0, 0, 0.02]), _ah, vmax=P.v_near)
    except ExpertFailure:
        pass
    safe_retreat(ctl, 0.25)

def _ob(ctl, sc, name):
    tilt = math.radians(25)
    part = sc.part(name)
    pos, rot = sc.pose(name)
    axis = rot[:, 0]
    centre = pos + axis * (part.under_head_x + 0.5 * (part.tip_x - part.under_head_x))
    _ih = []
    for yaw in np.arange(12) * math.pi / 6:
        approach = np.array([math.cos(tilt) * math.cos(yaw), math.cos(tilt) * math.sin(yaw), -math.sin(tilt)])
        _jh = np.cross(axis, approach)
        _kh = np.linalg.norm(_jh)
        if _kh < 1e-08:
            continue
        _jh /= _kh
        _nh = np.column_stack((np.cross(_jh, approach), _jh, approach))
        _lh = centre - approach * (tip_depth(g_for_gap(part.diameter)) - 0.01)
        for tool in (_nh, _nh @ np.diag([-1.0, -1.0, 1.0])):
            pre = _lh - approach * P.approach_h
            q0 = feasible(ctl, pre, tool)
            if q0 is None:
                continue
            q = feasible(ctl, _lh, tool, q_seed=q0)
            if q is not None:
                _ih.append((float(np.max(np.abs(q0 - ctl.q))), _lh, tool))
    if not _ih:
        return False
    _, _lh, _mh = min(_ih, key=lambda c: c[0])
    ctl.phase(f'side shank {name}')
    grasp(ctl, sc, name, _lh, _mh, part.diameter, pre_open=0.02)
    lift(ctl, 0.07, v=P.v_near)
    if not holding(ctl, name):
        raise ExpertFailure(f'side grip lost {name}')
    return True

def _mb(ctl, sc, name, candidate):
    _ph, tool, _oh = candidate
    part = sc.part(name)
    grasp(ctl, sc, name, _ph, tool, part.diameter, pre_open=0.02)
    ctl.line(_ph + _oh, tool, vmax=P.v_near)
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
                _rh = np.cross(axis, approach)
                n = np.linalg.norm(_rh)
                if n < 0.53 or axis @ approach < -0.55:
                    continue
                _rh /= n
                _xh = centre - approach * (tip_depth(g_for_gap(part.diameter)) - 0.01)
                _th = -0.04 * approach + 0.035 * up
                pre = _xh - P.approach_h * approach
                for y in (_rh, -_rh):
                    tool = np.column_stack((np.cross(y, approach), y, approach))
                    _zh = feasible(ctl, pre, tool)
                    if _zh is None:
                        continue
                    q = feasible(ctl, _xh, tool, _zh)
                    _yh = feasible(ctl, _xh + _th, tool, q) if q is not None else None
                    if _yh is None:
                        continue
                    _wh = tool.T @ (pos + axis * part.tip_x - _xh)
                    _1h = np.array([*seat.xy, seat.top_z + 0.04])
                    _vh = math.inf
                    for k in range(8):
                        _uh = Rz(k * math.pi / 4) @ _HEAD_UP
                        _0h = _uh @ rot.T @ tool
                        dest = feasible(ctl, _1h - _0h @ _wh, _0h, _yh)
                        if dest is not None:
                            _sh = dest - _yh
                            _sh[5] = wrap(_sh[5])
                            _vh = min(_vh, np.max(np.abs(_sh)))
                    if math.isfinite(_vh):
                        _qh = np.max(np.abs(_zh - ctl.q))
                        candidates.append((_qh + _vh, _xh, tool, _th))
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
    for _2h in _eb(ctl, sc, goal)[:4]:
        result = _db(ctl, goal, side=_2h, fast=True)
        if result and result[0] == 1 and (result[1] - ctl.env.step_count <= 275):
            cost = (result[2], result[1])
            if best is None or cost < best[0]:
                best = (cost, _2h)
    if best is None:
        return False
    _fb(ctl, sc, goal, side=best[1], fast=True)
    return True

def _sb(ctl, sc, goal):
    _3h = _db(ctl, goal)
    if not _3h:
        return False
    _4h, _5h, _ = _3h
    best = None
    for flip in (None, 0, 1):
        result = _db(ctl, goal, flip=flip, fast=True)
        if result and result[0] >= _4h and (result[1] < _5h):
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
    _8h = part.shape == 'nut' and seat.kind == 'tray' and (os.environ.get('RC_NUT_EDGE_DIRECT') == '1') and is_on_edge(sc, name)
    if part.shape == 'nut' and is_on_edge(sc, name) and (not _8h):
        topple_nut(ctl, sc, name)
    if _8h:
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
        _7h, _6h = sc.pose(name)
        fast = os.environ.get('RC_B1_FAST') == '1' and (not goal.on) and _gb(sc, goal)
        if fast and os.environ.get('RC_B1_DIRECT', '1') == '1' and (_6h[2, 0] < -math.sin(math.radians(45))) and _rb(ctl, sc, goal):
            return
        side = False
        if abs(_6h[2, 0]) > math.sin(math.radians(45)):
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
    _bi = part.shape == 'nut' and seat.kind == 'tray' and (os.environ.get('RC_NUT_EDGE_DIRECT') == '1') and is_on_edge(sc, name)
    if part.shape == 'nut' and is_on_edge(sc, name) and (not _bi):
        topple_nut(ctl, sc, name)
    if _bi:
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
        _ai, _9h = sc.pose(name)
        side = False
        if abs(_9h[2, 0]) > math.sin(math.radians(45)):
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
    _ci = {'hole_vertical': 0, 'hex_pocket': 1, 'tray': 2, 'stack': 3}[kind]
    return (_ci, bool(g.on), sc.part(g.part).shape != 'washer')
_l = (('clean_fast', dict(v_free=0.52, v_near=0.45, w_bolt=1.8, topple_v=0.14, approach_h=0.035, approach_above_dz=0.015, lift_h=0.045, lift_nut=0.035, lift_bolt=0.04, clear=0.025, pad_clear=0.02, bolt_pre_h=0.018, bolt_high_h=0.035, z_ups=(0.28, 0.36, 0.44), open_steps=2, corner_tol=0.05, corner_max_n=2, rel_hold=1, back_out=0.03, retreat_dz=0.035, retreat_z=0.2, goal_settle=4, end_hold=1, top_hold=4, box_safe=True)), ('speed_only', dict(v_free=0.54, v_near=0.48, w_bolt=2.0, topple_v=0.16, open_steps=2, corner_tol=0.06, corner_max_n=1, rel_hold=1, goal_settle=3, end_hold=1, top_hold=3, box_safe=True)), ('fast_prec', dict(v_free=0.52, v_near=0.45, w_bolt=1.8, topple_v=0.14, approach_h=0.035, approach_above_dz=0.015, lift_h=0.045, lift_nut=0.035, lift_bolt=0.04, clear=0.025, pad_clear=0.02, bolt_pre_h=0.018, bolt_high_h=0.035, z_ups=(0.28, 0.36, 0.44), open_steps=2, corner_tol=0.05, corner_max_n=2, sk_final=4, sk_settle=10, rel_hold=1, back_out=0.03, retreat_dz=0.035, retreat_z=0.2, goal_settle=4, end_hold=1, top_hold=4, box_safe=True, recentre=True, rec_tol=0.0003, rec_fine=0.00012, rec_drop=0.0005)), ('safe_prec', dict(v_free=0.5, v_near=0.4, w_bolt=1.5, sk_final=4, sk_settle=10, open_steps=2, corner_max_n=2, rel_hold=1, end_hold=1, goal_settle=6, box_safe=True, recentre=True, rec_tol=0.0003, rec_fine=0.00012, rec_drop=0.0005)), ('gentle_tray', dict(v_free=0.52, v_near=0.4, v_contact=0.1, v_seat=0.08, tray_drop=0.012, tray_drop_w=0.018, open_steps=2, corner_max_n=2, goal_settle=4, end_hold=1, box_safe=True)))
_j = dict(_l)

def _2() -> bool:
    return os.environ.get('RC_PHASE_SEARCH', '0') == '1'

def _6(ctl: Ctl) -> bool:
    env = ctl.env
    _di = int(os.environ.get('RC_PS_MAXGOALS', '0'))
    if _di > 0 and len(env.task.goals) > _di:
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
    sim = getattr(ctl, '_search_env', None)
    if sim is not None:
        return sim
    from rc_engine.tasks.tabletop import TabletopEnv
    env = ctl.env
    hit = _m.get(id(env))
    if hit is not None and hit[0] is env and (getattr(hit[1], 'variant', 0) == getattr(env, 'variant', 0)) and (hit[1].model.ngeom == env.model.ngeom):
        ctl._search_env = hit[1]
        return hit[1]
    sim = TabletopEnv(env.task_def)
    sim.render = False
    sim.profile = env.profile
    sim.reset(int(getattr(env, 'variant', 0)))
    sim.enforce_safety_stop = True
    ctl._search_env = sim
    if len(_m) > 16:
        _m.clear()
    _m[id(env)] = (env, sim)
    return sim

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
    _ii, _hi = (env.data, sim.data)
    mujoco.mj_resetData(sim.model, _hi)
    spec = mujoco.mjtState.mjSTATE_FULLPHYSICS
    _fi = np.empty(mujoco.mj_stateSize(env.model, spec))
    mujoco.mj_getState(env.model, _ii, _fi, spec)
    mujoco.mj_setState(sim.model, _hi, _fi, spec)
    _hi.ctrl[:] = _ii.ctrl
    _hi.mocap_pos[:] = _ii.mocap_pos
    _hi.mocap_quat[:] = _ii.mocap_quat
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
        _mi = env.fixture_pose
        _ji = float(np.clip(perturb_rng.normal(0.0, 0.0007), -0.0012, 0.0012))
        _ki = float(np.clip(perturb_rng.normal(0.0, 0.0007), -0.0012, 0.0012))
        _li = float(np.clip(perturb_rng.normal(0.0, math.radians(0.8)), -math.radians(1.5), math.radians(1.5)))
        _ni = FixturePose(_mi.x + _ji, _mi.y + _ki, _mi.yaw + _li)
        sim.fixture_pose = _ni
        sim.seats = seats_for(sim.task.fixture_spec or FIXTURE_SPEC, _ni)
        _hi.mocap_pos[sim.fixture_mocap] = [_ni.x, _ni.y, 0.0]
        _hi.mocap_quat[sim.fixture_mocap] = _ni.quat()
        seated = {g.part for g in env.task.goals if env._goal_ok(g)}
        _gi, _ri = (math.cos(_li), math.sin(_li))
        for name, _ei in sim.part_qpos.items():
            if name.startswith('clutter') or name == held_part:
                continue
            if name in seated:
                px, py = (_hi.qpos[_ei] - _mi.x, _hi.qpos[_ei + 1] - _mi.y)
                _hi.qpos[_ei] = _ni.x + _gi * px - _ri * py
                _hi.qpos[_ei + 1] = _ni.y + _ri * px + _gi * py
                _hi.qpos[_ei + 3:_ei + 7] = _7(_hi.qpos[_ei + 3:_ei + 7], _li)
            else:
                _oi = float(np.clip(perturb_rng.normal(0.0, 0.001), -0.0015, 0.0015))
                _pi = float(np.clip(perturb_rng.normal(0.0, 0.001), -0.0015, 0.0015))
                _qi = float(np.clip(perturb_rng.normal(0.0, math.radians(1.0)), -math.radians(1.8), math.radians(1.8)))
                _hi.qpos[_ei] += _oi
                _hi.qpos[_ei + 1] += _pi
                _hi.qpos[_ei + 3:_ei + 7] = _7(_hi.qpos[_ei + 3:_ei + 7], _qi)
    mujoco.mj_forward(sim.model, _hi)
    sim._refresh_scene_kinematics()

def _8(ctl: Ctl, sc: Scene, mode: str, cur_goal, rest_goals: list) -> None:
    env = ctl.env
    _ui = int(_ps(ctl, 'goal_settle', 25))
    if mode == 'place' and cur_goal is not None:
        _ab(ctl, sc, cur_goal, 'place')
        b = env.part_body[cur_goal.part]
        for _ in range(_ui):
            if np.linalg.norm(env.data.cvel[b][3:]) < 0.01:
                break
            ctl.hold(1)
    for goal in rest_goals:
        for _si in range(2):
            if env._goal_ok(goal):
                break
            try:
                do_goal(ctl, sc, goal)
                b = env.part_body[goal.part]
                for _ in range(_ui):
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
    _ti = int(_ps(ctl, 'end_hold', 10))
    ctl.hold(_ti)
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
        _9j = orig_step(action)
        v = sim._box.speed(sim.data)
        if v > peak_v[0]:
            peak_v[0] = v
        if not _9j.done and (sim.step_count >= max_steps or peak_v[0] >= 0.52 or sim.safety_peaks.get('tcp_force_n', 0.0) >= 135.0):
            raise EpisodeDone()
        return _9j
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
    _2i = ctl.cmd_pose()[0][:2]
    _yi = {g.part: sc.pose(g.part)[0][:2] for g in rem_goals}
    _0i = {}
    for g in rem_goals:
        if g.seat and g.seat in sc.env.seats:
            _0i[g.part] = np.array(sc.seat(g.seat).xy, float)
        elif g.on:
            _0i[g.part] = sc.pose(g.on)[0][:2]
        else:
            _0i[g.part] = _yi[g.part]
    _zi = []
    for perm in itertools.permutations(rem_goals):
        if not _bb(sc, perm):
            continue
        cur = _2i
        _wi = 0.0
        for g in perm:
            p = _yi[g.part]
            s = _0i[g.part]
            _wi += float(np.linalg.norm(p - cur) + np.linalg.norm(s - p))
            cur = s
        _zi.append((_wi, list(perm)))
    _zi.sort(key=lambda x: x[0])
    out = []
    _1i = set()
    for _vi, perm in _zi[:2]:
        k = tuple((g.part for g in perm))
        if k not in _1i:
            _1i.add(k)
            out.append(perm)
    _xi = tuple((g.part for g in rem_goals))
    if _xi not in _1i:
        out.append(list(rem_goals))
    return out

def _1(r: dict, q_req: float) -> bool:
    return r['ok'] and r['quality'] >= q_req and (r['peak_force'] < 135.0) and (r['peak_flange'] < 0.52)

def _cb(ctl: Ctl, sim, mode: str, cur_goal, rest_goals: list, params: dict | None, best_steps: int, q_req: float, held_part: str | None, deadline: float) -> dict | None:
    import time as _t
    if _t.perf_counter() >= deadline:
        return None
    _4i = _w(ctl, sim, mode, cur_goal, rest_goals, params, max_steps=min(1200, best_steps), perturb_rng=None, held_part=held_part, deadline=deadline)
    if not _1(_4i, q_req) or _4i['steps'] >= best_steps:
        return None
    _6i = min(1200, max(_4i['steps'] + 60, best_steps + 30))
    _3i = 1009 + int(ctl.env.step_count) * 31
    for k in range(3):
        if _t.perf_counter() >= deadline:
            return None
        rng = np.random.default_rng(_3i + k * 7)
        _5i = _w(ctl, sim, mode, cur_goal, rest_goals, params, max_steps=_6i, perturb_rng=rng, held_part=held_part, deadline=deadline)
        if not _1(_5i, q_req):
            return None
    return _4i

def _9(ctl: Ctl, sc: Scene, mode: str, cur_goal, rem_goals: list, ordered: bool, cur_params: dict | None, rem_boundaries: int) -> tuple[list, dict | None]:
    import time as _t
    _dj = float(os.environ.get('RC_PHASE_SEARCH_BUDGET', '26.0'))
    used = float(getattr(ctl, 'search_time_s', 0.0))
    left = min(_dj - used, _5(ctl.env))
    if mode == 'place' and os.environ.get('RC_PS_PRESETS_ONLY', '0') == '1':
        return (list(rem_goals), cur_params)
    if left < 1.5:
        return (list(rem_goals), cur_params)
    _uj = _t.perf_counter()
    _gj = _uj + left
    if ctl.env.step_count == 0:
        _8i = min(left, 16.0)
    else:
        _8i = min(left, max(5.5, left / max(1, rem_boundaries) * 1.8))
    _fj = _uj + _8i
    try:
        sim = _y(ctl)
        _hj = cur_goal.part if mode == 'place' and cur_goal is not None else None
        if _t.perf_counter() >= _fj:
            return (list(rem_goals), cur_params)
        base = _w(ctl, sim, mode, cur_goal, rem_goals, cur_params, max_steps=1200, perturb_rng=None, held_part=_hj, deadline=_fj)
        if base.get('timed_out'):
            return (list(rem_goals), cur_params)
        _rj = 0.999
        base_ok = _1(base, _rj)
        best_order = list(rem_goals)
        best_params = cur_params
        _cj = base['steps'] if base_ok else 1200
        if mode == 'full':
            _kj = [list(rem_goals)] if os.environ.get('RC_PS_PRESETS_ONLY', '0') == '1' else _q(ctl, sc, rem_goals, ordered)
            if base_ok:
                _pj = ('clean_fast', 'speed_only', 'fast_prec')
            elif base['ok'] and base['quality'] < _rj:
                _pj = ('fast_prec', 'safe_prec', 'speed_only', 'clean_fast')
            else:
                _pj = ('fast_prec', 'speed_only', 'gentle_tray', 'safe_prec', 'clean_fast')
            for _nj in _pj:
                if _t.perf_counter() >= _fj:
                    break
                _lj = _j[_nj]
                if cur_params is _lj and len(_kj) <= 1:
                    continue
                _bj = None
                for _jj in _kj:
                    if _t.perf_counter() >= _fj:
                        break
                    cap = _cj if _bj is None else min(_cj, _bj[0]['steps'])
                    _ij = _w(ctl, sim, 'full', None, _jj, _lj, max_steps=min(1200, cap), perturb_rng=None, held_part=None, deadline=_fj)
                    if _1(_ij, _rj) and _ij['steps'] < cap:
                        _bj = (_ij, _jj)
                if _bj is not None:
                    _ij, _jj = _bj
                    _tj = min(1200, max(_ij['steps'] + 60, _cj + 30))
                    _aj = 1009 + int(ctl.env.step_count) * 31
                    _7i = True
                    for k in range(3):
                        if _t.perf_counter() >= _gj:
                            _7i = False
                            break
                        rng = np.random.default_rng(_aj + k * 7)
                        _oj = _w(ctl, sim, 'full', None, _jj, _lj, max_steps=_tj, perturb_rng=rng, held_part=None, deadline=_gj)
                        if not _1(_oj, _rj):
                            _7i = False
                            break
                    if _7i:
                        _cj = _ij['steps']
                        best_order = _jj
                        best_params = _lj
                        break
        else:
            _ej = []
            _qj = os.environ.get('RC_PS_PRESETS_ONLY', '0') == '1'
            _9i = dict(cur_params) if cur_params else dict(_j['speed_only'])
            part = sc.part(cur_goal.part)
            seat = sc.seat(cur_goal.seat) if cur_goal.seat else None
            if seat is not None and seat.kind == 'hole_vertical' and (part.shape == 'bolt'):
                if base_ok:
                    _ej.append(dict(_9i, v_free=0.54, v_near=0.48, w_bolt=2.0, bolt_high_h=0.025, bolt_pre_h=0.015, z_ups=(0.24, 0.3, 0.38, 0.46), open_steps=1, rel_hold=0, back_out=0.025, retreat_z=0.18, goal_settle=2, box_safe=True))
                else:
                    _ej.append(dict(_9i, recentre=True, rec_tol=0.0003, box_safe=True, z_ups=(0.28, 0.36, 0.44, 0.5), goal_settle=4))
                    _ej.append(_j['safe_prec'])
            elif seat is not None and seat.kind == 'hex_pocket':
                _ej.append(dict(_9i, clear=0.016, v_near=0.52, v_contact=0.2, slow_zone=0.006, nut_release_z=0.005, nut_z_pad=0.018, nut_settle=2, corner_max_n=0, open_steps=1, retreat_dz=0.025, goal_settle=2, box_safe=True))
            elif seat is not None and seat.kind == 'tray':
                if base_ok:
                    _ej.append(dict(_9i, v_free=0.54, v_near=0.5, v_contact=0.2, tray_drop=0.02, tray_drop_w=0.024, corner_max_n=0, open_steps=1, retreat_dz=0.025, goal_settle=2, box_safe=True))
                else:
                    _ej.append(_j['gentle_tray'])
            if _qj:
                _ej = []
            if not base_ok:
                for _mj in ('fast_prec', 'speed_only', 'safe_prec', 'gentle_tray', 'clean_fast'):
                    _ej.append(_j[_mj])
            for _lj in _ej:
                if _t.perf_counter() >= _fj:
                    break
                _sj = _cb(ctl, sim, 'place', cur_goal, rem_goals, _lj, _cj, _rj, _hj, _gj)
                if _sj is not None:
                    _cj = _sj['steps']
                    best_params = _lj
                    break
        if os.environ.get('RC_PS_LOG', '0') == '1':
            name = next((k for k, v in _l if v is best_params), 'custom' if best_params else 'default')
            print(f'[ps] step {ctl.env.step_count} {mode} base ok {base_ok} steps {base['steps']} q {base['quality']:.3f} -> {name} steps {_cj} order {[g.part for g in best_order]} ({_t.perf_counter() - _uj:.1f}s)', file=sys.stderr, flush=True)
        return (best_order, best_params)
    finally:
        ctl.search_time_s = float(getattr(ctl, 'search_time_s', 0.0)) + (_t.perf_counter() - _uj)
        _k['used'] += _t.perf_counter() - _uj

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
    _wj = None
    rem, _wj = _9(ctl, sc, 'full', None, rem, ordered, _wj, max(1, 2 * len(rem)))
    while rem:
        goal = rem.pop(0)
        for _vj in range(3):
            if env._goal_ok(goal):
                break
            try:
                with _o(ctl, _wj):
                    _zj = _ab(ctl, sc, goal, 'pick')
                if _zj:
                    _, _0j = _9(ctl, sc, 'place', goal, rem, ordered, _wj, max(1, 2 * len(rem) + 1))
                    with _o(ctl, _0j):
                        _ab(ctl, sc, goal, 'place')
                        _yj = int(_ps(ctl, 'goal_settle', 25))
                        b = env.part_body[goal.part]
                        for _ in range(_yj):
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
            rem, _wj = _9(ctl, sc, 'full', None, rem, ordered, _wj, max(1, 2 * len(rem)))
    _xj = int(_wj.get('end_hold', 10)) if _wj else 10
    ctl.hold(_xj)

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
        for _1j in range(3):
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
    _2j = expert_generic if _2() and (not getattr(ctl, '_in_search', False)) and _6(ctl) else _f.get(task_id, expert_generic)
    err = None
    try:
        _2j(ctl)
        while True:
            ctl.hold(1)
    except EpisodeDone:
        pass
    except ExpertFailure as exc:
        err = str(exc)
    except Exception as exc:
        err = f'{type(exc).__name__}: {exc}'
    _3j = ctl.last
    return {'success': bool(_3j.success) if _3j else False, 'score': float(_3j.score) if _3j else 0.0, 'quality': float(_3j.quality) if _3j else 0.0, 'quality_limit': _3j.quality_limit if _3j else None, 'steps': ctl.env.step_count, 'error': err, 'phases': ctl.log.phases}
if not os.environ.get('RC_NO_SKILLS'):
    try:
        import skills as _skills
        _skills.install()
    except ImportError:
        print('[experts] WARNING: skills.py not found next to experts.py; running the pre-merge expert', file=sys.stderr, flush=True)
