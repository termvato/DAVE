"""Task experts for bolt_to_tray and bolt_and_nut_to_fixture (privileged state, track B).

Usage (in-process):
    env = TabletopEnv(task_id); env.reset(seed); ctl = Ctl(env); run_expert(ctl)
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

from expert_lib import (Ctl, EpisodeDone, ExpertFailure, axis_angle_R, rot_angle, topdown_R, wrap)

TABLE_Z = 0.0
BLOCK_TOP = 0.115

# Gripper command -> inner pad gap (m) and pad tip depth along the approach from gripperframe (m), measured.
_G = np.array([0.0, 0.2, 0.4, 0.6, 1.0])
_GAP = np.array([0.0, 0.0106, 0.0421, 0.0725, 0.1272])
_TIP = np.array([0.1381, 0.1379, 0.1357, 0.1310, 0.1144])


def g_for_gap(w: float) -> float:
    return float(np.interp(w, _GAP, _G))


def tip_depth(g: float) -> float:
    return float(np.interp(g, _G, _TIP))


# ----------------------------------------------------------------------------- params (speed knobs)

class P:
    v_free = 1.2      # m/s cap for free-space lines (joint clamp usually binds first)
    v_near = 0.25     # m/s for approach / descent near parts
    v_place = 0.2
    approach_h = 0.06  # pre-grasp height above grasp pose
    close_steps = 7
    open_steps = 4
    lift_h = 0.08
    clear = 0.05       # part clearance over the fixture block top during transit
    corner_tol = 0.03  # rad: wait at path corners until the servo has caught up this far
    w_bolt = float(os.environ.get("RC_WBOLT", "0.6"))       # rad/s tool rotation cap while turning a bolt head-up
    bolt_pre_h = 0.03  # pre-insert: bolt tip this much above its release depth
    bolt_high_h = 0.06 # transit end point above the pre-insert pose
    z_safe = 0.32      # gripperframe height for free reconfiguration moves
    nut_first = 0      # bolt_and_nut: seat the nut first (saves one arm reconfiguration)
    servo_tol_high = 0.005
    servo_max_high = 12
    servo_tol_pre = 0.001
    servo_max_pre = 40
    servo_max_ins = 25
    pad_margin = 0.025  # bolt tip depth = grasp point - this (pads stay above the top face)
    reseat = 1         # re-grip a dropped-in bolt by its head and seat it centred (precision)
    topple_frac = 0.6
    washer_drop = 0.007  # washer bottom this far above a hole's top face at release (pads clear the face)
    topple_stroke = 0.06
    topple_v = 0.2
    straighten_all = 1 # straighten light bolts in hand too (always on for heavy ones)
    pad_clear = 0.03   # pad tips this far above the fixture top when passing over it
    slow_zone = 0.02   # last metres before a contact at v_contact
    v_contact = 0.08


# ----------------------------------------------------------------------------- part helpers

class Scene:
    def __init__(self, env):
        self.env = env

    def pose(self, name):
        return self.env.part_pose(name)

    def part(self, name):
        return self.env._parts[name].part

    def com(self, name):
        pos, R = self.pose(name)
        b = self.env.part_body[name]
        return pos + R @ self.env.model.body_ipos[b]

    def seat(self, seat_id):
        return self.env.seats[seat_id]

    def lowest_z(self, name) -> float:
        """Approximate lowest point of the part (z)."""
        pos, R = self.pose(name)
        part = self.part(name)
        if part.shape == "bolt":
            a = R[:, 0]
            pts = [pos + a * part.tip_x, pos + a * (0.5 * (part.length + part.head_height))]
            r = 0.5 * part.across_flats / math.cos(math.pi / 6)
            hz = math.sqrt(max(0.0, 1 - a[2] ** 2))
            return min(p[2] for p in pts) - r * hz
        ax = R[:, 2]
        rad = (part.across_flats / math.sqrt(3.0)) if part.shape == "nut" else 0.5 * part.outer_diameter
        hz = math.sqrt(max(0.0, 1 - ax[2] ** 2))
        return pos[2] - 0.5 * part.thickness * abs(ax[2]) - rad * hz


def yaw_near(yaw: float, ref: float, period: float = math.pi) -> float:
    """The equivalent of `yaw` (mod period) closest to ref."""
    k = round((ref - yaw) / period)
    return yaw + k * period


def cur_yaw(ctl: Ctl) -> float:
    _p, R = ctl.cmd_pose()
    y = R[:, 1]
    return math.atan2(y[1], y[0])


# ----------------------------------------------------------------------------- primitives

def _near_fixture(sc: Scene, p0: np.ndarray, p1: np.ndarray, margin: float = 0.08) -> bool:
    fp = sc.env.fixture_pose
    return any(fp.distance(p0[:2] + t * (p1[:2] - p0[:2])) < margin for t in np.linspace(0, 1, 9))


def _ps(ctl: Ctl, key: str, default):
    ps = getattr(ctl, "_ps", None)
    return default if ps is None else ps.get(key, default)


def approach_from_above(ctl: Ctl, sc: Scene, p_target: np.ndarray, R: np.ndarray, grip: float) -> None:
    """Free move to p_target, coming down vertically; over or near the fixture the pads first clear its top
    (contact with the block edge costs hundreds of newtons of TCP force)."""
    p_now, _R = ctl.cmd_pose()
    z_clear = BLOCK_TOP + P.pad_clear + tip_depth(grip)
    above_dz = _ps(ctl, "approach_above_dz", 0.03)
    near_fix = _near_fixture(sc, p_now, p_target)
    high = p_target.copy()
    if near_fix:
        high[2] = max(p_target[2] + above_dz, z_clear)
    elif _ps(ctl, "p2_fast", False):
        high[2] = p_target[2]
    else:
        high[2] = p_target[2] + above_dz
    if p_now[2] < high[2] - 0.01 and _near_fixture(sc, p_now, p_now):
        ctl.line(np.array([p_now[0], p_now[1], high[2]]), _R, vmax=P.v_free, grip=grip)
    if not ctl.goto(high, R, grip=grip):
        safe_retreat(ctl, max(0.30, high[2]))
        if not ctl.goto(high, R, grip=grip):
            ctl.line(high, R, vmax=P.v_free, grip=grip)
    if high[2] > p_target[2] + 1e-4:
        cn = int(_ps(ctl, "corner_max_n", 8))
        if cn > 0 and _near_fixture(sc, high, high, 0.03):
            ctl.settle(tol=P.corner_tol, max_n=cn)  # no corner cutting down onto the block edge
        ctl.line(p_target, R, vmax=P.v_free, grip=grip)


def descend_slow(ctl: Ctl, p_goal: np.ndarray, R: np.ndarray, grip: float | None = None) -> None:
    """Approach a contact: normal speed, then the last `slow_zone` metres at `v_contact`."""
    p_now, _R = ctl.cmd_pose()
    d = p_goal - p_now
    L = float(np.linalg.norm(d))
    if L > P.slow_zone:
        ctl.line(p_goal - d / L * P.slow_zone, R, vmax=P.v_near, grip=grip)
    ctl.line(p_goal, R, vmax=P.v_contact, grip=grip)


def grasp(ctl: Ctl, sc: Scene, name: str, p_grasp: np.ndarray, R_grasp: np.ndarray, width: float,
          pre_open: float = 0.025) -> None:
    """Pre-shape, approach from above along the tool axis, descend, close, check."""
    g_open = min(1.0, g_for_gap(width + pre_open * _ps(ctl, "pre_open_scale", 1.0)))
    approach = R_grasp[:, 2]
    p_pre = p_grasp - approach * P.approach_h
    ctl.phase(f"approach {name}")
    approach_from_above(ctl, sc, p_pre, R_grasp, g_open)
    ctl.phase(f"descend {name}")
    descend_slow(ctl, p_grasp, R_grasp, g_open)
    gs = int(_ps(ctl, "grasp_settle", 6))
    if gs > 0:
        ctl.settle(tol=0.003, max_n=gs)
    ctl.phase(f"close {name}")
    ctl.hold(P.close_steps, grip=0.0)
    g_meas = ctl.env._obs().gripper if False else gripper_meas(ctl)
    if g_meas < 0.08:
        raise ExpertFailure(f"empty grasp on {name} (gripper {g_meas:.3f})")


def gripper_meas(ctl: Ctl) -> float:
    env = ctl.env
    d = env.data
    return float(np.clip((d.qpos[env.grip_qadr] - env.grip_closed_q) / (env.grip_open_q - env.grip_closed_q), 0, 1))


def in_hand(ctl: Ctl, sc: Scene, name: str) -> tuple[np.ndarray, np.ndarray]:
    """Part pose in the gripperframe (actual): (p_local, R_local)."""
    pg, Rg = ctl.tcp()
    pos, R = sc.pose(name)
    return Rg.T @ (pos - pg), Rg.T @ R


def holding(ctl: Ctl, name: str) -> bool:
    return name in ctl.env._contact_parts() and gripper_meas(ctl) > 0.08


def lift(ctl: Ctl, dz: float, v: float | None = None) -> None:
    p, R = ctl.cmd_pose()
    ctl.line(p + np.array([0, 0, dz]), R, vmax=v or P.v_near)


def gf_for_part(p_part_target: np.ndarray, R_part_target: np.ndarray, local: tuple[np.ndarray, np.ndarray]):
    """Gripperframe pose that puts the part at (p_part_target, R_part_target) given its in-hand pose."""
    p_l, R_l = local
    Rg = R_part_target @ R_l.T
    pg = p_part_target - Rg @ p_l
    return pg, Rg


def transit_to(ctl: Ctl, p_goal: np.ndarray, R_goal: np.ndarray, z_travel: float, grip=None) -> None:
    """Up to z_travel, across, down to p_goal (lines)."""
    p, R = ctl.cmd_pose()
    cn = int(_ps(ctl, "corner_max_n", 6))
    if p[2] < z_travel - 1e-3:
        ctl.line(np.array([p[0], p[1], z_travel]), R, vmax=P.v_free, grip=grip)
        if os.environ.get("SK_BLEND", "0") != "1" and not _ps(ctl, "p2_fast", False) and not _ps(ctl, "transit_blend_up", False) and cn > 0:
            ctl.settle(tol=P.corner_tol, max_n=cn)  # no corner cutting over the block edge
    ctl.line(np.array([p_goal[0], p_goal[1], max(z_travel, p_goal[2])]), R_goal, vmax=P.v_free, grip=grip)
    if p_goal[2] < z_travel - 1e-3:
        if os.environ.get("SK_BLEND", "0") != "1" and cn > 0:
            ctl.settle(tol=P.corner_tol, max_n=cn)
        descend_slow(ctl, p_goal, R_goal, grip)


def safe_retreat(ctl: Ctl, z: float = 0.30) -> None:
    """Up to a safe height; if the straight line has no IK, a joint move to a top-down pose above."""
    ctl.kin.held = None
    p, R = ctl.cmd_pose()
    try:
        ctl.line(np.array([p[0], p[1], max(z, p[2])]), R, vmax=P.v_free)
    except ExpertFailure:
        q, err = ctl.kin.ik(np.array([p[0], p[1], max(z, p[2])]), topdown_R(cur_yaw(ctl)), ctl.q, iters=200)
        ctl.joint_move(q)


def release(ctl: Ctl, width_open: float = 0.6) -> None:
    ctl.hold(P.open_steps, grip=width_open)


def retreat(ctl: Ctl, dz: float = 0.06) -> None:
    p, R = ctl.cmd_pose()
    dz = _ps(ctl, "retreat_dz", dz)
    ctl.line(p + np.array([0, 0, dz]), R, vmax=P.v_free)


# ----------------------------------------------------------------------------- grasp planners

def bolt_grasp_pose(ctl: Ctl, sc: Scene, name: str, yaw_ref: float):
    """Top-down grasp across a bolt's shank. Returns (p_gf, R_gf, width)."""
    pos, R = sc.pose(name)
    part = sc.part(name)
    a = R[:, 0]
    tilt_from_vertical = math.acos(min(1.0, abs(a[2])))
    com_x = float(sc.env.model.body_ipos[sc.env.part_body[name]][0])
    if tilt_from_vertical > math.radians(55):  # lying: grasp the shank near the centre of mass
        xs = float(np.clip(com_x, part.tip_x + 0.0145, part.under_head_x - 0.0145))
        c = pos + a * xs
        ah = np.array([a[0], a[1], 0.0])
        ah /= np.linalg.norm(ah)
        y = np.cross(np.array([0, 0, 1.0]), ah)  # closing across the shank
        yaw = yaw_near(math.atan2(y[1], y[0]), yaw_ref)
        g = g_for_gap(part.diameter)
        tip_h = 0.004
        z = tip_h + tip_depth(g)
        # the pad centre should not be above the shank centre line
        return np.array([c[0], c[1], z]), topdown_R(yaw), part.diameter
    # standing or leaning: grasp the upper shank top-down; pads closing horizontally, perpendicular to the lean
    tip = pos + a * part.tip_x
    up = -a if a[2] < 0 else a  # direction up the bolt
    if np.linalg.norm(a[:2]) > 0.05:
        ah = np.array([a[0], a[1], 0.0]) / np.linalg.norm(a[:2])
        y = np.cross(np.array([0, 0, 1.0]), ah)
        yaw = yaw_near(math.atan2(y[1], y[0]), yaw_ref)
    else:
        yaw = yaw_ref
    # grasp point: along the shank, 30 mm below its upper end
    top = max(tip, pos + a * part.under_head_x, key=lambda p: p[2])
    along = 0.03
    c = top - up * along
    g = g_for_gap(part.diameter)
    # pad tip 45 mm below the top end, but at least 8 mm above the table
    tip_z = max(top[2] - 0.045, 0.008)
    z = tip_z + tip_depth(g)
    return np.array([c[0], c[1], z]), topdown_R(yaw), part.diameter


# ----------------------------------------------------------------------------- task: bolt_to_tray

def place_washer(ctl: Ctl, sc: Scene, name: str, centre: np.ndarray, guide_top: float | None = None) -> None:
    """Put a held washer flat with its centre at `centre` (top-down gripper, any yaw), coming down vertically.
    guide_top: z of a standing shank's top the washer must pass over (descend slowly from above it)."""
    part = sc.part(name)
    p_l, R_l = in_hand(ctl, sc, name)
    _p, R_now = ctl.cmd_pose()
    a_w = R_now @ R_l[:, 2]  # washer axis, world
    tgt = np.array([0, 0, 1.0]) if a_w[2] >= 0 else np.array([0, 0, -1.0])
    axis = np.cross(a_w, tgt)
    sn = np.linalg.norm(axis)
    Rfix = np.eye(3) if sn < 1e-6 else axis_angle_R(axis / sn, math.atan2(sn, float(a_w @ tgt)))
    Rg = Rfix @ R_now
    pg = centre - Rg @ p_l
    low = 0.5 * part.thickness
    z_travel = max(BLOCK_TOP + P.clear + low + 0.01, (guide_top or 0) + low + 0.03) + (pg[2] - centre[2])
    ctl.phase(f"transit {name}")
    p, R = ctl.cmd_pose()
    if p[2] < z_travel:
        ctl.line(np.array([p[0], p[1], z_travel]), R, vmax=P.v_free)
        if os.environ.get("SK_BLEND", "0") != "1":
            ctl.settle(tol=P.corner_tol, max_n=6)
    ctl.line(np.array([pg[0], pg[1], z_travel]), Rg, vmax=P.v_free, wmax=P.w_bolt)
    ctl.settle(tol=0.002, max_n=20)
    # correct the in-hand estimate once settled, then come down
    p_l, R_l = in_hand(ctl, sc, name)
    pg = centre - Rg @ p_l
    if guide_top is not None:
        above = np.array([pg[0], pg[1], guide_top + low + 0.01 + (pg[2] - centre[2])])
        ctl.line(above, Rg, vmax=P.v_near)
        ctl.servo(ctl.q, tol=0.001, max_n=20)
        ctl.line(pg, Rg, vmax=P.v_contact)
    else:
        descend_slow(ctl, pg, Rg)
    ctl.servo(ctl.q, tol=0.001, max_n=15)
    ctl.phase(f"release {name}")
    release(ctl, 0.75)
    retreat(ctl, 0.05)


def tray_place(ctl: Ctl, sc: Scene, name: str) -> None:
    tray = sc.seat("tray")
    part = sc.part(name)
    local = in_hand(ctl, sc, name)
    p_l, R_l = local
    fy = tray.yaw + math.pi / 2  # tray long side direction (fixture y)
    long_dir = np.array([math.cos(fy), math.sin(fy), 0.0])
    _p, R_now = ctl.cmd_pose()
    yaw_now = cur_yaw(ctl)
    if part.shape == "bolt":
        a_l = R_l[:, 0]  # bolt axis in gripper frame
        a_vert = abs(a_l[2]) > 0.7  # bolt roughly along the approach: carried hanging
    else:
        a_vert = True
    # candidate gripper yaws: keep the gripper top-down; for a lying-carried bolt, put its axis along the tray.
    best = None
    for k in range(8):
        yaw = yaw_now + k * math.pi / 4 - math.pi
        Rg = topdown_R(yaw)
        R_part = Rg @ R_l
        cost = abs(wrap(yaw - yaw_now))
        if part.shape == "bolt" and not a_vert:
            cost += 3.0 * abs(float(R_part[:, 0] @ long_dir)) ** 0 - 3.0 * abs(float(R_part[:, 0] @ long_dir))
        if best is None or cost < best[0]:
            best = (cost, yaw, Rg, R_part)
    _c, yaw, Rg, R_part = best
    drop = _ps(ctl, "tray_drop_w", 0.025) if part.shape == "washer" else _ps(ctl, "tray_drop", 0.012)
    if part.shape == "bolt" and a_vert:
        # carried hanging (standing or leaning start): tilt the tool so the bolt hangs plumb, head down,
        # and set it down on its head (stable) instead of letting it topple over a tray wall.
        a_w = R_now @ R_l[:, 0]
        target = np.array([0.0, 0.0, -1.0]) if a_w[2] < 0 else np.array([0.0, 0.0, 1.0])
        axis = np.cross(a_w, target)
        s = np.linalg.norm(axis)
        Rfix = np.eye(3) if s < 1e-6 else axis_angle_R(axis / s, math.atan2(s, float(a_w @ target)))
        Rg = Rfix @ R_now
        R_part = Rg @ R_l
        drop = 0.008
    # part centre over the tray centre, lowest point ~8 mm above the floor
    centre_l = p_l
    if part.shape == "bolt":
        centre_l = p_l  # body origin = mid length
    pg = np.array([tray.xy[0], tray.xy[1], 0.0]) - Rg @ centre_l
    # lowest point of part relative to gf (in world, with this orientation)
    pts = part_extreme_points(part, R_part)
    low = min(float(q[2]) for q in pts) + float((Rg @ centre_l)[2])
    pg[2] = tray.floor_z + drop - low
    z_travel = BLOCK_TOP + P.clear - low
    ctl.phase(f"transit {name}")
    transit_to(ctl, pg, Rg, z_travel)
    ctl.phase(f"release {name}")
    release(ctl)


def part_extreme_points(part, R_part) -> list[np.ndarray]:
    """Points on the part hull relative to its body origin (world-rotated)."""
    out = []
    if part.shape == "bolt":
        a = R_part[:, 0]
        b1 = R_part[:, 1]
        b2 = R_part[:, 2]
        r_head = 0.5 * part.across_flats / math.cos(math.pi / 6)
        r_sh = 0.5 * part.diameter
        for x, r in ((part.tip_x, r_sh), (0.5 * (part.length + part.head_height), r_head),
                     (part.under_head_x, r_head)):
            for t in np.linspace(0, 2 * math.pi, 12, endpoint=False):
                out.append(a * x + r * (math.cos(t) * b1 + math.sin(t) * b2))
    else:
        ax = R_part[:, 2]
        b1, b2 = R_part[:, 0], R_part[:, 1]
        rad = (part.across_flats / math.sqrt(3.0)) if part.shape == "nut" else 0.5 * part.outer_diameter
        for h in (-0.5 * part.thickness, 0.5 * part.thickness):
            for t in np.linspace(0, 2 * math.pi, 12, endpoint=False):
                out.append(ax * h + rad * (math.cos(t) * b1 + math.sin(t) * b2))
    return out


def pick_bolt(ctl: Ctl, sc: Scene, name: str) -> None:
    p, R, w = bolt_grasp_pose(ctl, sc, name, cur_yaw(ctl))
    grasp(ctl, sc, name, p, R, w)
    lift(ctl, P.lift_h)
    if not holding(ctl, name):
        raise ExpertFailure(f"{name} dropped on lift")


def pick_washer(ctl: Ctl, sc: Scene, name: str) -> None:
    pos, R = sc.pose(name)
    part = sc.part(name)
    yaw = cur_yaw(ctl)
    g = g_for_gap(part.outer_diameter)
    z = 0.0012 + tip_depth(g)
    grasp(ctl, sc, name, np.array([pos[0], pos[1], z]), topdown_R(yaw), part.outer_diameter, pre_open=0.02)
    lift(ctl, P.lift_h)
    if not holding(ctl, name):
        raise ExpertFailure(f"{name} dropped on lift")


def expert_bolt_to_tray(ctl: Ctl) -> None:
    env = ctl.env
    sc = Scene(env)
    name = env.task.goals[0].part
    shape = sc.part(name).shape
    for attempt in range(3):
        try:
            if shape == "bolt":
                pick_bolt(ctl, sc, name)
            else:
                pick_washer(ctl, sc, name)
            tray_place(ctl, sc, name)
            retreat(ctl)
            ctl.hold(12)
            return
        except ExpertFailure as exc:
            ctl.phase(f"retry after: {exc}")
            ctl.hold(2, grip=1.0)
            retreat(ctl, 0.08)
    raise ExpertFailure("bolt_to_tray: out of attempts")


# ----------------------------------------------------------------------------- runner

# ----------------------------------------------------------------------------- task: bolt_and_nut_to_fixture

def Rz(t: float) -> np.ndarray:
    c, s = math.cos(t), math.sin(t)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


_HEAD_UP = np.array([[0, 0, -1.0], [0, 1.0, 0], [1.0, 0, 0]])  # body x -> world z (head up)
_FLIP_X = np.diag([1.0, -1.0, -1.0])


def feasible(ctl: Ctl, pg: np.ndarray, Rg: np.ndarray, q_seed: np.ndarray | None = None):
    """IK + robot-vs-world collision check. Returns q or None."""
    q_seed = ctl.q if q_seed is None else q_seed
    q, err = ctl.kin.ik(pg, Rg, q_seed, iters=120)
    if err > 0.003:
        return None
    if ctl.kin.contacts(q):
        return None
    return q


def choose_tool(ctl: Ctl, candidates: list[tuple[np.ndarray, np.ndarray]], check_also=None, by_joint: bool = False):
    """Among (pg, Rg) candidates, the feasible one needing the least tool rotation from now
    (by_joint: the least joint motion from the current target)."""
    _p, R_now = ctl.cmd_pose()
    if not by_joint:
        order = sorted(range(len(candidates)), key=lambda i: rot_angle(candidates[i][1], R_now))
        for i in order:
            pg, Rg = candidates[i]
            q = feasible(ctl, pg, Rg)
            if q is None:
                continue
            if check_also is not None and not check_also(i, q):
                continue
            return i
        return None
    scored = []
    for i, (pg, Rg) in enumerate(candidates):
        q = feasible(ctl, pg, Rg)
        if q is None:
            continue
        scored.append((float(np.max(np.abs(q - ctl.q))), i, q))
    for _c, i, q in sorted(scored, key=lambda t: t[0]):
        if check_also is None or check_also(i, q):
            return i
    return None


def is_on_edge(sc: Scene, name: str) -> bool:
    _p, R = sc.pose(name)
    return abs(R[2, 2]) < 0.6


def topple_nut(ctl: Ctl, sc: Scene, name: str) -> None:
    """A nut standing on a side flat: push its upper part along its axis so it falls onto a face."""
    pos, R = sc.pose(name)
    part = sc.part(name)
    n = np.array([R[0, 2], R[1, 2], 0.0])
    n /= np.linalg.norm(n)
    fp = sc.env.fixture_pose

    def clearance(nn):
        start = pos[:2] - nn[:2] * (0.5 * part.thickness + 0.012)
        land = pos[:2] + nn[:2] * (0.5 * part.across_flats + 0.01)
        return min(fp.distance(start) - 0.02, fp.distance(land))

    if clearance(-n) > clearance(n):
        n = -n
    yaw = yaw_near(math.atan2(n[1], n[0]), cur_yaw(ctl))
    Rg = topdown_R(yaw)
    # pad tips P.topple_frac x height below the nut's top (0.65 = the 30 mm tuned on the M30 nut)
    tip_z = pos[2] + 0.5 * part.across_flats - P.topple_frac * part.across_flats
    start = pos - n * (0.5 * part.thickness + 0.012)
    gz = tip_z + tip_depth(0.0)
    ctl.phase(f"topple {name}")
    approach_from_above(ctl, sc, np.array([start[0], start[1], gz + 0.03]), Rg, 0.0)
    descend_slow(ctl, np.array([start[0], start[1], gz]), Rg, 0.0)
    end = pos + n * (0.5 * part.thickness + P.topple_stroke)
    ctl.line(np.array([end[0], end[1], gz]), Rg, vmax=P.topple_v, grip=0.0)
    lift(ctl, 0.05, v=P.v_free)
    ctl.hold(6, grip=1.0)


def pick_nut(ctl: Ctl, sc: Scene, name: str) -> None:
    pos, R = sc.pose(name)
    part = sc.part(name)
    xyaw = math.atan2(R[1, 0], R[0, 0])  # a flat normal (body x)
    yaw = yaw_near(xyaw, cur_yaw(ctl), math.pi / 3)  # close across a pair of flats
    g = g_for_gap(part.across_flats)
    top = pos[2] + 0.5 * part.thickness
    tip_z = top - 0.011
    p = np.array([pos[0], pos[1], tip_z + tip_depth(g)])
    grasp(ctl, sc, name, p, topdown_R(yaw), part.across_flats, pre_open=0.022)
    lift(ctl, _ps(ctl, "lift_nut", 0.05), v=P.v_free)
    if not holding(ctl, name):
        raise ExpertFailure(f"{name} dropped on lift")


def pick_nut_edge(ctl: Ctl, sc: Scene, name: str) -> None:
    """RC_NUT_EDGE_DIRECT: a nut standing on a side flat, gripped top-down across its two faces (closing along
    its axis), pad tips a little below its centre; no topple first."""
    pos, R = sc.pose(name)
    part = sc.part(name)
    ax = R[:, 2]
    yaw = yaw_near(math.atan2(ax[1], ax[0]), cur_yaw(ctl))
    g = g_for_gap(part.thickness)
    tip_z = pos[2] - float(os.environ.get("RC_NUT_EDGE_TIPDOWN", "0.004"))
    p = np.array([pos[0], pos[1], tip_z + tip_depth(g)])
    grasp(ctl, sc, name, p, topdown_R(yaw), part.thickness, pre_open=0.022)
    lift(ctl, 0.05, v=P.v_free)
    if not holding(ctl, name):
        raise ExpertFailure(f"{name} dropped on lift")


def _edge_tray_scene(sc: Scene, name: str):
    """RC_NUT_EDGE_DIRECT: a nut held on edge lands standing (it is tall that way): release it over the tray spot
    (centre or either end along the long side) farthest from the parts already in the tray, not on top of one."""
    import copy
    import dataclasses
    try:
        tray = sc.seat("tray")
        part = sc.part(name)
        fy = tray.yaw + math.pi / 2
        ld = np.array([math.cos(fy), math.sin(fy)])
        c = np.asarray(tray.xy, float)[:2]
        end = max(0.0, float(tray.half[1]) - part.across_flats / math.sqrt(3.0) - 0.012)
        others = [np.asarray(sc.pose(n)[0], float)[:2] for n in sc.env._parts if n != name
                  and tray.in_tray(sc.pose(n)[0])]
        if not others:
            return sc
        best = max((0.0, end, -end), key=lambda o: min(np.linalg.norm(q - (c + ld * o)) for q in others))
        xy = c + ld * best
        seat2 = dataclasses.replace(tray, xy=type(tray.xy)(xy) if isinstance(tray.xy, tuple) else xy)
        sc2 = copy.copy(sc)
        sc2.seat = lambda sid, _s=sc.seat: seat2 if sid == "tray" else _s(sid)
        return sc2
    except Exception:  # noqa: BLE001
        return sc


def place_nut(ctl: Ctl, sc: Scene, name: str, seat_id: str) -> None:
    seat = sc.seat(seat_id)
    part = sc.part(name)
    p_l, R_l = in_hand(ctl, sc, name)
    target_z = seat.floor_z + 0.5 * part.thickness + _ps(ctl, "nut_release_z", 0.002)
    cands = []
    for k in range(6):
        for flip in (np.eye(3), _FLIP_X):
            R_part = Rz(seat.flat_normal_yaw + k * math.pi / 3) @ flip
            Rg = R_part @ R_l.T
            pg = np.array([seat.xy[0], seat.xy[1], target_z]) - Rg @ p_l
            cands.append((pg, Rg))
    i = choose_tool(ctl, cands)
    if i is None:
        raise ExpertFailure("no feasible nut placement")
    pg, Rg = cands[i]
    z_travel = max(pg[2] + _ps(ctl, "nut_z_pad", 0.04), BLOCK_TOP + P.clear + (pg[2] - target_z) + 0.5 * part.thickness)
    ctl.phase(f"transit {name}")
    transit_to(ctl, pg, Rg, z_travel)
    ns = int(_ps(ctl, "nut_settle", 8))
    if ns > 0:
        ctl.settle(tol=0.002, max_n=ns)
    ctl.phase(f"release {name}")
    release(ctl, 0.75)
    retreat(ctl, 0.05)


def lay_down_leaning_bolt(ctl: Ctl, sc: Scene, name: str) -> None:
    """A bolt standing or leaning on its head: grasp the upper shank top-down, lift, tilt the tool so the bolt
    leans 50 deg toward a free direction, set the head down and let go: it falls onto its side."""
    pos, R = sc.pose(name)
    part = sc.part(name)
    p, Rg, w = bolt_grasp_pose(ctl, sc, name, cur_yaw(ctl))
    grasp(ctl, sc, name, p, Rg, w)
    p2f = _ps(ctl, "p2_fast", False)
    lift(ctl, 0.03, v=P.v_free if (p2f and part.diameter < 0.024) else P.v_near)
    if not holding(ctl, name):
        raise ExpertFailure(f"{name} dropped while lifting to lay it down")
    p_l, R_l = in_hand(ctl, sc, name)
    head_now = sc.pose(name)[0] + sc.pose(name)[1][:, 0] * part.head_local_x
    fix = np.array([sc.env.fixture_pose.x, sc.env.fixture_pose.y])
    others = [sc.pose(n)[0][:2] for n in sc.env.part_body
              if n != name and (not n.startswith("clutter") or n in sc.env.active_clutter)]
    L = part.length + part.head_height
    away = (head_now[:2] - fix) / max(1e-6, np.linalg.norm(head_now[:2] - fix))
    side = np.array([-away[1], away[0]])
    best = None
    for r in (0.06, 0.10, 0.14):
        for lat in (0.0, -0.06, 0.06):
            head = head_now[:2] + away * r + side * lat
            for k in range(12):
                ang = k * math.pi / 6
                d = np.array([math.cos(ang), math.sin(ang), 0.0])
                seg = [head + d[:2] * t for t in np.linspace(0, L + 0.01, 6)]
                clear = min(sc.env.fixture_pose.distance(q) for q in seg)
                clear_o = min([min(np.linalg.norm(q - o) for q in seg) for o in others] or [1.0])
                reach = max(np.linalg.norm(q) for q in seg)
                if clear < 0.05 or clear_o < 0.05 or reach > 0.92:
                    continue
                # would the tilted grasp of the bolt lying there be feasible?
                ok = tilted_grasp_feasible(ctl, part, head, d)
                score = min(clear, 0.12) + min(clear_o, 0.12) - 0.3 * r + (1.0 if ok else 0.0)
                if best is None or score > best[0]:
                    best = (score, d, head)
    if best is None:
        raise ExpertFailure("no free place to lay the bolt down")
    _s, d, head = best
    ctl.laydown_plan = (head.copy(), d.copy())
    theta = math.radians(float(os.environ.get("SK_LAYTHETA", "50")))
    a_target = -math.cos(theta) * np.array([0, 0, 1.0]) - math.sin(theta) * d  # head direction, head down
    R_part = None
    _p, R_now = ctl.cmd_pose()
    a_w = R_now @ R_l[:, 0]
    axis = np.cross(a_w, a_target)
    sn = np.linalg.norm(axis)
    Rfix = np.eye(3) if sn < 1e-6 else axis_angle_R(axis / sn, math.atan2(sn, float(a_w @ a_target)))
    Rg2 = Rfix @ R_now
    R_part = Rg2 @ R_l
    head_l = p_l + R_l @ np.array([part.head_local_x, 0, 0])
    r_head = 0.5 * part.across_flats
    head_c = np.array([head[0], head[1], r_head + 0.004])
    pg = head_c - Rg2 @ head_l
    ctl.phase(f"laydown {name}")
    if not ctl.goto(pg + np.array([0, 0, 0.03]), Rg2, check_parts=False):
        ctl.line(pg + np.array([0, 0, 0.03]), Rg2, vmax=P.v_near)
    ctl.line(pg, Rg2, vmax=P.v_near)
    ctl.hold(2 if p2f else 4, grip=1.0)
    lift(ctl, 0.04 if p2f else 0.05, v=P.v_free)
    if p2f:
        for _ in range(6):
            if abs(sc.pose(name)[1][2, 0]) <= 0.3:
                break
            ctl.hold(1)
    else:
        ctl.hold(6)
    _p, Rb = sc.pose(name)
    if abs(Rb[2, 0]) > 0.3:  # balanced on its head rim: push the raised end over along d
        push_over(ctl, sc, name, d)


def push_over(ctl: Ctl, sc: Scene, name: str, d: np.ndarray) -> None:
    pos, R = sc.pose(name)
    part = sc.part(name)
    a = R[:, 0]
    ends = [pos + a * part.tip_x, pos + a * part.head_local_x]
    top = max(ends, key=lambda p: p[2])
    yaw = yaw_near(math.atan2(d[1], d[0]), cur_yaw(ctl))
    Rg = topdown_R(yaw)
    z = max(top[2] - 0.012, 0.012) - 0.006 + tip_depth(0.0)
    start = top - d * 0.03
    ctl.phase(f"push over {name}")
    p2f = _ps(ctl, "p2_fast", False)
    light = part.diameter < 0.024
    zh = z + (0.03 if p2f else 0.05)
    if not ctl.goto(np.array([start[0], start[1], zh]), Rg, grip=0.0):
        ctl.line(np.array([start[0], start[1], zh]), Rg, vmax=P.v_free, grip=0.0)
    ctl.line(np.array([start[0], start[1], z]), Rg, vmax=P.v_near, grip=0.0)
    end = top + d * 0.05
    ctl.line(np.array([end[0], end[1], z]), Rg, vmax=0.35 if (p2f and light) else 0.2, grip=0.0)
    lift(ctl, 0.03 if p2f else 0.05, v=P.v_free)
    if p2f:
        b = sc.env.part_body[name]
        for _ in range(8):
            ctl.hold(1, grip=1.0)
            if abs(sc.pose(name)[1][2, 0]) <= 0.3 and np.linalg.norm(sc.env.data.cvel[b][3:]) < 0.02:
                break
    else:
        ctl.hold(8, grip=1.0)


def tilted_grasp_feasible(ctl: Ctl, part, head_xy: np.ndarray, d: np.ndarray) -> bool:
    """Feasibility of pick_bolt_tilted for a bolt lying with its head at head_xy and its tip toward d."""
    phi = BOLT_PHI
    h = -d  # head direction
    zw = np.array([0, 0, 1.0])
    y = np.cross(zw, h)
    approach = -math.cos(phi) * zw - math.sin(phi) * h
    x = np.cross(y, approach)
    Rg = np.column_stack([x, y, approach])
    L = part.length + part.head_height
    tip = np.array([head_xy[0], head_xy[1], 0.0]) + d * L
    T = tip + h * bolt_corner(part)
    T[2] = BOLT_PAD_LOW + 0.0135 * math.sin(phi)
    pg = T - approach * tip_depth(g_for_gap(part.diameter))
    return any(feasible(ctl, pg, R) is not None for R in (Rg, Rg @ np.diag([-1.0, -1.0, 1.0])))


BOLT_PHI = math.radians(float(__import__("os").environ.get("RC_BOLT_PHI", "15")))  # pick tilt about the closing axis, toward the tip
BOLT_CORNER = float(__import__("os").environ.get("RC_BOLT_CORNER", "0.033"))  # pads tip-edge centre along the shank from the tip (m)
BOLT_PAD_LOW = 0.004           # lowest pad point above the table at the grasp (m)
BOLT_TIP_DEPTH = 0.005         # release with the tip at least this far below the hole's top face


def bolt_corner(part) -> float:
    """Grasp point along the shank from the tip: 2/3 of the shank (33 mm on the M16, as tuned)."""
    return {0.05: BOLT_CORNER, 0.07: float(os.environ.get("RC_C24", "0.033")),
            0.1: float(os.environ.get("RC_C30", "0.033"))}.get(round(part.length, 2), BOLT_CORNER * part.length / 0.05)


def bolt_tip_depth(part) -> float:
    """Insert long bolts deeper before letting go (pads stay ~9 mm above the top face): less drop, less jamming."""
    return max(BOLT_TIP_DEPTH, bolt_corner(part) - P.pad_margin)


def pick_bolt_tilted(ctl: Ctl, sc: Scene, name: str, phi: float = None, corner_s: float = None,
                     toward_head: bool = False, flip: int | None = None) -> None:
    """Grasp a lying bolt across its shank with the tool tilted `phi` about the closing axis (toward the tip),
    so the later head-up insertion needs the tool only (90 deg - phi) off vertical. `corner_s`: along-shank
    position (from the tip) of the pads' tip-edge centre."""
    phi = BOLT_PHI if phi is None else phi
    corner_s = bolt_corner(sc.part(name)) if corner_s is None else corner_s
    pos, R = sc.pose(name)
    part = sc.part(name)
    a_b = R[:, 0]
    h = np.array([a_b[0], a_b[1], 0.0])
    h /= np.linalg.norm(h)
    zw = np.array([0, 0, 1.0])
    y = np.cross(zw, h)
    sgn = 1.0 if toward_head else -1.0  # toward the tip: head-up later; toward the head: head-down later
    approach = -math.cos(phi) * zw + sgn * math.sin(phi) * h
    x = np.cross(y, approach)
    Rg = np.column_stack([x, y, approach])
    tip = pos + a_b * part.tip_x
    T = tip + a_b * corner_s
    T[2] = BOLT_PAD_LOW + 0.0135 * math.sin(phi)
    g = g_for_gap(part.diameter)
    pg = T - approach * tip_depth(g)
    cands = [(pg, Rg), (pg, Rg @ np.diag([-1.0, -1.0, 1.0]))]
    if flip is not None:  # force which side of the bolt the wrist camera bracket ends up on
        cands = [cands[flip]]
    i = choose_tool(ctl, cands)
    if i is None:  # widen the search: other tilts and grasp points along the shank
        for dphi in (math.radians(5), -math.radians(5), math.radians(10), -math.radians(10)):
            for dc in (0.0, -0.004, 0.004):
                ph = phi + dphi
                ap = -math.cos(ph) * zw + sgn * math.sin(ph) * h
                xx = np.cross(y, ap)
                R2 = np.column_stack([xx, y, ap])
                T2 = tip + a_b * (corner_s + dc)
                T2[2] = BOLT_PAD_LOW + 0.0135 * math.sin(ph)
                p2 = T2 - ap * tip_depth(g)
                cands = [(p2, R2), (p2, R2 @ np.diag([-1.0, -1.0, 1.0]))]
                if flip is not None:
                    cands = [cands[flip]]
                i = choose_tool(ctl, cands)
                if i is not None:
                    break
            if i is not None:
                break
    if i is None:
        raise ExpertFailure("no feasible tilted bolt grasp")
    pg, Rg = cands[i]
    grasp(ctl, sc, name, pg, Rg, part.diameter, pre_open=0.02)
    p, Rn = ctl.cmd_pose()
    ctl.line(p + np.array([0, 0, _ps(ctl, "lift_bolt", 0.05)]), Rn,
             vmax=P.v_free if (_ps(ctl, "p2_fast", False) and part.diameter < 0.024) else P.v_near)
    if not holding(ctl, name):
        raise ExpertFailure(f"{name} dropped on lift")


def reseat_bolt(ctl: Ctl, sc: Scene, name: str, seat_id: str, on: str = "") -> None:
    """Precision: a bolt dropped into its hole lands ~1-2 mm off axis and ~1-2 deg tilted (the head stops on
    the 45 deg chamfer). Grip the head from straight above, lift it 3 mm, centre it on the hole axis with the
    shank plumb, lower until the bearing face is ~1 mm above its rest, and let go."""
    env = sc.env
    seat = sc.seat(seat_id)
    part = sc.part(name)
    b = env.part_body[name]
    for _ in range(20):  # wait until it has come to rest
        if np.linalg.norm(env.data.cvel[b][3:]) < 0.005:
            break
        ctl.hold(1)
    pts = env.bolt_points(name)
    if not env._occupies(name, seat) or math.degrees(math.acos(min(1.0, float(pts["axis"][2])))) > 12:
        raise ExpertFailure("bolt not standing in its hole")
    face = seat.top_z + (sc.part(on).thickness if on else 0.0)
    rest = face if on else seat.top_z - env.head_sink(part, seat)
    head_top = float(pts["under_head"][2]) + part.head_height
    _pos, R = sc.pose(name)
    y = np.array([R[0, 1], R[1, 1], 0.0])
    if np.linalg.norm(y) < 1e-3:
        y = np.array([1.0, 0, 0])
    yaw = yaw_near(math.atan2(y[1], y[0]), cur_yaw(ctl), math.pi / 3)
    Rg = topdown_R(yaw)
    g = g_for_gap(part.across_flats)
    tip_z = max(head_top - part.head_height + 0.0005, face + 0.0015)
    if head_top - tip_z < 0.0035:
        raise ExpertFailure("head too low to grip")
    c = pts["head"]
    pg = np.array([c[0], c[1], tip_z + tip_depth(g)])
    ctl.phase(f"reseat {name}")
    grasp(ctl, sc, name, pg, Rg, part.across_flats, pre_open=0.02)
    p_now, R_now = ctl.cmd_pose()
    ctl.line(p_now + np.array([0, 0, 0.003]), R_now, vmax=P.v_contact)
    ctl.settle(tol=0.002, max_n=8)
    p_l, R_l = in_hand(ctl, sc, name)
    _pt, Rt = ctl.tcp()
    a_w = Rt @ R_l[:, 0]
    ang = math.acos(min(1.0, float(a_w[2])))
    Rg2 = R_now
    if ang > math.radians(0.3):
        axis = np.cross(a_w, np.array([0, 0, 1.0]))
        Rg2 = axis_angle_R(axis / np.linalg.norm(axis), ang) @ R_now
    R_part = Rg2 @ R_l
    target_uh = np.array([seat.xy[0], seat.xy[1], rest + 0.001])
    p_part = target_uh - R_part @ np.array([part.under_head_x, 0, 0])
    pg2 = p_part - Rg2 @ p_l
    ctl.line(pg2 + np.array([0, 0, 0.002]), Rg2, vmax=P.v_contact)
    ctl.servo(ctl.q, tol=0.001, max_n=15)
    ctl.line(pg2, Rg2, vmax=0.03)
    ctl.settle(tol=0.001, max_n=6)
    ctl.phase(f"release {name}")
    release(ctl, 0.6)
    retreat(ctl, 0.05)


def insert_bolt(ctl: Ctl, sc: Scene, name: str, seat_id: str, on: str = "") -> None:
    seat = sc.seat(seat_id)
    part = sc.part(name)
    if not holding(ctl, name):
        raise ExpertFailure(f"{name} not in hand before insertion")
    p_l, R_l = in_hand(ctl, sc, name)
    ctl.kin.held = (name, p_l, R_l)  # collision checks carry the bolt (and see seated parts)
    ctl.kin.held_ok = {sc.env.part_body[on]} if on else set()
    cands, pres = [], []
    for k in range(24):
        R_part = Rz(k * math.pi / 12) @ _HEAD_UP
        Rg = R_part @ R_l.T
        lift_on = sc.part(on).thickness if on else 0.0
        tip_t = np.array([seat.xy[0], seat.xy[1], seat.top_z + lift_on - bolt_tip_depth(part)])
        p_part = tip_t - R_part @ np.array([part.tip_x, 0, 0])
        pg = p_part - Rg @ p_l
        cands.append((pg, Rg))
        pres.append(pg + np.array([0, 0, P.bolt_pre_h]))

    def pre_ok(i, q):
        return feasible(ctl, pres[i], cands[i][1], q) is not None

    i = choose_tool(ctl, cands, pre_ok, by_joint=True)
    if i is None:
        raise ExpertFailure("no feasible bolt insertion pose")
    pg, Rg = cands[i]
    pre = pres[i]
    ctl.phase(f"transit {name}")
    p_now, R_now = ctl.cmd_pose()
    high = pre + np.array([0, 0, P.bolt_high_h])
    # straight up first (the joint move would sweep the held bolt through the block), then the joint move
    ctl.line(np.array([p_now[0], p_now[1], max(p_now[2], P.z_safe)]), R_now, vmax=P.v_free)
    if os.environ.get("SK_BLEND", "0") != "1":
        ctl.settle(tol=P.corner_tol, max_n=6)
    heavy = sc.env.mass(name) > 0.02
    rot_step = float(os.environ.get("RC_ROTSTEP", "0.02")) if heavy else 0.049
    if not ctl.goto(high, Rg, check_parts=False, ignore=("pad",), step=rot_step):
        if not ctl.goto(high, Rg, check_parts=False, ignore=("pad",), n_check=20, step=rot_step):
            top = np.array([high[0], high[1], max(high[2], P.z_safe)])
            if not ctl.goto(top, Rg, check_parts=False, ignore=("pad",), n_check=20, step=rot_step):
                raise ExpertFailure("no collision-free path to the insertion pose")
            ctl.line(high, Rg, vmax=P.v_free)
    q_high = ctl.q
    ctl.servo(q_high, tol=P.servo_tol_high, max_n=P.servo_max_high)
    # the bolt may have turned in the grip on the way: re-measure and straighten it before going down
    # (plain moves from the nominal target; no integral correction here)
    for _ in range(int(os.environ.get("RC_STRAIGHTEN", "2")) if (heavy or P.straighten_all) else 0):
        p_l, R_l = in_hand(ctl, sc, name)
        _pt, Rt = ctl.tcp()
        a_w = Rt @ R_l[:, 0]
        ang = math.acos(min(1.0, float(a_w[2])))
        if ang < math.radians(1.5):
            break
        axis = np.cross(a_w, np.array([0, 0, 1.0]))
        ctl.joint_move(q_high)  # drop any servo offset
        _pn, Rn = ctl.kin.fk(q_high)
        Rg2 = axis_angle_R(axis / np.linalg.norm(axis), ang) @ Rn
        R_part = Rg2 @ R_l
        tip_t = np.array([seat.xy[0], seat.xy[1], seat.top_z + lift_on - bolt_tip_depth(part)])
        p_part = tip_t - R_part @ np.array([part.tip_x, 0, 0])
        pg2 = p_part - Rg2 @ p_l
        pre2 = pg2 + np.array([0, 0, P.bolt_pre_h])
        high2 = pre2 + np.array([0, 0, P.bolt_high_h])
        if feasible(ctl, high2, Rg2, q_high) is None or feasible(ctl, pre2, Rg2, q_high) is None:
            break  # would bring the arm into the table or fixture: go down as planned
        pre, high, Rg, pg = pre2, high2, Rg2, pg2
        ctl.phase(f"straighten {name}")
        ctl.line(high, Rg, vmax=P.v_near, wmax=0.6)
        q_high = ctl.q
        ctl.servo(q_high, tol=P.servo_tol_high, max_n=P.servo_max_high)
    off = ctl.env.target - q_high  # steady-state servo offset in this pose: keep it while descending
    qs = ctl.plan_line(pre, Rg, q0=q_high)
    ctl.follow([q + off for q in qs], vmax=P.v_near)
    q_pre = qs[-1]
    ctl.servo(q_pre, tol=P.servo_tol_pre, max_n=P.servo_max_pre)
    if not holding(ctl, name):
        raise ExpertFailure(f"{name} dropped in transit")
    # correct for in-hand slip seen at the pre-insert pose
    p_l2, R_l2 = in_hand(ctl, sc, name)
    R_part = Rg @ R_l2
    tip_now = ctl.tcp()[0] + ctl.tcp()[1] @ (p_l2 + R_l2 @ np.array([part.tip_x, 0, 0]))
    err = np.array([seat.xy[0] - tip_now[0], seat.xy[1] - tip_now[1], 0.0])
    if np.linalg.norm(err) > 0.012:
        err *= 0.012 / np.linalg.norm(err)
    ctl.phase(f"insert {name}")
    qs = ctl.plan_line(pg + err, Rg, q0=q_pre)
    off = ctl.env.target - q_pre  # keep the servo offset found at the pre pose while descending
    ctl.follow([q + off for q in qs], vmax=P.v_contact)
    ctl.servo(qs[-1], tol=P.servo_tol_pre, max_n=P.servo_max_ins)
    ctl.kin.held = None
    ctl.phase(f"release {name}")
    release(ctl, 0.5)
    ctl.hold(2)
    # back out along the tool axis, then up
    p, R = ctl.cmd_pose()
    try:
        ctl.line(p - R[:, 2] * 0.04 + np.array([0, 0, 0.02]), R, vmax=P.v_near)
    except ExpertFailure:
        pass
    safe_retreat(ctl, 0.25)
    if P.reseat:
        try:
            reseat_bolt(ctl, sc, name, seat_id, on)
        except ExpertFailure as exc:
            ctl.phase(f"reseat skipped: {exc}")
            safe_retreat(ctl, 0.25)


_P2_FAST_P = dict(
    v_near=0.35,
    v_contact=0.05,
    w_bolt=1.8,
    approach_h=0.035,
    slow_zone=0.012,
    close_steps=8,
    open_steps=5,
    clear=0.025,
    pad_clear=0.020,
    corner_tol=0.015,
)
_P2_FAST_PS = dict(
    p2_fast=True,
    box_safe=True,
    direct_transit=True,
    transit_blend=True,
    rot_step=0.095,
    rot_step_heavy=0.049,
    str_tol_light=0.8,
    v_seat_light=0.09,
    bolt_pre_h_light=0.018,
    bolt_high_h_light=0.030,
    approach_above_dz=0.015,
    corner_max_n=3,
    grasp_settle=3,
    lift_bolt=0.04,
    lift_nut=0.035,
    z_ups=(0.26, 0.32, 0.40, 0.48),
    servo_high=30,
    servo_high_tol=0.002,
    servo_high_light=8,
    servo_high_tol_light=0.003,
    servo_pre=40,
    servo_pre_tol=0.001,
    servo_pre_light=10,
    servo_pre_tol_light=0.0015,
    sk_settle=10,
    sk_settle_light=6,
    rel_hold=2,
    rel_hold_light=1,
    back_out=0.04,
    back_out_light=0.028,
    retreat_z=0.25,
    retreat_z_light=0.18,
    nut_z_pad=0.028,
    nut_settle=8,
    retreat_dz=0.03,
    topple_v=0.20,
    top_hold=6,
)


_P2_FAST_P_HEAVY = {}
_P2_FAST_PS_HEAVY = dict(
    box_safe=True,
    transit_blend_up=True,
    lift_nut=0.035,
    nut_z_pad=0.025,
    nut_settle=6,
    retreat_dz=0.03,
    top_hold=4,
)


def _p2_fast_task(env) -> bool:
    if os.environ.get("RC_P2_FAST", "0") != "1":
        return False
    goals = env.task.goals
    if len(goals) != 2:
        return False
    shapes_seats = set()
    for g in goals:
        if g.pose or g.on or not g.seat:
            return False
        part = env._parts[g.part].part
        seat = env.seats.get(g.seat)
        if seat is None:
            return False
        shapes_seats.add((part.shape, seat.kind))
    return shapes_seats == {("bolt", "hole_vertical"), ("nut", "hex_pocket")}


def _p2_fast_enter(ctl: Ctl):
    if not _p2_fast_task(ctl.env):
        return None
    light_bolt = all(
        ctl.env._parts[g.part].part.diameter < 0.024
        for g in ctl.env.task.goals
        if ctl.env._parts[g.part].part.shape == "bolt"
    )
    p_ov = _P2_FAST_P if light_bolt else _P2_FAST_P_HEAVY
    ps_ov = _P2_FAST_PS if light_bolt else _P2_FAST_PS_HEAVY
    saved_p = {k: getattr(P, k) for k in p_ov}
    saved_ps = getattr(ctl, "_ps", None)
    for k, v in p_ov.items():
        setattr(P, k, v)
    merged = dict(ps_ov)
    if saved_ps:
        merged.update(saved_ps)
    ctl._ps = merged
    return saved_p, saved_ps


def _p2_fast_exit(ctl: Ctl, token) -> None:
    if token is None:
        return
    saved_p, saved_ps = token
    for k, v in saved_p.items():
        setattr(P, k, v)
    ctl._ps = saved_ps


def expert_bolt_and_nut(ctl: Ctl) -> None:
    tok = _p2_fast_enter(ctl)
    try:
        _expert_bolt_and_nut_body(ctl)
    finally:
        _p2_fast_exit(ctl, tok)


def _expert_bolt_and_nut_body(ctl: Ctl) -> None:
    env = ctl.env
    sc = Scene(env)
    goals = {g.part: g.seat for g in env.task.goals}
    bolt = next(n for n in goals if sc.part(n).shape == "bolt")
    nut = next(n for n in goals if sc.part(n).shape == "nut")
    goal_of = {g.part: g for g in env.task.goals}
    p2f = _ps(ctl, "p2_fast", False)

    def met(n):
        return env._goal_ok(goal_of[n])

    if P.nut_first:
        _nut_goal(ctl, sc, nut, goals[nut], met)
    # bolt
    for attempt in range(3):
        if met(bolt):
            break
        try:
            _p, R = sc.pose(bolt)
            if abs(R[2, 0]) > math.sin(math.radians(45)):  # standing / leaning
                lay_down_leaning_bolt(ctl, sc, bolt)
            pick_bolt_tilted(ctl, sc, bolt)
            insert_bolt(ctl, sc, bolt, goals[bolt])
            break
        except ExpertFailure as exc:
            ctl.phase(f"retry bolt after: {exc}")
            ctl.hold(2, grip=1.0)
            safe_retreat(ctl)
    if not P.nut_first:
        _nut_goal(ctl, sc, nut, goals[nut], met)
    ctl.hold(10)


def _nut_goal(ctl: Ctl, sc: Scene, nut: str, seat_id: str, met) -> None:
    for attempt in range(3):
        if met(nut):
            break
        try:
            if is_on_edge(sc, nut):
                topple_nut(ctl, sc, nut)
            pick_nut(ctl, sc, nut)
            place_nut(ctl, sc, nut, seat_id)
            break
        except ExpertFailure as exc:
            ctl.phase(f"retry nut after: {exc}")
            ctl.hold(2, grip=1.0)
            safe_retreat(ctl)


_HEAD_DOWN = np.array([[0, 0, 1.0], [0, 1.0, 0], [-1.0, 0, 0]])  # body x -> world -z (standing on its head)


def stand_bolt_in_tray(ctl: Ctl, sc: Scene, name: str) -> None:
    """Goal pose 'standing' in the tray: the bolt on its head, shank up."""
    part = sc.part(name)
    _p, R = sc.pose(name)
    if abs(R[2, 0]) > math.sin(math.radians(45)):  # already head-down (standing / leaning): carry it hanging
        pick_bolt(ctl, sc, name)
        tray_place(ctl, sc, name)  # plumbs a hanging bolt head-down and sets it on its head
        retreat(ctl)
        return
    try:  # flip 1 keeps the wrist camera bracket above the tool when the bolt is turned head-down
        pick_bolt_tilted(ctl, sc, name, toward_head=True, flip=1)
    except ExpertFailure:
        pick_bolt_tilted(ctl, sc, name, toward_head=True)
    tray = sc.seat("tray")
    p_l, R_l = in_hand(ctl, sc, name)
    ctl.kin.held = (name, p_l, R_l)
    z_c = tray.floor_z + 0.5 * (part.length + part.head_height) + 0.006
    cands = []
    for k in range(24):
        R_part = Rz(k * math.pi / 12) @ _HEAD_DOWN
        Rg = R_part @ R_l.T
        pg = np.array([tray.xy[0], tray.xy[1], z_c]) - Rg @ p_l
        cands.append((pg, Rg))
    i = choose_tool(ctl, cands, by_joint=True)
    if i is None:
        ctl.kin.held = None
        raise ExpertFailure("no feasible pose to stand the bolt in the tray")
    pg, Rg = cands[i]
    ctl.phase(f"transit {name}")
    p_now, R_now = ctl.cmd_pose()
    ctl.line(np.array([p_now[0], p_now[1], max(p_now[2], P.z_safe)]), R_now, vmax=P.v_free)
    high = pg + np.array([0, 0, 0.06])
    # joint step while the held bolt is turned head-down on the way to the tray (SK_STANDSTEP; 0.049 = full speed)
    stand_step = float(os.environ.get("SK_STANDSTEP", "0.02"))
    if not ctl.goto(high, Rg, check_parts=False, ignore=("pad",), step=stand_step):
        top = np.array([high[0], high[1], max(0.40, high[2])])
        if not ctl.goto(top, Rg, check_parts=False, ignore=("pad",), step=stand_step):
            ctl.line(top, Rg, vmax=P.v_free, wmax=0.6)
        ctl.line(high, Rg, vmax=P.v_near)
    ctl.settle(tol=0.003, max_n=12)
    descend_slow(ctl, pg, Rg)
    ctl.settle(tol=0.002, max_n=10)
    ctl.kin.held = None
    ctl.phase(f"release {name}")
    release(ctl, 0.6)
    p, Rr = ctl.cmd_pose()
    try:
        ctl.line(p - Rr[:, 2] * 0.04 + np.array([0, 0, 0.02]), Rr, vmax=P.v_near)
    except ExpertFailure:
        pass
    safe_retreat(ctl, 0.25)


def pick_standing_side(ctl, sc, name):
    tilt = math.radians(25)
    part = sc.part(name)
    pos, rot = sc.pose(name)
    axis = rot[:, 0]
    # Centre the pad patch on the shank, above the head and clear of the tip.
    centre = pos + axis * (part.under_head_x + 0.50 * (part.tip_x - part.under_head_x))
    candidates = []
    for yaw in np.arange(12) * math.pi / 6:
        approach = np.array([math.cos(tilt) * math.cos(yaw), math.cos(tilt) * math.sin(yaw), -math.sin(tilt)])
        closing = np.cross(axis, approach)
        norm = np.linalg.norm(closing)
        if norm < 1e-8:
            continue
        closing /= norm
        rz = np.column_stack((np.cross(closing, approach), closing, approach))
        pg = centre - approach * (tip_depth(g_for_gap(part.diameter)) - 0.010)
        for tool in (rz, rz @ np.diag([-1., -1., 1.])):
            pre = pg - approach * P.approach_h
            q0 = feasible(ctl, pre, tool)
            if q0 is None:
                continue
            q = feasible(ctl, pg, tool, q_seed=q0)
            if q is not None:
                candidates.append((float(np.max(np.abs(q0 - ctl.q))), pg, tool))
    if not candidates:
        return False
    _, pg, rg = min(candidates, key=lambda c: c[0])
    ctl.phase(f"side shank {name}")
    grasp(ctl, sc, name, pg, rg, part.diameter, pre_open=0.02)
    if _ps(ctl, "p2_fast", False):
        lift(ctl, 0.04, v=P.v_free)
    else:
        lift(ctl, 0.07, v=P.v_near)
    if not holding(ctl, name):
        raise ExpertFailure(f"side grip lost {name}")
    return True


def pick_b1_side(ctl, sc, name, candidate):
    pg, tool, extract = candidate
    part = sc.part(name)
    grasp(ctl, sc, name, pg, tool, part.diameter, pre_open=0.02)
    ctl.line(pg + extract, tool, vmax=P.v_near)
    if not holding(ctl, name):
        raise ExpertFailure(f'{name} dropped on direct lift')

def b1_grasps(ctl, sc, goal):
    name = goal.part
    part = sc.part(name)
    pos, rot = sc.pose(name)
    axis = rot[:, 0]
    seat = sc.seat(goal.seat)
    up = np.array([0., 0., 1.])
    candidates = []
    for fraction in (0.55, 0.72, 0.36):
        centre = pos + axis * (part.under_head_x + fraction * (part.tip_x - part.under_head_x))
        for tilt in (25, 10, 40, 55):
            angle = math.radians(tilt)
            for yaw in np.arange(12) * math.pi / 6:
                approach = np.array([math.cos(angle) * math.cos(yaw), math.cos(angle) * math.sin(yaw), -math.sin(angle)])
                closing = np.cross(axis, approach)
                n = np.linalg.norm(closing)
                if n < 0.53 or axis @ approach < -0.55:
                    continue
                closing /= n
                pg = centre - approach * (tip_depth(g_for_gap(part.diameter)) - 0.010)
                extract = -0.04 * approach + 0.035 * up
                pre = pg - P.approach_h * approach
                for y in (closing, -closing):
                    tool = np.column_stack((np.cross(y, approach), y, approach))
                    qp = feasible(ctl, pre, tool)
                    if qp is None:
                        continue
                    q = feasible(ctl, pg, tool, qp)
                    q_lift = feasible(ctl, pg + extract, tool, q) if q is not None else None
                    if q_lift is None:
                        continue
                    local_tip = tool.T @ (pos + axis * part.tip_x - pg)
                    tip_pre = np.array([*seat.xy, seat.top_z + 0.04])
                    insert_cost = math.inf
                    for k in range(8):
                        head_up = Rz(k * math.pi / 4) @ _HEAD_UP
                        rg = head_up @ rot.T @ tool
                        dest = feasible(ctl, tip_pre - rg @ local_tip, rg, q_lift)
                        if dest is not None:
                            delta = dest - q_lift
                            delta[5] = wrap(delta[5])
                            insert_cost = min(insert_cost, np.max(np.abs(delta)))
                    if math.isfinite(insert_cost):
                        approach_cost = np.max(np.abs(qp - ctl.q))
                        candidates.append((approach_cost + insert_cost, pg, tool, extract))
    candidates.sort(key=lambda c: c[0])
    return [c[1:] for c in candidates]

def b1_motion(ctl, sc, goal, side=None, flip=None, fast=False):
    ctl.b1_fast = fast
    ctl.b1_direct = side is not None
    try:
        if side is None:
            pick_bolt_tilted(ctl, sc, goal.part, flip=flip)
        else:
            pick_b1_side(ctl, sc, goal.part, side)
        insert_bolt(ctl, sc, goal.part, goal.seat, on=goal.on)
    finally:
        ctl.b1_fast = False
        ctl.b1_direct = False

def b1_check(ctl, goal, **route):
    wrist_turn = 0.0

    def count_turn(kind, action):
        nonlocal wrist_turn
        if kind == 'pre' and not any(p.startswith('release ') for _, p in preview.log.phases):
            wrist_turn += abs(action.values[5])

    preview = ctl.b1_preview(count_turn)
    try:
        b1_motion(preview, Scene(preview.env), goal, **route)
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
    state = next(s for s in env.last_eval.goals if s.goal == goal)
    return (state.quality, env.step_count, wrist_turn) if state.met else None

def try_b1_direct(ctl, sc, goal):
    best = None
    for choice in b1_grasps(ctl, sc, goal)[:4]:
        result = b1_check(ctl, goal, side=choice, fast=True)
        if result and result[0] == 1 and result[1] - ctl.env.step_count <= 275:
            cost = (result[2], result[1])
            if best is None or cost < best[0]:
                best = (cost, choice)
    if best is None:
        return False
    b1_motion(ctl, sc, goal, side=best[1], fast=True)
    return True

def try_b1_flat(ctl, sc, goal):
    baseline = b1_check(ctl, goal)
    if not baseline:
        return False
    baseline_q, baseline_steps, _ = baseline
    best = None
    for flip in (None, 0, 1):
        result = b1_check(ctl, goal, flip=flip, fast=True)
        if result and result[0] >= baseline_q and result[1] < baseline_steps:
            cost = (result[2], result[1])
            if best is None or cost < best[0]:
                best = (cost, flip)
    if best is None:
        return False
    b1_motion(ctl, sc, goal, flip=best[1], fast=True)
    return True

def b1_task_supported(sc, goal):
    task = sc.env.task
    if len(task.goals) == 1:
        return True
    if task.ordered or len(task.goals) != 2 or goal.seat != 'bore_m16':
        return False
    other = next(g for g in task.goals if g != goal)
    return other.seat == 'hex_m30' and not other.on and sc.part(other.part).shape == 'nut'

def do_goal(ctl: Ctl, sc: Scene, goal) -> None:
    """One goal of any task: part -> seat, for the seat kinds the expert knows."""
    split = getattr(ctl, "_ps_split", None)
    if split is not None:  # RC_PHASE_SEARCH only: one half of the goal, through the do_goal wrappers (trayfast)
        if split == "pick":
            ctl._ps_needs_place = _pick_goal(ctl, sc, goal)
        else:
            _place_goal(ctl, sc, goal)
        return
    name = goal.part
    part = sc.part(name)
    seat = sc.seat(goal.seat) if goal.seat else None
    if goal.pose == "standing" and seat is not None and seat.kind == "tray" and part.shape == "bolt":
        stand_bolt_in_tray(ctl, sc, name)
        return
    if goal.pose:
        raise ExpertFailure(f"goal kind not supported: {goal}")
    if seat is None:  # a washer onto a standing bolt
        if part.shape != "washer" or not goal.on:
            raise ExpertFailure(f"goal kind not supported: {goal}")
        pick_washer(ctl, sc, name)
        pts = sc.env.bolt_points(goal.on)
        c = pts["under_head"] + np.array([0, 0, 0.5 * part.thickness + 0.006])
        place_washer(ctl, sc, name, c, guide_top=float(pts["tip"][2]))
        return
    edge_direct = (part.shape == "nut" and seat.kind == "tray" and os.environ.get("RC_NUT_EDGE_DIRECT") == "1"
                   and is_on_edge(sc, name))
    if part.shape == "nut" and is_on_edge(sc, name) and not edge_direct:
        topple_nut(ctl, sc, name)
    if edge_direct:  # RC_NUT_EDGE_DIRECT: a nut on edge goes to the tray as it stands (pads on its faces)
        pick_nut_edge(ctl, sc, name)
        tray_place(ctl, _edge_tray_scene(sc, name), name)
        retreat(ctl)
    elif seat.kind == "tray":
        if part.shape == "bolt":
            pick_bolt(ctl, sc, name)
        elif part.shape == "washer":
            pick_washer(ctl, sc, name)
        else:
            pick_nut(ctl, sc, name)
        tray_place(ctl, sc, name)
        retreat(ctl)
    elif seat.kind == "hole_vertical" and part.shape == "bolt":
        _p, R = sc.pose(name)
        fast = os.environ.get("RC_B1_FAST") == "1" and not goal.on and b1_task_supported(sc, goal)
        if (fast and os.environ.get("RC_B1_DIRECT", "1") == "1" and R[2, 0] < -math.sin(math.radians(45))
                and try_b1_direct(ctl, sc, goal)):
            return
        side = False
        if abs(R[2, 0]) > math.sin(math.radians(45)):
            if getattr(ctl, "try_side_grasp", False) and part.diameter <= 0.0161:
                side = pick_standing_side(ctl, sc, name)
            if not side:
                lay_down_leaning_bolt(ctl, sc, name)
        if not side:
            if fast and try_b1_flat(ctl, sc, goal):
                return
            pick_bolt_tilted(ctl, sc, name)
        insert_bolt(ctl, sc, name, goal.seat, on=goal.on)
    elif seat.kind == "hole_vertical" and part.shape == "washer":
        pick_washer(ctl, sc, name)
        place_washer(ctl, sc, name, np.array([seat.xy[0], seat.xy[1], seat.top_z + 0.5 * part.thickness + P.washer_drop]))
    elif seat.kind == "hex_pocket" and part.shape == "nut":
        pick_nut(ctl, sc, name)
        place_nut(ctl, sc, name, goal.seat)
    else:
        raise ExpertFailure(f"no skill for {part.shape} -> {seat.kind}")


def _pick_goal(ctl: Ctl, sc: Scene, goal) -> bool:
    """RC_PHASE_SEARCH: pick phase of `do_goal`. True if `_place_goal` should run next, False if the goal was done
    whole here (standing bolt to the tray, a nut on edge carried straight to the tray). do_goal itself is unchanged."""
    name = goal.part
    part = sc.part(name)
    seat = sc.seat(goal.seat) if goal.seat else None
    if goal.pose == "standing" and seat is not None and seat.kind == "tray" and part.shape == "bolt":
        stand_bolt_in_tray(ctl, sc, name)
        return False
    if goal.pose:
        raise ExpertFailure(f"goal kind not supported: {goal}")
    if seat is None:  # a washer onto a standing bolt
        if part.shape != "washer" or not goal.on:
            raise ExpertFailure(f"goal kind not supported: {goal}")
        pick_washer(ctl, sc, name)
        return True
    edge_direct = (part.shape == "nut" and seat.kind == "tray" and os.environ.get("RC_NUT_EDGE_DIRECT") == "1"
                   and is_on_edge(sc, name))
    if part.shape == "nut" and is_on_edge(sc, name) and not edge_direct:
        topple_nut(ctl, sc, name)
    if edge_direct:
        pick_nut_edge(ctl, sc, name)
        tray_place(ctl, _edge_tray_scene(sc, name), name)
        retreat(ctl)
        return False
    if seat.kind == "tray":
        if part.shape == "bolt":
            pick_bolt(ctl, sc, name)
        elif part.shape == "washer":
            pick_washer(ctl, sc, name)
        else:
            pick_nut(ctl, sc, name)
    elif seat.kind == "hole_vertical" and part.shape == "bolt":
        _p, R = sc.pose(name)
        side = False
        if abs(R[2, 0]) > math.sin(math.radians(45)):
            if getattr(ctl, "try_side_grasp", False) and part.diameter <= 0.0161:
                side = pick_standing_side(ctl, sc, name)
            if not side:
                lay_down_leaning_bolt(ctl, sc, name)
        if not side:
            pick_bolt_tilted(ctl, sc, name)
    elif seat.kind == "hole_vertical" and part.shape == "washer":
        pick_washer(ctl, sc, name)
    elif seat.kind == "hex_pocket" and part.shape == "nut":
        pick_nut(ctl, sc, name)
    else:
        raise ExpertFailure(f"no skill for {part.shape} -> {seat.kind}")
    return True


def _place_goal(ctl: Ctl, sc: Scene, goal) -> None:
    """RC_PHASE_SEARCH: place / insert phase of `do_goal` (after `_pick_goal` returned True)."""
    name = goal.part
    part = sc.part(name)
    seat = sc.seat(goal.seat) if goal.seat else None
    if seat is None:
        pts = sc.env.bolt_points(goal.on)
        c = pts["under_head"] + np.array([0, 0, 0.5 * part.thickness + 0.006])
        place_washer(ctl, sc, name, c, guide_top=float(pts["tip"][2]))
    elif seat.kind == "tray":
        tray_place(ctl, sc, name)
        retreat(ctl)
    elif seat.kind == "hole_vertical" and part.shape == "bolt":
        insert_bolt(ctl, sc, name, goal.seat, on=goal.on)
    elif seat.kind == "hole_vertical" and part.shape == "washer":
        place_washer(ctl, sc, name, np.array([seat.xy[0], seat.xy[1], seat.top_z + 0.5 * part.thickness + P.washer_drop]))
    elif seat.kind == "hex_pocket" and part.shape == "nut":
        place_nut(ctl, sc, name, goal.seat)
    else:
        raise ExpertFailure(f"no skill for {part.shape} -> {seat.kind}")


def default_goal_rank(env, sc: Scene, g) -> tuple:
    """Order when the instruction gives none: holes, then pockets, then tray, then parts stacked on a standing
    bolt; within a hole a washer before the bolt that goes through it (a stacked part after its base)."""
    seat = env.seats.get(g.seat) if g.seat else None
    kind = seat.kind if seat is not None else "stack"
    rank = {"hole_vertical": 0, "hex_pocket": 1, "tray": 2, "stack": 3}[kind]
    return (rank, bool(g.on), sc.part(g.part).shape != "washer")


# ----------------------------------------------------------------------------- mid-task phase search (RC_PHASE_SEARCH)

_PS_PRESETS = (
    ("clean_fast", dict(
        v_free=0.52, v_near=0.45, w_bolt=1.8, topple_v=0.14,
        approach_h=0.035, approach_above_dz=0.015, lift_h=0.045, lift_nut=0.035, lift_bolt=0.040,
        clear=0.025, pad_clear=0.020, bolt_pre_h=0.018, bolt_high_h=0.035,
        z_ups=(0.28, 0.36, 0.44),
        open_steps=2, corner_tol=0.05, corner_max_n=2,
        rel_hold=1, back_out=0.030, retreat_dz=0.035, retreat_z=0.20,
        goal_settle=4, end_hold=1, top_hold=4, box_safe=True,
    )),
    ("speed_only", dict(
        v_free=0.54, v_near=0.48, w_bolt=2.0, topple_v=0.16,
        open_steps=2, corner_tol=0.06, corner_max_n=1,
        rel_hold=1, goal_settle=3, end_hold=1, top_hold=3, box_safe=True,
    )),
    ("fast_prec", dict(
        v_free=0.52, v_near=0.45, w_bolt=1.8, topple_v=0.14,
        approach_h=0.035, approach_above_dz=0.015, lift_h=0.045, lift_nut=0.035, lift_bolt=0.040,
        clear=0.025, pad_clear=0.020, bolt_pre_h=0.018, bolt_high_h=0.035,
        z_ups=(0.28, 0.36, 0.44),
        open_steps=2, corner_tol=0.05, corner_max_n=2, sk_final=4, sk_settle=10,
        rel_hold=1, back_out=0.030, retreat_dz=0.035, retreat_z=0.20,
        goal_settle=4, end_hold=1, top_hold=4, box_safe=True, recentre=True, rec_tol=0.0003, rec_fine=0.00012, rec_drop=0.0005,
    )),
    ("safe_prec", dict(
        v_free=0.50, v_near=0.40, w_bolt=1.5, sk_final=4, sk_settle=10,
        open_steps=2, corner_max_n=2, rel_hold=1, end_hold=1, goal_settle=6,
        box_safe=True, recentre=True, rec_tol=0.0003, rec_fine=0.00012, rec_drop=0.0005,
    )),
    ("gentle_tray", dict(
        v_free=0.52, v_near=0.40, v_contact=0.10, v_seat=0.08,
        tray_drop=0.012, tray_drop_w=0.018,
        open_steps=2, corner_max_n=2, goal_settle=4, end_hold=1, box_safe=True,
    )),
)
_PS_BY_NAME = dict(_PS_PRESETS)


def _phase_search_enabled() -> bool:
    return os.environ.get("RC_PHASE_SEARCH", "0") == "1"


def _ps_task_ok(ctl: Ctl) -> bool:
    """RC_PS_TRAYONLY=1: search only when no goal is a bolt into a hole or a nut into a pocket (tray, standing in
    the tray and washer goals only)."""
    env = ctl.env
    mg = int(os.environ.get("RC_PS_MAXGOALS", "0"))
    if mg > 0 and len(env.task.goals) > mg:  # RC_PS_MAXGOALS: no search on episodes with more goals than this
        return False
    ms = int(os.environ.get("RC_PS_MAXSTEP", "0"))
    if ms > 0 and env.step_count > ms:  # RC_PS_MAXSTEP: no search on plans that start late in the episode
        return False
    if os.environ.get("RC_PS_TRAYONLY", "0") != "1":
        return True
    sc = Scene(env)
    for g in env.task.goals:
        seat = env.seats.get(g.seat) if g.seat else None
        if seat is None:
            continue
        shape = sc.part(g.part).shape
        if (seat.kind == "hole_vertical" and shape == "bolt") or (seat.kind == "hex_pocket" and shape == "nut"):
            return False
    return True


def _split_goal(ctl: Ctl, sc: Scene, goal, which: str):
    """Run the pick or place half of a goal via the module's do_goal (so the policy's do_goal wrappers apply)."""
    ctl._ps_split = which
    ctl._ps_needs_place = True
    try:
        do_goal(ctl, sc, goal)
    finally:
        ctl._ps_split = None
    return ctl._ps_needs_place


# Search wall-clock per episode (RC_PHASE_SEARCH_EP_BUDGET, s): in the policy the expert runs once per twin plan,
# many plans per episode. A new episode is seen as the env step count going back down.
_PS_EP = {"step": -1, "used": 0.0}


def _ps_episode_left(env) -> float:
    st = int(env.step_count)
    if st < _PS_EP["step"]:
        _PS_EP["used"] = 0.0
    _PS_EP["step"] = st
    return float(os.environ.get("RC_PHASE_SEARCH_EP_BUDGET", "1e9")) - _PS_EP["used"]


class _UseParams:
    def __init__(self, ctl: Ctl, params: dict | None):
        self.ctl = ctl
        self.params = params
        self._saved_p = {}
        self._saved_ps = None

    def __enter__(self):
        self._saved_ps = getattr(self.ctl, "_ps", None)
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


_PS_SHADOW = {}


def _get_shadow_env(ctl: Ctl):
    sim = getattr(ctl, "_search_env", None)
    if sim is not None:
        return sim
    from rc_engine.tasks.tabletop import TabletopEnv
    env = ctl.env
    hit = _PS_SHADOW.get(id(env))
    if (hit is not None and hit[0] is env and getattr(hit[1], "variant", 0) == getattr(env, "variant", 0)
            and hit[1].model.ngeom == env.model.ngeom):
        ctl._search_env = hit[1]
        return hit[1]
    sim = TabletopEnv(env.task_def)
    sim.render = False
    sim.profile = env.profile
    sim.reset(int(getattr(env, "variant", 0)))  # seed = variant index plays that variant (multi-variant tasks)
    sim.enforce_safety_stop = True
    ctl._search_env = sim
    if len(_PS_SHADOW) > 16:
        _PS_SHADOW.clear()
    _PS_SHADOW[id(env)] = (env, sim)
    return sim


def _quat_mul_z(quat: np.ndarray, dyaw: float) -> np.ndarray:
    c, s = math.cos(0.5 * dyaw), math.sin(0.5 * dyaw)
    w, x, y, z = quat
    return np.array([c * w - s * z, c * x - s * y, c * y + s * x, c * z + s * w], dtype=float)


def _copy_state_to_sim(env, sim, perturb_rng=None, held_part: str | None = None) -> None:
    import mujoco
    from rc_engine.tasks.fixture import FIXTURE_SPEC, FixturePose, seats_for

    sim.episode = env.episode
    sim.fixture_pose = env.fixture_pose
    sim.seats = env.seats
    sim.active_clutter = env.active_clutter
    sim._clutter_decoys = env._clutter_decoys
    sim.model.body_mass[:] = env.model.body_mass
    sim.model.geom_friction[:] = env.model.geom_friction

    d_src, d_dst = env.data, sim.data
    mujoco.mj_resetData(sim.model, d_dst)
    spec = mujoco.mjtState.mjSTATE_FULLPHYSICS
    buf = np.empty(mujoco.mj_stateSize(env.model, spec))
    mujoco.mj_getState(env.model, d_src, buf, spec)
    mujoco.mj_setState(sim.model, d_dst, buf, spec)
    d_dst.ctrl[:] = d_src.ctrl
    d_dst.mocap_pos[:] = d_src.mocap_pos
    d_dst.mocap_quat[:] = d_src.mocap_quat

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
        fp = env.fixture_pose
        dx = float(np.clip(perturb_rng.normal(0.0, 0.0007), -0.0012, 0.0012))
        dy = float(np.clip(perturb_rng.normal(0.0, 0.0007), -0.0012, 0.0012))
        dyaw = float(np.clip(perturb_rng.normal(0.0, math.radians(0.8)), -math.radians(1.5), math.radians(1.5)))
        nfp = FixturePose(fp.x + dx, fp.y + dy, fp.yaw + dyaw)
        sim.fixture_pose = nfp
        sim.seats = seats_for(sim.task.fixture_spec or FIXTURE_SPEC, nfp)
        d_dst.mocap_pos[sim.fixture_mocap] = [nfp.x, nfp.y, 0.0]
        d_dst.mocap_quat[sim.fixture_mocap] = nfp.quat()
        seated = {g.part for g in env.task.goals if env._goal_ok(g)}
        c_dy, s_dy = math.cos(dyaw), math.sin(dyaw)
        for name, adr in sim.part_qpos.items():
            if name.startswith("clutter") or name == held_part:
                continue
            if name in seated:
                px, py = d_dst.qpos[adr] - fp.x, d_dst.qpos[adr + 1] - fp.y
                d_dst.qpos[adr] = nfp.x + c_dy * px - s_dy * py
                d_dst.qpos[adr + 1] = nfp.y + s_dy * px + c_dy * py
                d_dst.qpos[adr + 3:adr + 7] = _quat_mul_z(d_dst.qpos[adr + 3:adr + 7], dyaw)
            else:
                pdx = float(np.clip(perturb_rng.normal(0.0, 0.001), -0.0015, 0.0015))
                pdy = float(np.clip(perturb_rng.normal(0.0, 0.001), -0.0015, 0.0015))
                pdyaw = float(np.clip(perturb_rng.normal(0.0, math.radians(1.0)), -math.radians(1.8), math.radians(1.8)))
                d_dst.qpos[adr] += pdx
                d_dst.qpos[adr + 1] += pdy
                d_dst.qpos[adr + 3:adr + 7] = _quat_mul_z(d_dst.qpos[adr + 3:adr + 7], pdyaw)

    mujoco.mj_forward(sim.model, d_dst)
    sim._refresh_scene_kinematics()


def _run_remaining_in_ctl(ctl: Ctl, sc: Scene, mode: str, cur_goal, rest_goals: list) -> None:
    env = ctl.env
    gs_max = int(_ps(ctl, "goal_settle", 25))
    if mode == "place" and cur_goal is not None:
        _split_goal(ctl, sc, cur_goal, "place")
        b = env.part_body[cur_goal.part]
        for _ in range(gs_max):
            if np.linalg.norm(env.data.cvel[b][3:]) < 0.01:
                break
            ctl.hold(1)
    for goal in rest_goals:
        for _attempt in range(2):
            if env._goal_ok(goal):
                break
            try:
                do_goal(ctl, sc, goal)
                b = env.part_body[goal.part]
                for _ in range(gs_max):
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
    end_h = int(_ps(ctl, "end_hold", 10))
    ctl.hold(end_h)
    while True:
        ctl.hold(1)


def _eval_remaining(ctl: Ctl, sim, mode: str, cur_goal, rest_goals: list, params: dict | None,
                    max_steps: int, perturb_rng=None, held_part: str | None = None,
                    deadline: float | None = None) -> dict:
    import time as _t
    if deadline is not None and _t.perf_counter() >= deadline:
        return dict(ok=False, steps=max_steps, quality=0.0, peak_force=999.0, peak_flange=9.9, timed_out=True)
    _copy_state_to_sim(ctl.env, sim, perturb_rng=perturb_rng, held_part=held_part)
    orig_step = sim.step
    peak_v = [0.0]
    timed_out = [False]

    def _step(action):
        if deadline is not None and _t.perf_counter() >= deadline:
            timed_out[0] = True
            raise EpisodeDone()
        res = orig_step(action)
        v = sim._box.speed(sim.data)
        if v > peak_v[0]:
            peak_v[0] = v
        if (not res.done and (sim.step_count >= max_steps or peak_v[0] >= 0.52
                              or sim.safety_peaks.get("tcp_force_n", 0.0) >= 135.0)):
            raise EpisodeDone()
        return res

    sim.step = _step
    sim_ctl = Ctl(sim, max_steps=max_steps)
    sim_ctl.grip = ctl.grip
    sim_ctl._in_search = True
    sim_ctl._deadline = deadline
    g = globals()
    had_ck, saved_ck = "_c_checkpoints" in g, g.get("_c_checkpoints")
    g["_c_checkpoints"] = False  # the policy's stop-and-look checkpoints (twin.generic_expert) do not end a search run
    try:
        with _UseParams(sim_ctl, params):
            _run_remaining_in_ctl(sim_ctl, Scene(sim), mode, cur_goal, rest_goals)
    except EpisodeDone:
        pass
    except Exception:
        pass
    finally:
        sim.__dict__.pop("step", None)
        if had_ck:
            g["_c_checkpoints"] = saved_ck
        else:
            g.pop("_c_checkpoints", None)
    res = sim_ctl.last
    stop = (getattr(res, "limits", None) or {}).get("protective_stop") if res is not None else None
    ok = bool(not timed_out[0] and res is not None and res.success and stop is None)
    return dict(
        ok=ok,
        steps=int(sim.step_count),
        quality=float(res.quality) if res is not None else 0.0,
        peak_force=float(sim.safety_peaks.get("tcp_force_n", 0.0)),
        peak_flange=float(peak_v[0]),
        timed_out=timed_out[0],
    )


def _valid_order(sc: Scene, order: list) -> bool:
    seen = set()
    for g in order:
        if g.on and g.on not in seen and any(x.part == g.on for x in order):
            return False
        if g.seat and sc.part(g.part).shape == "bolt":
            if any(x.seat == g.seat and sc.part(x.part).shape == "washer" and x.part not in seen for x in order):
                return False
        seen.add(g.part)
    return True


def _candidate_orders(ctl: Ctl, sc: Scene, rem_goals: list, ordered: bool) -> list[list]:
    import itertools
    if ordered or len(rem_goals) <= 1:
        return [list(rem_goals)]
    if len(rem_goals) == 2:
        orders = [list(rem_goals), [rem_goals[1], rem_goals[0]]]
        return [o for o in orders if _valid_order(sc, o)]
    tcp_xy = ctl.cmd_pose()[0][:2]
    part_xy = {g.part: sc.pose(g.part)[0][:2] for g in rem_goals}
    seat_xy = {}
    for g in rem_goals:
        if g.seat and g.seat in sc.env.seats:
            seat_xy[g.part] = np.array(sc.seat(g.seat).xy, float)
        elif g.on:
            seat_xy[g.part] = sc.pose(g.on)[0][:2]
        else:
            seat_xy[g.part] = part_xy[g.part]
    scored = []
    for perm in itertools.permutations(rem_goals):
        if not _valid_order(sc, perm):
            continue
        cur = tcp_xy
        dist = 0.0
        for g in perm:
            p = part_xy[g.part]
            s = seat_xy[g.part]
            dist += float(np.linalg.norm(p - cur) + np.linalg.norm(s - p))
            cur = s
        scored.append((dist, list(perm)))
    scored.sort(key=lambda x: x[0])
    out = []
    seen_keys = set()
    for _d, perm in scored[:2]:
        k = tuple(g.part for g in perm)
        if k not in seen_keys:
            seen_keys.add(k)
            out.append(perm)
    dk = tuple(g.part for g in rem_goals)
    if dk not in seen_keys:
        out.append(list(rem_goals))
    return out


def _passes(r: dict, q_req: float) -> bool:
    return (r["ok"] and r["quality"] >= q_req and r["peak_force"] < 135.0 and r["peak_flange"] < 0.52)


def _verify_candidate(ctl: Ctl, sim, mode: str, cur_goal, rest_goals: list, params: dict | None,
                      best_steps: int, q_req: float, held_part: str | None, deadline: float) -> dict | None:
    import time as _t
    if _t.perf_counter() >= deadline:
        return None
    nom = _eval_remaining(ctl, sim, mode, cur_goal, rest_goals, params,
                          max_steps=min(1200, best_steps), perturb_rng=None, held_part=held_part,
                          deadline=deadline)
    if not _passes(nom, q_req) or nom["steps"] >= best_steps:
        return None
    step_cap = min(1200, max(nom["steps"] + 60, best_steps + 30))
    base_seed = 1009 + int(ctl.env.step_count) * 31
    for k in range(3):
        if _t.perf_counter() >= deadline:
            return None
        rng = np.random.default_rng(base_seed + k * 7)
        pr = _eval_remaining(ctl, sim, mode, cur_goal, rest_goals, params,
                             max_steps=step_cap, perturb_rng=rng, held_part=held_part,
                             deadline=deadline)
        if not _passes(pr, q_req):
            return None
    return nom


def _search_boundary(ctl: Ctl, sc: Scene, mode: str, cur_goal, rem_goals: list, ordered: bool,
                     cur_params: dict | None, rem_boundaries: int) -> tuple[list, dict | None]:
    import time as _t
    budget_total = float(os.environ.get("RC_PHASE_SEARCH_BUDGET", "26.0"))
    used = float(getattr(ctl, "search_time_s", 0.0))
    left = min(budget_total - used, _ps_episode_left(ctl.env))
    if mode == "place" and os.environ.get("RC_PS_PRESETS_ONLY", "0") == "1":
        return list(rem_goals), cur_params  # presets only: the after-grasp boundary keeps the current preset
    if left < 1.5:
        return list(rem_goals), cur_params
    t0 = _t.perf_counter()
    global_deadline = t0 + left
    if ctl.env.step_count == 0:
        b_budget = min(left, 16.0)
    else:
        b_budget = min(left, max(5.5, left / max(1, rem_boundaries) * 1.8))
    deadline = t0 + b_budget
    try:
        sim = _get_shadow_env(ctl)
        held_part = cur_goal.part if mode == "place" and cur_goal is not None else None
        if _t.perf_counter() >= deadline:
            return list(rem_goals), cur_params
        # Baseline check with current params from current true state
        base = _eval_remaining(ctl, sim, mode, cur_goal, rem_goals, cur_params,
                               max_steps=1200, perturb_rng=None, held_part=held_part,
                               deadline=deadline)
        if base.get("timed_out"):
            return list(rem_goals), cur_params
        q_req = 0.999
        base_ok = _passes(base, q_req)
        best_order = list(rem_goals)
        best_params = cur_params
        best_steps = base["steps"] if base_ok else 1200

        if mode == "full":
            orders = ([list(rem_goals)] if os.environ.get("RC_PS_PRESETS_ONLY", "0") == "1"
                      else _candidate_orders(ctl, sc, rem_goals, ordered))
            if base_ok:
                preset_names = ("clean_fast", "speed_only", "fast_prec")
            elif base["ok"] and base["quality"] < q_req:
                # Succeeded with low precision (e.g. M30 bolt off-axis): prioritize recentre presets
                preset_names = ("fast_prec", "safe_prec", "speed_only", "clean_fast")
            else:
                # Failed or exceeded force/speed: prioritize box-safe / low-force recovery + fast_prec
                preset_names = ("fast_prec", "speed_only", "gentle_tray", "safe_prec", "clean_fast")

            for pname in preset_names:
                if _t.perf_counter() >= deadline:
                    break
                pdict = _PS_BY_NAME[pname]
                if cur_params is pdict and len(orders) <= 1:
                    continue
                best_ord_nom = None
                for ord_c in orders:
                    if _t.perf_counter() >= deadline:
                        break
                    cap = best_steps if best_ord_nom is None else min(best_steps, best_ord_nom[0]["steps"])
                    nom = _eval_remaining(ctl, sim, "full", None, ord_c, pdict,
                                          max_steps=min(1200, cap), perturb_rng=None, held_part=None,
                                          deadline=deadline)
                    if _passes(nom, q_req) and nom["steps"] < cap:
                        best_ord_nom = (nom, ord_c)
                if best_ord_nom is not None:
                    nom, ord_c = best_ord_nom
                    step_cap = min(1200, max(nom["steps"] + 60, best_steps + 30))
                    base_seed = 1009 + int(ctl.env.step_count) * 31
                    all_ok = True
                    # Once nominal passes, allow up to global_deadline to finish the 3 perturbed copies
                    for k in range(3):
                        if _t.perf_counter() >= global_deadline:
                            all_ok = False
                            break
                        rng = np.random.default_rng(base_seed + k * 7)
                        pr = _eval_remaining(ctl, sim, "full", None, ord_c, pdict,
                                             max_steps=step_cap, perturb_rng=rng, held_part=None,
                                             deadline=global_deadline)
                        if not _passes(pr, q_req):
                            all_ok = False
                            break
                    if all_ok:
                        best_steps = nom["steps"]
                        best_order = ord_c
                        best_params = pdict
                        break
        else:
            # After-grasp boundary: search placement parameters for the held part + remaining skills
            cands = []
            presets_only = os.environ.get("RC_PS_PRESETS_ONLY", "0") == "1"
            base_p = dict(cur_params) if cur_params else dict(_PS_BY_NAME["speed_only"])
            part = sc.part(cur_goal.part)
            seat = sc.seat(cur_goal.seat) if cur_goal.seat else None
            if seat is not None and seat.kind == "hole_vertical" and part.shape == "bolt":
                if base_ok:
                    cands.append(dict(base_p, v_free=0.54, v_near=0.48, w_bolt=2.0,
                                      bolt_high_h=0.025, bolt_pre_h=0.015,
                                      z_ups=(0.24, 0.30, 0.38, 0.46),
                                      open_steps=1, rel_hold=0, back_out=0.025, retreat_z=0.18,
                                      goal_settle=2, box_safe=True))
                else:
                    cands.append(dict(base_p, recentre=True, rec_tol=0.0003, box_safe=True,
                                      z_ups=(0.28, 0.36, 0.44, 0.50), goal_settle=4))
                    cands.append(_PS_BY_NAME["safe_prec"])
            elif seat is not None and seat.kind == "hex_pocket":
                cands.append(dict(base_p, clear=0.016, v_near=0.52, v_contact=0.20, slow_zone=0.006,
                                  nut_release_z=0.005, nut_z_pad=0.018, nut_settle=2, corner_max_n=0,
                                  open_steps=1, retreat_dz=0.025, goal_settle=2, box_safe=True))
            elif seat is not None and seat.kind == "tray":
                if base_ok:
                    cands.append(dict(base_p, v_free=0.54, v_near=0.50, v_contact=0.20,
                                      tray_drop=0.020, tray_drop_w=0.024, corner_max_n=0,
                                      open_steps=1, retreat_dz=0.025, goal_settle=2, box_safe=True))
                else:
                    cands.append(_PS_BY_NAME["gentle_tray"])
            if presets_only:  # RC_PS_PRESETS_ONLY: no hand-tuned place candidates; named presets only on a failing base
                cands = []
            if not base_ok:
                for pn in ("fast_prec", "speed_only", "safe_prec", "gentle_tray", "clean_fast"):
                    cands.append(_PS_BY_NAME[pn])
            for pdict in cands:
                if _t.perf_counter() >= deadline:
                    break
                res = _verify_candidate(ctl, sim, "place", cur_goal, rem_goals, pdict,
                                        best_steps, q_req, held_part, global_deadline)
                if res is not None:
                    best_steps = res["steps"]
                    best_params = pdict
                    break
        if os.environ.get("RC_PS_LOG", "0") == "1":
            name = next((k for k, v in _PS_PRESETS if v is best_params), "custom" if best_params else "default")
            print(f"[ps] step {ctl.env.step_count} {mode} base ok {base_ok} steps {base['steps']} q {base['quality']:.3f}"
                  f" -> {name} steps {best_steps} order {[g.part for g in best_order]}"
                  f" ({_t.perf_counter() - t0:.1f}s)", file=sys.stderr, flush=True)
        return best_order, best_params
    finally:
        ctl.search_time_s = float(getattr(ctl, "search_time_s", 0.0)) + (_t.perf_counter() - t0)
        _PS_EP["used"] += _t.perf_counter() - t0


def _expert_phase_search(ctl: Ctl, ordered: bool | None = None, goal_order: list[str] | None = None) -> None:
    env = ctl.env
    sc = Scene(env)
    goals = list(env.task.goals)
    ordered = env.task.ordered if ordered is None else ordered
    if goal_order:
        rank = {n: i for i, n in enumerate(goal_order)}
        goals.sort(key=lambda g: rank.get(g.part, len(rank)))
    elif not ordered:
        goals.sort(key=lambda g: default_goal_rank(env, sc, g))

    ctl.search_time_s = 0.0
    rem = [g for g in goals if not env._goal_ok(g)]
    cur_params = None
    rem, cur_params = _search_boundary(ctl, sc, "full", None, rem, ordered, cur_params, max(1, 2 * len(rem)))

    while rem:
        goal = rem.pop(0)
        for _attempt in range(3):
            if env._goal_ok(goal):
                break
            try:
                with _UseParams(ctl, cur_params):
                    needs_place = _split_goal(ctl, sc, goal, "pick")
                if needs_place:
                    # After-grasp phase boundary
                    _, place_params = _search_boundary(
                        ctl, sc, "place", goal, rem, ordered, cur_params, max(1, 2 * len(rem) + 1))
                    with _UseParams(ctl, place_params):
                        _split_goal(ctl, sc, goal, "place")
                        gs_max = int(_ps(ctl, "goal_settle", 25))
                        b = env.part_body[goal.part]
                        for _ in range(gs_max):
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
                ctl.phase(f"retry {goal.part} after: goal not met")
                safe_retreat(ctl)
            except ExpertFailure as exc:
                ctl.phase(f"retry {goal.part} after: {exc}")
                ctl.hold(2, grip=1.0)
                safe_retreat(ctl)
        rem = [g for g in rem if not env._goal_ok(g)]
        if rem:
            # After-placement phase boundary
            rem, cur_params = _search_boundary(
                ctl, sc, "full", None, rem, ordered, cur_params, max(1, 2 * len(rem)))

    end_h = int(cur_params.get("end_hold", 10)) if cur_params else 10
    ctl.hold(end_h)


def expert_generic(ctl: Ctl, ordered: bool | None = None, goal_order: list[str] | None = None) -> None:
    """Goal-driven expert for any engine task (public or generated), up to 3 attempts per goal.

    Order: `goal_order` (part names, e.g. from the instruction) if given; else the task's goal order when
    `ordered` (default: the task's own `ordered` flag); else default_goal_rank (holes, pockets, tray, stacks)."""
    if _phase_search_enabled() and not getattr(ctl, "_in_search", False) and _ps_task_ok(ctl):
        _expert_phase_search(ctl, ordered=ordered, goal_order=goal_order)
        return
    tok = _p2_fast_enter(ctl)
    try:
        _expert_generic_body(ctl, ordered=ordered, goal_order=goal_order)
    finally:
        _p2_fast_exit(ctl, tok)


def _expert_generic_body(ctl: Ctl, ordered: bool | None = None, goal_order: list[str] | None = None) -> None:
    env = ctl.env
    sc = Scene(env)
    goals = list(env.task.goals)
    ordered = env.task.ordered if ordered is None else ordered
    if goal_order:
        rank = {n: i for i, n in enumerate(goal_order)}
        goals.sort(key=lambda g: rank.get(g.part, len(rank)))
    elif not ordered:
        goals.sort(key=lambda g: default_goal_rank(env, sc, g))
    for goal in goals:
        for attempt in range(3):
            if env._goal_ok(goal):
                break
            try:
                do_goal(ctl, sc, goal)
                b = env.part_body[goal.part]
                for _ in range(25):  # let it settle
                    if np.linalg.norm(env.data.cvel[b][3:]) < 0.01:
                        break
                    ctl.hold(1)
                seat = env.seats.get(goal.seat) if goal.seat else None
                if env._goal_ok(goal) or (seat is not None and env._occupies(goal.part, seat)):
                    break  # placed, or in its seat but imperfect: leave it (re-grasping a jammed part does harm)
                ctl.phase(f"retry {goal.part} after: goal not met")
                safe_retreat(ctl)
            except ExpertFailure as exc:
                ctl.phase(f"retry {goal.part} after: {exc}")
                ctl.hold(2, grip=1.0)
                safe_retreat(ctl)
    ctl.hold(10)


_do_goal = do_goal  # old name

EXPERTS = {"bolt_to_tray": expert_bolt_to_tray, "bolt_and_nut_to_fixture": expert_bolt_and_nut}


def run_expert(ctl: Ctl) -> dict:
    task_id = ctl.env.task.task_id
    fn = expert_generic if (_phase_search_enabled() and not getattr(ctl, "_in_search", False) and _ps_task_ok(ctl)) else EXPERTS.get(task_id, expert_generic)
    err = None
    try:
        fn(ctl)
        while True:  # wait for the success hold or the step limit
            ctl.hold(1)
    except EpisodeDone:
        pass
    except ExpertFailure as exc:
        err = str(exc)
    except Exception as exc:  # noqa: BLE001
        err = f"{type(exc).__name__}: {exc}"
    res = ctl.last
    return {"success": bool(res.success) if res else False, "score": float(res.score) if res else 0.0,
            "quality": float(res.quality) if res else 0.0, "quality_limit": res.quality_limit if res else None,
            "steps": ctl.env.step_count, "error": err, "phases": ctl.log.phases}


# ----------------------------------------------------------------------------- skills (merged from track/B-skills v4)
# The skills agent's drop-in replacements (insert_bolt -> insert_bolt_centred, bolt_corner, bolt_tip_depth,
# bolt_grasp_pose, topple_nut, place_washer), installed into this module on import. Set RC_NO_SKILLS=1 to run
# the pre-merge expert. Packaging: ship skills.py next to experts.py and expert_lib.py.
if not os.environ.get("RC_NO_SKILLS"):
    try:
        import skills as _skills  # noqa: E402  (imports this module back; every name above is defined)

        _skills.install()
    except ImportError:  # a package without skills.py keeps the pre-merge expert: say so loudly
        print("[experts] WARNING: skills.py not found next to experts.py; running the pre-merge expert",
              file=sys.stderr, flush=True)
