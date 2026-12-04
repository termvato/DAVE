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
    v_free = 0.50     # m/s: just under the 0.52 flange cap (1.2 was split into three sub-steps of 0.40)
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
    high = p_target.copy()
    if _near_fixture(sc, p_now, p_target):
        high[2] = max(p_target[2] + above_dz, z_clear)
    else:
        high[2] = p_target[2] + above_dz
    if p_now[2] < high[2] - 0.01 and _near_fixture(sc, p_now, p_now):
        ctl.line(np.array([p_now[0], p_now[1], high[2]]), _R, vmax=P.v_free, grip=grip)
    if not ctl.goto(high, R, grip=grip):
        safe_retreat(ctl, max(0.30, high[2]))
        if not ctl.goto(high, R, grip=grip):
            ctl.line(high, R, vmax=P.v_free, grip=grip)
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
        if cn > 0:
            ctl.settle(tol=P.corner_tol, max_n=cn)  # no corner cutting over the block edge
    ctl.line(np.array([p_goal[0], p_goal[1], max(z_travel, p_goal[2])]), R_goal, vmax=P.v_free, grip=grip)
    if p_goal[2] < z_travel - 1e-3:
        if cn > 0:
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
    lift(ctl, 0.03, v=P.v_near)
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
    theta = math.radians(50)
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
    ctl.hold(4, grip=1.0)
    lift(ctl, 0.05, v=P.v_free)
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
    if not ctl.goto(np.array([start[0], start[1], z + 0.05]), Rg, grip=0.0):
        ctl.line(np.array([start[0], start[1], z + 0.05]), Rg, vmax=P.v_free, grip=0.0)
    ctl.line(np.array([start[0], start[1], z]), Rg, vmax=P.v_near, grip=0.0)
    end = top + d * 0.05
    ctl.line(np.array([end[0], end[1], z]), Rg, vmax=0.2, grip=0.0)
    lift(ctl, 0.05, v=P.v_free)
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
    ctl.line(p + np.array([0, 0, _ps(ctl, "lift_bolt", 0.05)]), Rn, vmax=P.v_near)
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


def expert_bolt_and_nut(ctl: Ctl) -> None:
    env = ctl.env
    sc = Scene(env)
    goals = {g.part: g.seat for g in env.task.goals}
    bolt = next(n for n in goals if sc.part(n).shape == "bolt")
    nut = next(n for n in goals if sc.part(n).shape == "nut")
    goal_of = {g.part: g for g in env.task.goals}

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
    if not ctl.goto(high, Rg, check_parts=False, ignore=("pad",), step=0.02):
        top = np.array([high[0], high[1], max(0.40, high[2])])
        if not ctl.goto(top, Rg, check_parts=False, ignore=("pad",), step=0.02):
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


def _pick_goal(ctl: Ctl, sc: Scene, goal) -> bool:
    """Pick phase of a goal. Returns True if `_place_goal` should run next, False if the goal is already complete."""
    name = goal.part
    part = sc.part(name)
    seat = sc.seat(goal.seat) if goal.seat else None
    if goal.pose == "standing" and seat is not None and seat.kind == "tray" and part.shape == "bolt":
        stand_bolt_in_tray(ctl, sc, name)
        return False
    if goal.pose:
        raise ExpertFailure(f"goal kind not supported: {goal}")
    if seat is None:
        if part.shape != "washer" or not goal.on:
            raise ExpertFailure(f"goal kind not supported: {goal}")
        pick_washer(ctl, sc, name)
        return True
    if part.shape == "nut" and is_on_edge(sc, name):
        topple_nut(ctl, sc, name)
    if seat.kind == "tray":
        if part.shape == "bolt":
            pick_bolt(ctl, sc, name)
        elif part.shape == "washer":
            pick_washer(ctl, sc, name)
        else:
            pick_nut(ctl, sc, name)
    elif seat.kind == "hole_vertical" and part.shape == "bolt":
        _p, R = sc.pose(name)
        if abs(R[2, 0]) > math.sin(math.radians(45)):
            lay_down_leaning_bolt(ctl, sc, name)
        pick_bolt_tilted(ctl, sc, name)
    elif seat.kind == "hole_vertical" and part.shape == "washer":
        pick_washer(ctl, sc, name)
    elif seat.kind == "hex_pocket" and part.shape == "nut":
        pick_nut(ctl, sc, name)
    else:
        raise ExpertFailure(f"no skill for {part.shape} -> {seat.kind}")
    return True


def _place_goal(ctl: Ctl, sc: Scene, goal) -> None:
    """Place/insert phase of a goal (called after `_pick_goal` returned True)."""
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


def do_goal(ctl: Ctl, sc: Scene, goal) -> None:
    """One goal of any task: part -> seat, for the seat kinds the expert knows."""
    if _pick_goal(ctl, sc, goal):
        _place_goal(ctl, sc, goal)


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


def _get_shadow_env(ctl: Ctl):
    env = ctl.env
    sim = getattr(ctl, "_search_env", None)
    if sim is not None:
        if getattr(env, "variant", 0) != getattr(sim, "variant", 0):
            sim._use_variant(env.variant)
        return sim
    from rc_engine.tasks.tabletop import TabletopEnv
    sim = TabletopEnv(env.task_def)
    sim.render = False
    sim.profile = env.profile
    if getattr(env, "variant", 0) != getattr(sim, "variant", 0):
        sim._use_variant(env.variant)
    sim.reset(0)
    sim.enforce_safety_stop = True
    ctl._search_env = sim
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
        _place_goal(ctl, sc, cur_goal)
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
    orig_speed = sim._box.speed
    peak_v = [0.0]
    timed_out = [False]

    def _tracked_speed(data):
        v = orig_speed(data)
        if v > peak_v[0]:
            peak_v[0] = v
        return v

    def _step(action):
        if deadline is not None and _t.perf_counter() >= deadline:
            timed_out[0] = True
            raise EpisodeDone()
        res = orig_step(action)
        v = orig_speed(sim.data)
        if v > peak_v[0]:
            peak_v[0] = v
        if (not res.done and (sim.step_count >= max_steps or peak_v[0] >= 0.52
                              or sim.safety_peaks.get("tcp_force_n", 0.0) >= 135.0)):
            raise EpisodeDone()
        return res

    sim._box.speed = _tracked_speed
    sim.step = _step
    sim_ctl = Ctl(sim, max_steps=max_steps)
    sim_ctl.grip = ctl.grip
    sim_ctl._in_search = True
    sim_ctl._deadline = deadline
    had_cp = "_c_checkpoints" in globals()
    saved_cp = globals().get("_c_checkpoints", True)
    globals()["_c_checkpoints"] = False
    try:
        with _UseParams(sim_ctl, params):
            _run_remaining_in_ctl(sim_ctl, Scene(sim), mode, cur_goal, rest_goals)
    except EpisodeDone:
        pass
    except Exception:
        pass
    finally:
        if had_cp:
            globals()["_c_checkpoints"] = saved_cp
        else:
            globals().pop("_c_checkpoints", None)
        sim.__dict__.pop("step", None)
        sim._box.__dict__.pop("speed", None)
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


_PS_TWIN_STATE = {"last_step": -1, "used": 0.0}


def _search_boundary(ctl: Ctl, sc: Scene, mode: str, cur_goal, rem_goals: list, ordered: bool,
                     cur_params: dict | None, rem_boundaries: int) -> tuple[list, dict | None]:
    import time as _t
    budget_total = float(os.environ.get("RC_PHASE_SEARCH_BUDGET", "26.0"))
    call_cap = getattr(ctl, "_ps_call_cap", None)
    if call_cap is not None:
        budget_total = min(budget_total, float(call_cap))
    used = float(getattr(ctl, "search_time_s", 0.0))
    left = budget_total - used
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
            orders = _candidate_orders(ctl, sc, rem_goals, ordered)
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
        return best_order, best_params
    finally:
        ctl.search_time_s = float(getattr(ctl, "search_time_s", 0.0)) + (_t.perf_counter() - t0)
        if getattr(ctl.env.task, "task_id", None) == "twin":
            _PS_TWIN_STATE["used"] = ctl.search_time_s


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

    if getattr(env.task, "task_id", None) == "twin":
        if env.step_count < _PS_TWIN_STATE["last_step"]:
            _PS_TWIN_STATE["used"] = 0.0
        _PS_TWIN_STATE["last_step"] = env.step_count
        ctl.search_time_s = _PS_TWIN_STATE["used"]
        ctl._ps_call_cap = ctl.search_time_s + 5.0
    else:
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
                    needs_place = _pick_goal(ctl, sc, goal)
                if needs_place:
                    # After-grasp phase boundary
                    _, cur_params = _search_boundary(
                        ctl, sc, "place", goal, rem, ordered, cur_params, max(1, 2 * len(rem) + 1))
                    with _UseParams(ctl, cur_params):
                        _place_goal(ctl, sc, goal)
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
    if _phase_search_enabled() and not getattr(ctl, "_in_search", False):
        _expert_phase_search(ctl, ordered=ordered, goal_order=goal_order)
        return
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
    fn = expert_generic if (_phase_search_enabled() and not getattr(ctl, "_in_search", False)) else EXPERTS.get(task_id, expert_generic)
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
