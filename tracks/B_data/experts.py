"""Task experts for bolt_to_tray and bolt_and_nut_to_fixture (privileged state, track B).

Usage (in-process):
    env = TabletopEnv(task_id); env.reset(seed); ctl = Ctl(env); run_expert(ctl)
"""
from __future__ import annotations

import math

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
    clear = 0.035      # part clearance over the fixture block top during transit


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

def grasp(ctl: Ctl, sc: Scene, name: str, p_grasp: np.ndarray, R_grasp: np.ndarray, width: float,
          pre_open: float = 0.025) -> None:
    """Pre-shape, approach from above along the tool axis, descend, close, check."""
    g_open = min(1.0, g_for_gap(width + pre_open))
    approach = R_grasp[:, 2]
    p_pre = p_grasp - approach * P.approach_h
    ctl.phase(f"approach {name}")
    ctl.line(p_pre, R_grasp, vmax=P.v_free, grip=g_open)
    ctl.phase(f"descend {name}")
    ctl.line(p_grasp, R_grasp, vmax=P.v_near, grip=g_open)
    ctl.settle(tol=0.003, max_n=6)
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
    if p[2] < z_travel - 1e-3:
        ctl.line(np.array([p[0], p[1], z_travel]), R, vmax=P.v_free, grip=grip)
    ctl.line(np.array([p_goal[0], p_goal[1], max(z_travel, p_goal[2])]), R_goal, vmax=P.v_free, grip=grip)
    if p_goal[2] < z_travel - 1e-3:
        ctl.line(p_goal, R_goal, vmax=P.v_place, grip=grip)


def release(ctl: Ctl, width_open: float = 0.6) -> None:
    ctl.hold(P.open_steps, grip=width_open)


def retreat(ctl: Ctl, dz: float = 0.06) -> None:
    p, R = ctl.cmd_pose()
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
    drop = 0.010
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
        drop = 0.003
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

EXPERTS = {"bolt_to_tray": expert_bolt_to_tray}


def run_expert(ctl: Ctl) -> dict:
    task_id = ctl.env.task.task_id
    fn = EXPERTS[task_id]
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
