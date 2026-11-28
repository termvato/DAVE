"""Skill library on top of Track B's privileged expert (tracks/B_data/experts.py).

Each skill is a drop-in replacement for one of B's functions, with the same signature. `install()` swaps them into
B's module (experts.<name> = skill), so the rest of B's expert (task dispatch, retries) is unchanged and a skill can
be merged by copying one function. `run_expert` = B's run_expert with the skills installed.

Knobs are env vars so the bench can sweep them without code edits (defaults = the best measured values).
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BDATA = HERE.parent / "B_data"
if str(BDATA) not in sys.path:
    sys.path.insert(0, str(BDATA))

import numpy as np  # noqa: E402

import experts as X  # noqa: E402
from expert_lib import Ctl, ExpertFailure, axis_angle_R  # noqa: E402


def _f(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


# ----------------------------------------------------------------------------- bolt grasp point and insert depth

def bolt_corner(part) -> float:
    """Grasp point (pads' tip-edge centre) along the shank from the tip. M30x100: near its centre of mass
    (~69 mm from the tip) so the heavy bolt does not turn in the grip and can go deep before release."""
    L = round(part.length, 2)
    if L == 0.1:
        return _f("SK_C30", 0.065)
    if L == 0.07:
        return _f("SK_C24", 0.033)
    return _f("SK_C16", 0.033)


def bolt_tip_depth(part) -> float:
    """Tip depth below the hole's top face at release."""
    return max(X.BOLT_TIP_DEPTH, bolt_corner(part) - _f("SK_PADM", 0.035))


# ----------------------------------------------------------------------------- held-part collision checks

import mujoco  # noqa: E402

from expert_lib import STEP_SAFE, rot_angle  # noqa: E402


def _part_geoms(env, name):
    b = env.part_body[name]
    return {g for g in range(env.model.ngeom) if env.model.geom_bodyid[g] == b}


def held_hits(ctl: Ctl, name: str, local, q, tol: float = 0.0015, robot: bool = True) -> list:
    """Contacts at arm configuration q with the held part carried rigidly in the hand (in-hand pose `local`):
    held part vs world (not the robot), and (robot=True) robot vs world (not the held part)."""
    env, kin = ctl.env, ctl.kin
    m, d = kin.m, kin.d
    kin.sync()
    d.qpos[:6] = q
    mujoco.mj_kinematics(m, d)
    pg = d.site_xpos[kin.site].copy()
    Rg = d.site_xmat[kin.site].reshape(3, 3).copy()
    p_l, R_l = local
    pos = pg + Rg @ p_l
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, (Rg @ R_l).ravel())
    a = env.part_qpos[name]
    d.qpos[a:a + 3] = pos
    d.qpos[a + 3:a + 7] = quat
    mujoco.mj_kinematics(m, d)
    mujoco.mj_collision(m, d)
    pgeoms = _part_geoms(env, name)
    out = []
    for c in d.contact[:d.ncon]:
        g1, g2 = int(c.geom1), int(c.geom2)
        if c.dist > -tol:
            continue
        r1, r2 = kin.robot_geom[g1], kin.robot_geom[g2]
        h1, h2 = g1 in pgeoms, g2 in pgeoms
        if (h1 and r2) or (h2 and r1) or (h1 and h2) or (r1 and r2):
            continue
        if h1 or h2:
            out.append(("held", m.geom(g2 if h1 else g1).name, float(c.dist)))
        elif robot and (r1 or r2):
            other = g2 if r1 else g1
            if kin.part_geom[other]:
                continue  # robot vs another loose part: B's checks ignore these too
            out.append(("robot", m.geom(other).name, float(c.dist)))
    return out


def seg_clear(ctl, name, local, qa, qb, max_dq: float = 0.03) -> bool:
    n = max(2, int(math.ceil(float(np.max(np.abs(qb - qa))) / max_dq)))
    return all(not held_hits(ctl, name, local, qa + t * (qb - qa)) for t in np.linspace(0, 1, n + 1)[1:])


def path_clear(ctl, name, local, qs, q0=None) -> bool:
    prev = ctl.q if q0 is None else q0
    for q in qs:
        if not seg_clear(ctl, name, local, prev, q):
            return False
        prev = q
    return True


def plan_transit(ctl: Ctl, name: str, local, p_high, Rg, z_ups=(0.32, 0.40, 0.48)):
    """A transit for a held part to (p_high, Rg) whose whole sweep (part carried rigidly) is clear of the world.
    Returns a list of ("line", qs) / ("joint", q) moves or None. Tries: up + joint move; up + rotate in place
    + line across + line down."""
    p_now, R_now = ctl.cmd_pose()
    q_high, err = ctl.kin.ik(np.asarray(p_high, float), Rg, ctl.q, iters=150)
    seeds = [ctl.q, q_high] if err < 0.002 else [ctl.q]
    for z_up in z_ups:
        z = max(z_up, p_now[2])
        try:
            up = ctl.plan_line(np.array([p_now[0], p_now[1], z]), R_now)
        except ExpertFailure:
            continue
        if not path_clear(ctl, name, local, up):
            continue
        q_up = up[-1]
        # (a) one joint move from the top of the lift to the high pose
        for s in seeds + [q_up]:
            qh, e = ctl.kin.ik(np.asarray(p_high, float), Rg, s, iters=150)
            if e > 0.002:
                continue
            qh[5] = q_up[5] + X.wrap(qh[5] - q_up[5])
            if not held_hits(ctl, name, local, qh) and seg_clear(ctl, name, local, q_up, qh):
                return [("line", up), ("joint", qh)]
        # (b) rotate in place at the top, line across at that height, line down to the high pose
        qr, e = ctl.kin.ik(np.array([p_now[0], p_now[1], z]), Rg, q_up, iters=150)
        if e > 0.002:
            continue
        qr[5] = q_up[5] + X.wrap(qr[5] - q_up[5])
        if held_hits(ctl, name, local, qr) or not seg_clear(ctl, name, local, q_up, qr):
            continue
        try:
            across = ctl.plan_line(np.array([p_high[0], p_high[1], z]), Rg, q0=qr)
            down = ctl.plan_line(np.asarray(p_high, float), Rg, q0=across[-1])
        except ExpertFailure:
            continue
        if path_clear(ctl, name, local, across, qr) and path_clear(ctl, name, local, down, across[-1]):
            return [("line", up), ("joint", qr), ("line", across), ("line", down)]
    return None


def run_transit(ctl: Ctl, plan, rot_step: float) -> None:
    for kind, x in plan:
        if kind == "line":
            ctl.follow(x, vmax=X.P.v_free)
            ctl.settle(tol=X.P.corner_tol, max_n=6)
        else:
            ctl.joint_move(x, step=rot_step)


def insert_bolt(ctl: Ctl, sc, name: str, seat_id: str, on: str = "") -> None:
    """B's insert_bolt with a transit whose sweep is checked with the bolt carried in the hand (B's joint move
    checks the arm only, so the long M30 bolt was knocked against the block and turned in the grip)."""
    seat = sc.seat(seat_id)
    part = sc.part(name)
    if not X.holding(ctl, name):
        raise ExpertFailure(f"{name} not in hand before insertion")
    p_l, R_l = X.in_hand(ctl, sc, name)
    local = (p_l, R_l)
    lift_on = sc.part(on).thickness if on else 0.0
    cands, pres = [], []
    for k in range(24):
        R_part = X.Rz(k * math.pi / 12) @ X._HEAD_UP
        Rg = R_part @ R_l.T
        tip_t = np.array([seat.xy[0], seat.xy[1], seat.top_z + lift_on - X.bolt_tip_depth(part)])
        p_part = tip_t - R_part @ np.array([part.tip_x, 0, 0])
        pg = p_part - Rg @ p_l
        cands.append((pg, Rg))
        pres.append(pg + np.array([0, 0, X.P.bolt_pre_h]))
    heavy = sc.env.mass(name) > 0.02
    rot_step = _f("SK_ROTSTEP", 0.02) if heavy else 0.049
    # candidates by joint distance; the first whose pre pose is feasible and whose transit is clear
    scored = []
    for i, (pg, Rg) in enumerate(cands):
        q = X.feasible(ctl, pg, Rg)
        if q is None or X.feasible(ctl, pres[i], Rg, q) is None:
            continue
        scored.append((float(np.max(np.abs(q - ctl.q))), i))
    scored.sort()
    plan, i = None, None
    for _c, j in scored[:int(_f("SK_NCAND", 10))]:
        high = pres[j] + np.array([0, 0, X.P.bolt_high_h])
        plan = plan_transit(ctl, name, local, high, cands[j][1])
        if plan is not None:
            i = j
            break
    if plan is None:
        if not scored:
            raise ExpertFailure("no feasible bolt insertion pose")
        raise ExpertFailure("no clear transit to the insertion pose")
    pg, Rg = cands[i]
    pre = pres[i]
    high = pre + np.array([0, 0, X.P.bolt_high_h])
    ctl.phase(f"transit {name}")
    run_transit(ctl, plan, rot_step)
    q_high = ctl.q
    ctl.servo(q_high, tol=0.002, max_n=30)
    for _ in range(2):
        p_l, R_l = X.in_hand(ctl, sc, name)
        _pt, Rt = ctl.tcp()
        a_w = Rt @ R_l[:, 0]
        ang = math.acos(min(1.0, float(a_w[2])))
        if ang < math.radians(1.5):
            break
        axis = np.cross(a_w, np.array([0, 0, 1.0]))
        ctl.joint_move(q_high)
        _pn, Rn = ctl.kin.fk(q_high)
        Rg2 = axis_angle_R(axis / np.linalg.norm(axis), ang) @ Rn
        R_part = Rg2 @ R_l
        tip_t = np.array([seat.xy[0], seat.xy[1], seat.top_z + lift_on - X.bolt_tip_depth(part)])
        p_part = tip_t - R_part @ np.array([part.tip_x, 0, 0])
        pg2 = p_part - Rg2 @ p_l
        pre2 = pg2 + np.array([0, 0, X.P.bolt_pre_h])
        high2 = pre2 + np.array([0, 0, X.P.bolt_high_h])
        if X.feasible(ctl, high2, Rg2, q_high) is None or X.feasible(ctl, pre2, Rg2, q_high) is None:
            break
        pg, pre, high, Rg = pg2, pre2, high2, Rg2
        ctl.phase(f"straighten {name}")
        ctl.line(high, Rg, vmax=X.P.v_near, wmax=0.6)
        q_high = ctl.q
        ctl.servo(q_high, tol=0.002, max_n=30)
    off = ctl.env.target - q_high
    qs = ctl.plan_line(pre, Rg, q0=q_high)
    ctl.follow([q + off for q in qs], vmax=X.P.v_near)
    q_pre = qs[-1]
    ctl.servo(q_pre, tol=0.001, max_n=40)
    if not X.holding(ctl, name):
        raise ExpertFailure(f"{name} dropped in transit")
    p_l2, R_l2 = X.in_hand(ctl, sc, name)
    tip_now = ctl.tcp()[0] + ctl.tcp()[1] @ (p_l2 + R_l2 @ np.array([part.tip_x, 0, 0]))
    err = np.array([seat.xy[0] - tip_now[0], seat.xy[1] - tip_now[1], 0.0])
    if np.linalg.norm(err) > 0.012:
        err *= 0.012 / np.linalg.norm(err)
    ctl.phase(f"insert {name}")
    qs = ctl.plan_line(pg + err, Rg, q0=q_pre)
    off = ctl.env.target - q_pre
    ctl.follow([q + off for q in qs], vmax=X.P.v_contact)
    ctl.servo(qs[-1], tol=0.001, max_n=25)
    ctl.phase(f"release {name}")
    X.release(ctl, 0.5)
    ctl.hold(2)
    p, R = ctl.cmd_pose()
    try:
        ctl.line(p - R[:, 2] * 0.04 + np.array([0, 0, 0.02]), R, vmax=X.P.v_near)
    except ExpertFailure:
        pass
    X.safe_retreat(ctl, 0.25)


SWAPS = {"bolt_corner": bolt_corner, "bolt_tip_depth": bolt_tip_depth, "insert_bolt": insert_bolt}


def install(names=None) -> None:
    sel = os.environ.get("SK_SWAPS")
    names = names or (sel.split(",") if sel else list(SWAPS))
    for n in names:
        if n:
            setattr(X, n, SWAPS[n])


def run_expert(ctl: Ctl) -> dict:
    install()
    return X.run_expert(ctl)
