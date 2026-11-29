"""Merged into tracks/B_data from track/B-skills 4cd39d5 (skills agent v4); experts.py installs SWAPS on import.

Skill library on top of Track B's privileged expert (tracks/B_data/experts.py).

Each skill is a drop-in replacement for one of B's functions, with the same signature. `install()` swaps them into
B's module (experts.<name> = skill), so the rest of B's expert (task dispatch, retries) is unchanged and a skill can
be merged by copying one function. `run_expert` = B's run_expert with the skills installed.

Knobs are env vars so the bench can sweep them without code edits (defaults = the best measured values).

Swaps (SWAPS, all measured on 62 pairings x 30 seeds, logs/compare_v3.txt):
  insert_bolt -> insert_bolt_centred: transit swept with the held bolt in the collision check (plan_transit),
      insert until the fingers are SK_HANDCLR above the top face (hand_low_z), guarded seat (guarded_seat:
      stop on tracking lag, lateral compliance, spiral), centre tip and bearing face before opening.
  bolt_corner / bolt_tip_depth: grasp near the head end (M30 0.100, M24 0.065, M16 0.040 m from the tip).
  bolt_grasp_pose: standing/leaning bolt grasp raised until the gripper clears the fixture.
  topple_nut: push high and slow, repeat until the nut lies flat.
  place_washer: guarded last approach, no integral servo into the fixture face.
OPTIONAL (not installed, no gain measured): place_nut (guarded nut seat + hex wiggle + spiral).
Twin note: tool_lag() reads ctl.env.target and ctl.env.data.qpos; in an open-loop twin those are the twin's own,
so the stop/spiral only reacts to real misalignment when the seat phase runs on the real joint_pos.
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BDATA = HERE if (HERE / "experts.py").exists() else HERE.parent / "B_data"  # merged copy lives next to experts.py
if str(BDATA) not in sys.path:
    sys.path.insert(0, str(BDATA))

import numpy as np  # noqa: E402

import experts as X  # noqa: E402
from expert_lib import Ctl, ExpertFailure, axis_angle_R  # noqa: E402


def _f(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def _two_fast(ctl: Ctl | None = None) -> bool:
    if os.environ.get("RC_TWO_FAST", "0") != "1":
        return False
    return True if ctl is None else len(ctl.env.task.goals) >= 2


_TF_BOX = (-0.194, 0.444, -0.594, -0.494, 0.944)  # bottom, left, right, back, front (6mm inside safety limits)


def _box_bad(kin, q) -> bool:
    if not (kin.lo[0] <= q[0] <= kin.hi[0] and kin.lo[2] <= q[2] <= kin.hi[2]):
        return True
    boxb = getattr(kin, "_boxb", None)
    if boxb is None:
        return False
    pts = kin.d.xpos[boxb] - kin.d.xpos[kin._base]
    b, l, r, bk, fr = _TF_BOX
    return bool((pts[:, 2] < b).any() or (pts[:, 1] > l).any() or (pts[:, 1] < r).any()
                or (pts[:, 0] < bk).any() or (pts[:, 0] > fr).any())


# ----------------------------------------------------------------------------- bolt grasp point and insert depth

def bolt_corner(part) -> float:
    """Grasp point (pads' tip-edge centre) along the shank from the tip. M30x100: near its centre of mass
    (~69 mm from the tip) so the heavy bolt does not turn in the grip and can go deep before release."""
    L = round(part.length, 2)
    if L == 0.1:
        return _f("SK_C30", 0.100)
    if L == 0.07:
        return _f("SK_C24", 0.065)
    return _f("SK_C16", 0.040)


def bolt_tip_depth(part) -> float:
    """Tip depth below the hole's top face at release."""
    return max(X.BOLT_TIP_DEPTH, bolt_corner(part) - _f("SK_PADM", 0.035))


# ----------------------------------------------------------------------------- held-part collision checks

import mujoco  # noqa: E402

from expert_lib import STEP_SAFE, rot_angle  # noqa: E402


def _part_geoms(env, name):
    b = env.part_body[name]
    return {g for g in range(env.model.ngeom) if env.model.geom_bodyid[g] == b}


def held_hits(ctl: Ctl, name: str, local, q, tol: float = 0.0015, robot: bool = True,
              box_safe: bool = False) -> list:
    """Contacts at arm configuration q with the held part carried rigidly in the hand (in-hand pose `local`):
    held part vs world (not the robot), and (robot=True) robot vs world (not the held part)."""
    env, kin = ctl.env, ctl.kin
    m, d = kin.m, kin.d
    kin.sync()
    d.qpos[:6] = q
    mujoco.mj_kinematics(m, d)
    if box_safe and _box_bad(kin, q):
        return [("safety_box", "joint_origin", -0.01)]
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


def seg_clear(ctl, name, local, qa, qb, max_dq: float = 0.03, box_safe: bool = False) -> bool:
    n = max(2, int(math.ceil(float(np.max(np.abs(qb - qa))) / max_dq)))
    return all(not held_hits(ctl, name, local, qa + t * (qb - qa), box_safe=box_safe)
               for t in np.linspace(0, 1, n + 1)[1:])


def path_clear(ctl, name, local, qs, q0=None, box_safe: bool = False) -> bool:
    prev = ctl.q if q0 is None else q0
    for q in qs:
        if not seg_clear(ctl, name, local, prev, q, box_safe=box_safe):
            return False
        prev = q
    return True


_GRIP_GEOMS = None


def hand_low_z(ctl: Ctl, q) -> float:
    """Lowest point (z) of the gripper's finger geoms (pads, followers, spring links, couplers) at q,
    from their local bounding boxes."""
    global _GRIP_GEOMS
    m, d = ctl.kin.m, ctl.kin.d
    if _GRIP_GEOMS is None:
        _GRIP_GEOMS = [g for g in range(m.ngeom) if ctl.kin.robot_geom[g]
                       and any(k in m.body(m.geom_bodyid[g]).name for k in ("follower", "spring_link", "coupler", "driver"))
                       and (m.geom_contype[g] | m.geom_conaffinity[g])]
    d.qpos[:6] = q
    mujoco.mj_kinematics(m, d)
    low = 1e9
    for g in _GRIP_GEOMS:
        c, h = m.geom_aabb[g][:3], m.geom_aabb[g][3:]
        R = d.geom_xmat[g].reshape(3, 3)
        zc = d.geom_xpos[g][2] + R[2] @ c
        low = min(low, zc - float(np.abs(R[2]) @ h))
    return low


def _plan_steps(ctl: Ctl, plan, rot_step: float) -> float:
    q_prev = ctl.q
    total = 0.0
    step_j = min(rot_step, STEP_SAFE)
    for kind, x in plan:
        if kind == "joint":
            total += max(1, int(math.ceil(float(np.max(np.abs(x - q_prev))) / step_j)))
            q_prev = x
        else:
            if not x:
                continue
            p0, _ = ctl.kin.fk(q_prev)
            p1, _ = ctl.kin.fk(x[-1])
            dist = float(np.linalg.norm(p1 - p0))
            dq = float(np.max(np.abs(x[-1] - q_prev)))
            total += max(1.0, dist / (X.P.v_free * 0.05), dq / STEP_SAFE)
            q_prev = x[-1]
    return total


def _plan_transit_fast(ctl: Ctl, name: str, local, p_high, Rg, rot_step: float):
    """Box-safe, minimum-step transit: tries direct 1-segment joint move, then 2-segment (up, joint) across
    low-to-high z_ups, then 4-segment fallback."""
    p_now, R_now = ctl.cmd_pose()
    q_high, err = ctl.kin.ik(np.asarray(p_high, float), Rg, ctl.q, iters=150)
    seeds = [ctl.q, q_high] if err < 0.002 else [ctl.q]
    best, best_cost = None, 1e9

    # (0) Direct 1-segment joint move (zero vertical lift)
    for s in seeds:
        qh, e = ctl.kin.ik(np.asarray(p_high, float), Rg, s, iters=150)
        if e > 0.002:
            continue
        qh[5] = ctl.q[5] + X.wrap(qh[5] - ctl.q[5])
        if not held_hits(ctl, name, local, qh, box_safe=True) and seg_clear(ctl, name, local, ctl.q, qh, box_safe=True):
            cand = [("joint", qh)]
            c = _plan_steps(ctl, cand, rot_step)
            if c < best_cost:
                best, best_cost = cand, c
    if best is not None:
        return best

    # (a) 2-segment (up, joint) across low-to-high lift heights
    ups = []
    for z_up in (0.24, 0.28, 0.32, 0.40, 0.48):
        z = max(z_up, p_now[2])
        if z - p_now[2] < 0.015:
            continue
        try:
            up = ctl.plan_line(np.array([p_now[0], p_now[1], z]), R_now)
        except ExpertFailure:
            continue
        if not path_clear(ctl, name, local, up, box_safe=True):
            continue
        ups.append((z, up))
        q_up = up[-1]
        for s in seeds + [q_up]:
            qh, e = ctl.kin.ik(np.asarray(p_high, float), Rg, s, iters=150)
            if e > 0.002:
                continue
            qh[5] = q_up[5] + X.wrap(qh[5] - q_up[5])
            if not held_hits(ctl, name, local, qh, box_safe=True) and seg_clear(ctl, name, local, q_up, qh, box_safe=True):
                cand = [("line", up), ("joint", qh)]
                c = _plan_steps(ctl, cand, rot_step)
                if c < best_cost:
                    best, best_cost = cand, c
    if best is not None:
        return best

    # (b) 4-segment fallback (box-safe)
    for z, up in ups:
        q_up = up[-1]
        qr, e = ctl.kin.ik(np.array([p_now[0], p_now[1], z]), Rg, q_up, iters=150)
        if e > 0.002:
            continue
        qr[5] = q_up[5] + X.wrap(qr[5] - q_up[5])
        if held_hits(ctl, name, local, qr, box_safe=True) or not seg_clear(ctl, name, local, q_up, qr, box_safe=True):
            continue
        try:
            across = ctl.plan_line(np.array([p_high[0], p_high[1], z]), Rg, q0=qr)
            down = ctl.plan_line(np.asarray(p_high, float), Rg, q0=across[-1])
        except ExpertFailure:
            continue
        if path_clear(ctl, name, local, across, qr, box_safe=True) and path_clear(ctl, name, local, down, across[-1], box_safe=True):
            return [("line", up), ("joint", qr), ("line", across), ("line", down)]
    return plan_transit(ctl, name, local, p_high, Rg)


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
    tf = _two_fast(ctl)
    for kind, x in plan:
        if kind == "line":
            ctl.follow(x, vmax=X.P.v_free)
            if not tf:
                ctl.settle(tol=X.P.corner_tol, max_n=6)
        else:
            ctl.joint_move(x, step=rot_step)


# ----------------------------------------------------------------------------- force-stopped (guarded) seating
# Uses only what the policy can observe: the commanded joint target and the measured joint positions (lag between
# the commanded and the measured tool pose). No contact forces, no part poses during the descent.

def tool_lag(ctl: Ctl) -> np.ndarray:
    """Commanded tool position minus measured tool position (m), from the joint target and joint_pos."""
    pt, _ = ctl.kin.fk(ctl.env.target)
    pa, _ = ctl.kin.fk(ctl.env.data.qpos[:6].copy())
    return pt - pa


def guarded_line(ctl: Ctl, p_goal: np.ndarray, R: np.ndarray, v: float, lag0: np.ndarray, comply: bool = True,
                 z_stop: float | None = None, xy_tol: float | None = None, grip=None):
    """Move the commanded tool position toward p_goal at v (m/s), one IK per step. Lateral compliance: when the
    measured tool lags the command sideways (a part guided by a chamfer or bore wall), the command follows the
    measurement. Stops when the measured tool lags the command vertically by more than z_stop (contact below).
    Returns ("reached" | "contact", commanded position)."""
    z_stop = _f("SK_ZSTOP", 0.0025) if z_stop is None else z_stop
    xy_tol = _f("SK_XYTOL", 0.0006) if xy_tol is None else xy_tol
    p_cmd, _ = ctl.kin.fk(ctl.env.target)
    shift = np.zeros(3)
    for _ in range(400):
        dl = tool_lag(ctl) - lag0
        if dl[2] > z_stop:  # commanded below measured: blocked
            return "contact", p_cmd
        if comply and dl[2] > _f("SK_COMPLYZ", 0.0008) and np.linalg.norm(dl[:2]) > xy_tol:
            corr = np.array([dl[0], dl[1], 0.0]) * _f("SK_COMPLY", 0.8)
            shift -= corr
            p_cmd = p_cmd - corr
        d = (p_goal + shift) - p_cmd
        L = float(np.linalg.norm(d))
        if L < 1e-4:
            return "reached", p_cmd
        p_cmd = p_cmd + d * min(1.0, v * 0.05 / L)
        q, err = ctl.kin.ik(p_cmd, R, ctl.env.target)
        if err > 0.005:
            return "contact", p_cmd
        ctl.step_to(q, grip)
    return "reached", p_cmd


def guarded_seat(ctl: Ctl, p_goal: np.ndarray, R: np.ndarray, top_drop: float, final_xy=None, grip=None,
                 v_seat: float | None = None, settle_n: int | None = None) -> str:
    """Descend from the current (pre) pose to p_goal with lateral compliance; on a vertical stop above the
    seat's mouth (the part sits on the face, the estimate is off by more than the chamfer catches), back off
    2 mm and probe a spiral of offsets (2-10 mm). `top_drop`: commanded descent from the start pose at which
    the part reaches the seat's top face. `final_xy()`: optional xy correction applied compliantly at the end."""
    lag0 = tool_lag(ctl)
    p0, _ = ctl.kin.fk(ctl.env.target)
    v = (_f("SK_VSEAT", X.P.v_contact) if v_seat is None else v_seat)
    st, p_cmd = guarded_line(ctl, p_goal, R, v, lag0, grip=grip)
    tries = 0
    rings = [(r, k) for r in (0.002, 0.004, 0.006, 0.008, 0.010) for k in range(8 if r > 0.003 else 6)]
    while st == "contact" and tries < len(rings):
        ctl.phase("seat contact")
        down = p0[2] - p_cmd[2]
        if down > top_drop + 0.006:  # already inside the mouth: a jam lower down, not a miss
            break
        r, k = rings[tries]
        tries += 1
        n = 8 if r > 0.003 else 6
        ang = 2 * math.pi * k / n + (0.5 if r > 0.003 else 0.0)
        up = p_cmd + np.array([0, 0, 0.002])
        guarded_line(ctl, up, R, 0.05, lag0, comply=False, z_stop=1.0, grip=grip)
        probe = np.array([p_goal[0] + r * math.cos(ang), p_goal[1] + r * math.sin(ang), up[2]])
        guarded_line(ctl, probe, R, 0.05, lag0, comply=False, z_stop=1.0, grip=grip)
        st, p_cmd = guarded_line(ctl, np.array([probe[0], probe[1], p_goal[2]]), R, v, lag0, grip=grip)
    if final_xy is not None and st == "reached":
        for _ in range(int(_f("SK_FINAL", 2))):
            e = final_xy()
            if np.linalg.norm(e) < 0.0003:
                break
            e = e * min(1.0, 0.003 / max(1e-9, float(np.linalg.norm(e))))
            pc, _ = ctl.kin.fk(ctl.env.target)
            guarded_line(ctl, pc + np.array([e[0], e[1], 0.0]), R, 0.02, tool_lag(ctl), comply=False,
                         z_stop=1.0, grip=grip)
    ctl.settle(tol=0.001, max_n=(int(_f("SK_SETTLE", 10)) if settle_n is None else settle_n), grip=grip)
    return st


def soft_release(ctl: Ctl, g_final: float = 0.5) -> None:
    """Open slowly through the contact width, so the grip force fades and the part slides down guided by the
    pads instead of being kicked by them (an instant open knocked the M30 bolt 2-3 mm off the hole axis)."""
    n = int(_f("SK_RELN", 0))
    if n <= 0:
        X.release(ctl, g_final)
        return
    gm = X.gripper_meas(ctl)
    lo, hi = gm - _f("SK_RELLO", 0.03), gm + _f("SK_RELHI", 0.03)
    for k in range(1, n + 1):
        ctl.hold(1, grip=lo + (hi - lo) * k / n)
    ctl.hold(X.P.open_steps, grip=g_final)


def insert_bolt(ctl: Ctl, sc, name: str, seat_id: str, on: str = "") -> None:
    """B's insert_bolt with a transit whose sweep is checked with the bolt carried in the hand (B's joint move
    checks the arm only, so the long M30 bolt was knocked against the block and turned in the grip)."""
    seat = sc.seat(seat_id)
    part = sc.part(name)
    if not X.holding(ctl, name):
        raise ExpertFailure(f"{name} not in hand before insertion")
    tf = _two_fast(ctl)
    heavy = sc.env.mass(name) > 0.02
    pre_h = X.P.bolt_pre_h
    high_h = (0.05 if heavy else 0.03) if tf else X.P.bolt_high_h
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
        pres.append(pg + np.array([0, 0, pre_h]))
    rot_step = _f("SK_ROTSTEP", 0.049) if heavy else 0.049
    # candidates by joint distance; the first whose pre pose is feasible and whose transit is clear
    scored = []
    for i, (pg, Rg) in enumerate(cands):
        q = X.feasible(ctl, pg, Rg)
        if q is None or X.feasible(ctl, pres[i], Rg, q) is None:
            continue
        scored.append((float(np.max(np.abs(q - ctl.q))), i))
    scored.sort()
    plan, i = None, None
    if tf:
        best_cost = 1e9
        for _c, j in scored[:12]:
            if _c / min(rot_step, STEP_SAFE) >= best_cost:
                break
            high = pres[j] + np.array([0, 0, high_h])
            p_cand = _plan_transit_fast(ctl, name, local, high, cands[j][1], rot_step)
            if p_cand is not None:
                cost = _plan_steps(ctl, p_cand, rot_step)
                if cost < best_cost:
                    best_cost, plan, i = cost, p_cand, j
    else:
        for _c, j in scored[:int(_f("SK_NCAND", 10))]:
            high = pres[j] + np.array([0, 0, high_h])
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
    high = pre + np.array([0, 0, high_h])
    depth_adj = 0.0
    if os.environ.get("SK_AUTODEPTH", "1") == "1":
        q_ins = X.feasible(ctl, pg, Rg)
        if q_ins is not None:
            clr = _f("SK_HANDCLR", 0.004)
            room = hand_low_z(ctl, q_ins) - (seat.top_z + lift_on + clr)
            d0 = X.bolt_tip_depth(part)
            dmax = _f("SK_DMAX", 0.75) * part.length
            depth_adj = float(np.clip(room, X.BOLT_TIP_DEPTH - d0, dmax - d0))
            pg = pg - np.array([0, 0, depth_adj])
            if X.feasible(ctl, pg, Rg, q_ins) is None:
                pg = pg + np.array([0, 0, depth_adj])
                depth_adj = 0.0
    ctl.depth_adj = depth_adj
    ctl.phase(f"transit {name}")
    run_transit(ctl, plan, rot_step)
    q_high = ctl.q
    ctl.servo(q_high, tol=0.002, max_n=(15 if tf else 30))
    str_tol = math.radians(_f("SK_STRTOL", 0.4))
    for _ in range(2):
        p_l, R_l = X.in_hand(ctl, sc, name)
        _pt, Rt = ctl.tcp()
        a_w = Rt @ R_l[:, 0]
        ang = math.acos(min(1.0, float(a_w[2])))
        if ang < str_tol:
            break
        axis = np.cross(a_w, np.array([0, 0, 1.0]))
        ctl.joint_move(q_high)
        _pn, Rn = ctl.kin.fk(q_high)
        Rg2 = axis_angle_R(axis / np.linalg.norm(axis), ang) @ Rn
        R_part = Rg2 @ R_l
        tip_t = np.array([seat.xy[0], seat.xy[1], seat.top_z + lift_on - X.bolt_tip_depth(part) - depth_adj])
        p_part = tip_t - R_part @ np.array([part.tip_x, 0, 0])
        pg2 = p_part - Rg2 @ p_l
        pre2 = pg2 + np.array([0, 0, pre_h + depth_adj])
        high2 = pre2 + np.array([0, 0, high_h])
        if X.feasible(ctl, high2, Rg2, q_high) is None or X.feasible(ctl, pre2, Rg2, q_high) is None:
            break
        pg, pre, high, Rg = pg2, pre2, high2, Rg2
        ctl.phase(f"straighten {name}")
        ctl.line(high, Rg, vmax=X.P.v_near, wmax=0.6)
        q_high = ctl.q
        ctl.servo(q_high, tol=0.002, max_n=(15 if tf else 30))
    off = ctl.env.target - q_high
    qs = ctl.plan_line(pre, Rg, q0=q_high)
    ctl.follow([q + off for q in qs], vmax=X.P.v_near)
    q_pre = qs[-1]
    ctl.servo(q_pre, tol=0.001, max_n=(35 if tf else 40))
    if not X.holding(ctl, name):
        raise ExpertFailure(f"{name} dropped in transit")
    p_l2, R_l2 = X.in_hand(ctl, sc, name)
    tip_now = ctl.tcp()[0] + ctl.tcp()[1] @ (p_l2 + R_l2 @ np.array([part.tip_x, 0, 0]))
    err = np.array([seat.xy[0] - tip_now[0], seat.xy[1] - tip_now[1], 0.0])
    if np.linalg.norm(err) > 0.012:
        err *= 0.012 / np.linalg.norm(err)
    ctl.phase(f"insert {name}")
    if os.environ.get("SK_GUARD", "1") == "1":
        guarded_seat(ctl, pg + err, Rg, top_drop=pre_h + depth_adj,
                     final_xy=lambda: np.array(seat.xy) - 0.5 * (sc.env.bolt_points(name)["tip"][:2]
                                                                + sc.env.bolt_points(name)["under_head"][:2]))
    else:
        qs = ctl.plan_line(pg + err, Rg, q0=q_pre)
        off = ctl.env.target - q_pre
        ctl.follow([q + off for q in qs], vmax=X.P.v_contact)
        ctl.servo(qs[-1], tol=0.001, max_n=25)
        for _ in range(int(_f("SK_FINAL", 2))):  # centre the held bolt on the hole axis with the true state
            pts = sc.env.bolt_points(name)
            e = np.array(seat.xy) - 0.5 * (pts["tip"][:2] + pts["under_head"][:2])
            if np.linalg.norm(e) < 0.0003:
                break
            pc, Rc = ctl.cmd_pose()
            ctl.line(pc + np.array([e[0], e[1], 0.0]), Rc, vmax=0.03)
            ctl.servo(ctl.q, tol=0.0008, max_n=10)
    ctl.phase(f"release {name}")
    if tf and int(_f("SK_RELN", 0)) <= 0:
        if part.length >= 0.09:
            gm = X.gripper_meas(ctl)
            for dg in (0.012, 0.028, 0.055):
                ctl.hold(1, grip=min(0.5, gm + dg))
            ctl.hold(2, grip=0.5)
        else:
            ctl.hold(X.P.open_steps, grip=0.5)
        ctl.hold(2)
        p, R = ctl.cmd_pose()
        try:
            ctl.line(p - R[:, 2] * 0.04 + np.array([0, 0, 0.02]), R, vmax=X.P.v_near)
        except ExpertFailure:
            pass
        if not on and bolt_axis_offset(sc, name, seat) > 0.0013:
            try:
                recentre_bolt(ctl, sc, name, seat_id)
            except ExpertFailure:
                if X.holding(ctl, name):
                    X.release(ctl, 0.5)
                    X.safe_retreat(ctl, 0.25)
    else:
        soft_release(ctl, 0.5)
        ctl.hold(2)
        p, R = ctl.cmd_pose()
        try:
            ctl.line(p - R[:, 2] * 0.04 + np.array([0, 0, 0.02]), R, vmax=X.P.v_near)
        except ExpertFailure:
            pass
        X.safe_retreat(ctl, 0.25)


def bolt_axis_offset(sc, name: str, seat) -> float:
    pts = sc.env.bolt_points(name)
    c = np.array(seat.xy)
    return float(max(np.linalg.norm(pts["tip"][:2] - c), np.linalg.norm(pts["under_head"][:2] - c)))


def recentre_bolt(ctl: Ctl, sc, name: str, seat_id: str) -> None:
    """A bolt standing in its hole but off the axis (it leans on the bore wall after the drop): grasp the head
    top-down, lift it a few mm, centre tip and bearing face on the hole axis, set it down from ~1 mm, open."""
    seat = sc.seat(seat_id)
    part = sc.part(name)
    env = sc.env
    pts = env.bolt_points(name)
    if pts["tip"][2] > seat.top_z or pts["axis"][2] < math.cos(math.radians(12)):
        return  # not standing in the bore
    if bolt_axis_offset(sc, name, seat) < _f("SK_RECTOL", 0.0008):
        return
    head_w = part.across_flats
    g_open = min(1.0, X.g_for_gap(head_w + 0.02))
    uh = pts["under_head"]
    tip_z = uh[2] + _f("SK_RECPAD", 0.005)  # pad tips this far above the bearing face
    yaw = X.cur_yaw(ctl)
    R = X.topdown_R(yaw)
    p = np.array([pts["head"][0], pts["head"][1], tip_z + X.tip_depth(g_open)])
    ctl.phase(f"recentre approach {name}")
    X.approach_from_above(ctl, sc, p + np.array([0, 0, 0.04]), R, g_open)
    X.descend_slow(ctl, p, R, g_open)
    ctl.settle(tol=0.003, max_n=6)
    ctl.phase(f"recentre close {name}")
    ctl.hold(X.P.close_steps, grip=0.0)
    if not X.holding(ctl, name):
        raise ExpertFailure(f"recentre: no grip on {name}")
    ctl.phase(f"recentre lift {name}")
    pc, Rc = ctl.cmd_pose()
    lift = _f("SK_RECLIFT", 0.004)
    ctl.line(pc + np.array([0, 0, lift]), Rc, vmax=0.05)
    ctl.servo(ctl.q, tol=0.001, max_n=10)
    for _ in range(3):
        pts = env.bolt_points(name)
        mid = 0.5 * (pts["tip"][:2] + pts["under_head"][:2])
        e = np.array(seat.xy) - mid
        if np.linalg.norm(e) < 0.0003:
            break
        pc, Rc = ctl.cmd_pose()
        ctl.line(pc + np.array([e[0], e[1], 0.0]), Rc, vmax=0.03)
        ctl.servo(ctl.q, tol=0.0008, max_n=10)
    ctl.phase(f"recentre set down {name}")
    pts = env.bolt_points(name)
    dz = float(pts["under_head"][2]) - (seat.top_z + _f("SK_RECDROP", 0.001))
    pc, Rc = ctl.cmd_pose()
    ctl.line(pc - np.array([0, 0, max(0.0, dz)]), Rc, vmax=0.03)
    ctl.servo(ctl.q, tol=0.0008, max_n=8)
    X.release(ctl, g_open)
    ctl.hold(2)
    pc, Rc = ctl.cmd_pose()
    ctl.line(pc + np.array([0, 0, 0.05]), Rc, vmax=X.P.v_near)


def insert_bolt_centred(ctl: Ctl, sc, name: str, seat_id: str, on: str = "") -> None:
    """insert_bolt, then (no washer under the head) recentre_bolt when the bolt came to rest off the axis."""
    insert_bolt(ctl, sc, name, seat_id, on)
    if on or os.environ.get("SK_RECENTRE", "0") == "0":
        return
    b = sc.env.part_body[name]
    for _ in range(25):
        if np.linalg.norm(sc.env.data.cvel[b][3:]) < 0.01:
            break
        ctl.hold(1)
    recentre_bolt(ctl, sc, name, seat_id)


def topple_nut(ctl: Ctl, sc, name: str) -> None:
    """B's topple_nut with the push high on the nut (pad tips SK_TOPH below its top: a tipping moment, not a
    shove), slower, and repeated (alternating sides) until the nut lies on a face."""
    for attempt in range(int(_f("SK_TOPN", 3))):
        if not X.is_on_edge(sc, name):
            return
        pos, R = sc.pose(name)
        part = sc.part(name)
        n = np.array([R[0, 2], R[1, 2], 0.0])
        n /= np.linalg.norm(n)
        fp = sc.env.fixture_pose

        def clearance(nn):
            start = pos[:2] - nn[:2] * (0.5 * part.thickness + 0.012)
            land = pos[:2] + nn[:2] * (0.5 * part.across_flats + 0.01)
            return min(fp.distance(start) - 0.02, fp.distance(land))

        if (clearance(-n) > clearance(n)) != bool(attempt % 2):
            n = -n
        yaw = X.yaw_near(math.atan2(n[1], n[0]), X.cur_yaw(ctl))
        Rg = X.topdown_R(yaw)
        top = pos[2] + 0.5 * part.across_flats
        tip_z = top - _f("SK_TOPH", 0.012)
        start = pos - n * (0.5 * part.thickness + 0.012)
        gz = tip_z + X.tip_depth(0.0)
        ctl.phase(f"topple {name}")
        tf = _two_fast(ctl)
        X.approach_from_above(ctl, sc, np.array([start[0], start[1], gz + (0.02 if tf else 0.03)]), Rg, 0.0)
        X.descend_slow(ctl, np.array([start[0], start[1], gz]), Rg, 0.0)
        end = pos + n * (0.5 * part.thickness + _f("SK_TOPD", 0.03))
        ctl.line(np.array([end[0], end[1], gz]), Rg, vmax=(0.11 if tf else _f("SK_TOPV", 0.08)), grip=0.0)
        X.lift(ctl, 0.04 if tf else 0.05, v=X.P.v_free)
        if tf:
            for _ in range(6):
                ctl.hold(1, grip=1.0)
                if not X.is_on_edge(sc, name):
                    b = sc.env.part_body[name]
                    if np.linalg.norm(sc.env.data.cvel[b][3:]) < 0.01:
                        break
        else:
            ctl.hold(6, grip=1.0)


def hex_wiggle(ctl: Ctl, R: np.ndarray, lag0: np.ndarray, amp: float = 0.08, n: int = 8, grip=None) -> bool:
    """Small yaw oscillation of the tool about vertical while pressing lightly down (z target 1.5 mm below the
    measured pose): lets a held nut's flats find the pocket's. True when the nut dropped in (no vertical lag)."""
    p, _ = ctl.kin.fk(ctl.env.target)
    for k in range(n):
        ang = amp * math.sin(2 * math.pi * (k + 1) / n)
        Rk = X.Rz(ang) @ R
        q, err = ctl.kin.ik(p - np.array([0, 0, 0.0015]), Rk, ctl.env.target)
        if err > 0.005:
            continue
        ctl.step_to(q, grip)
        if (tool_lag(ctl) - lag0)[2] < 0.001:
            q, _e = ctl.kin.ik(p - np.array([0, 0, 0.0015]), R, ctl.env.target)
            ctl.step_to(q, grip)
            return True
    q, _e = ctl.kin.ik(p, R, ctl.env.target)
    ctl.step_to(q, grip)
    return False


def place_nut(ctl: Ctl, sc, name: str, seat_id: str) -> None:
    """B's place_nut, with the last centimetres as a guarded seat: lateral compliance, stop on vertical lag,
    then a hex wiggle, then a spiral search; release only once down (or after the search)."""
    seat = sc.seat(seat_id)
    part = sc.part(name)
    p_l, R_l = X.in_hand(ctl, sc, name)
    target_z = seat.floor_z + 0.5 * part.thickness + 0.002
    cands = []
    for k in range(6):
        for flip in (np.eye(3), X._FLIP_X):
            R_part = X.Rz(seat.flat_normal_yaw + k * math.pi / 3) @ flip
            Rg = R_part @ R_l.T
            pg = np.array([seat.xy[0], seat.xy[1], target_z]) - Rg @ p_l
            cands.append((pg, Rg))
    i = X.choose_tool(ctl, cands)
    if i is None:
        raise ExpertFailure("no feasible nut placement")
    pg, Rg = cands[i]
    above = _f("SK_NUTABOVE", 0.012)  # guarded from this far above the seated pose (pocket depth + lead-in)
    depth = (seat.top_z - seat.floor_z)
    pre = pg + np.array([0, 0, depth + above])
    z_travel = max(pre[2] + 0.04, X.BLOCK_TOP + X.P.clear + (pg[2] - target_z) + 0.5 * part.thickness)
    ctl.phase(f"transit {name}")
    X.transit_to(ctl, pre, Rg, z_travel)
    ctl.servo(ctl.q, tol=0.001, max_n=10)
    ctl.phase(f"seat {name}")
    lag0 = tool_lag(ctl)
    v = _f("SK_VSEAT", X.P.v_contact)
    st, p_cmd = guarded_line(ctl, pg, Rg, v, lag0)
    if st == "contact":
        ctl.phase("seat contact: hex wiggle")
        if hex_wiggle(ctl, Rg, lag0):
            st, p_cmd = guarded_line(ctl, pg, Rg, v, lag0)
    if st == "contact":
        rings = [(r, k) for r in (0.002, 0.004, 0.006) for k in range(6)]
        for r, k in rings:
            ctl.phase("seat contact: spiral")
            up = p_cmd + np.array([0, 0, 0.002])
            guarded_line(ctl, up, Rg, 0.05, lag0, comply=False, z_stop=1.0)
            ang = 2 * math.pi * k / 6
            probe = np.array([pg[0] + r * math.cos(ang), pg[1] + r * math.sin(ang), up[2]])
            guarded_line(ctl, probe, Rg, 0.05, lag0, comply=False, z_stop=1.0)
            st, p_cmd = guarded_line(ctl, np.array([probe[0], probe[1], pg[2]]), Rg, v, lag0)
            if st == "contact" and hex_wiggle(ctl, Rg, lag0):
                st, p_cmd = guarded_line(ctl, np.array([probe[0], probe[1], pg[2]]), Rg, v, lag0)
            if st == "reached":
                break
    ctl.settle(tol=0.001, max_n=int(_f("SK_SETTLE", 10)))
    ctl.phase(f"release {name}")
    X.release(ctl, 0.75)
    X.retreat(ctl, 0.05)


def place_washer(ctl: Ctl, sc, name: str, centre: np.ndarray, guide_top: float | None = None) -> None:
    """B's place_washer with the last approach as a guarded descent (stop on vertical tracking lag, no integral
    servo): the pads met the fixture top face and the integral servo pushed them in up to ~200 N."""
    part = sc.part(name)
    tf = _two_fast(ctl)
    p_l, R_l = X.in_hand(ctl, sc, name)
    _p, R_now = ctl.cmd_pose()
    a_w = R_now @ R_l[:, 2]
    tgt = np.array([0, 0, 1.0]) if a_w[2] >= 0 else np.array([0, 0, -1.0])
    axis = np.cross(a_w, tgt)
    sn = np.linalg.norm(axis)
    Rfix = np.eye(3) if sn < 1e-6 else axis_angle_R(axis / sn, math.atan2(sn, float(a_w @ tgt)))
    Rg = Rfix @ R_now
    pg = centre - Rg @ p_l
    low = 0.5 * part.thickness
    clear_h = 0.025 if tf else X.P.clear
    z_travel = max(X.BLOCK_TOP + clear_h + low + 0.01, (guide_top or 0) + low + 0.03) + (pg[2] - centre[2])
    ctl.phase(f"transit {name}")
    p, R = ctl.cmd_pose()
    if p[2] < z_travel:
        ctl.line(np.array([p[0], p[1], z_travel]), R, vmax=X.P.v_free)
        ctl.settle(tol=X.P.corner_tol, max_n=(2 if tf else 6))
    ctl.line(np.array([pg[0], pg[1], z_travel]), Rg, vmax=X.P.v_free, wmax=(1.5 if tf else X.P.w_bolt))
    ctl.settle(tol=0.002, max_n=(14 if tf else 20))
    p_l, R_l = X.in_hand(ctl, sc, name)
    pg = centre - Rg @ p_l
    ctl.phase(f"seat {name}")
    if guide_top is not None:
        above = np.array([pg[0], pg[1], guide_top + low + 0.01 + (pg[2] - centre[2])])
        ctl.line(above, Rg, vmax=X.P.v_near)
        ctl.settle(tol=0.001, max_n=(5 if tf else 20))
        lag0 = tool_lag(ctl)
        guarded_line(ctl, pg, Rg, X.P.v_contact, lag0)
    else:
        p_now, _ = ctl.cmd_pose()
        d = pg - p_now
        L = float(np.linalg.norm(d))
        if L > X.P.slow_zone:
            ctl.line(pg - d / L * X.P.slow_zone, Rg, vmax=X.P.v_near)
        ctl.settle(tol=0.001, max_n=10)
        lag0 = tool_lag(ctl)
        guarded_line(ctl, pg, Rg, X.P.v_contact, lag0)
    ctl.settle(tol=0.001, max_n=10)
    ctl.phase(f"release {name}")
    X.release(ctl, 0.75)
    X.retreat(ctl, 0.05)


_B_GRASP_POSE = X.bolt_grasp_pose  # B's original (wrapped below)


def bolt_grasp_pose(ctl: Ctl, sc, name: str, yaw_ref: float):
    """B's bolt_grasp_pose; for a standing/leaning bolt, raise the grasp until the gripper at the grasp pose
    keeps clear of the fixture (a bolt leaning on the block put the pads on its top face: up to ~800 N)."""
    p, R, w = _B_GRASP_POSE(ctl, sc, name, yaw_ref)
    _pos, Rb = sc.pose(name)
    if math.acos(min(1.0, abs(Rb[2, 0]))) > math.radians(55):
        return p, R, w  # lying: unchanged
    part = sc.part(name)
    pts = sc.env.bolt_points(name)
    top_z = max(pts["tip"][2], pts["under_head"][2])
    for dz in np.arange(0.0, 0.04, 0.003):
        q, err = ctl.kin.ik(p + np.array([0, 0, dz]), R, ctl.q, iters=120)
        if err > 0.003:
            break
        hits = [h for h in ctl.kin.contacts(q) if "fixture" in h[0] or "fixture" in h[1]]
        if not hits:
            # keep at least 12 mm of shank between the pad tips and the bolt's upper end
            if p[2] + dz - X.tip_depth(X.g_for_gap(part.diameter)) > top_z - 0.012:
                break
            return p + np.array([0, 0, dz]), R, w
    return p, R, w


SWAPS = {"place_washer": place_washer, "bolt_grasp_pose": bolt_grasp_pose, "bolt_corner": bolt_corner, "bolt_tip_depth": bolt_tip_depth, "insert_bolt": insert_bolt_centred, "topple_nut": topple_nut}
OPTIONAL = {"place_nut": place_nut}  # guarded nut seat: no gain over B in sim (see README numbers)


def install(names=None) -> None:
    sel = os.environ.get("SK_SWAPS")
    names = names or (sel.split(",") if sel else list(SWAPS))
    for n in names:
        if n and n != "none":
            setattr(X, n, SWAPS.get(n) or OPTIONAL[n])


# ----------------------------------------------------------------------------- estimate-error injection (bench only)

_ORIG_SEAT = X.Scene.seat


def _noisy_seat(self, seat_id):
    """Scene.seat with every seat shifted by the episode's offset: the expert plans on a wrong fixture estimate
    (as the camera twin would), the engine scores on the true one."""
    import dataclasses
    seat = _ORIG_SEAT(self, seat_id)
    off = getattr(self.env, "_sk_off", None)
    if off is None:
        return seat
    return dataclasses.replace(seat, xy=(seat.xy[0] + off[0], seat.xy[1] + off[1]))


def set_seat_noise(env) -> None:
    mm = _f("SK_SEATNOISE", 0.0)
    if mm <= 0:
        env._sk_off = None
        X.Scene.seat = _ORIG_SEAT
        return
    key = int(abs(float(np.sum(env.data.qpos))) * 1e6) % (2 ** 32)
    ang = np.random.default_rng(key).uniform(0, 2 * math.pi)
    env._sk_off = (mm / 1000 * math.cos(ang), mm / 1000 * math.sin(ang))
    X.Scene.seat = _noisy_seat


def run_expert(ctl: Ctl) -> dict:
    install()
    set_seat_noise(ctl.env)
    return X.run_expert(ctl)
