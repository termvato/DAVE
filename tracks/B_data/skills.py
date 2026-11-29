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
import time as _time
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


def _ps(ctl: Ctl, key: str, default):
    ps = getattr(ctl, "_ps", None)
    return default if ps is None else ps.get(key, default)


def _ps_l(ctl: Ctl, light: bool, key: str, default):
    ps = getattr(ctl, "_ps", None)
    if ps is None:
        return default
    if light and (key + "_light") in ps:
        return ps[key + "_light"]
    return ps.get(key, default)


def _box_violation(ctl: Ctl, q) -> bool:
    kin = ctl.kin
    if not hasattr(kin, "_boxb"):
        return False
    if not (-4.450589 <= q[0] <= -1.413467) or not (-2.740167 <= q[2] <= -0.575959):
        return True
    sd = kin._sd
    sd.qpos[:6] = q
    mujoco.mj_kinematics(kin.m, sd)
    pts = sd.xpos[kin._boxb] - sd.xpos[kin._base]
    return bool((pts[:, 2] < -0.185).any() or (pts[:, 1] > 0.435).any() or (pts[:, 1] < -0.585).any()
                or (pts[:, 0] < -0.485).any() or (pts[:, 0] > 0.935).any())


def held_hits(ctl: Ctl, name: str, local, q, tol: float = 0.0015, robot: bool = True) -> list:
    """Contacts at arm configuration q with the held part carried rigidly in the hand (in-hand pose `local`):
    held part vs world (not the robot), and (robot=True) robot vs world (not the held part)."""
    if _ps(ctl, "box_safe", False) and _box_violation(ctl, q):
        return [("box", "safety_box", -0.01)]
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


def plan_transit(ctl: Ctl, name: str, local, p_high, Rg, z_ups=(0.32, 0.40, 0.48), fast_plan: bool = False):
    """A transit for a held part to (p_high, Rg) whose whole sweep (part carried rigidly) is clear of the world.
    Returns a list of ("line", qs) / ("joint", q) moves or None. Tries: up + joint move; up + rotate in place
    + line across + line down."""
    z_ups = _ps(ctl, "z_ups", z_ups)
    p_now, R_now = ctl.cmd_pose()
    q_high, err = ctl.kin.ik(np.asarray(p_high, float), Rg, ctl.q, iters=150)
    seeds = [ctl.q, q_high] if err < 0.002 else [ctl.q]
    p2f = fast_plan
    if p2f and _ps(ctl, "direct_transit", False):
        q0 = ctl.q
        for s in seeds:
            qh, e = ctl.kin.ik(np.asarray(p_high, float), Rg, s, iters=150)
            if e > 0.002:
                continue
            qh[5] = q0[5] + X.wrap(qh[5] - q0[5])
            if not held_hits(ctl, name, local, qh) and seg_clear(ctl, name, local, q0, qh):
                return [("joint", qh)]
    ups = {}
    if p2f:
        # Try fast 2-segment (up + joint) across all z_ups before falling back to 4-segment plans
        for z_up in z_ups:
            dl = getattr(ctl, "_deadline", None)
            if dl is not None and _time.perf_counter() >= dl:
                raise X.EpisodeDone()
            z = max(z_up, p_now[2])
            try:
                up = ctl.plan_line(np.array([p_now[0], p_now[1], z]), R_now)
            except ExpertFailure:
                continue
            if not path_clear(ctl, name, local, up):
                continue
            ups[z_up] = (z, up)
            q_up = up[-1]
            for s in seeds + [q_up]:
                qh, e = ctl.kin.ik(np.asarray(p_high, float), Rg, s, iters=150)
                if e > 0.002:
                    continue
                qh[5] = q_up[5] + X.wrap(qh[5] - q_up[5])
                if not held_hits(ctl, name, local, qh) and seg_clear(ctl, name, local, q_up, qh):
                    return [("line", up), ("joint", qh)]
    for z_up in z_ups:
        dl = getattr(ctl, "_deadline", None)
        if dl is not None and _time.perf_counter() >= dl:
            raise X.EpisodeDone()
        if z_up in ups:
            z, up = ups[z_up]
        elif p2f:
            continue
        else:
            z = max(z_up, p_now[2])
            try:
                up = ctl.plan_line(np.array([p_now[0], p_now[1], z]), R_now)
            except ExpertFailure:
                continue
            if not path_clear(ctl, name, local, up):
                continue
        q_up = up[-1]
        if not p2f:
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
        if e <= 0.002:
            qr[5] = q_up[5] + X.wrap(qr[5] - q_up[5])
            if not held_hits(ctl, name, local, qr) and seg_clear(ctl, name, local, q_up, qr):
                try:
                    across = ctl.plan_line(np.array([p_high[0], p_high[1], z]), Rg, q0=qr)
                    down = ctl.plan_line(np.asarray(p_high, float), Rg, q0=across[-1])
                except ExpertFailure:
                    across = down = None
                if across and down and path_clear(ctl, name, local, across, qr) and path_clear(ctl, name, local, down, across[-1]):
                    return [("line", up), ("joint", qr), ("line", across), ("line", down)]
        # (c) RC_PHASE_SEARCH box_safe only: translate across first with R_now, then rotate over the target
        if _ps(ctl, "box_safe", False):
            try:
                across0 = ctl.plan_line(np.array([p_high[0], p_high[1], z]), R_now, q0=q_up)
            except ExpertFailure:
                across0 = None
            if across0 and path_clear(ctl, name, local, across0, q_up):
                qa = across0[-1]
                for s in (qa, q_high):
                    qr2, e2 = ctl.kin.ik(np.array([p_high[0], p_high[1], z]), Rg, s, iters=150)
                    if e2 > 0.002:
                        continue
                    qr2[5] = qa[5] + X.wrap(qr2[5] - qa[5])
                    if held_hits(ctl, name, local, qr2) or not seg_clear(ctl, name, local, qa, qr2):
                        continue
                    try:
                        down2 = ctl.plan_line(np.asarray(p_high, float), Rg, q0=qr2)
                    except ExpertFailure:
                        continue
                    if path_clear(ctl, name, local, down2, qr2):
                        return [("line", up), ("line", across0), ("joint", qr2), ("line", down2)]
    return None


def _est_transit_steps(ctl: Ctl, plan, rot_step: float) -> float:
    q = ctl.q
    total = 0.0
    for kind, x in plan:
        if kind == "line":
            total += len(x) * 0.45
            if x:
                q = x[-1]
        else:
            total += float(np.max(np.abs(x - q))) / max(1e-6, min(rot_step, STEP_SAFE))
            q = x
    return total


def run_transit(ctl: Ctl, plan, rot_step: float, blend: bool = False) -> None:
    cn = int(_ps(ctl, "corner_max_n", 6))
    blend = blend or os.environ.get("SK_BLEND", "0") == "1"
    for kind, x in plan:
        if kind == "line":
            ctl.follow(x, vmax=X.P.v_free)
            if not blend and cn > 0:  # SK_BLEND=1: no stop at transit corners
                ctl.settle(tol=X.P.corner_tol, max_n=cn)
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
                 v_seat: float | None = None, settle_final: bool = False) -> str:
    """Descend from the current (pre) pose to p_goal with lateral compliance; on a vertical stop above the
    seat's mouth (the part sits on the face, the estimate is off by more than the chamfer catches), back off
    2 mm and probe a spiral of offsets (2-10 mm). `top_drop`: commanded descent from the start pose at which
    the part reaches the seat's top face. `final_xy()`: optional xy correction applied compliantly at the end."""
    lag0 = tool_lag(ctl)
    p0, _ = ctl.kin.fk(ctl.env.target)
    v = _ps(ctl, "v_seat", _f("SK_VSEAT", X.P.v_contact)) if v_seat is None else v_seat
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
    if settle_final:
        ctl.settle(tol=0.001, max_n=6, grip=grip)
        if final_xy is not None and st == "reached":
            for _ in range(int(_f("SK_FINAL", 3))):
                e = final_xy()
                if np.linalg.norm(e) < 0.00025:
                    break
                e = e * min(1.0, 0.003 / max(1e-9, float(np.linalg.norm(e))))
                pc, _ = ctl.kin.fk(ctl.env.target)
                guarded_line(ctl, pc + np.array([e[0], e[1], 0.0]), R, 0.04, tool_lag(ctl), comply=False,
                             z_stop=1.0, grip=grip)
                ctl.settle(tol=0.0008, max_n=4, grip=grip)
        return st
    if final_xy is not None and st == "reached":
        for _ in range(int(_ps(ctl, "sk_final", _f("SK_FINAL", 2)))):
            e = final_xy()
            if np.linalg.norm(e) < 0.0003:
                break
            e = e * min(1.0, 0.003 / max(1e-9, float(np.linalg.norm(e))))
            pc, _ = ctl.kin.fk(ctl.env.target)
            guarded_line(ctl, pc + np.array([e[0], e[1], 0.0]), R, 0.02, tool_lag(ctl), comply=False,
                         z_stop=1.0, grip=grip)
    sn = int(_ps(ctl, "sk_settle", _f("SK_SETTLE", 10)))
    if sn > 0:
        ctl.settle(tol=0.001, max_n=sn, grip=grip)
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
    p_l, R_l = X.in_hand(ctl, sc, name)
    local = (p_l, R_l)
    lift_on = sc.part(on).thickness if on else 0.0
    fast = getattr(ctl, "b1_fast", False)  # RC_B1_FAST (set by experts.b1_motion only)
    direct = getattr(ctl, "b1_direct", False)
    depth = 0.008 if direct else X.bolt_tip_depth(part)
    light = part.diameter < 0.024
    pre_h = _ps(ctl, "bolt_pre_h_light", X.P.bolt_pre_h) if light else X.P.bolt_pre_h
    high_h = 0.045 if fast else (_ps(ctl, "bolt_high_h_light", X.P.bolt_high_h) if light else X.P.bolt_high_h)
    cands, pres = [], []
    for k in range(24):
        R_part = X.Rz(k * math.pi / 12) @ X._HEAD_UP
        Rg = R_part @ R_l.T
        tip_t = np.array([seat.xy[0], seat.xy[1], seat.top_z + lift_on - depth])
        p_part = tip_t - R_part @ np.array([part.tip_x, 0, 0])
        pg = p_part - Rg @ p_l
        cands.append((pg, Rg))
        pres.append(pg + np.array([0, 0, pre_h]))
    heavy = sc.env.mass(name) > 0.02
    rot_step = _ps(ctl, "rot_step_heavy" if heavy else "rot_step",
                   _f("SK_ROTSTEP", 0.049) if heavy else 0.049)
    # candidates by joint distance; the first whose pre pose is feasible and whose transit is clear
    scored = []
    for i, (pg, Rg) in enumerate(cands):
        q = X.feasible(ctl, pg, Rg)
        if q is None or X.feasible(ctl, pres[i], Rg, q) is None:
            continue
        scored.append((float(np.max(np.abs(q - ctl.q))), i))
    scored.sort()
    cand_off = int(_ps(ctl, "cand_offset", 0))
    cand_list = scored[cand_off:] + scored[:cand_off] if cand_off and len(scored) > 1 else scored
    plan, i = None, None
    best_est = 1e9
    pick_best = light and _ps(ctl, "p2_fast", False)
    cand_limit = 6 if pick_best else int(_f("SK_NCAND", 10))
    for _c, j in cand_list[:cand_limit]:
        high = pres[j] + np.array([0, 0, high_h])
        if fast:
            pl = plan_transit(ctl, name, local, high, cands[j][1], z_ups=(0.27, 0.30, 0.32, 0.4, 0.48), fast_plan=pick_best)
        else:
            pl = plan_transit(ctl, name, local, high, cands[j][1], fast_plan=pick_best)
        if pl is not None:
            if not pick_best:
                plan, i = pl, j
                break
            est = _est_transit_steps(ctl, pl, rot_step)
            if est < best_est:
                best_est, plan, i = est, pl, j
            if len(pl) == 1:
                break
    if plan is None:
        if not scored:
            raise ExpertFailure("no feasible bolt insertion pose")
        raise ExpertFailure("no clear transit to the insertion pose")
    pg, Rg = cands[i]
    pre = pres[i]
    high = pre + np.array([0, 0, high_h])
    b30_fix = os.environ.get("RC_B30_AFTER_TOPPLE", "0") == "1" and part.diameter >= 0.029
    depth_adj = 0.0
    if os.environ.get("SK_AUTODEPTH", "1") == "1":
        q_ins = X.feasible(ctl, pg, Rg)
        if q_ins is not None:
            clr = _ps(ctl, "hand_clr", _f("SK_HANDCLR", 0.004))
            room = hand_low_z(ctl, q_ins) - (seat.top_z + lift_on + clr)
            d0 = depth
            dmax = _ps(ctl, "dmax", _f("SK_DMAX", 0.95 if b30_fix else 0.75)) * part.length
            depth_adj = float(np.clip(room, X.BOLT_TIP_DEPTH - d0, dmax - d0))
            pg = pg - np.array([0, 0, depth_adj])
            if X.feasible(ctl, pg, Rg, q_ins) is None:
                pg = pg + np.array([0, 0, depth_adj])
                depth_adj = 0.0
    ctl.depth_adj = depth_adj
    ctl.phase(f"transit {name}")
    run_transit(ctl, plan, rot_step, blend=pick_best and _ps(ctl, "transit_blend", False))
    q_high = ctl.q
    sh = int(_ps_l(ctl, light, "servo_high", 16 if fast else 30))
    sh_tol = float(_ps_l(ctl, light, "servo_high_tol", 0.002))
    if sh > 0:
        ctl.servo(q_high, tol=sh_tol, max_n=sh)
    for _ in range(int(_ps(ctl, "str_max", 2))):
        p_l, R_l = X.in_hand(ctl, sc, name)
        _pt, Rt = ctl.tcp()
        a_w = Rt @ R_l[:, 0]
        ang = math.acos(min(1.0, float(a_w[2])))
        str_tol = _ps(ctl, "str_tol_light", _f("SK_STRTOL", 0.4)) if light else _f("SK_STRTOL", 0.4)
        if ang < math.radians(str_tol):
            break
        axis = np.cross(a_w, np.array([0, 0, 1.0]))
        ctl.joint_move(q_high)
        _pn, Rn = ctl.kin.fk(q_high)
        Rg2 = axis_angle_R(axis / np.linalg.norm(axis), ang) @ Rn
        R_part = Rg2 @ R_l
        tip_t = np.array([seat.xy[0], seat.xy[1], seat.top_z + lift_on - depth - depth_adj])
        p_part = tip_t - R_part @ np.array([part.tip_x, 0, 0])
        pg2 = p_part - Rg2 @ p_l
        pre2 = pg2 + np.array([0, 0, pre_h + depth_adj])
        high2 = pre2 + np.array([0, 0, high_h])
        if X.feasible(ctl, high2, Rg2, q_high) is None or X.feasible(ctl, pre2, Rg2, q_high) is None:
            break
        pg, pre, high, Rg = pg2, pre2, high2, Rg2
        ctl.phase(f"straighten {name}")
        ctl.line(high, Rg, vmax=X.P.v_near, wmax=X.P.w_bolt)
        q_high = ctl.q
        if sh > 0:
            ctl.servo(q_high, tol=sh_tol, max_n=sh)
    off = ctl.env.target - q_high
    qs = ctl.plan_line(pre, Rg, q0=q_high)
    ctl.follow([q + off for q in qs],
               vmax=min(X.P.v_near, 0.25) if (not light and _ps(ctl, "p2_fast", False)) else X.P.v_near)
    q_pre = qs[-1]
    if b30_fix:
        ctl.servo(q_pre, tol=0.0025, max_n=8)
    else:
        sp = int(_ps_l(ctl, light, "servo_pre", 24 if fast else 40))
        sp_tol = float(_ps_l(ctl, light, "servo_pre_tol", 0.001))
        if sp > 0:
            ctl.servo(q_pre, tol=sp_tol, max_n=sp)
    if not X.holding(ctl, name):
        raise ExpertFailure(f"{name} dropped in transit")
    p_l2, R_l2 = X.in_hand(ctl, sc, name)
    tip_now = ctl.tcp()[0] + ctl.tcp()[1] @ (p_l2 + R_l2 @ np.array([part.tip_x, 0, 0]))
    err = np.array([seat.xy[0] - tip_now[0], seat.xy[1] - tip_now[1], 0.0])
    if np.linalg.norm(err) > 0.012:
        err *= 0.012 / np.linalg.norm(err)
    ctl.phase(f"insert {name}")
    if os.environ.get("SK_GUARD", "1") == "1":
        v_seat_eff = 0.12 if b30_fix else (_ps(ctl, "v_seat_light", None) if light else None)
        old_sk = ctl._ps.get("sk_settle") if getattr(ctl, "_ps", None) else None
        if light and getattr(ctl, "_ps", None) and "sk_settle_light" in ctl._ps:
            ctl._ps["sk_settle"] = ctl._ps["sk_settle_light"]
        try:
            guarded_seat(ctl, pg + err, Rg, top_drop=pre_h + depth_adj,
                         final_xy=lambda: np.array(seat.xy) - 0.5 * (sc.env.bolt_points(name)["tip"][:2]
                                                                    + sc.env.bolt_points(name)["under_head"][:2]),
                         v_seat=v_seat_eff, settle_final=b30_fix)
        finally:
            if light and getattr(ctl, "_ps", None) and "sk_settle_light" in ctl._ps:
                if old_sk is None:
                    ctl._ps.pop("sk_settle", None)
                else:
                    ctl._ps["sk_settle"] = old_sk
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
    soft_release(ctl, 0.5)
    rh = int(_ps_l(ctl, light, "rel_hold", 2))
    if rh > 0:
        ctl.hold(rh)
    p, R = ctl.cmd_pose()
    try:
        ctl.line(p - R[:, 2] * _ps_l(ctl, light, "back_out", 0.04) + np.array([0, 0, 0.02]),
                 R, vmax=X.P.v_near)
    except ExpertFailure:
        pass
    X.safe_retreat(ctl, _ps_l(ctl, light, "retreat_z", 0.25))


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
    if bolt_axis_offset(sc, name, seat) < _ps(ctl, "rec_tol", _f("SK_RECTOL", 0.0008)):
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
    rec_fine = _ps(ctl, "rec_fine", 0.0003)
    for _ in range(4 if _ps(ctl, "recentre", False) else 3):
        pts = env.bolt_points(name)
        mid = 0.5 * (pts["tip"][:2] + pts["under_head"][:2])
        e = np.array(seat.xy) - mid
        if np.linalg.norm(e) < rec_fine:
            break
        pc, Rc = ctl.cmd_pose()
        ctl.line(pc + np.array([e[0], e[1], 0.0]), Rc, vmax=0.03)
        ctl.servo(ctl.q, tol=0.0008, max_n=10)
    ctl.phase(f"recentre set down {name}")
    pts = env.bolt_points(name)
    dz = float(pts["under_head"][2]) - (seat.top_z + _ps(ctl, "rec_drop", _f("SK_RECDROP", 0.001)))
    pc, Rc = ctl.cmd_pose()
    ctl.line(pc - np.array([0, 0, max(0.0, dz)]), Rc, vmax=0.03)
    ctl.servo(ctl.q, tol=0.0008, max_n=8)
    if getattr(ctl, "_ps", None):  # RC_PHASE_SEARCH presets only
        soft_release(ctl, g_open)
    else:
        X.release(ctl, g_open)
    ctl.hold(2)
    pc, Rc = ctl.cmd_pose()
    ctl.line(pc + np.array([0, 0, 0.05]), Rc, vmax=X.P.v_near)


def insert_bolt_centred(ctl: Ctl, sc, name: str, seat_id: str, on: str = "") -> None:
    """insert_bolt, then (no washer under the head) recentre_bolt when the bolt came to rest off the axis."""
    insert_bolt(ctl, sc, name, seat_id, on)
    if on or (os.environ.get("SK_RECENTRE", "0") == "0" and not _ps(ctl, "recentre", False)):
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
        p2f = _ps(ctl, "p2_fast", False)
        X.approach_from_above(ctl, sc, np.array([start[0], start[1], gz + (0.015 if p2f else 0.03)]), Rg, 0.0)
        if p2f:
            ctl.line(np.array([start[0], start[1], gz]), Rg, vmax=X.P.v_near, grip=0.0)
        else:
            X.descend_slow(ctl, np.array([start[0], start[1], gz]), Rg, 0.0)
        end = pos + n * (0.5 * part.thickness + _f("SK_TOPD", 0.03))
        ctl.line(np.array([end[0], end[1], gz]), Rg, vmax=_ps(ctl, "topple_v", _f("SK_TOPV", 0.08)), grip=0.0)
        X.lift(ctl, 0.03 if p2f else 0.05, v=X.P.v_free)
        if p2f:
            b = sc.env.part_body[name]
            for _ in range(int(_ps(ctl, "top_hold", 6))):
                ctl.hold(1, grip=1.0)
                if not X.is_on_edge(sc, name) and np.linalg.norm(sc.env.data.cvel[b][3:]) < 0.02:
                    break
        else:
            ctl.hold(int(_ps(ctl, "top_hold", 6)), grip=1.0)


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
    z_travel = max(X.BLOCK_TOP + X.P.clear + low + 0.01, (guide_top or 0) + low + 0.03) + (pg[2] - centre[2])
    ctl.phase(f"transit {name}")
    p, R = ctl.cmd_pose()
    if p[2] < z_travel:
        ctl.line(np.array([p[0], p[1], z_travel]), R, vmax=X.P.v_free)
        if os.environ.get("SK_BLEND", "0") != "1":
            ctl.settle(tol=X.P.corner_tol, max_n=6)
    ctl.line(np.array([pg[0], pg[1], z_travel]), Rg, vmax=X.P.v_free, wmax=X.P.w_bolt)
    ctl.settle(tol=0.002, max_n=20)
    p_l, R_l = X.in_hand(ctl, sc, name)
    pg = centre - Rg @ p_l
    ctl.phase(f"seat {name}")
    if guide_top is not None:
        above = np.array([pg[0], pg[1], guide_top + low + 0.01 + (pg[2] - centre[2])])
        ctl.line(above, Rg, vmax=X.P.v_near)
        ctl.settle(tol=0.001, max_n=20)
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
