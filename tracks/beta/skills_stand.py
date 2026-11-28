"""Track beta: stand a lying bolt on its head in the tray (goal pose "standing").

experts.stand_bolt_in_tray picks a lying bolt with a 15 deg tilted grasp and then needs the tool ~75 deg off
vertical to hold it plumb, head down, at tray-floor level: no IK pose clears the table and the SafetyBox
(t_b*_tray_stand: lying starts 0/n). Two changes make it feasible (measured on 50000001: 0 -> 100-300 poses):
- a bigger grasp tilt toward the head (per bolt size, as far as the pads still reach the shank's centre line),
  gripping at the centre of mass (off it, the bolt pivots out of the pads as the tool tilts);
- set it down on its head LEANING up to 20 deg, inside the tray, and let go: a bolt on its head leaning less
  than tip_over_angle (26-28 deg for these bolts) falls back upright by itself.
Standing and leaning starts keep the original path (pick hanging, tray_place plumbs it).

install() replaces experts.stand_bolt_in_tray (called from skills.install()).
"""
from __future__ import annotations

import math
import os

import numpy as np

import experts as X
from expert_lib import ExpertFailure, axis_angle_R

_ORIG = X.stand_bolt_in_tray
LEANS = tuple(math.radians(float(a)) for a in os.environ.get("ST_LEANS", "0,6,12,17,22").split(","))
MAX_TILT = math.radians(float(os.environ.get("ST_MAX_TILT", "55")))  # tool off vertical while carrying
ROT_STEP = float(os.environ.get("ST_ROT_STEP", "0.012"))  # rad per step on the fastest joint while turning the bolt
TRAY_MARGIN = 0.004  # m: bolt hull this far inside the tray's inner walls at the set-down pose


def grasp_options(sc, name: str) -> list[tuple[float, float | None]]:
    """(tilt, along-shank grip point from the tip) to try, best first. Grip at the centre of mass: the pads hold
    a bolt against gravity torque only weakly (gripped 18 mm off it, an M16 pivots out once the tool passes
    ~42 deg off vertical). Tilt: the pads' tip-edge centre sits 4 mm + 13.5 mm x sin(tilt) above the table;
    keep it within 1.5 mm above the shank's centre line."""
    part = sc.part(name)
    com_x = float(sc.env.model.body_ipos[sc.env.part_body[name]][0])
    cs = float(np.clip(com_x - part.tip_x, 0.0145, part.under_head_x - part.tip_x - 0.0145))
    env = os.environ.get("ST_GRASP")  # debug: "deg:corner_m,deg:" ("" corner = centre of mass)
    if env:
        return [(math.radians(float(a)), float(c) if c else cs) for a, c in (o.split(":") for o in env.split(","))]
    r = 0.5 * part.diameter
    phi = math.asin(min(1.0, max(0.0, (r + 0.0015 - 0.004) / 0.0135)))
    phi = float(np.clip(phi, math.radians(15), math.radians(35)))
    return [(phi, cs), (math.radians(15), cs)]


def _fits_tray(part, tray, p_part: np.ndarray, R_part: np.ndarray) -> bool:
    for q in X.part_extreme_points(part, R_part):
        w = p_part + q
        if w[2] < tray.floor_z - 1e-4 or not tray.in_tray(w, TRAY_MARGIN):
            return False
    return True


def _lean_R(lean: float, direction: float, yaw: float) -> np.ndarray:
    R = X.Rz(yaw) @ X._HEAD_DOWN
    if lean == 0.0:
        return R
    return axis_angle_R(np.array([math.cos(direction), math.sin(direction), 0.0]), lean) @ R


def plan_setdown(ctl, sc, name: str):
    """Gripper pose that puts the held bolt on its head in the tray, with the tool as close to vertical as
    possible (lean <= LEANS[-1]; the bolt rights itself after release). Returns (pg, Rg, lean) or None."""
    tray = sc.seat("tray")
    part = sc.part(name)
    p_l, R_l = X.in_hand(ctl, sc, name)
    r_head = 0.5 * part.across_flats / math.cos(math.pi / 6)
    du = max(0.0, tray.half[0] - r_head - 0.006)
    spots = [(0.0, 0.0)] + [(u, v) for v in (-0.07, -0.035, 0.035, 0.07, 0.0) for u in (-du, 0.0, du)
                            if (u, v) != (0.0, 0.0)]
    cands = []
    for lean in LEANS:
        for j in range(8 if lean else 1):
            for k in range(24):
                R_part = _lean_R(lean, j * math.pi / 4, k * math.pi / 12)
                Rg = R_part @ R_l.T
                tilt = math.acos(float(np.clip(-Rg[2, 2], -1.0, 1.0)))
                if tilt > MAX_TILT:
                    continue
                low = min(float(q[2]) for q in X.part_extreme_points(part, R_part))
                for si, (u, v) in enumerate(spots):
                    xy = tray.world((u, v))
                    # body origin so the hull's lowest point is 4 mm above the floor
                    p_part = np.array([xy[0], xy[1], tray.floor_z + 0.004 - low])
                    if _fits_tray(part, tray, p_part, R_part):
                        cands.append((round(math.degrees(tilt) / 3), si, lean, p_part - Rg @ p_l, Rg))
    cands.sort(key=lambda c: c[:3])
    for _t, _si, lean, pg, Rg in cands[:400]:
        q = X.feasible(ctl, pg, Rg)
        if q is not None and X.feasible(ctl, pg + np.array([0, 0, 0.06]), Rg, q) is not None:
            return pg, Rg, lean
    return None


def stand_bolt_in_tray(ctl, sc, name: str) -> None:
    """Goal pose 'standing' in the tray: the bolt on its head, shank up."""
    _p, R = sc.pose(name)
    if abs(R[2, 0]) > math.sin(math.radians(45)):  # standing / leaning start: B's path (carried hanging)
        _ORIG(ctl, sc, name)
        return
    part = sc.part(name)
    plan = None
    opts = grasp_options(sc, name)
    for n, (phi, cs) in enumerate(opts):
        try:
            X.pick_bolt_tilted(ctl, sc, name, phi=phi, corner_s=cs, toward_head=True)
        except ExpertFailure:
            if n == len(opts) - 1:
                raise
            X.safe_retreat(ctl, 0.25)
            continue
        ctl.kin.held = (name, *X.in_hand(ctl, sc, name))
        plan = plan_setdown(ctl, sc, name)
        if plan is not None:
            break
        # no set-down for this grasp: put the bolt back down where it was and try the next grasp
        ctl.kin.held = None
        p, Rn = ctl.cmd_pose()
        ctl.line(p - np.array([0, 0, 0.045]), Rn, vmax=X.P.v_near)
        X.release(ctl, 0.6)
        X.safe_retreat(ctl, 0.25)
        ctl.hold(4)
    if plan is None:
        ctl.kin.held = None
        raise ExpertFailure("no feasible pose to stand the bolt in the tray")
    pg, Rg, lean = plan
    ctl.phase(f"transit {name} (lean {math.degrees(lean):.0f} deg)")
    p_now, R_now = ctl.cmd_pose()
    ctl.line(np.array([p_now[0], p_now[1], max(p_now[2], X.P.z_safe)]), R_now, vmax=X.P.v_free)
    for k in range(3):
        high = pg + np.array([0, 0, 0.06])
        if not ctl.goto(high, Rg, check_parts=False, ignore=("pad",), step=ROT_STEP):
            ctl.line(high, Rg, vmax=X.P.v_free, wmax=0.6)
        ctl.settle(tol=0.003, max_n=12)
        if not X.holding(ctl, name):
            ctl.kin.held = None
            raise ExpertFailure(f"{name} dropped in transit")
        # the bolt turns in the pads while the tool tilts: check its real lean, re-plan from the new in-hand pose
        _pb, Rb = sc.pose(name)
        actual = math.acos(float(np.clip(-Rb[2, 0], -1.0, 1.0)))
        if actual <= LEANS[-1] + math.radians(3) or k == 2:
            break
        ctl.phase(f"re-plan {name} (leans {math.degrees(actual):.0f} deg)")
        ctl.kin.held = (name, *X.in_hand(ctl, sc, name))
        plan = plan_setdown(ctl, sc, name)
        if plan is None:
            break
        pg, Rg, lean = plan
    # correct the height for slip in the hand before the last few centimetres
    p_l, R_l = X.in_hand(ctl, sc, name)
    R_part = Rg @ R_l
    low = min(float(q[2]) for q in X.part_extreme_points(part, R_part))
    p_part_now = pg + Rg @ p_l
    pg = pg + np.array([0, 0, sc.seat("tray").floor_z + 0.004 - (p_part_now[2] + low)])
    X.descend_slow(ctl, pg, Rg)
    ctl.settle(tol=0.002, max_n=10)
    ctl.kin.held = None
    ctl.phase(f"release {name}")
    X.release(ctl, 0.6)
    ctl.hold(4)
    p, Rr = ctl.cmd_pose()
    try:
        ctl.line(p - Rr[:, 2] * 0.04 + np.array([0, 0, 0.02]), Rr, vmax=X.P.v_near)
    except ExpertFailure:
        pass
    X.safe_retreat(ctl, 0.25)


def install() -> None:
    setattr(X, "stand_bolt_in_tray", stand_bolt_in_tray)
