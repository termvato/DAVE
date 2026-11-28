"""Washer skills for track beta: a light, low pinch for thin washers (M12/M16/M20), and its placing.

Why: B's pick_washer closed the gripper to 0 (full force, ~25 N per pad). A PLA washer weighs 1.5-6 g and
MuJoCo's soft contacts scale with the body's mass, so the pads sank ~3 mm into the rim, the washer tipped
about the axis across the jaws (~0.7 deg per step) and squirted out within ~25 steps ("dropped on lift",
or lost in transit). Commanding the gripper to a gap just under the washer's outer diameter (OD - 1 mm)
keeps the squeeze light: the washer stays flat in the hand (< 0.5 deg over 40 steps) for every size.

install() swaps these into the experts module (experts.<name> = fn), like skills.install().
Knobs are env vars (SW_*) so the bench can sweep them.
"""
from __future__ import annotations

import math
import os

import numpy as np

import experts as X
from expert_lib import Ctl, ExpertFailure, topdown_R


def _f(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def washer_grip(part) -> float:
    """Gripper command for a washer pinch: pad gap = outer diameter minus SW_DELTA (light squeeze)."""
    return X.g_for_gap(part.outer_diameter - _f("SW_DELTA", 0.001))


def pick_washer(ctl: Ctl, sc, name: str) -> None:
    """Top-down pinch across a flat washer's rim with a light grip, pad tips just above the table."""
    pos, _R = sc.pose(name)
    part = sc.part(name)
    yaw = X.cur_yaw(ctl)
    g_close = washer_grip(part)
    g_open = min(1.0, X.g_for_gap(part.outer_diameter + _f("SW_PREOPEN", 0.02)))
    Rg = topdown_R(yaw)
    p_grasp = np.array([pos[0], pos[1], _f("SW_TIPZ", 0.0006) + X.tip_depth(g_close)])
    p_pre = p_grasp - Rg[:, 2] * X.P.approach_h
    ctl.phase(f"approach {name}")
    X.approach_from_above(ctl, sc, p_pre, Rg, g_open)
    ctl.phase(f"descend {name}")
    X.descend_slow(ctl, p_grasp, Rg, g_open)
    ctl.settle(tol=0.003, max_n=6)
    ctl.phase(f"close {name}")
    ctl.hold(int(_f("SW_CLOSEN", 8)), grip=g_close)
    z0 = float(sc.pose(name)[0][2])
    X.lift(ctl, X.P.lift_h)
    pos1, R1 = sc.pose(name)
    lifted = float(pos1[2]) > z0 + 0.5 * X.P.lift_h
    if not lifted or name not in ctl.env._contact_parts():
        raise ExpertFailure(f"{name} dropped on lift")
    if math.degrees(math.acos(min(1.0, abs(float(R1[2, 2]))))) > _f("SW_MAXTILT", 20.0):
        raise ExpertFailure(f"{name} tilted in the hand")


_B_TRAY_PLACE = X.tray_place


def tray_place(ctl: Ctl, sc, name: str) -> None:
    """B's tray_place; for a washer, a release pose where the hand clears the fixture (open jaws across the
    tray's 95 mm side put a finger link on the block top: up to ~190 N): the current yaw raised a little, or
    the jaws turned toward the tray's long side."""
    part = sc.part(name)
    if part.shape != "washer":
        return _B_TRAY_PLACE(ctl, sc, name)
    tray = sc.seat("tray")
    p_l, R_l = X.in_hand(ctl, sc, name)
    yaw_now = X.cur_yaw(ctl)
    yaw_long = X.yaw_near(tray.yaw + math.pi / 2, yaw_now, math.pi)  # jaws along the tray's long side

    def pose_for(yaw, dz):
        Rg = topdown_R(yaw)
        pg = np.array([tray.xy[0], tray.xy[1], 0.0]) - Rg @ p_l
        low = min(float(q[2]) for q in X.part_extreme_points(part, Rg @ R_l)) + float((Rg @ p_l)[2])
        pg[2] = tray.floor_z + _f("SW_TRAYDROP", 0.02) - low + dz
        return pg, Rg, low

    def clear(pg, Rg):
        q, err = ctl.kin.ik(pg, Rg, ctl.q, iters=120)
        if err > 0.003:
            return False
        return not [h for h in ctl.kin.contacts(q) if "fixture" in h[0] or "fixture" in h[1]]

    # cheapest clear release pose: a wrist turn toward jaws-along-the-tray costs ~1 step per 3 deg, raising
    # the release costs little (less descent), so try small turns over a range of heights first
    best = None
    dyaw = yaw_long - yaw_now
    for t in (0.0, 0.25, 0.5, 0.75, 1.0):
        for dz in np.arange(0.0, _f("SW_TRAYRAISE", 0.06) + 1e-9, 0.01):
            cost = abs(t * dyaw) + _f("SW_RAISECOST", 1.0) * dz
            if best is not None and cost >= best[0]:
                continue
            pg, Rg, low = pose_for(yaw_now + t * dyaw, dz)
            if clear(pg, Rg):
                best = (cost, pg, Rg, low)
                break
    _c, pg, Rg, low = best if best is not None else (0.0, *pose_for(yaw_long, 0.06))
    z_travel = X.BLOCK_TOP + X.P.clear - low
    ctl.phase(f"transit {name}")
    X.transit_to(ctl, pg, Rg, z_travel)
    ctl.phase(f"release {name}")
    X.release(ctl)


SWAPS = {"pick_washer": pick_washer, "tray_place": tray_place}


def install(names=None) -> None:
    sel = os.environ.get("SW_SWAPS")
    names = names or (sel.split(",") if sel else list(SWAPS))
    for n in names:
        if n and n != "none":
            setattr(X, n, SWAPS[n])
