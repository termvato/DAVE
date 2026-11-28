"""Track beta expert fixes from the failure videos (28 Nov evening; beta-data/failvids/).

Eren: demos should be smooth, not "barely made it". So no extra retries; the first attempt should work, and
when the expert gives up the episode ends there (no idling to the step limit).

  b. small-nut pinch (M12-M20 nuts, across flats <= 31 mm). B's pick_nut closes to 0 (full force); light PLA
     nuts squirt out of the pads like the washers did ("empty grasp", "dropped on lift", lost in transit).
     Close to a gap just under the across-flats instead (as skills_washer.py does for washers).
  d. tray release only with the part in the hand: a nut lost in transit was "released" over the tray and the
     expert then retried from wherever it fell. Now a lost part raises ExpertFailure at once.
  fail fast: expert_generic gives up a goal after its attempts and then ends the episode (EpisodeDone), instead
     of holding until the 1,200-step limit (failed tries cost 1,200 steps of compute in the recorder).

install() swaps these into the experts module, after skills / skills_washer / skills_stand. Knobs: SF_* env vars.
"""
from __future__ import annotations

import math
import os

import numpy as np

import experts as X
from expert_lib import Ctl, EpisodeDone, ExpertFailure, topdown_R


def _f(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


SMALL_AF = 0.031  # M12 (18 mm), M16 (24 mm), M20 (30 mm) nuts

_B_PICK_NUT = X.pick_nut


def pick_nut(ctl: Ctl, sc, name: str) -> None:
    """Small nuts: top-down light pinch across a pair of flats, pad tips low on the nut; larger nuts: B's grasp."""
    part = sc.part(name)
    if part.across_flats > SMALL_AF:
        return _B_PICK_NUT(ctl, sc, name)
    pos, R = sc.pose(name)
    xyaw = math.atan2(R[1, 0], R[0, 0])  # a flat normal (body x)
    yaw = X.yaw_near(xyaw, X.cur_yaw(ctl), math.pi / 3)
    g_close = X.g_for_gap(part.across_flats - _f("SF_DELTA", 0.001))
    g_open = min(1.0, X.g_for_gap(part.across_flats + _f("SF_PREOPEN", 0.022)))
    top = pos[2] + 0.5 * part.thickness
    tip_z = max(_f("SF_TIPZ", 0.0015), top - _f("SF_TIPDOWN", 0.009))
    Rg = topdown_R(yaw)
    p_grasp = np.array([pos[0], pos[1], tip_z + X.tip_depth(g_close)])
    p_pre = p_grasp - Rg[:, 2] * X.P.approach_h
    ctl.phase(f"approach {name}")
    X.approach_from_above(ctl, sc, p_pre, Rg, g_open)
    ctl.phase(f"descend {name}")
    X.descend_slow(ctl, p_grasp, Rg, g_open)
    ctl.settle(tol=0.003, max_n=6)
    ctl.phase(f"close {name}")
    ctl.hold(int(_f("SF_CLOSEN", 8)), grip=g_close)
    z0 = float(sc.pose(name)[0][2])
    X.lift(ctl, 0.05, v=X.P.v_free)
    pos1, R1 = sc.pose(name)
    if float(pos1[2]) < z0 + 0.025 or name not in ctl.env._contact_parts():
        raise ExpertFailure(f"{name} dropped on lift")
    if math.degrees(math.acos(min(1.0, abs(float(R1[2, 2]))))) > _f("SF_MAXTILT", 20.0):
        raise ExpertFailure(f"{name} tilted in the hand")


_PREV_TOPPLE = X.topple_nut


def topple_nut(ctl: Ctl, sc, name: str) -> None:
    """Small nuts standing on edge: push higher on the nut (SF_TOPFRAC x across flats below its top, not the
    12 mm tuned on the M30), so it tips instead of sliding."""
    part = sc.part(name)
    if part.across_flats > SMALL_AF:
        return _PREV_TOPPLE(ctl, sc, name)
    old = os.environ.get("SK_TOPH")
    os.environ["SK_TOPH"] = str(_f("SF_TOPFRAC", 0.12) * part.across_flats)
    try:
        _PREV_TOPPLE(ctl, sc, name)
    finally:
        if old is None:
            os.environ.pop("SK_TOPH", None)
        else:
            os.environ["SK_TOPH"] = old


def _in_hand(ctl: Ctl, name: str) -> bool:
    return name in ctl.env._contact_parts()


_PREV_TRAY_PLACE = X.tray_place


def tray_place(ctl: Ctl, sc, name: str) -> None:
    """The current tray_place, but the release only happens with the part still in the hand."""
    orig = X.release

    def checked_release(c, width_open: float = 0.6):
        if not _in_hand(c, name):
            raise ExpertFailure(f"{name} lost in transit")
        orig(c, width_open)

    X.release = checked_release
    try:
        _PREV_TRAY_PLACE(ctl, sc, name)
    finally:
        X.release = orig


def lay_down_leaning_bolt(ctl: Ctl, sc, name: str) -> None:
    """B's lay-down with more candidate spots: away from the fixture (B), toward the table middle and sideways,
    at 4-16 cm. A spot where the later tilted grasp is infeasible is only used when no spot has a feasible one
    (B scored it +1 but searched only away from the fixture: next to a SafetyBox wall that meant every spot
    was ungraspable, e.g. g_b30_hole_d24 seed 50000003)."""
    part = sc.part(name)
    p, Rg, w = X.bolt_grasp_pose(ctl, sc, name, X.cur_yaw(ctl))
    X.grasp(ctl, sc, name, p, Rg, w)
    X.lift(ctl, 0.03, v=X.P.v_near)
    if not X.holding(ctl, name):
        raise ExpertFailure(f"{name} dropped while lifting to lay it down")
    p_l, R_l = X.in_hand(ctl, sc, name)
    head_now = sc.pose(name)[0] + sc.pose(name)[1][:, 0] * part.head_local_x
    fix = np.array([sc.env.fixture_pose.x, sc.env.fixture_pose.y])
    others = [sc.pose(n)[0][:2] for n in sc.env.part_body
              if n != name and (not n.startswith("clutter") or n in sc.env.active_clutter)]
    L = part.length + part.head_height
    away = (head_now[:2] - fix) / max(1e-6, np.linalg.norm(head_now[:2] - fix))
    mid = np.array([_f("SF_MIDX", 0.55), _f("SF_MIDY", -0.20)]) - head_now[:2]
    mid = mid / max(1e-6, np.linalg.norm(mid))
    side = np.array([-away[1], away[0]])

    def search(heads, clear_o_min, ok_bonus):
        best = None
        for head, r in heads:
            for k in range(12):
                ang = k * math.pi / 6
                d = np.array([math.cos(ang), math.sin(ang), 0.0])
                seg = [head + d[:2] * t for t in np.linspace(0, L + 0.01, 6)]
                clear = min(sc.env.fixture_pose.distance(q) for q in seg)
                clear_o = min([min(np.linalg.norm(q - o) for q in seg) for o in others] or [1.0])
                reach = max(np.linalg.norm(q) for q in seg)
                if clear < 0.05 or clear_o < clear_o_min or reach > 0.92:
                    continue
                if not X.laydown_box_ok(ctl, part, p_l, R_l, head, d):
                    continue
                ok = X.tilted_grasp_feasible(ctl, part, head, d)
                score = min(clear, 0.12) + min(clear_o, 0.12) - 0.3 * r + (ok_bonus if ok else 0.0)
                if best is None or score > best[0]:
                    best = (score, d, head, ok)
        return best

    # B's spots first (away from the fixture, as tuned); the wider search only when none of them is regraspable
    best = search([(head_now[:2] + away * r + side * lat, r) for r in (0.06, 0.10, 0.14) for lat in (0.0, -0.06, 0.06)],
                  0.05, 1.0)
    if best is None or not best[3]:
        dirs = [mid, side, -side]
        wide = search([(head_now[:2] + u * r, r) for u in dirs for r in (0.04, 0.08, 0.12, 0.16)], 0.04, 10.0)
        if wide is not None and (best is None or wide[3]):
            best = wide
    if best is None:
        raise ExpertFailure("no free place to lay the bolt down")
    _s, d, head, _ok = best
    ctl.laydown_plan = (head.copy(), d.copy())
    pg, Rg2 = X.laydown_pose(ctl, part, p_l, R_l, head, d)
    ctl.phase(f"laydown {name}")
    if not ctl.goto(pg + np.array([0, 0, 0.03]), Rg2, check_parts=False):
        ctl.line(pg + np.array([0, 0, 0.03]), Rg2, vmax=X.P.v_near)
    ctl.line(pg, Rg2, vmax=X.P.v_near)
    ctl.hold(4, grip=1.0)
    X.lift(ctl, 0.05, v=X.P.v_free)
    ctl.hold(6)
    _p, Rb = sc.pose(name)
    if abs(Rb[2, 0]) > 0.3:  # balanced on its head rim: push the raised end over along d
        X.push_over(ctl, sc, name, d)


_PREV_GENERIC = X.expert_generic


def expert_generic(ctl: Ctl, ordered: bool | None = None, goal_order: list[str] | None = None) -> None:
    """B's goal loop; afterwards, if a goal's part is not even in its seat the expert has given up: end the
    episode now (parts in their seat but not yet passing keep the old wait: they often settle into a pass)."""
    _PREV_GENERIC(ctl, ordered=ordered, goal_order=goal_order)
    env = ctl.env

    def placed(g):  # met, or in its seat and still settling (B leaves those: they often settle into a pass)
        seat = env.seats.get(g.seat) if g.seat else None
        return env._goal_ok(g) or (seat is not None and env._occupies(g.part, seat))

    if not all(placed(g) for g in env.task.goals):
        ctl.phase("gave up")
        raise EpisodeDone


SWAPS = {"pick_nut": pick_nut, "topple_nut": topple_nut, "tray_place": tray_place, "lay_down_leaning_bolt": lay_down_leaning_bolt, "expert_generic": expert_generic}


def install(names=None) -> None:
    global _B_PICK_NUT, _PREV_TRAY_PLACE, _PREV_GENERIC, _PREV_TOPPLE
    sel = os.environ.get("SF_SWAPS")
    names = names or (sel.replace(";", ",").split(",") if sel else list(SWAPS))
    # wrap whatever is installed now (idempotent: never wrap our own functions)
    if X.pick_nut is not pick_nut:
        _B_PICK_NUT = X.pick_nut
    if X.topple_nut is not topple_nut:
        _PREV_TOPPLE = X.topple_nut
    if X.tray_place is not tray_place:
        _PREV_TRAY_PLACE = X.tray_place
    if X.expert_generic is not expert_generic:
        _PREV_GENERIC = X.expert_generic
    for n in names:
        if n and n != "none":
            setattr(X, n, SWAPS[n])
