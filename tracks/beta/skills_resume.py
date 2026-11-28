"""Track beta, DAgger only: the expert resumes from mid-task states (a policy's states, dagger.py).

The goal loop (experts.expert_generic) already skips goals that are met. What it lacks: when the gripper already
holds the goal part (the policy picked it), do_goal starts with a pick, whose approach opens the gripper and drops
the part. Here the pick is skipped and the place skill runs from the current grasp; the place skills read the part's
real in-hand pose (experts.in_hand), so they do not depend on how the part was picked. Anything else (part on the
table, half-seated, wrong part in hand) keeps the normal do_goal.

The recorder does not install this (its episodes always start empty-handed).
"""
from __future__ import annotations

import numpy as np

import experts as X

_PREV_DO_GOAL = None


def do_goal(ctl, sc, goal) -> None:
    name = goal.part
    if not X.holding(ctl, name):
        return _PREV_DO_GOAL(ctl, sc, goal)
    part = sc.part(name)
    seat = sc.seat(goal.seat) if goal.seat else None
    ctl.phase(f"resume holding {name}")
    if goal.pose == "standing" or (seat is None and not goal.on):
        return _PREV_DO_GOAL(ctl, sc, goal)  # stand-in-tray re-grasps by design
    if seat is None:  # washer onto a standing bolt
        pts = sc.env.bolt_points(goal.on)
        c = pts["under_head"] + np.array([0, 0, 0.5 * part.thickness + 0.006])
        X.place_washer(ctl, sc, name, c, guide_top=float(pts["tip"][2]))
    elif seat.kind == "tray":
        X.tray_place(ctl, sc, name)
        X.retreat(ctl)
    elif seat.kind == "hole_vertical" and part.shape == "bolt":
        X.insert_bolt(ctl, sc, name, goal.seat, on=goal.on)
    elif seat.kind == "hole_vertical" and part.shape == "washer":
        X.place_washer(ctl, sc, name, np.array([seat.xy[0], seat.xy[1],
                                                seat.top_z + 0.5 * part.thickness + X.P.washer_drop]))
    elif seat.kind == "hex_pocket" and part.shape == "nut":
        X.place_nut(ctl, sc, name, goal.seat)
    else:
        return _PREV_DO_GOAL(ctl, sc, goal)


def install() -> None:
    global _PREV_DO_GOAL
    if X.do_goal is not do_goal:
        _PREV_DO_GOAL = X.do_goal
        X.do_goal = do_goal
