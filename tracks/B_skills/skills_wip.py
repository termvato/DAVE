"""Work in progress on top of skills.py (kept separate while benchmarks of skills.py run on frozen images)."""
from __future__ import annotations

import math
import os

import numpy as np

import skills as S
from skills import X, Ctl, axis_angle_R, guarded_line, tool_lag, _f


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


S.SWAPS["place_washer"] = place_washer


def run_expert(ctl: Ctl) -> dict:
    return S.run_expert(ctl)
