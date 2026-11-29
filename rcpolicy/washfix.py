from __future__ import annotations
import math
import os
import numpy as np

def _f(name: str, default: float) -> float:
    return float(os.environ.get(name, default))

def install(ex, el) -> None:
    if getattr(ex, '_washfix', False):
        return
    ex._washfix = True
    P = ex.P
    orig_place = ex.place_washer

    def place_on_bolt(ctl, sc, name, centre, guide_top):
        part = sc.part(name)
        p_l, R_l = ex.in_hand(ctl, sc, name)
        _p, R_now = ctl.cmd_pose()
        a_w = R_now @ R_l[:, 2]
        tgt = np.array([0, 0, 1.0]) if a_w[2] >= 0 else np.array([0, 0, -1.0])
        axis = np.cross(a_w, tgt)
        sn = np.linalg.norm(axis)
        Rfix = np.eye(3) if sn < 1e-06 else el.axis_angle_R(axis / sn, math.atan2(sn, float(a_w @ tgt)))
        Rg = Rfix @ R_now
        low = 0.5 * part.thickness
        centre = np.array([centre[0], centre[1], centre[2] - 0.006 + _f('RCP_WASH_REL', 0.004)])
        pg = centre - Rg @ p_l
        z_over = guide_top + low + _f('RCP_WASH_OVER', 0.012) + (pg[2] - centre[2])
        ctl.phase(f'transit {name}')
        p, R = ctl.cmd_pose()
        if p[2] < z_over:
            ctl.line(np.array([p[0], p[1], z_over]), R, vmax=P.v_free)
        ctl.line(np.array([pg[0], pg[1], z_over]), Rg, vmax=P.v_free, wmax=P.w_bolt)
        ctl.phase(f'settle0 {name}')
        ctl.settle(tol=0.002, max_n=20)
        p_l, R_l = ex.in_hand(ctl, sc, name)
        pg = centre - Rg @ p_l
        ctl.phase(f'seat {name}')
        over = np.array([pg[0], pg[1], z_over])
        ctl.line(over, Rg, vmax=P.v_near)
        ctl.phase(f'settle1 {name}')
        ctl.settle(tol=_f('RCP_WASH_TOL1', 0.0007), max_n=int(_f('RCP_WASH_N1', 12)))
        if os.environ.get('RCP_WASH_MODE', 'fast') != 'drop':
            ctl.phase(f'down {name}')
            ctl.line(pg, Rg, vmax=_f('RCP_WASH_V', 0.25))
            ctl.phase(f'settle2 {name}')
            ctl.settle(tol=_f('RCP_WASH_TOL2', 0.0007), max_n=int(_f('RCP_WASH_N2', 10)))
        ctl.phase(f'release {name}')
        ex.release(ctl, 0.75)
        ex.retreat(ctl, 0.05)

    def place_washer(ctl, sc, name, centre, guide_top=None):
        if guide_top is None:
            return orig_place(ctl, sc, name, centre)
        return place_on_bolt(ctl, sc, name, centre, guide_top)
    ex.place_washer = place_washer

def install_dbg(ex, el) -> None:
    if getattr(ex, '_washdbg', False):
        return
    ex._washdbg = True
    orig = ex.do_goal

    def do_goal(ctl, sc, goal):
        r = orig(ctl, sc, goal)
        if goal.on and (not goal.seat):
            env = ctl.env
            m = env.goal_measures(goal)
            bp = env.part_pose(goal.on)[0]
            wp = env.part_pose(goal.part)[0]
            print(f'[washdbg] twin step {env.step_count} ok {env._goal_ok(goal)} measures ' + (str([(x.label.split()[-1], round(x.err * 1000, 2), round(x.tol * 1000, 2)) for x in m]) if m else 'None') + f' touching {sorted(env._contact_parts())} bolt {np.round(bp, 4).tolist()} start {np.round(env._start_xy.get(goal.on, bp[:2]), 4).tolist()} washer {np.round(wp, 4).tolist()}', flush=True)
        return r
    ex.do_goal = do_goal
