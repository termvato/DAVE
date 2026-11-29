from __future__ import annotations
import math
import os
import numpy as np
OBSTACLES: list = []
CENTRAL_SPOTS = [(0.6, -0.2), (0.68, -0.22), (0.76, -0.2), (0.56, -0.28), (0.66, -0.3), (0.78, -0.3), (0.52, -0.18), (0.84, -0.22)]

def _q_in_box(ctl, q) -> bool:
    return not any((h[0] == 'safety_box' for h in ctl.kin.contacts(q, ignore_parts=True)))

def install(ex, el) -> None:
    if getattr(ex, '_c2_installed', False):
        return
    ex._c2_installed = True
    P = ex.P
    orig = ex.lay_down_leaning_bolt

    def lay_down_box_aware(ctl, sc, name):
        part = sc.part(name)
        p, Rg, w = ex.bolt_grasp_pose(ctl, sc, name, ex.cur_yaw(ctl))
        ex.grasp(ctl, sc, name, p, Rg, w)
        ex.lift(ctl, 0.03, v=P.v_near)
        if not ex.holding(ctl, name):
            raise el.ExpertFailure(f'{name} dropped while lifting to lay it down')
        p_l, R_l = ex.in_hand(ctl, sc, name)
        head_now = sc.pose(name)[0] + sc.pose(name)[1][:, 0] * part.head_local_x
        fix = np.array([sc.env.fixture_pose.x, sc.env.fixture_pose.y])
        others = [sc.pose(n)[0][:2] for n in sc.env.part_body if n != name and (not n.startswith('clutter') or n in sc.env.active_clutter)]
        others += [np.asarray(o, float) for o in OBSTACLES]
        L = part.length + part.head_height
        away = (head_now[:2] - fix) / max(1e-06, np.linalg.norm(head_now[:2] - fix))
        side = np.array([-away[1], away[0]])
        heads = [head_now[:2] + away * r + side * lat for r in (0.06, 0.1, 0.14) for lat in (0.0, -0.06, 0.06)]
        heads += [np.array(s) for s in CENTRAL_SPOTS if np.linalg.norm(np.array(s) - head_now[:2]) > 0.15]
        cands = []
        for head in heads:
            far = np.linalg.norm(head - head_now[:2]) > 0.15
            for k in range(12):
                ang = k * math.pi / 6
                d = np.array([math.cos(ang), math.sin(ang), 0.0])
                seg = [head + d[:2] * t for t in np.linspace(0, L + 0.01, 6)]
                clear = min((sc.env.fixture_pose.distance(q) for q in seg))
                clear_o = min([min((np.linalg.norm(q - o) for q in seg)) for o in others] or [1.0])
                reach = max((np.linalg.norm(q) for q in seg))
                if clear < 0.05 or clear_o < 0.085 or reach > 0.92 or (min((q[1] for q in seg)) < -0.5):
                    continue
                ok = ex.tilted_grasp_feasible(ctl, part, head, d)
                r = np.linalg.norm(head - head_now[:2])
                score = min(clear, 0.12) + min(clear_o, 0.15) - 0.3 * min(r, 0.14) - (0.3 if far else 0.0) + (1.0 if ok else 0.0)
                cands.append((score, far, d, head))
        cands.sort(key=lambda c: -c[0])
        _p, R_now = ctl.cmd_pose()
        a_w = R_now @ R_l[:, 0]
        head_l = p_l + R_l @ np.array([part.head_local_x, 0, 0])
        r_head = 0.5 * part.across_flats
        tested = 0
        for _s, far, d, head in cands:
            for theta in (math.radians(50), math.radians(40)):
                a_target = -math.cos(theta) * np.array([0, 0, 1.0]) - math.sin(theta) * d
                axis = np.cross(a_w, a_target)
                sn = np.linalg.norm(axis)
                Rfix = np.eye(3) if sn < 1e-06 else ex.axis_angle_R(axis / sn, math.atan2(sn, float(a_w @ a_target)))
                Rg2 = Rfix @ R_now
                head_c = np.array([head[0], head[1], r_head + 0.004])
                pg = head_c - Rg2 @ head_l
                above = pg + np.array([0, 0, 0.03])
                tested += 1
                if tested > 40:
                    break
                q1 = ex.feasible(ctl, above, Rg2)
                if q1 is None:
                    continue
                q2 = ex.feasible(ctl, pg, Rg2, q_seed=q1)
                if q2 is None or not _q_in_box(ctl, q2):
                    continue
                if far:
                    p0, R0 = ctl.cmd_pose()
                    z_tr = max(p0[2], pg[2]) + 0.1
                    try:
                        ctl.line(np.array([p0[0], p0[1], z_tr]), R0, vmax=P.v_near)
                        ctl.line(np.array([above[0], above[1], z_tr]), R0, vmax=P.v_free)
                    except el.ExpertFailure:
                        continue
                if not ctl.goto(above, Rg2, check_parts=False):
                    continue
                ctl.laydown_plan = (head.copy(), d.copy())
                ctl.phase(f'laydown {name}')
                ctl.line(pg, Rg2, vmax=P.v_near)
                ctl.hold(4, grip=1.0)
                ex.lift(ctl, 0.05, v=P.v_free)
                ctl.hold(6)
                _p, Rb = sc.pose(name)
                if abs(Rb[2, 0]) > 0.3:
                    ex.push_over(ctl, sc, name, d)
                return
        raise el.ExpertFailure('no free place to lay the bolt down inside the safety box')
    lay_down_box_aware._c2_orig = orig
    ex.lay_down_leaning_bolt = lay_down_box_aware

def install_tray_slow(ex) -> None:
    if getattr(ex, '_c2_tray_slow', False):
        return
    ex._c2_tray_slow = True
    orig = ex.tray_place
    P = ex.P

    def tray_place(ctl, sc, name):
        old = (P.slow_zone, P.v_contact)
        P.slow_zone, P.v_contact = (max(old[0], float(os.environ.get('RCP_TRAY_SLOWZ', '0.06'))), min(old[1], 0.06))
        try:
            return orig(ctl, sc, name)
        finally:
            P.slow_zone, P.v_contact = old
    ex.tray_place = tray_place
EDGE_Y = -0.4

def install_edge_shift(ex, el) -> None:
    if getattr(ex, '_c2_edge', False):
        return
    ex._c2_edge = True
    P = ex.P

    def shift_in(ctl):
        p, R = ctl.cmd_pose()
        if p[1] >= EDGE_Y:
            return
        try:
            z = max(p[2], 0.14)
            if z > p[2] + 0.001:
                ctl.line(np.array([p[0], p[1], z]), R, vmax=P.v_near)
            ctl.line(np.array([p[0], float(os.environ.get('RCP_EDGE_TO', '-0.28')), z]), R, vmax=P.v_near)
        except el.ExpertFailure:
            pass
    for fname in ('insert_bolt', 'tray_place'):
        orig = getattr(ex, fname)

        def wrapped(ctl, sc, name, *a, _o=orig, **k):
            shift_in(ctl)
            return _o(ctl, sc, name, *a, **k)
        setattr(ex, fname, wrapped)

def install_press(ex, el) -> None:
    if getattr(ex, '_c2_press', False):
        return
    ex._c2_press = True
    P = ex.P
    orig = ex.insert_bolt

    def insert_bolt(ctl, sc, name, seat_id, *a, **k):
        r = orig(ctl, sc, name, seat_id, *a, **k)
        try:
            seat = sc.seat(seat_id)
            part = sc.part(name)
            pts = sc.env.bolt_points(name)
            top = float(pts['under_head'][2]) + part.head_height
            if not sc.env._occupies(name, seat):
                return r
            kinds = os.environ.get('RCP_PRESS_KINDS', 'bolt_m16x50').split(',')
            if part.part_id not in kinds and 'all' not in kinds:
                return r
            over = float(os.environ.get('RCP_PRESS_MM', '3.0')) * 0.001
            Rg = ex.topdown_R(ex.cur_yaw(ctl))
            z = top + ex.tip_depth(0.0) - over
            c = np.array([seat.xy[0], seat.xy[1]])
            ctl.phase(f'press {name}')
            p_now, _R = ctl.cmd_pose()
            ctl.hold(4, grip=0.0)
            ctl.line(np.array([p_now[0], p_now[1], max(z + 0.03, p_now[2])]), _R, vmax=P.v_near, grip=0.0)
            ctl.line(np.array([c[0], c[1], max(z + 0.03, p_now[2])]), Rg, vmax=P.v_near, grip=0.0)
            ctl.line(np.array([c[0], c[1], z + 0.006]), Rg, vmax=P.v_near, grip=0.0)
            ctl.line(np.array([c[0], c[1], z]), Rg, vmax=0.02, grip=0.0)
            ctl.hold(4, grip=0.0)
            ctl.line(np.array([c[0], c[1], z + 0.04]), Rg, vmax=P.v_near, grip=0.0)
        except el.ExpertFailure:
            pass
        return r
    ex.insert_bolt = insert_bolt

def install_centre(ex, el) -> None:
    import sys
    sk = sys.modules.get('skills')
    if sk is None or getattr(ex, '_c2_centre', False):
        return
    ex._c2_centre = True
    ctx = {}
    orig_sr = sk.soft_release

    def soft_release(ctl, g_final=0.5, **kw):
        if ctx:
            try:
                sc, name, seat_id = (ctx['sc'], ctx['name'], ctx['seat'])
                seat = sc.seat(seat_id)
                if os.environ.get('RCP_CENTRE_TILT', '1') == '1':
                    for _ in range(2):
                        pts = sc.env.bolt_points(name)
                        a = np.asarray(pts['axis'], float)
                        a = a / np.linalg.norm(a)
                        up = np.array([0.0, 0.0, 1.0]) if a[2] > 0 else np.array([0.0, 0.0, -1.0])
                        ax = np.cross(a, up)
                        sn = float(np.linalg.norm(ax))
                        ang = math.atan2(sn, float(a @ up))
                        if ang < math.radians(0.15) or ang > math.radians(4):
                            break
                        Rf = ex.axis_angle_R(ax / sn, ang)
                        h = np.asarray(pts['under_head'], float)
                        p, R = ctl.cmd_pose()
                        ctl.line(h + Rf @ (p - h), Rf @ R, vmax=0.02)
                        ctl.servo(ctl.q, tol=0.0008, max_n=8)
                for _ in range(2):
                    pts = sc.env.bolt_points(name)
                    mid = 0.5 * (pts['tip'][:2] + pts['under_head'][:2])
                    e = np.array(seat.xy, float) - mid
                    if not 0.0003 < np.linalg.norm(e) < 0.004:
                        break
                    p, R = ctl.cmd_pose()
                    ctl.line(p + np.array([e[0], e[1], 0.0]), R, vmax=0.02)
                    ctl.servo(ctl.q, tol=0.0008, max_n=8)
            except Exception:
                pass
            try:
                low = float(os.environ.get('RCP_PRELOWER_MM', '1.5')) * 0.001
                kinds = os.environ.get('RCP_PRELOWER_KINDS', 'bolt_m24x70,bolt_m30x100').split(',')
                if ctx and sc.part(ctx['name']).part_id not in kinds and ('all' not in kinds):
                    low = 0.0
                if low > 0:
                    p, R = ctl.cmd_pose()
                    ctl.line(p - np.array([0, 0, low]), R, vmax=0.01)
                    ctl.hold(3)
            except Exception:
                pass
        return orig_sr(ctl, g_final, **kw)
    sk.soft_release = soft_release
    orig_ins = ex.insert_bolt

    def insert_bolt(ctl, sc, name, seat_id, *a, **k):
        on = k.get('on', a[0] if a else '')
        if not on and os.environ.get('RCP_CENTRE', '1') == '1':
            ctx.update(sc=sc, name=name, seat=seat_id)
        try:
            return orig_ins(ctl, sc, name, seat_id, *a, **k)
        finally:
            ctx.clear()
    ex.insert_bolt = insert_bolt
TRAY_END = 0.07
REAL = False

def install_tray_spread(ex) -> None:
    if getattr(ex, '_c2_tray_spread', False):
        return
    ex._c2_tray_spread = True
    orig = ex.tray_place

    def tray_place(ctl, sc, name):
        if os.environ.get('RCP_TRAYFIX', '0') != '1' or REAL or os.environ.get('RCP_TRAYFIX_SPREAD', '1') != '1':
            return orig(ctl, sc, name)
        try:
            import copy
            import dataclasses
            tray = sc.seat('tray')
            part = sc.part(name)
            if part.shape != 'bolt':
                return orig(ctl, sc, name)
            _p_l, R_l = ex.in_hand(ctl, sc, name)
            hanging = abs(float(R_l[2, 0])) > 0.7
            fy = tray.yaw + math.pi / 2
            ld = np.array([math.cos(fy), math.sin(fy)])
            c = np.asarray(tray.xy, float)[:2]
            if hanging:
                r_head = 0.5 * part.across_flats / math.cos(math.pi / 6)
                end = min(TRAY_END, float(tray.half[1]) - r_head - 0.01)
                others = [np.asarray(sc.pose(n)[0], float)[:2] for n in sc.env._parts if n != name]
                off = end
                if any((np.linalg.norm(o - (c + ld * end)) < 0.05 for o in others)):
                    off = -end
                    if any((np.linalg.norm(o - (c + ld * off)) < 0.05 for o in others)):
                        return orig(ctl, sc, name)
            elif 0.5 * (part.length + part.head_height) > 0.045:
                off = -0.02
            else:
                return orig(ctl, sc, name)
            seat2 = dataclasses.replace(tray, xy=type(tray.xy)(c + ld * off) if isinstance(tray.xy, tuple) else c + ld * off)
            sc2 = copy.copy(sc)
            sc2.seat = lambda sid, _s=sc.seat: seat2 if sid == 'tray' else _s(sid)
        except Exception:
            return orig(ctl, sc, name)
        return orig(ctl, sc2, name)
    ex.tray_place = tray_place
