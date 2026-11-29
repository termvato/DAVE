from __future__ import annotations
import math
import os
import numpy as np
OBSTACLES: list = []
_a = [(0.6, -0.2), (0.68, -0.22), (0.76, -0.2), (0.56, -0.28), (0.66, -0.3), (0.78, -0.3), (0.52, -0.18), (0.84, -0.22)]

def _d(ctl, q) -> bool:
    return not any((h[0] == 'safety_box' for h in ctl.kin.contacts(q, ignore_parts=True)))

def install(ex, el) -> None:
    if getattr(ex, '_c2_installed', False):
        return
    ex._c2_installed = True
    P = ex.P
    _f = ex.lay_down_leaning_bolt

    def lay_down_box_aware(ctl, sc, name):
        part = sc.part(name)
        p, _n, w = ex.bolt_grasp_pose(ctl, sc, name, ex.cur_yaw(ctl))
        ex.grasp(ctl, sc, name, p, _n, w)
        ex.lift(ctl, 0.03, v=P.v_near)
        if not ex.holding(ctl, name):
            raise el.ExpertFailure(f'{name} dropped while lifting to lay it down')
        _3, _j = ex.in_hand(ctl, sc, name)
        head_now = sc.pose(name)[0] + sc.pose(name)[1][:, 0] * part.head_local_x
        fix = np.array([sc.env.fixture_pose.x, sc.env.fixture_pose.y])
        others = [sc.pose(n)[0][:2] for n in sc.env.part_body if n != name and (not n.startswith('clutter') or n in sc.env.active_clutter)]
        others += [np.asarray(o, float) for o in OBSTACLES]
        L = part.length + part.head_height
        away = (head_now[:2] - fix) / max(1e-06, np.linalg.norm(head_now[:2] - fix))
        side = np.array([-away[1], away[0]])
        _1 = [head_now[:2] + away * r + side * lat for r in (0.06, 0.1, 0.14) for lat in (0.0, -0.06, 0.06)]
        _1 += [np.array(s) for s in _a if np.linalg.norm(np.array(s) - head_now[:2]) > 0.15]
        _x = []
        for head in _1:
            far = np.linalg.norm(head - head_now[:2]) > 0.15
            for k in range(12):
                _w = k * math.pi / 6
                d = np.array([math.cos(_w), math.sin(_w), 0.0])
                seg = [head + d[:2] * t for t in np.linspace(0, L + 0.01, 6)]
                clear = min((sc.env.fixture_pose.distance(q) for q in seg))
                _y = min([min((np.linalg.norm(q - o) for q in seg)) for o in others] or [1.0])
                reach = max((np.linalg.norm(q) for q in seg))
                if clear < 0.05 or _y < 0.085 or reach > 0.92 or (min((q[1] for q in seg)) < -0.5):
                    continue
                ok = ex.tilted_grasp_feasible(ctl, part, head, d)
                r = np.linalg.norm(head - head_now[:2])
                score = min(clear, 0.12) + min(_y, 0.15) - 0.3 * min(r, 0.14) - (0.3 if far else 0.0) + (1.0 if ok else 0.0)
                _x.append((score, far, d, head))
        _x.sort(key=lambda c: -c[0])
        _r, _k = ctl.cmd_pose()
        _v = _k @ _j[:, 0]
        _0 = _3 + _j @ np.array([part.head_local_x, 0, 0])
        _6 = 0.5 * part.across_flats
        _9 = 0
        for _t, far, d, head in _x:
            for theta in (math.radians(50), math.radians(40)):
                _u = -math.cos(theta) * np.array([0, 0, 1.0]) - math.sin(theta) * d
                axis = np.cross(_v, _u)
                _8 = np.linalg.norm(axis)
                _m = np.eye(3) if _8 < 1e-06 else ex.axis_angle_R(axis / _8, math.atan2(_8, float(_v @ _u)))
                _q = _m @ _k
                _z = np.array([head[0], head[1], _6 + 0.004])
                _4 = _z - _q @ _0
                above = _4 + np.array([0, 0, 0.03])
                _9 += 1
                if _9 > 40:
                    break
                q1 = ex.feasible(ctl, above, _q)
                if q1 is None:
                    continue
                _5 = ex.feasible(ctl, _4, _q, q_seed=q1)
                if _5 is None or not _d(ctl, _5):
                    continue
                if far:
                    _2, _i = ctl.cmd_pose()
                    _ab = max(_2[2], _4[2]) + 0.1
                    try:
                        ctl.line(np.array([_2[0], _2[1], _ab]), _i, vmax=P.v_near)
                        ctl.line(np.array([above[0], above[1], _ab]), _i, vmax=P.v_free)
                    except el.ExpertFailure:
                        continue
                if not ctl.goto(above, _q, check_parts=False):
                    continue
                ctl.laydown_plan = (head.copy(), d.copy())
                ctl.phase(f'laydown {name}')
                ctl.line(_4, _q, vmax=P.v_near)
                ctl.hold(4, grip=1.0)
                ex.lift(ctl, 0.05, v=P.v_free)
                ctl.hold(6)
                _r, _l = sc.pose(name)
                _7 = os.environ.get('RCP_NO_PUSHOVER', '0') == '1' and (not REAL) and (part.part_id in os.environ.get('RCP_NO_PUSHOVER_KINDS', 'bolt_m24x70').split(','))
                if abs(_l[2, 0]) > 0.3 and (not _7):
                    ex.push_over(ctl, sc, name, d)
                return
        raise el.ExpertFailure('no free place to lay the bolt down inside the safety box')
    lay_down_box_aware._c2_orig = _f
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
_b = -0.4

def install_edge_shift(ex, el) -> None:
    if getattr(ex, '_c2_edge', False):
        return
    ex._c2_edge = True
    P = ex.P

    def shift_in(ctl):
        p, _bb = ctl.cmd_pose()
        if p[1] >= _b:
            return
        try:
            z = max(p[2], 0.14)
            if z > p[2] + 0.001:
                ctl.line(np.array([p[0], p[1], z]), _bb, vmax=P.v_near)
            ctl.line(np.array([p[0], float(os.environ.get('RCP_EDGE_TO', '-0.28')), z]), _bb, vmax=P.v_near)
        except el.ExpertFailure:
            pass
    for _g in ('insert_bolt', 'tray_place'):
        orig = getattr(ex, _g)

        def wrapped(ctl, sc, name, *a, _o=orig, **k):
            shift_in(ctl)
            return _o(ctl, sc, name, *a, **k)
        setattr(ex, _g, wrapped)

def _e(sc, name, seat) -> bool:
    """RCP_NOPRESS_SEATED: the twin bolt already sits well inside the ideal quality band (every
    seat measure under RCP_NOPRESS_FRAC of the ideal band) and has come to rest, so a press can only cost steps."""
    try:
        env = sc.env
        b = env.part_body[name]
        if float(np.linalg.norm(env.data.cvel[b][3:])) > float(os.environ.get('RCP_NOPRESS_VEL', '0.01')):
            return False
        ms = env._seat_measures(name, seat)
        if not ms:
            return False
        frac = float(os.environ.get('RCP_NOPRESS_FRAC', '0.5')) * 0.25
        return all((float(m.err) <= frac * float(m.tol) for m in ms))
    except Exception:
        return False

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
            if os.environ.get('RCP_NOPRESS_SEATED', '0') == '1' and (not REAL) and _e(sc, name, seat):
                return r
            over = float(os.environ.get('RCP_PRESS_MM', '3.0')) * 0.001
            _cb = ex.topdown_R(ex.cur_yaw(ctl))
            z = top + ex.tip_depth(0.0) - over
            if os.environ.get('RCP_PHASEDBG') == '1':
                print('[press] z', round(float(z), 4), 'top', round(top, 4), 'seat top', round(float(seat.top_z), 4), 'now', np.round(ctl.cmd_pose()[0], 3).tolist(), 'step', len(getattr(ctl.log, 'phases', [])), flush=True)
            c = np.array([seat.xy[0], seat.xy[1]])
            ctl.phase(f'press {name}')
            _fb, _db = ctl.cmd_pose()
            if os.environ.get('RCP_PRESS_FAST', '0') == '1' and (not REAL):
                _eb = float(os.environ.get('RCP_PRESS_HOP', '0.015'))
                ctl.hold(int(os.environ.get('RCP_PRESS_H0', '1')), grip=0.0)
                ctl.line(np.array([_fb[0], _fb[1], max(z + _eb, _fb[2])]), _db, vmax=P.v_near, grip=0.0)
                ctl.line(np.array([c[0], c[1], max(z + _eb, _fb[2])]), _cb, vmax=P.v_near, grip=0.0)
                ctl.line(np.array([c[0], c[1], z + 0.0035]), _cb, vmax=P.v_near, grip=0.0)
                ctl.line(np.array([c[0], c[1], z]), _cb, vmax=0.02, grip=0.0)
                ctl.hold(int(os.environ.get('RCP_PRESS_H1', '2')), grip=0.0)
                ctl.line(np.array([c[0], c[1], z + 0.02]), _cb, vmax=P.v_near, grip=0.0)
                return r
            ctl.hold(4, grip=0.0)
            ctl.line(np.array([_fb[0], _fb[1], max(z + 0.03, _fb[2])]), _db, vmax=P.v_near, grip=0.0)
            ctl.line(np.array([c[0], c[1], max(z + 0.03, _fb[2])]), _cb, vmax=P.v_near, grip=0.0)
            ctl.line(np.array([c[0], c[1], z + 0.006]), _cb, vmax=P.v_near, grip=0.0)
            ctl.line(np.array([c[0], c[1], z]), _cb, vmax=0.02, grip=0.0)
            ctl.hold(4, grip=0.0)
            ctl.line(np.array([c[0], c[1], z + 0.04]), _cb, vmax=P.v_near, grip=0.0)
        except el.ExpertFailure:
            pass
        return r
    ex.insert_bolt = insert_bolt

def install_centre(ex, el) -> None:
    import sys
    _h = sys.modules.get('skills')
    if _h is None or getattr(ex, '_c2_centre', False):
        return
    ex._c2_centre = True
    ctx = {}
    orig_sr = _h.soft_release

    def soft_release(ctl, g_final=0.5, **kw):
        if ctx:
            try:
                sc, name, _kb = (ctx['sc'], ctx['name'], ctx['seat'])
                seat = sc.seat(_kb)
                if os.environ.get('RCP_CENTRE_TILT', '1') == '1':
                    for _ in range(2):
                        pts = sc.env.bolt_points(name)
                        a = np.asarray(pts['axis'], float)
                        a = a / np.linalg.norm(a)
                        up = np.array([0.0, 0.0, 1.0]) if a[2] > 0 else np.array([0.0, 0.0, -1.0])
                        _jb = np.cross(a, up)
                        _lb = float(np.linalg.norm(_jb))
                        _ib = math.atan2(_lb, float(a @ up))
                        if _ib < math.radians(0.15) or _ib > math.radians(4):
                            break
                        _hb = ex.axis_angle_R(_jb / _lb, _ib)
                        h = np.asarray(pts['under_head'], float)
                        p, _gb = ctl.cmd_pose()
                        ctl.line(h + _hb @ (p - h), _hb @ _gb, vmax=0.02)
                        ctl.servo(ctl.q, tol=0.0008, max_n=8)
                for _ in range(2):
                    pts = sc.env.bolt_points(name)
                    mid = 0.5 * (pts['tip'][:2] + pts['under_head'][:2])
                    e = np.array(seat.xy, float) - mid
                    if not 0.0003 < np.linalg.norm(e) < 0.004:
                        break
                    p, _gb = ctl.cmd_pose()
                    ctl.line(p + np.array([e[0], e[1], 0.0]), _gb, vmax=0.02)
                    ctl.servo(ctl.q, tol=0.0008, max_n=8)
            except Exception:
                pass
            try:
                low = float(os.environ.get('RCP_PRELOWER_MM', '1.5')) * 0.001
                kinds = os.environ.get('RCP_PRELOWER_KINDS', 'bolt_m24x70,bolt_m30x100').split(',')
                if ctx and sc.part(ctx['name']).part_id not in kinds and ('all' not in kinds):
                    low = 0.0
                if low > 0:
                    p, _gb = ctl.cmd_pose()
                    ctl.line(p - np.array([0, 0, low]), _gb, vmax=0.01)
                    ctl.hold(3)
            except Exception:
                pass
        return orig_sr(ctl, g_final, **kw)
    _h.soft_release = soft_release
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
_c = 0.07
REAL = False

def install_tray_spread(ex) -> None:
    if getattr(ex, '_c2_tray_spread', False):
        return
    ex._c2_tray_spread = True
    orig = ex.tray_place

    def _nut_spot(sc, name):
        import copy
        import dataclasses
        tray = sc.seat('tray')
        part = sc.part(name)
        if part.shape != 'nut':
            return None
        _nb = tray.yaw + math.pi / 2
        ld = np.array([math.cos(_nb), math.sin(_nb)])
        c = np.asarray(tray.xy, float)[:2]
        rad = part.across_flats / math.sqrt(3.0)
        _pb = float(tray.half[1]) - rad - 0.006
        others = [np.asarray(sc.pose(n)[0], float)[:2] for n in sc.env._parts if n != name]
        others = [o for o in others if abs(float((o - c) @ ld)) < float(tray.half[1]) + 0.03 and abs(float((o - c) @ np.array([-ld[1], ld[0]]))) < float(tray.half[0]) + 0.03]
        best = None
        for v in (0.0, -0.03, 0.03, -0.055, 0.055, -0.08, 0.08):
            v = float(np.clip(v, -_pb, _pb))
            p_ = c + ld * v
            _mb = min((float(np.linalg.norm(o - p_)) for o in others), default=1.0)
            if _mb >= rad + 0.03:
                best = (_mb, v)
                break
            if best is None or _mb > best[0] + 0.005:
                best = (_mb, v)
        off = best[1]
        if abs(off) < 1e-06:
            return None
        seat2 = dataclasses.replace(tray, xy=type(tray.xy)(c + ld * off) if isinstance(tray.xy, tuple) else c + ld * off)
        _ob = copy.copy(sc)
        _ob.seat = lambda sid, _s=sc.seat: seat2 if sid == 'tray' else _s(sid)
        return _ob

    def tray_place(ctl, sc, name):
        if os.environ.get('RCP_TRAYFIX', '0') != '1' or REAL or os.environ.get('RCP_TRAYFIX_SPREAD', '1') != '1':
            return orig(ctl, sc, name)
        if os.environ.get('RCP_TRAYSPREAD_NUT', '0') == '1':
            try:
                _wb = _nut_spot(sc, name)
            except Exception:
                _wb = None
            if _wb is not None:
                return orig(ctl, _wb, name)
        try:
            import copy
            import dataclasses
            tray = sc.seat('tray')
            part = sc.part(name)
            if part.shape != 'bolt':
                return orig(ctl, sc, name)
            _rb, _qb = ex.in_hand(ctl, sc, name)
            _tb = abs(float(_qb[2, 0])) > 0.7
            _sb = tray.yaw + math.pi / 2
            ld = np.array([math.cos(_sb), math.sin(_sb)])
            c = np.asarray(tray.xy, float)[:2]
            if _tb:
                _ub = 0.5 * part.across_flats / math.cos(math.pi / 6)
                end = min(_c, float(tray.half[1]) - _ub - 0.01)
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
            _vb = copy.copy(sc)
            _vb.seat = lambda sid, _s=sc.seat: seat2 if sid == 'tray' else _s(sid)
        except Exception:
            return orig(ctl, sc, name)
        return orig(ctl, _vb, name)
    ex.tray_place = tray_place
