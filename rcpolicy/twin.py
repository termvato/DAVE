from __future__ import annotations
import math
import os
import re
import sys
import mujoco
import numpy as np
BASE_Z = 0.187
_e = [(0.45, -0.36), (0.97, -0.36), (0.95, 0.38), (0.45, 0.38), (0.97, 0.0)]

def _i(engine_dir: str | None):
    if engine_dir and engine_dir not in sys.path:
        sys.path.insert(0, engine_dir)
    import rc_engine

def _j(expert_dir: str | None):
    if expert_dir and expert_dir not in sys.path:
        sys.path.insert(0, expert_dir)
    import expert_lib
    import experts
    return (sys.modules['expert_lib'], sys.modules['experts'])

def safe_name(n: str) -> str:
    s = re.sub('[^a-z0-9_]', '_', n.lower())
    if not s[0].isalpha():
        s = 'p' + s
    return s

class Twin:

    def __init__(self, engine_dir: str | None=None, expert_dir: str | None=None, log=print):
        _i(engine_dir)
        self.el, self.ex = _j(expert_dir)
        _m(self.el)
        for kv in os.environ.get('RCP_BP', '').replace(';', ',').split(','):
            if '=' in kv:
                _cb, _db = kv.split('=', 1)
                setattr(self.ex.P, _cb, type(getattr(self.ex.P, _cb))(float(_db)))
        if os.environ.get('RCP_C2LAY', '1') == '1':
            from . import c2plan
            c2plan.install(self.ex, self.el)
        if os.environ.get('RCP_CENTRE', '1') == '1':
            from . import c2plan
            c2plan.install_centre(self.ex, self.el)
        if os.environ.get('RCP_PRESS', '1') == '1':
            from . import c2plan
            c2plan.install_press(self.ex, self.el)
        if os.environ.get('RCP_EDGE_SHIFT', '1') == '1':
            from . import c2plan
            c2plan.install_edge_shift(self.ex, self.el)
        if os.environ.get('RCP_TRAY_SLOW', '1') == '1':
            from . import c2plan
            c2plan.install_tray_slow(self.ex)
        from . import c2plan as _c2
        _c2.install_tray_spread(self.ex)
        if os.environ.get('RCP_WASHFIX', '0') == '1':
            from . import washfix
            washfix.install(self.ex, self.el)
        if os.environ.get('RCP_WASHDBG', '0') == '1':
            from . import washfix
            washfix.install_dbg(self.ex, self.el)
        self.log = log
        self._cache = {}

    def build(self, world, q, gripper: float, target, step: int, ordered: bool=False):
        from rc_engine.tasks.tabletop import TableTask, TabletopEnv
        from rc_engine.tasks.fixture import FIXTURE_SPEC, FixturePose, seats_for
        names = {}
        parts = []
        target_names = {g[0] for g in world.goals}
        from .geometry import TARGET_PARTS
        _fb = [n for n, p in world.parts.items() if p.part_id in TARGET_PARTS]
        _fb.sort(key=lambda n: (n not in target_names, -world.parts[n].conf))
        for i, n in enumerate(_fb[:4]):
            _pb = safe_name(n)
            names[n] = _pb
            xy = _e[i]
            parts.append({'id': _pb, 'part': world.parts[n].part_id, 'spawn': {'xy': list(xy), 'jitter': [0.0, 0.0], 'yaw_jitter_deg': 0}})
        goals = []
        _lb = {}
        _ob = {}
        for g in world.goals:
            _nb, seat = (g[0], g[1])
            if _nb not in names:
                continue
            if seat in ('tray', 'bore_m16', 'bore_m24', 'bore_m30', 'hex_m24', 'hex_m30', 'hex_m36'):
                goals.append({'part': names[_nb], 'seat': seat})
            elif seat == 'tray:standing':
                goals.append({'part': names[_nb], 'seat': 'tray', 'pose': 'standing'})
            elif seat.endswith('+washer'):
                bore = seat.split('+')[0]
                w = next((names[n] for n, s_ in world.goals if n in names and s_ == bore and (world.parts[n].part_id == 'washer_m33')), None)
                if w is None and len(parts) < 4:
                    w = 'c2_washer_seated'
                    parts.append({'id': w, 'part': 'washer_m33', 'spawn': {'xy': list(_e[len(parts)]), 'jitter': [0.0, 0.0], 'yaw_jitter_deg': 0}})
                    _ob[w] = bore
                if w:
                    if not any((g_.get('part') == w for g_ in goals)):
                        goals.append({'part': w, 'seat': bore})
                    goals.append({'part': names[_nb], 'seat': bore, 'on': w})
            elif seat == 'on':
                b = next((names[n] for n, p in world.parts.items() if n in names and p.part_id.startswith('bolt') and (p.extra.get('pose') == 'standing')), None)
                if b:
                    goals.append({'part': names[_nb], 'on': b})
                    _lb[b] = True
        for _mb in parts:
            if _mb['id'] in _lb:
                _mb['spawn']['pose'] = 'standing'
        seen, _qb = (set(), [])
        for g_ in goals:
            if g_['part'] not in seen:
                seen.add(g_['part'])
                _qb.append(g_)
        goals = _qb
        if not goals:
            return (None, names)
        key = (tuple(((p['id'], p['part'], p['spawn'].get('pose', '')) for p in parts)), tuple(((g['part'], g.get('seat', ''), g.get('on', ''), g.get('pose', '')) for g in goals)), bool(ordered))
        env = self._cache.get(key)
        if env is None:
            try:
                task = TableTask.from_json({'task_id': 'twin', 'kind': 'tabletop', 'visibility': 'public', 'instruction': 'twin', 'parts': parts, 'goals': goals, 'ordered': bool(ordered and len(goals) > 1)}, default_visibility='public')
            except ValueError as exc:
                self.log(f'[agent] twin build rejected: {exc}')
                return (None, names)
            env = TabletopEnv(task)
            env.render = False
            env.profile = 'nominal' if 'nominal' in _l() else env.profile
            self._cache[key] = env
        env.render = False
        env.enforce_safety_stop = False
        env.reset(0)
        _hb, _ib, _jb = world.fixture
        sb = os.environ.get('RCP_SEATBIAS', '' if os.environ.get('RCP_RETARGET', '0') == '1' else '-0.6:0.3')
        if sb and (not any((world.parts[g[0]].part_id.startswith('washer') for g in world.goals if g[0] in world.parts))):
            _eb, by = (float(v) * 0.001 for v in sb.split(':'))
            _hb, _ib = (_hb + _eb, _ib + by)
        _gb = FixturePose(float(_hb), float(_ib), float(_jb))
        env.fixture_pose = _gb
        env.seats = seats_for(env.task.fixture_spec or FIXTURE_SPEC, _gb)
        if env.episode is not None:
            env.episode.fixture = _gb
            env.episode.clutter_pose.clear()
        env.active_clutter = ()
        env._clutter_decoys = ()
        d, m = (env.data, env.model)
        mujoco.mj_resetData(m, d)
        d.mocap_pos[env.fixture_mocap] = [_gb.x, _gb.y, 0.0]
        d.mocap_quat[env.fixture_mocap] = _gb.quat()
        for n, _pb in names.items():
            p = world.parts[n]
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, np.asarray(p.rot, float).reshape(9))
            env._set_part(d, _pb, np.asarray(p.pos, float) + np.array([0, 0, BASE_Z]), quat)
        for _pb, bore in _ob.items():
            st = env.seats[bore]
            th = env._parts[_pb].part.thickness
            env._set_part(d, _pb, np.array([st.xy[0], st.xy[1], st.top_z + 0.5 * th + 0.0005]), np.array([1.0, 0, 0, 0]))
        q = np.asarray(q, float)
        d.qpos[:6] = q
        _kb = env.grip_closed_q + gripper * (env.grip_open_q - env.grip_closed_q)
        d.qpos[env.grip_qadr] = _kb
        d.ctrl[:6] = q
        d.ctrl[env.grip_act] = env.grip_closed_ctrl + gripper * (env.grip_open_ctrl - env.grip_closed_ctrl)
        mujoco.mj_forward(m, d)
        for _ in range(30):
            mujoco.mj_step(m, d)
            d.qpos[:6] = q
            d.qvel[:6] = 0
        env._refresh_scene_kinematics()
        env.target = np.asarray(target, float).copy()
        env.q_cmd = q.copy()
        env.step_count = int(step)
        env.hold = 0
        env._first_met = [-1] * len(env.task.goals)
        env._start_xy = {tp.name: env.part_pose(tp.name)[0][:2] for tp in env.task.parts}
        slots = env._tray_slots()
        env._start_dist = [env._goal_distance(g, *slots.get(g.part, (0, 1))) for g in env.task.goals]
        return (env, names)

    def plan(self, env, expert_fn) -> dict:
        _sb = self.el
        actions, pred = ([], [])

        def on_step(kind, x):
            if kind == 'pre':
                actions.append((list(x.values), float(x.gripper)))
            else:
                _bc = x.obs
                pred.append((_bc.joint_pos.copy(), float(_bc.gripper), env.target.copy()))
        _rb = _sb.Ctl(env, on_step=on_step, max_steps=1200)
        inhand = []
        if os.environ.get('RCP_INHAND', '0') == '1':
            orig_phase = _rb.phase

            def phase(name, _o=orig_phase):
                if name.startswith('transit ') and len(actions) > 0:
                    _fc = name.split(' ', 1)[1]
                    try:
                        img = env._grab(env.data, 'wrist', (640, 360))
                        pos = env.part_pose(_fc)[0] - np.array([0, 0, BASE_Z])
                        inhand.append(dict(i=len(actions), part=_fc, img=img, pos=pos, q=np.asarray(env.data.qpos[:6], float).copy()))
                    except Exception:
                        pass
                return _o(name)
            _rb.phase = phase
        ok, err = (True, None)
        try:
            expert_fn(_rb)
        except _sb.EpisodeDone:
            pass
        except _a as exc:
            _rb.hold(4, grip=1.0)
            _tb = {}
            if os.environ.get('RCP_MV2', '0') == '1':
                try:
                    _tb = {n: (env.part_pose(n)[0] - np.array([0, 0, BASE_Z]), np.asarray(env.part_pose(n)[1])) for n in env.part_body if not n.startswith('clutter')}
                except Exception:
                    _tb = {}
            return dict(actions=actions, pred=pred, ok=True, err=None, success=False, checkpoint=str(exc), force=float(getattr(env, 'safety_peaks', {}).get('tcp_force_n', 0.0)), phases=_rb.log.phases, final_ck=_tb)
        except Exception as exc:
            ok, err = (False, repr(exc))
        success = bool(_rb.last is not None and _rb.last.success)
        stop = (getattr(_rb.last, 'limits', None) or {}).get('protective_stop') if _rb.last is not None else None
        if stop and err is None:
            err = f'protective_stop {stop}'
        final = {}
        if True:
            try:
                final = {n: env.part_pose(n)[0] - np.array([0, 0, BASE_Z]) for n in env.part_body if not n.startswith('clutter')}
                final['_seats'] = {k: np.array(v.xy, float) for k, v in env.seats.items()}
            except Exception:
                final = {}
        return dict(actions=actions, pred=pred, ok=ok, err=err, success=success, phases=_rb.log.phases, inhand=inhand, final=final, force=float(getattr(env, 'safety_peaks', {}).get('tcp_force_n', 0.0)))

def _l():
    try:
        from rc_engine.tasks import variation
        return set(variation.PROFILES) if hasattr(variation, 'PROFILES') else set()
    except Exception:
        return set()

class _a(Exception):
    pass

def generic_expert(ex, el, checkpoints: bool=True, ordered: bool=False):
    if hasattr(ex, 'expert_generic'):
        if checkpoints and (not getattr(ex, '_c_wrapped', False)):
            for _r, why in (('topple_nut', 'nut toppled'), ('lay_down_leaning_bolt', 'bolt laid down')):
                orig = getattr(ex, _r)

                def wrapped(*a, _orig=orig, _why=why, **k):
                    _orig(*a, **k)
                    if getattr(ex, '_c_checkpoints', True):
                        raise _a(_why)
                setattr(ex, _r, wrapped)
            ex._c_wrapped = True

        def run_b(ctl):
            ex._c_checkpoints = checkpoints
            ex.expert_generic(ctl, ordered=ordered)
            ctl.hold(12)
        return run_b
    return _h(ex, el, checkpoints, ordered)

def _h(ex, el, checkpoints: bool=True, ordered: bool=False):

    def run(ctl):
        env = ctl.env
        sc = ex.Scene(env)
        _xb = {g.part: g for g in env.task.goals}
        if ordered:
            order = list(env.task.goals)
        else:
            order = sorted(env.task.goals, key=lambda g: 0 if sc.part(g.part).shape == 'washer' and g.seat else 1 if g.seat.startswith('bore') else 2)
        for g in order:
            name = g.part
            part = sc.part(name)
            for _wb in range(2):
                if env._goal_ok(_xb[name]):
                    break
                try:
                    if not g.seat and g.on:
                        _n(ctl, sc, ex, name, g.on)
                    elif part.shape == 'washer' and g.seat.startswith('bore'):
                        _q(ctl, sc, ex, name, g.seat)
                    elif g.seat == 'tray':
                        if part.shape == 'bolt':
                            ex.pick_bolt(ctl, sc, name)
                        elif part.shape == 'nut':
                            if ex.is_on_edge(sc, name):
                                ex.topple_nut(ctl, sc, name)
                                if checkpoints:
                                    raise _a('nut toppled')
                            ex.pick_nut(ctl, sc, name)
                        else:
                            ex.pick_washer(ctl, sc, name)
                        ex.tray_place(ctl, sc, name)
                        ex.retreat(ctl)
                    elif g.seat.startswith('bore'):
                        _vb, _ub = sc.pose(name)
                        if abs(_ub[2, 0]) > math.sin(math.radians(45)):
                            ex.lay_down_leaning_bolt(ctl, sc, name)
                            if checkpoints:
                                raise _a('bolt laid down')
                        ex.pick_bolt_tilted(ctl, sc, name)
                        ex.insert_bolt(ctl, sc, name, g.seat)
                    elif g.seat.startswith('hex'):
                        if ex.is_on_edge(sc, name):
                            ex.topple_nut(ctl, sc, name)
                            if checkpoints:
                                raise _a('nut toppled')
                        ex.pick_nut(ctl, sc, name)
                        ex.place_nut(ctl, sc, name, g.seat)
                    break
                except el.ExpertFailure:
                    ctl.hold(2, grip=1.0)
                    ex.safe_retreat(ctl)
        ctl.hold(12)
    return run

def _k(ctl, sc, ex, name, xy, z_centre, z_clear):
    _v, _s = ex.in_hand(ctl, sc, name)
    _u, _t = ctl.cmd_pose()
    _w = np.array([xy[0], xy[1], z_centre]) - _t @ _v
    ex.transit_to(ctl, _w, _t, max(_w[2] + 0.05, z_clear))
    ctl.settle(tol=0.002, max_n=8)
    ex.release(ctl, 0.75)
    ex.retreat(ctl, 0.05)

def _q(ctl, sc, ex, name, seat_id):
    seat = sc.seat(seat_id)
    part = sc.part(name)
    ex.pick_washer(ctl, sc, name)
    z = seat.top_z + 0.5 * part.thickness + 0.002
    _k(ctl, sc, ex, name, seat.xy, z, ex.BLOCK_TOP + 0.06)

def _n(ctl, sc, ex, name, bolt):
    part = sc.part(name)
    pts = None
    pos, _x = sc.pose(bolt)
    _1 = sc.part(bolt)
    under = pos + _x[:, 0] * _1.under_head_x
    tip = pos + _x[:, 0] * _1.tip_x
    ex.pick_washer(ctl, sc, name)
    z = under[2] + 0.5 * part.thickness + 0.003
    _2, _y = ex.in_hand(ctl, sc, name)
    _0, _z = ctl.cmd_pose()
    above = np.array([tip[0], tip[1], tip[2] + 0.5 * part.thickness + 0.02]) - _z @ _2
    ex.transit_to(ctl, above, _z, max(above[2], ex.BLOCK_TOP + 0.06))
    ctl.settle(tol=0.002, max_n=8)
    _3 = np.array([tip[0], tip[1], z]) - _z @ _2
    ctl.line(_3, _z, vmax=0.1)
    ctl.settle(tol=0.002, max_n=6)
    ex.release(ctl, 0.75)
    ex.retreat(ctl, 0.06)
    del pts

def replay(env, actions) -> bool:
    from rc_engine.schema import JointDelta
    for d, g in actions:
        _4 = env.step(JointDelta(list(d), float(g)))
        if _4.done:
            return bool(_4.success)
    for _ in range(12):
        _4 = env.step(JointDelta([0.0] * 6, float(actions[-1][1]) if actions else 1.0))
        if _4.done:
            return bool(_4.success)
    return False

def replay_rec(env, actions) -> dict:
    from rc_engine.schema import JointDelta
    acts, pred = ([], [])
    _5 = None
    _6 = [(list(d), float(g)) for d, g in actions]
    hold = [([0.0] * 6, _6[-1][1] if _6 else 1.0)] * 12
    for d, g in _6 + hold:
        _5 = env.step(JointDelta(list(d), float(g)))
        acts.append((list(d), float(g)))
        pred.append((_5.obs.joint_pos.copy(), float(_5.obs.gripper), env.target.copy()))
        if _5.done:
            break
    final = {}
    try:
        final = {n: env.part_pose(n)[0] - np.array([0, 0, BASE_Z]) for n in env.part_body if not n.startswith('clutter')}
    except Exception:
        final = {}
    stop = (getattr(_5, 'limits', None) or {}).get('protective_stop') if _5 is not None else None
    return dict(actions=acts, pred=pred, success=bool(_5 is not None and _5.done and _5.success and (not stop)), final=final, force=float(getattr(env, 'safety_peaks', {}).get('tcp_force_n', 0.0)))

def perturb_world(world, rng, sig_xy=0.001, sig_yaw=0.035, sig_fx=0.0007, sig_fyaw=0.004):
    import copy
    from .robot import rot_z
    w = copy.deepcopy(world)
    _7, _8, _9 = w.fixture
    w.fixture = (_7 + rng.normal(0, sig_fx), _8 + rng.normal(0, sig_fx), _9 + rng.normal(0, sig_fyaw))
    for p in w.parts.values():
        p.pos = p.pos + np.array([rng.normal(0, sig_xy), rng.normal(0, sig_xy), 0.0])
        p.rot = rot_z(rng.normal(0, sig_yaw)) @ p.rot
    return w

class LiveRun:
    LIVE_PHASES = ('insert', 'seat')

    def __init__(self, twin: 'Twin', env, expert_fn):
        import queue
        import threading
        self.twin, self.env = (twin, env)
        self.out = queue.Queue()
        self.inp = queue.Queue()
        self.live = False
        self.steps = 0
        self.diverged = None
        el = twin.el
        orig_step = env.step
        run = self

        def step(action):
            run.out.put(('act', (list(action.values), float(action.gripper))))
            _ec = orig_step(action)
            run.steps += 1
            if run.live or run.steps % 16 == 0:
                run.out.put(('sync',))
                obs = run.inp.get()
                if obs is None:
                    raise el.EpisodeDone()
                _cc = float(obs['proprio']['gripper'])
                _dc = float(_ec.obs.gripper)
                q = np.asarray(obs['proprio']['joint_pos'], float)
                if abs(_cc - _dc) > 0.1 or (not run.live and np.max(np.abs(q - _ec.obs.joint_pos)) > 0.08):
                    run.diverged = f'grip {_cc:.2f} vs twin {_dc:.2f}, dq {np.max(np.abs(q - _ec.obs.joint_pos)):.3f}'
                    raise el.EpisodeDone()
                if run.live:
                    env.data.qpos[:6] = q
                    env.data.qvel[:6] = np.asarray(obs['proprio']['joint_vel'], float)
                    mujoco.mj_forward(env.model, env.data)
            return _ec
        env.step = step
        ctl = el.Ctl(env, max_steps=1200)
        orig_phase = ctl.phase

        def phase(name):
            orig_phase(name)
            low = name.lower()
            run.live = any((low.startswith(p) for p in run.LIVE_PHASES))
        ctl.phase = phase
        self.ctl = ctl

        def worker():
            result = dict(success=False, err=None, checkpoint=None)
            try:
                try:
                    expert_fn(ctl)
                finally:
                    env.__dict__.pop('step', None)
            except el.EpisodeDone:
                pass
            except _a as exc:
                result['checkpoint'] = str(exc)
            except Exception as exc:
                result['err'] = repr(exc)
            result['success'] = bool(ctl.last is not None and ctl.last.success)
            result['diverged'] = self.diverged
            self.out.put(('done', result))
        self.thread = threading.Thread(target=worker, daemon=True)
        self.thread.start()

    def next_item(self, timeout: float=30.0):
        import queue
        try:
            return self.out.get(timeout=timeout)
        except queue.Empty:
            return ('done', dict(success=False, err='timeout', checkpoint=None))

    def give_obs(self, obs) -> None:
        self.inp.put(obs)

    def stop(self) -> None:
        self.inp.put(None)
        self.thread.join(timeout=10.0)
        self.env.__dict__.pop('step', None)
FLANGE_CAP = float(os.environ.get('RCP_FCAP', '0.52'))
_f = (-2.932028 - math.radians(87), -2.932028 + math.radians(87))
_g = (math.radians(-157), math.radians(-33))
_c = dict(bottom=-0.18, left=0.43, right=-0.58, back=-0.48, front=0.93)
_d = dict(bottom=-0.195, left=0.445, right=-0.595, back=-0.495, front=0.945)

def _m(el) -> None:
    if getattr(el, '_c_safety', False):
        return
    _ab, _bb = (el.Ctl, el.Kin)
    orig_step_to = _ab.step_to
    orig_kin_init = _bb.__init__
    orig_contacts = _bb.contacts

    def kin_init(self, env, *a, **k):
        orig_kin_init(self, env, *a, **k)
        self.lo = self.lo.copy()
        self.hi = self.hi.copy()
        self.lo[0], self.hi[0] = (max(self.lo[0], _f[0]), min(self.hi[0], _f[1]))
        self.lo[2], self.hi[2] = (max(self.lo[2], _g[0]), min(self.hi[2], _g[1]))
        m = self.m
        self._flange = m.body('tool0').id
        self._base = m.body('base_link').id
        self._boxb = [m.body(b).id for b in ('shoulder_link', 'upper_arm_link', 'forearm_link', 'wrist_1_link', 'wrist_2_link', 'wrist_3_link', 'tool0')]
        self._dofs = [int(m.jnt_dofadr[m.joint(j).id]) for j in ('shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint', 'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint')]
        self._jf = np.zeros((3, m.nv))
        self._sd = mujoco.MjData(m)

    def contacts(self, q, *a, **k):
        out = orig_contacts(self, q, *a, **k)
        d = self.d
        pts = d.xpos[self._boxb] - d.xpos[self._base]
        if (pts[:, 2] < _c['bottom']).any() or (pts[:, 1] > _c['left']).any() or (pts[:, 1] < _c['right']).any() or (pts[:, 0] < _c['back']).any() or (pts[:, 0] > _c['front']).any() or (not _f[0] <= q[0] <= _f[1]) or (not _g[0] <= q[2] <= _g[1]):
            out = list(out) + [('safety_box', 'joint_origin', -0.01)]
        return out

    def flange_speed(kin, target, dq):
        _yb = kin._sd
        _yb.qpos[:6] = target
        mujoco.mj_kinematics(kin.m, _yb)
        mujoco.mj_comPos(kin.m, _yb)
        mujoco.mj_jacBody(kin.m, _yb, kin._jf, None, kin._flange)
        return float(np.linalg.norm(kin._jf[:, kin._dofs] @ dq)) / 0.05

    def step_to(self, q_des, grip=None):
        _1b = self.env.target.copy()
        if os.environ.get('RCP_BOXDBG') == '1':
            _0b = self.kin._sd
            _0b.qpos[:6] = np.asarray(q_des, float)
            mujoco.mj_kinematics(self.kin.m, _0b)
            pts = _0b.xpos[self.kin._boxb] - _0b.xpos[self.kin._base]
            bad = [(i, np.round(p_, 3).tolist()) for i, p_ in enumerate(pts) if p_[1] < -0.59 or p_[1] > 0.44 or p_[0] > 0.94 or (p_[2] < -0.19)]
            if bad:
                print('[boxdbg]', self.log.phases[-1] if self.log.phases else None, bad, np.round(q_des, 3).tolist())
        _zb = np.clip(np.asarray(q_des, float) - _1b, -0.049, 0.049)
        v = flange_speed(self.kin, _1b + _zb, _zb)
        n = int(math.ceil(v / FLANGE_CAP))
        if n <= 1:
            return orig_step_to(self, q_des, grip)
        for k in range(1, n + 1):
            orig_step_to(self, _1b + _zb * k / n, grip)
    orig_plan_line = _ab.plan_line

    def out_of_box(kin, qs) -> bool:
        _2b = kin._sd
        for q in qs[::2] + qs[-1:]:
            _2b.qpos[:6] = q
            mujoco.mj_kinematics(kin.m, _2b)
            pts = _2b.xpos[kin._boxb] - _2b.xpos[kin._base]
            B = _d
            if (pts[:, 2] < B['bottom']).any() or (pts[:, 1] > B['left']).any() or (pts[:, 1] < B['right']).any() or (pts[:, 0] < B['back']).any() or (pts[:, 0] > B['front']).any() or (not _f[0] <= q[0] <= _f[1]) or (not _g[0] <= q[2] <= _g[1]):
                return True
        return False

    def plan_line(self, p1, R1, q0=None, **kw):
        _7b = orig_plan_line(self, p1, R1, q0, **kw)
        if os.environ.get('RCP_LINEFIX', '0') != '1' or not out_of_box(self.kin, _7b):
            return _7b
        q0_ = self.q if q0 is None else q0
        _5b, _3b = self.kin.fk(q0_)
        p1 = np.asarray(p1, float)
        mid = 0.5 * (_5b + p1)
        for way in ((p1, _3b), (_5b, R1), (mid, _3b)):
            try:
                a = orig_plan_line(self, way[0], way[1], q0_, **kw)
                if way[0] is mid:
                    b = orig_plan_line(self, mid, R1, a[-1], **kw)
                    a = a + b
                rest = orig_plan_line(self, p1, R1, a[-1], **kw)
            except el.ExpertFailure:
                continue
            if not out_of_box(self.kin, a + rest):
                return a + rest
        try:
            q1, err = self.kin.ik(p1, R1, q0_, iters=200)
            if err < 0.002:
                q1[5] = q0_[5] + ((q1[5] - q0_[5] + math.pi) % (2 * math.pi) - math.pi)
                n = int(max(8, math.ceil(np.max(np.abs(q1 - q0_)) / 0.01)))
                js = [q0_ + (q1 - q0_) * (i / n) for i in range(1, n + 1)]
                if not out_of_box(self.kin, js) and (not any((self.collides(q, False, ('safety_box',)) for q in js[::4]))):
                    if os.environ.get('RCP_BOXDBG') == '1':
                        print('[boxdbg] line -> joint move', np.round(_5b, 3).tolist(), np.round(p1, 3).tolist())
                    return js
        except Exception:
            pass
        if os.environ.get('RCP_BOXDBG') == '1':

            def wy(q):
                _gc = self.kin._sd
                _gc.qpos[:6] = q
                mujoco.mj_kinematics(self.kin.m, _gc)
                return np.round((_gc.xpos[self.kin._boxb] - _gc.xpos[self.kin._base])[:, 1].min(), 3)
            try:
                _6b, _4b = self.kin.ik(p1, R1, q0_, iters=200)
            except Exception:
                _6b, _4b = (q0_, -1)
            print('[boxdbg] line fix failed', np.round(_5b, 3).tolist(), np.round(p1, 3).tolist(), 'start ymin', wy(q0_), 'end ymin', wy(_6b), 'basemat', np.round(self.kin._sd.xmat[self.kin._base], 2).tolist(), 'pts', np.round(self.kin._sd.xpos[self.kin._boxb] - self.kin._sd.xpos[self.kin._base], 3).tolist(), 'ik err', round(float(_4b), 4), 'q0', np.round(q0_, 2).tolist(), 'q1', np.round(_6b, 2).tolist())
        return _7b
    _bb.__init__ = kin_init
    _bb.contacts = contacts
    _ab.step_to = step_to
    _ab.plan_line = plan_line
    el._c_safety = True
_b = [(0.7, -0.25), (0.64, -0.3), (0.76, -0.32), (0.7, -0.36), (0.62, -0.22), (0.78, -0.22), (0.6, -0.18), (0.68, -0.18), (0.56, -0.26), (0.84, -0.24)]

def relocate_expert(ex, el, name: str, state: dict, rank: int=0, then=None):
    import types

    def run(ctl):
        env = ctl.env
        sc = ex.Scene(env)
        part = sc.part(name)
        pos, _8b = sc.pose(name)
        if part.shape == 'bolt' and abs(_8b[2, 0]) > 0.5:
            ex._c_checkpoints = False
            ex.lay_down_leaning_bolt(ctl, sc, name)
            state['done'] = 'laid down'
            ctl.hold(8, grip=1.0)
            if then is not None:
                then(ctl)
            return
        if part.shape == 'nut' and ex.is_on_edge(sc, name):
            ex._c_checkpoints = False
            ex.topple_nut(ctl, sc, name)
            state['done'] = 'toppled'
            ctl.hold(8, grip=1.0)
            if then is not None:
                then(ctl)
            return
        others = [sc.pose(n)[0][:2] for n in env.part_body if n != name and (not n.startswith('clutter') or n in env.active_clutter)]
        from . import c2plan
        others += [np.asarray(o, float) for o in c2plan.OBSTACLES]
        fx = np.array([env.fixture_pose.x, env.fixture_pose.y])

        def free(xy):
            xy = np.asarray(xy)
            d = min([np.linalg.norm(xy - o) for o in others] + [1.0])
            return min(d, np.linalg.norm(xy - fx) - 0.12) - 0.3 * np.linalg.norm(xy - pos[:2])
        _ac = sorted([s_ for s_ in _b if np.linalg.norm(np.asarray(s_) - pos[:2]) >= 0.06], key=free, reverse=True)
        if rank >= len(_ac):
            raise el.ExpertFailure('no relocation spot left')
        spot = _ac[rank]
        if part.shape == 'bolt':
            ex.pick_bolt(ctl, sc, name)
        elif part.shape == 'nut':
            ex.pick_nut(ctl, sc, name)
        else:
            ex.pick_washer(ctl, sc, name)
        tray = sc.seat('tray')
        fake = types.SimpleNamespace(**{k: getattr(tray, k) for k in dir(tray) if not k.startswith('__')})
        fake.xy = np.array(spot, float)
        fake.floor_z = 0.0
        orig_seat = sc.seat
        sc.seat = lambda s, _o=orig_seat: fake if s == 'tray' else _o(s)
        try:
            ex.tray_place(ctl, sc, name)
        finally:
            sc.seat = orig_seat
        ex.retreat(ctl)
        _9b = sc.pose(name)[0]
        if np.linalg.norm(_9b[:2] - np.asarray(spot)) > 0.06:
            raise el.ExpertFailure('relocation missed the spot')
        state['done'] = f'moved to {spot}'
        ctl.hold(8, grip=1.0)
        if then is not None:
            then(ctl)
    return run

class gentle:
    ENV = {'SK_TOPV': '0.04'}
    P_KEYS = ('v_near', 'v_place', 'v_contact', 'topple_v')

    def __init__(self, ex, factor: float=0.5):
        self.ex, self.f = (ex, factor)

    def __enter__(self):
        self.old_env = {k: os.environ.get(k) for k in self.ENV}
        os.environ.update(self.ENV)
        P = self.ex.P
        self.old_p = {k: getattr(P, k) for k in self.P_KEYS if hasattr(P, k)}
        for k, v in self.old_p.items():
            setattr(P, k, v * self.f)
        return self

    def __exit__(self, *a):
        for k, v in self.old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        for k, v in self.old_p.items():
            setattr(self.ex.P, k, v)
        return False
