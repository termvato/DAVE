from __future__ import annotations
import math
import os
import traceback
import numpy as np
from . import geometry as G
from . import gripper as GR
from .motion import IKError, Motion, topdown_R, wrap
from .robot import HOME_Q, TABLE_Z, Robot
_b = '__obs__'
_a = 16

def _d(name: str) -> str:
    import re
    return re.split('[@#]', name)[0]

def _c(plan: dict, s0: int, i_div: int) -> list:
    from .twin import safe_name
    ph = list(plan.get('phases') or [])
    out = []
    for _e, _h in plan.get('goals') or []:
        sn = safe_name(_e)
        _f = [k for k, (_ps, nm) in enumerate(ph) if nm == f'release {sn}']
        if not _f:
            continue
        k = _f[-1]
        if k + 1 >= len(ph) or ph[k + 1][0] - s0 > i_div:
            continue
        if any((nm.startswith(f'retry {sn}') and ps - s0 <= i_div for ps, nm in ph[k + 1:])):
            continue
        out.append((_e, _h))
    return out

class Agent:

    def __init__(self, robot: Robot, perceiver, log=print) -> None:
        self.robot = robot
        self.motion = Motion(robot)
        self.perceiver = perceiver
        self.log = log
        self.gen = None
        self.buf: list = []
        self.waiting = False
        self.finished = False
        self.episode = None
        self.obs = None
        from . import memory as _mem
        self.memory = _mem.TaskMemory(log=log) if _mem.enabled() else None
        self.variant = 0
        from . import fixer as _fx
        self.fixer = _fx.Fixer(log=log) if _fx.enabled() else None
    FLANGE_CAP = float(os.environ.get('RCP_FCAP', '0.52'))

    def act(self, obs: dict) -> list:
        import time as _t
        _i = _t.time()
        out = []
        try:
            ep = obs.get('episode_id')
            if self._pending and self._pending_ep == ep:
                out, self._pending = (self._pending[:_a], self._pending[_a:])
                return out
            self._pending = []
            raw = self._act(obs)
            out = self._speed_limit(raw)
            self._pending_ep = ep
            out, self._pending = (out[:_a], out[_a:])
            return out
        finally:
            dt = _t.time() - _i
            self.act_time += dt
            if self.memory is not None:
                self.memory.note_act(int(obs.get('step', 0)), len(out), dt)
            if self.fixer is not None:
                self.fixer.note_act(int(obs.get('step', 0)), len(out))
    _pending: list = []
    _pending_ep = None
    _real_target = None
    _real_target_ep = None
    _target_at_chunk_start = HOME_Q

    def _speed_limit(self, acts: list) -> list:
        if self._real_target is None or self._real_target_ep != self.episode:
            self._real_target = self._target_at_chunk_start.copy()
            self._real_target_ep = self.episode
        out = []
        t = self._real_target
        for d, g in acts:
            d = np.clip(np.asarray(d, float), -0.05, 0.05)
            v = self.robot.flange_speed(t + d, d)
            n = max(1, int(math.ceil(v / self.FLANGE_CAP)))
            for _ in range(n):
                out.append(([float(x) for x in d / n], g))
            t = t + d
        self._real_target = t
        return out

    def budget_left(self) -> float:
        return float(os.environ.get('RCP_ACT_BUDGET', '50')) - self.act_time

    def _act(self, obs: dict) -> list:
        ep = obs.get('episode_id')
        if self.gen is None or (obs.get('step', 0) == 0 and ep != self.episode) or ep != self.episode:
            self._start(obs)
        self.obs = obs
        if self.waiting:
            self.waiting = False
            self._advance(obs)
        while len(self.buf) < _a and (not self.waiting) and (not self.finished):
            self._advance(None)
        if not self.buf:
            if self.waiting:
                self.waiting = False
                self._advance(obs)
                while len(self.buf) < _a and (not self.waiting) and (not self.finished):
                    self._advance(None)
        if not self.buf:
            self.buf = self.motion.hold(1)
        out, self.buf = (self.buf[:_a], self.buf[_a:])
        return out
    act_time = 0.0
    REAL_FLAGS_DEFAULT = 'RCP_SIDECAM=0+RCP_MV2=0+RCP_GOALSIDE=0+RCP_R2C=0+RCP_RETARGET=0+RCP_RETIME=0+RCP_LAGTOL=2+RCP_REALGRIP=1+RCP_REALCLOSE=12+RCP_REALOPEN=8+RCP_REALLOOK=3+RCP_TRAYDROP=0.02+RCP_REALNUT30=1+RCP_TRAYFAST=0+RCP_FULLRATE=0+RCP_REALCONTRAST=15'
    TASK_FLAGS_DEFAULT = '3:RCP_MEMORY=1+RCP_FIXER_PRE=1;bolt_to_tray:RCP_RETIME=1;2:RCP_RETIME=1'

    def _apply_task_flags(self, task_id) -> None:
        for k, v in getattr(self, '_flag_undo', {}).items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self._flag_undo = {}
        spec = os.environ.get('RCP_TASKFLAGS', self.TASK_FLAGS_DEFAULT)
        for entry in filter(None, spec.split(';')):
            _k, _, _j = entry.partition(':')
            if _k.strip() != str(task_id):
                continue
            for kv in filter(None, _j.split('+')):
                k, _, v = kv.partition('=')
                self._flag_undo.setdefault(k, os.environ.get(k))
                os.environ[k] = v
            self.log(f'[agent] task {task_id}: switches {_j}')

    def _start(self, obs: dict) -> None:
        self._apply_task_flags(obs.get('task_id', ''))
        self.episode = obs.get('episode_id')
        self.act_time = 0.0
        self._real_target = None
        self._target_at_chunk_start = HOME_Q.copy()
        from .robot import REAL_GRIPPER_START_MAX
        try:
            _l = float(obs['proprio']['gripper'])
        except Exception:
            _l = 1.0
        real = obs.get('step', 0) == 0 and 0.5 < _l < REAL_GRIPPER_START_MAX
        if not real and obs.get('step', 0) == 0 and (os.environ.get('RCP_REALQ0', '0') == '1'):
            try:
                from .robot import SIM_START_Q, SIM_START_V
                _q0d = float(np.max(np.abs(np.asarray(obs['proprio']['joint_pos'], float) - np.asarray(SIM_START_Q))))
                _v0d = float(np.max(np.abs(np.asarray(obs['proprio'].get('joint_vel', SIM_START_V), float) - np.asarray(SIM_START_V))))
                if _q0d < 0.05 and (_q0d > 3e-06 or _v0d > 0.0002):
                    real = True
                    self.log(f'[agent] real arm (first joint reading {_q0d:.2e} rad, velocity {_v0d:.2e} rad/s off the simulator start)')
            except Exception:
                pass
        self.robot.set_real_camera(real)
        self._real_off = set()
        from . import c2plan as _c2
        _c2.REAL = bool(real)
        if real:
            self.log(f'[agent] real arm (gripper reads {_l:.2f} at step 0): using the real wrist camera')
            for kv in filter(None, os.environ.get('RCP_REALFLAGS', self.REAL_FLAGS_DEFAULT).split('+')):
                k, _, v = kv.partition('=')
                self._flag_undo.setdefault(k, os.environ.get(k))
                os.environ[k] = v
            self._real_off = {kv.partition('=')[0] for kv in os.environ.get('RCP_REALFLAGS', self.REAL_FLAGS_DEFAULT).split('+') if kv}
            self.log(f'[agent] real arm switches {os.environ.get('RCP_REALFLAGS', self.REAL_FLAGS_DEFAULT)}')
        _lagset = os.environ.get('RCP_LAGTOL', '0') if real else '0'
        self._configured_reading_lag = {'1': 1, '2': 2, '3': 3}.get(_lagset, 0)
        from . import memory as _mem
        if self.memory is None and _mem.enabled():
            self.memory = _mem.TaskMemory(log=self.log)
        if self.memory is not None and (not _mem.enabled()):
            self.variant = 0
        elif self.memory is not None:
            self.variant = self.memory.start(obs.get('task_id', ''), self.episode)
        if self.perceiver is not None:
            self.perceiver.variant = self.variant
        if self.fixer is not None:
            self.fixer.start(self, obs.get('task_id', ''), self.episode)
        self.motion.reset()
        self.buf, self.waiting, self.finished = ([], False, False)
        self.gen = self._safe_script(obs)
        self._primed = False

    @property
    def reading_lag(self) -> int:
        return getattr(self, '_configured_reading_lag', 0) if self.robot.real_cam else 0

    def _advance(self, value) -> None:
        try:
            if not self._primed:
                self._primed = True
                item = next(self.gen)
            else:
                item = self.gen.send(value)
        except StopIteration:
            self.finished = True
            return
        if isinstance(item, str) and item == _b:
            self.waiting = True
        elif item:
            self.buf.extend(item)

    def _safe_script(self, obs):
        for restart in range(3):
            try:
                yield from self.script(obs)
                break
            except Exception as exc:
                self.log(f'[agent] script error (restart {restart}): {exc!r}\n{traceback.format_exc()}')
                try:
                    p, _m = self.motion.pose()
                    yield self.motion.hold(4, grip=1.0)
                    yield self.motion.line(p + np.array([0, 0, 0.08]), _m, vmax=0.5, grip=1.0)
                except Exception:
                    pass
                obs = (yield _b)
        while True:
            yield self.motion.hold(_a)

    def wait_obs(self):
        _lk = int(os.environ.get('RCP_REALLOOK', '0') or 0)
        if _lk > 0:
            yield from self.settle(max_steps=16, tol=0.002)
            yield self.motion.hold(_lk)
        obs = (yield _b)
        return obs

    def settle(self, max_steps: int=20, tol: float=0.003):
        for _ in range(max_steps // 2):
            obs = (yield _b)
            q = np.array(obs['proprio']['joint_pos'])
            if np.max(np.abs(q - self.motion.target)) < tol:
                return obs
            yield self.motion.hold(2)
        obs = (yield _b)
        return obs

    def grip_yaw(self, desired: float) -> float:
        _u, _r = self.motion.pose()
        cur = math.atan2(_r[1, 1], _r[0, 1])
        best = desired
        for k in (-2, -1, 0, 1, 2):
            c = desired + k * math.pi
            if abs(wrap(c - cur)) < abs(wrap(best - cur)) or (k == 0 and False):
                best = c
        return cur + wrap(best - cur)

    def _init_world(self, obs):
        if self.fixer is not None:
            self.fixer.pre_survey()
        w = self.perceiver.initial(self, obs)
        if hasattr(w, '__next__'):
            w = (yield from w)
        if self.fixer is not None and w is not None:
            self.fixer.progress(len(w.goals), int((self.obs or {}).get('step', 0)))
        if os.environ.get('RCP_ORACLE') and getattr(self, '_truth_env', None) is not None and (w is not None):
            self._oracle(w, 'survey', log_only=True)
        return w

    def _oracle(self, world, tag, log_only=False):
        import json as _json
        from rc_engine.cell import BASE_Z
        _eb = self._truth_env
        modes = set(os.environ.get('RCP_ORACLE', '').split('+'))
        step = int((self.obs or {}).get('step', 0))
        _5 = _eb.fixture_pose
        _6 = (float(_5.x), float(_5.y), float(_5.yaw))
        _4 = tuple((float(v) for v in world.fixture))
        _8 = {'tag': tag, 'step': step, 'fix_dxy_mm': [round((_4[0] - _6[0]) * 1000.0, 2), round((_4[1] - _6[1]) * 1000.0, 2)], 'fix_dyaw_deg': round(math.degrees((_4[2] - _6[2] + math.pi) % (2 * math.pi) - math.pi), 3), 'seats': {}, 'parts': []}
        _ab, _cb = (G.seats(_4), G.seats(_6))
        for _w, seat in world.goals:
            _bb = seat.split('+')[0]
            if _bb in _ab:
                _8['seats'][_bb] = np.round((_ab[_bb].xy - _cb[_bb].xy) * 1000.0, 2).tolist()
        truth = []
        for name, tp in _eb._parts.items():
            pos, rot = _eb.part_pose(name)
            if pos[2] < -0.1:
                continue
            truth.append((name, tp.part.part_id, np.asarray(pos, float) - np.array([0, 0, BASE_Z]), np.asarray(rot, float)))
        _7 = {n for n, _s in world.goals}
        for n, p in world.parts.items():
            if p.part_id not in G.KIT:
                continue
            _1 = [t for t in truth if G.KIT.get(t[1], {}).get('shape') == p.shape]
            if not _1:
                continue
            t = min(_1, key=lambda t_: np.linalg.norm(t_[2][:2] - p.pos[:2]) + (0.0 if t_[1] == p.part_id else 0.01))
            d = (np.asarray(p.pos, float) - t[2]) * 1000.0
            if np.linalg.norm(d[:2]) > 40:
                continue
            _y = 0 if p.shape == 'bolt' else 2
            _0 = float(np.clip(np.dot(np.asarray(p.rot, float)[:, _y], t[3][:, _y]), -1, 1))
            if p.shape != 'bolt':
                _0 = abs(_0)
            _gb = math.atan2(p.rot[1][0], p.rot[0][0])
            _hb = math.atan2(t[3][1][0], t[3][0][0])
            per = 360.0 if p.shape == 'bolt' else 60.0
            _2 = (math.degrees(_gb - _hb) + per / 2) % per - per / 2
            _fb = float(t[3][2, 0])
            _db = ('standing' if _fb < -0.95 else 'lying' if abs(_fb) < 0.15 else 'leaning') if p.shape == 'bolt' else 'flat' if abs(t[3][2, 2]) > 0.9 else 'edge'
            _8['parts'].append({'n': n, 'pid': p.part_id, 'tpid': t[1], 'goal': n in _7, 'd_mm': np.round(d, 2).tolist(), 'axis_deg': round(math.degrees(math.acos(_0)), 2), 'yaw_deg': round(_2, 2), 'pose': p.extra.get('pose') or ('edge' if p.extra.get('on_edge') else None), 'tpose': _db, 'unseen': bool(p.extra.get('unseen')), 'fix': bool(p.extra.get('on_fixture'))})
            _8['parts'][-1].update(tilt=[round(math.degrees(math.asin(float(np.clip(p.rot[2][_y], -1, 1)))), 2), round(math.degrees(math.asin(float(np.clip(t[3][2][_y], -1, 1)))), 2)])
            same = _8['parts'][-1]['pose'] in (_db, None) or ((_8['parts'][-1]['pose'] == 'edge') == (_db == 'edge') and p.shape != 'bolt')
            if not log_only and t[1] == p.part_id and (not p.extra.get('on_fixture')) and same and ('snap' in modes or 'xyyaw' in modes):
                _3 = math.radians(_2)
                if p.shape == 'bolt' and _db == 'standing' or p.shape == 'washer':
                    _3 = 0.0
                elif p.shape == 'nut' and _db == 'edge':
                    _3 = (math.atan2(p.rot[1][2], p.rot[0][2]) - math.atan2(t[3][1][2], t[3][0][2]) + math.pi / 2) % math.pi - math.pi / 2
                _z, _9 = (math.cos(_3), math.sin(_3))
                _v = np.array([[_z, -_9, 0], [_9, _z, 0], [0, 0, 1.0]])
                if 'snap' in modes:
                    p.pos = np.array([p.pos[0], p.pos[1], t[2][2]])
                    p.rot = _v @ t[3]
                else:
                    p.pos = np.array([t[2][0], t[2][1], p.pos[2]])
                    p.rot = _v.T @ np.asarray(p.rot, float)
            if not log_only and 'part' in modes and (t[1] == p.part_id) and (not p.extra.get('on_fixture')):
                p.pos, p.rot = (t[2].copy(), t[3].copy())
                if p.shape == 'bolt':
                    p.extra['pose'] = _db
                    p.extra.pop('lean_fit', None)
        if not log_only and 'fix' in modes:
            world.fixture = _6
        print('[oracle] ' + _json.dumps(_8), flush=True)

    def _wash_looks(self, world, lost_):
        from . import views
        bolts = [n for n, p in world.parts.items() if p.part_id.startswith('bolt') and (not p.extra.get('on_fixture'))]
        if bolts:
            b = max(bolts, key=lambda n: G.KIT[world.parts[n].part_id]['L'])
            st = (yield from self.perceiver.refine(self, world.parts[b], force='standing'))
            k = G.KIT[st.part_id]
            _ob = k['L'] + k['hh']
            st.pos = np.array([st.pos[0], st.pos[1], TABLE_Z + 0.5 * _ob])
            st = (yield from self.perceiver.refine(self, st, force='standing'))
            st.pos = np.array([st.pos[0], st.pos[1], TABLE_Z + 0.5 * _ob])
            yield from self.settle(max_steps=10, tol=0.002)
            st = (yield from self.perceiver.refine(self, st, force='standing'))
            _mb = self.obs or {}
            try:
                _kb, _jb = self.robot.wrist_cam(np.array(_mb['proprio']['joint_pos'], float))
                _lb = float(os.environ.get('RCP_WASH_K', '0.09'))
                _ib, by = (float(v) * 0.001 for v in os.environ.get('RCP_WASH_B0', '0.17:0.69').split(':'))
                if float(np.abs(_jb - views.DOWN_CAM_R).max()) > 0.05:
                    _ib = by = 0.0
                if st.extra.get('lc') is not None:
                    _ib = by = _lb = 0.0
                xy = np.asarray(st.pos[:2], float)
                _pb = (xy - np.array([_ib, by]) - _lb * np.asarray(_kb[:2], float)) / (1.0 - _lb)
                if np.linalg.norm(_pb - xy) < 0.004:
                    self.log(f'[wash] bolt axis {np.round(xy, 4).tolist()} -> {np.round(_pb, 4).tolist()} (camera off by {np.round((_kb[:2] - xy) * 1000, 1).tolist()} mm)')
                    st.pos = np.array([_pb[0], _pb[1], st.pos[2]])
            except Exception as exc:
                self.log(f'[wash] bolt axis correction skipped: {exc!r}')
            st.rot = np.array([[0, 0, 1.0], [0, 1.0, 0], [-1.0, 0, 0]])
            st.pos = np.array([st.pos[0], st.pos[1], TABLE_Z + 0.5 * _ob])
            st.extra['pose'] = 'standing'
            world.parts[b] = st
        for _nb, seat in list(world.goals):
            if _nb in world.parts:
                st = (yield from self.perceiver._refine(self, world.parts[_nb]))
                world.parts[_nb] = st
                if st.extra.get('lost') and os.environ.get('RCP_F2', '1') == '1':
                    lost_.append((_nb, seat))
        self.log('[wash] est ' + ' '.join((f'{p_.part_id.split('_')[0]} {np.round(p_.pos[:2], 5).tolist()}' for p_ in world.parts.values() if p_.part_id in G.TARGET_PARTS)))
    twin = None

    def _reloc_count(self, seat) -> int:
        return getattr(self, '_reloc', {}).get((getattr(self.perceiver, 'goal_episode', None), seat), 0)

    def _relocate_plan(self, world, pr, step):
        import copy
        from .twin import relocate_expert
        if not world.goals or self.budget_left() < 25.0:
            return None
        _sb, seat = world.goals[0]
        part = world.parts.get(_sb)
        if part is None or part.extra.get('unseen'):
            return None
        key = (getattr(self.perceiver, 'goal_episode', None), seat)
        _qb = getattr(self, '_reloc', {})
        self._reloc = _qb
        if _qb.get(key, 0) >= 2:
            return None
        _qb[key] = _qb.get(key, 0) + 1
        w = copy.copy(world)
        w.goals = [(_sb, seat)]
        import time as _t
        from .twin import generic_expert
        _ub = _t.time()
        cap = max(3.0, min(10.0, self.budget_left() - 20.0))
        first, chosen = (None, None)
        for _tb in range(4):
            if _t.time() - _ub > cap:
                break
            env, names = self.twin.build(w, pr['joint_pos'], pr['gripper'], self.motion.target, step)
            if env is None or _sb not in names:
                return None
            state = {}
            full = self.twin.plan(env, relocate_expert(self.twin.ex, self.twin.el, names[_sb], state, rank=_tb, then=generic_expert(self.twin.ex, self.twin.el, checkpoints=False)))
            self.twin.ex._c_checkpoints = True
            self.log(f'[agent] relocate {_sb} (option {_tb}): {state.get('done')}, then goal success {full['success']}, err {str(full['err'])[:80]}')
            if not state.get('done'):
                if 'already' in str(full['err']) or 'no relocation spot' in str(full['err']):
                    break
                continue
            if first is None:
                first = _tb
                _rb = str(state.get('done'))
            if full['success']:
                chosen = _tb
                break
            if state.get('done') in ('laid down', 'toppled'):
                break
        if first is None or (chosen is None and _rb.startswith('moved')):
            return None
        if chosen is not None and _rb.startswith('moved') and (os.environ.get('RCP_RELOC_FULL', '1') == '1'):
            full['goals'] = [(_sb, seat)]
            self.log(f'[agent] relocate {_sb} and do its goal in one plan ({len(full['actions'])} steps)')
            return full
        env, names = self.twin.build(w, pr['joint_pos'], pr['gripper'], self.motion.target, step)
        if env is None or _sb not in names:
            return None
        state = {}
        plan = self.twin.plan(env, relocate_expert(self.twin.ex, self.twin.el, names[_sb], state, rank=first if chosen is None else chosen))
        self.twin.ex._c_checkpoints = True
        self.log(f'[agent] relocate {_sb}: {state.get('done')}, {len(plan['actions'])} steps, err {plan['err']}')
        if not state.get('done') or plan['err'] or (not plan['actions']):
            return None
        plan['checkpoint'] = state['done']
        return plan

    def _inhand_offset(self, obs, c):
        from .perception import CLASS_OFFSET, backproject_plane, part_instances, project
        try:
            img, _2b, _zb, _xb = self.perceiver.look(obs)
            q = np.array(obs['proprio']['joint_pos'])
            _3b = self.perceiver.seg(c['img'])
            _0b, _yb = self.robot.wrist_cam(c['q'])
            K = self.robot.K_wrist
            uv0 = project(K, _0b, _yb, np.asarray(c['pos'], float)[None])[0]

            def blob(lb):
                _qh = [b for b in part_instances(lb) if b['px'] >= 40]
                if not _qh:
                    return None
                b = min(_qh, key=lambda b_: np.linalg.norm(b_['centroid'] - uv0))
                return b if np.linalg.norm(b['centroid'] - uv0) < 60 else None
            _wb, _vb = (blob(_3b), blob(_2b))
            if _wb is None or _vb is None or (not 0.6 < _vb['px'] / max(1, _wb['px']) < 1.6):
                self.log(f'[agent] in-hand look: no match (twin {_wb is not None}, real {_vb is not None})')
                return None
            z = float(c['pos'][2])
            pt = backproject_plane(K, _0b, _yb, np.asarray(_wb['centroid'], float)[None], z)[0]
            pr = backproject_plane(K, _zb, _xb, np.asarray(_vb['centroid'], float)[None], z)[0]
            _6b = self.robot.tcp(c['q'])
            _5b = self.robot.tcp(q)
            dt = _6b[1].T @ (pt - _6b[0])
            _1b = _5b[1].T @ (pr - _5b[0])
            d = _1b - dt
            d[2] = 0.0 if abs(_6b[1][2, 2]) > 0.9 else d[2]
            _4b = float(np.linalg.norm(d))
            te = getattr(self, '_truth_env', None)
            if te is not None:
                base_z = 0.187
                cands = [n for n in te.part_body if te._parts[n].part.part_id == c['part'].split('_last')[0].split('_2')[0] or c['part'].startswith(te._parts[n].part.part_id.replace('@', '_'))]
                if cands:
                    tp = min((te.part_pose(n)[0] - np.array([0, 0, base_z]) for n in cands), key=lambda v: np.linalg.norm(v - pr))
                    _7b = _5b[1].T @ (tp - _5b[0]) - _6b[1].T @ (np.asarray(c['pos']) - _6b[0])
                    self.log(f'[agent] in-hand TRUE offset {np.round(_7b * 1000, 1).tolist()} mm')
            self.log(f'[agent] in-hand look {c['part']}: offset {np.round(d * 1000, 1).tolist()} mm')
            if 0.0007 < _4b < 0.015:
                return d
        except Exception as exc:
            self.log(f'[agent] in-hand look failed: {exc!r}'[:200])
        return None

    def _shift_rest(self, acts, pred, i, d_tool, phases, step0, part):
        end = len(acts)
        _dc = list(phases or [])
        _ic = False
        for _fc, name in _dc:
            k = _fc - int(step0)
            if k <= i:
                continue
            if name.startswith('release') and name.endswith(part):
                _ic = True
                continue
            if _ic:
                end = k
                break
        _jc = [np.asarray(pred[j][2], float) for j in range(len(pred))]
        _ec = _jc[i - 1].copy()
        _ac = []
        _hc = _ec.copy()
        for j in range(i, end):
            p, _8b = self.robot.tcp(_jc[j])
            _gc, ok = self.robot.ik(p - _8b @ d_tool, _8b, _hc, iters=60)
            if not ok:
                self.log('[agent] in-hand shift: IK failed, plan kept')
                return (acts, pred)
            _ac.append(_gc)
            _hc = _gc
        _bc, _cc = (list(acts), list(pred))
        last = _ec
        for _9b, j in enumerate(range(i, end)):
            _gc = _ac[_9b]
            _bc[j] = (list(_gc - last), acts[j][1])
            dq = _gc - _jc[j]
            _cc[j] = (np.asarray(pred[j][0], float) + dq, pred[j][1], _gc)
            last = _gc
        for _9b, j in enumerate(range(end, min(len(acts), end + 10))):
            w = 1.0 - (_9b + 1) / 10.0
            _gc = _jc[j] + w * (_ac[-1] - _jc[end - 1]) if _ac else _jc[j]
            _bc[j] = (list(_gc - last), acts[j][1])
            _cc[j] = (np.asarray(pred[j][0], float) + (_gc - _jc[j]), pred[j][1], _gc)
            last = _gc
        if end + 10 < len(acts):
            j = end + 10
            _bc[j] = (list(_jc[j] - last), acts[j][1])
        self.log(f'[agent] in-hand shift applied to plan steps {i}-{end}')
        return (_bc, _cc)

    def _twin_place_errs(self, world, pr, step, actions, ordered):
        from .twin import replay, safe_name
        env, names = self.twin.build(world, pr['joint_pos'], pr['gripper'], self.motion.target, step, ordered=ordered)
        if env is None:
            return (None, False)
        ok = replay(env, actions)
        _kc = {}
        for _mc, seat in world.goals:
            _nc = seat.split('+')[0]
            _oc = names.get(_mc)
            if _oc is None or _nc not in env.seats or env.seats[_nc].kind == 'tray':
                continue
            _lc = env.part_pose(_oc)[0][:2]
            _kc[_oc] = np.asarray(_lc, float) - np.asarray(env.seats[_nc].xy, float)
            _pc = getattr(self, '_truth_env', None)
            if os.environ.get('RCP_RETARGET_ORACLE') == '1' and _pc is not None and (_nc in _pc.seats):
                _kc[_oc] = _kc[_oc] + np.asarray(env.seats[_nc].xy, float) - np.asarray(_pc.seats[_nc].xy, float)
        return (_kc, ok)

    def _shift_base(self, acts, pred, a, end, d):
        _xc = [np.asarray(pred[j][2], float) for j in range(len(pred))]
        _tc, _uc = (list(acts), list(pred))
        last = _xc[a - 1].copy() if a > 0 else _xc[0] - np.asarray(acts[0][0], float)
        _wc = last.copy()
        _sc = []
        for j in range(a, end):
            w = min(1.0, (j - a + 1) / 10.0)
            p, _qc = self.robot.tcp(_xc[j])
            _vc, ok = self.robot.ik(p - w * np.array([d[0], d[1], 0.0]), _qc, _wc, iters=60)
            if not ok:
                return None
            _sc.append(_vc)
            _wc = _vc
        for _rc, j in enumerate(range(a, end)):
            _vc = _sc[_rc]
            _tc[j] = (list(_vc - last), acts[j][1])
            _uc[j] = (np.asarray(pred[j][0], float) + (_vc - _xc[j]), pred[j][1], _vc)
            last = _vc
        for _rc, j in enumerate(range(end, min(len(acts), end + 10))):
            w = 1.0 - (_rc + 1) / 10.0
            _vc = _xc[j] + w * (_sc[-1] - _xc[end - 1])
            _tc[j] = (list(_vc - last), acts[j][1])
            _uc[j] = (np.asarray(pred[j][0], float) + (_vc - _xc[j]), pred[j][1], _vc)
            last = _vc
        if end + 10 < len(acts):
            j = end + 10
            _tc[j] = (list(_xc[j] - last), acts[j][1])
        return (_tc, _uc)

    def _retarget(self, plan, world, pr, step0):
        _yc = float(os.environ.get('RCP_RETARGET_MIN', '0.0003'))
        "RCP_RETARGET: the twin's own placement residual (where the replayed plan leaves each seated part vs its\n        seat) is removed by shifting that part's transit + release by minus the residual. Kept only when a\n        re-replay of the shifted plan succeeds and shrinks the largest residual (a bad shift never runs)."
        import time as _t
        if not plan.get('success') or plan.get('checkpoint') or self.budget_left() < 15.0:
            return plan
        _9c = _t.time()
        ordered = bool(getattr(self.perceiver, 'ordered', False))
        acts, pred = (list(plan['actions']), list(plan['pred']))
        errs, ok = self._twin_place_errs(world, pr, step0, acts, ordered)
        if not errs or not ok:
            return plan
        _5c = list(plan.get('phases') or [])
        _7c = int(step0)
        _2c, _3c, shifted = (acts, pred, [])
        for _8c, e in errs.items():
            n = float(np.linalg.norm(e))
            if not _yc < n < 0.003:
                continue
            a = end = None
            for _zc, (_6c, name) in enumerate(_5c):
                if name == f'transit {_8c}':
                    a = _6c - _7c
                if name == f'release {_8c}' and a is not None:
                    end = _5c[_zc + 1][0] - _7c if _zc + 1 < len(_5c) else len(acts)
            if a is None or end is None or (not 0 < a < end <= len(acts)):
                continue
            r = self._shift_base(_2c, _3c, a, end, e)
            if r is None:
                continue
            _2c, _3c = r
            shifted.append((_8c, np.round(e * 1000, 2).tolist()))
        if not shifted:
            return plan
        errs2, _4c = self._twin_place_errs(world, pr, step0, _2c, ordered)
        _0c = max((float(np.linalg.norm(e)) for e in errs.values()))
        _1c = max((float(np.linalg.norm(e)) for e in (errs2 or {}).values()), default=9.9)
        keep = bool(_4c and errs2 and (_1c < 0.8 * _0c))
        self.log(f'[agent] retarget {shifted}: twin residual max {_0c * 1000:.2f} -> {_1c * 1000:.2f} mm, {('kept' if keep else 'dropped')} ({_t.time() - _9c:.1f}s)')
        if not keep:
            return plan
        out = dict(plan)
        out['actions'], out['pred'] = (_2c, _3c)
        return out

    def seatdbg(self, te):
        from .twin import safe_name
        if not getattr(self, '_last_plan', None):
            return
        plan, _dd = self._last_plan
        if not plan.get('final'):
            return
        for _cd, _hd in plan.get('goals') or []:
            _id = _hd.split('+')[0]
            if _id not in te.seats or _id == 'tray':
                continue
            _jd = safe_name(_cd)
            pid = _dd.get(_cd)
            if _jd not in plan['final'] or pid is None:
                continue
            _fd = [te.part_pose(n)[0] - np.array([0, 0, 0.187]) for n in te.part_body if te._parts[n].part.part_id == pid]
            if not _fd:
                continue
            tf = plan['final'][_jd]
            _gd = min(_fd, key=lambda v: np.linalg.norm(v[:2] - tf[:2]))
            if pid.startswith('bolt'):
                _ad = min((n for n in te.part_body if te._parts[n].part.part_id == pid), key=lambda n: np.linalg.norm(te.part_pose(n)[0][:2] - np.array([0, 0, 0.187])[:2] - tf[:2]))
                pts = te.bolt_points(_ad)
                _bd = np.array(te.seats[_id].xy, float)
                tilt = math.degrees(te._tilt(_ad))
                print(f'BOLTDBG {pid} {_id}: tilt {tilt:.2f} deg, tip off {np.linalg.norm(pts['tip'][:2] - _bd) * 1000:.2f} mm, head off {np.linalg.norm(pts['under_head'][:2] - _bd) * 1000:.2f} mm, under_head z {(pts['under_head'][2] - te.seats[_id].top_z) * 1000:.2f} mm above top', flush=True)
            _ed = plan['final']['_seats'][_id]
            _kd = np.array(te.seats[_id].xy, float)
            print(f'SEATDBG {pid} {_id}: seat_err {np.round((_ed - _kd) * 1000, 1).tolist()} twin_place {np.round((tf[:2] - _ed) * 1000, 1).tolist()} real_vs_twin {np.round((_gd[:2] - tf[:2]) * 1000, 1).tolist()} total {np.round((_gd[:2] - _kd) * 1000, 1).tolist()} mm', flush=True)
    FORCE_SOFT = 135.0

    def _twin_plan(self, world, pr, step, tried):
        plan = self._twin_plan_g(world, pr, step, tried)
        if plan is not None and plan.get('success') and (os.environ.get('RCP_PLACEFIX', '0') == '1'):
            plan = self._placefix(plan, world, pr, step)
        return plan

    def _placefix(self, plan, world, pr, step):
        import copy
        import dataclasses
        from .twin import generic_expert, safe_name
        _od = plan.get('final') or {}
        seats = _od.get('_seats') or {}
        offs = {}
        for _pd, _qd in plan.get('goals') or []:
            _rd = _qd.split('+')[0]
            _sd = safe_name(_pd)
            if _rd in seats and _rd != 'tray' and (_sd in _od):
                offs[_rd] = (_sd, np.asarray(_od[_sd][:2], float) - seats[_rd])
        bad = {k: v for k, v in offs.items() if 0.0005 < np.linalg.norm(v[1]) < 0.006}
        if not bad or self.budget_left() < 15.0:
            return plan
        ordered = bool(getattr(self.perceiver, 'ordered', False))
        w = copy.copy(world)
        w.goals = plan['goals']
        env, _ld = self.twin.build(w, pr['joint_pos'], pr['gripper'], self.motion.target, step, ordered=ordered)
        if env is None:
            return plan
        true_xy = {k: np.array(env.seats[k].xy, float) for k in bad}
        for k, (_tn, o) in bad.items():
            env.seats[k] = dataclasses.replace(env.seats[k], xy=tuple((float(v) for v in true_xy[k] - o)))
        alt = self.twin.plan(env, generic_expert(self.twin.ex, self.twin.el, ordered=ordered))
        self.twin.ex._c_checkpoints = True
        if not (alt['success'] or alt.get('checkpoint')) or alt['err']:
            pass
        _nd = alt.get('final') or {}
        before = sum((np.linalg.norm(o) for _tn, o in bad.values()))
        after = 0.0
        for k, (_sd, _md) in bad.items():
            if _sd not in _nd:
                return plan
            after += float(np.linalg.norm(np.asarray(_nd[_sd][:2], float) - true_xy[k]))
        self.log(f'[agent] place fix: seat offsets {before * 1000:.1f} -> {after * 1000:.1f} mm (sum), alt success {alt['success']}, err {alt['err']}')
        if alt['err'] or not alt['actions'] or after >= 0.7 * before or (not alt['success'] and (not alt.get('checkpoint'))):
            return plan
        alt['goals'] = plan['goals']
        alt['final'] = dict(_nd, _seats=dict(_nd.get('_seats', {}), **true_xy))
        return alt

    def _twin_plan_g(self, world, pr, step, tried):
        plan = self._twin_plan_raw(world, pr, step, tried)
        if plan is None or plan.get('force', 0.0) <= self.FORCE_SOFT or (not plan.get('goals')) or (os.environ.get('RCP_GENTLE', '1') != '1') or (self.budget_left() < 15.0):
            return plan
        import copy
        from .twin import generic_expert, gentle
        ordered = bool(getattr(self.perceiver, 'ordered', False))
        w = copy.copy(world)
        w.goals = plan['goals']
        env, _td = self.twin.build(w, pr['joint_pos'], pr['gripper'], self.motion.target, step, ordered=ordered)
        if env is None:
            return plan
        with gentle(self.twin.ex):
            alt = self.twin.plan(env, generic_expert(self.twin.ex, self.twin.el, ordered=ordered))
        self.twin.ex._c_checkpoints = True
        self.log(f'[agent] twin force {plan['force']:.0f} N: gentle plan force {alt.get('force', 0):.0f} N, success {alt['success']}, checkpoint {alt.get('checkpoint')}')
        _ud = alt['success'] and (plan['success'] or plan.get('checkpoint')) or (alt.get('checkpoint') and plan.get('checkpoint'))
        if _ud and alt.get('force', 1000000000.0) < plan['force'] and (not alt['err']):
            alt['goals'] = plan['goals']
            return alt
        return plan

    def _try_side_insert(self, plan, world, pr, step, ordered, expert):
        if plan.get('checkpoint') != 'bolt laid down' or self.robot.real_cam or getattr(self, '_real_off', None) or (self.budget_left() < 30.0) or (os.environ.get('RCP_SIDE_INSERT', '0') != '1'):
            return plan
        from .twin import safe_name
        m16_names = {safe_name(n): n for n, seat in world.goals if n in world.parts and world.parts[n].part_id == 'bolt_m16x50' and seat.startswith('bore')}
        target = next((m16_names[n] for _, phase in plan['phases'] for n in m16_names if phase == f'laydown {n}'), None)
        if target is None:
            return plan
        key = (self.episode, tuple(world.goals))
        if getattr(self, '_last_side_try', None) == key:
            return plan
        self._last_side_try = key
        env, _ = self.twin.build(world, pr['joint_pos'], pr['gripper'], self.motion.target, step, ordered=ordered)
        if env is None:
            return plan

        def side_expert(ctl):
            ctl.try_side_grasp = True
            expert(ctl)
        alt = self.twin.plan(env, side_expert)
        if not alt['success'] or alt['err'] or alt['force'] > 90.0:
            return plan
        phases = [phase for _, phase in alt['phases']]
        if f'side shank {safe_name(target)}' not in phases or any((p.startswith('retry') for p in phases)):
            return plan
        if self._robust(alt, world, pr, step, ordered, side_expert, verify_bolt=target) is None:
            return plan
        self.log(f'[agent] M16 side insert: one grasp, {len(alt['actions'])} steps, peak {alt['force']:.0f} N')
        alt['goals'], alt['ctx'] = (plan['goals'], plan['ctx'])
        return alt

    def _twin_plan_raw(self, world, pr, step, tried):
        import copy
        import time as _t
        from .twin import generic_expert
        ordered = bool(getattr(self.perceiver, 'ordered', False))
        expert = generic_expert(self.twin.ex, self.twin.el, ordered=ordered)
        self.twin.ex._c_nut_nock = os.environ.get('RCP_NUT_NOCK', '0') == '1' and (not self.robot.real_cam)
        self.twin.ex._c_bolt_nock = os.environ.get('RCP_BOLT_NOCK', '0') == '1' and (not self.robot.real_cam)
        goals_all = list(world.goals)
        if ordered:
            options = [goals_all] + ([goals_all[:1]] if len(goals_all) > 1 else [])
            if len(goals_all) > 1 and tuple(goals_all[:1]) in tried | {tuple(goals_all)} and (self._reloc_count(goals_all[0][1]) >= 2):
                options += [[g] for g in goals_all[1:]]
        else:
            options = [goals_all] + ([[g] for g in goals_all] if len(goals_all) > 1 else [])
        fallback, best = (None, None)
        _0d = _t.time()
        cap = max(2.0, min(12.0, self.budget_left() - 10.0))
        for goals in options:
            if _t.time() - _0d > cap:
                self.log('[agent] planning time guard hit')
                break
            w = copy.copy(world)
            w.goals = goals
            env, _wd = self.twin.build(w, pr['joint_pos'], pr['gripper'], self.motion.target, step, ordered=ordered)
            if env is None:
                continue
            _1d = _t.time()
            plan = self.twin.plan(env, expert)
            plan['goals'] = goals
            plan['ctx'] = (w, dict(joint_pos=list(pr['joint_pos']), gripper=float(pr['gripper'])), self.motion.target.copy(), int(step), ordered)
            self.log(f'[agent] twin plan {goals}: {len(plan['actions'])} steps, success {plan['success']}, err {plan['err']}, {_t.time() - _1d:.1f}s, force {plan.get('force', 0):.0f} N')
            if not plan['success'] and (not plan.get('checkpoint')) or os.environ.get('RCP_FORCEDBG') == '1':
                self.log(f'[agent] twin phases {str(plan.get('phases'))[-300:]}')
            if plan.get('checkpoint'):
                self.log(f'[agent] twin checkpoint: {plan['checkpoint']}')
                return self._try_side_insert(plan, w, pr, step, ordered, expert)
            if plan['success']:
                if goals == options[0]:
                    self._robust_base = None
                    rb = self._robust(plan, w, pr, step, ordered, expert)
                    if getattr(self.twin.ex, '_c_nut_nock', False) and os.environ.get('RCP_NUT_NOCK_RB', '0') == '1' and (self._robust_base is not None) and (self._robust_base[0] < self._robust_base[1]) and any((str(ph).startswith('topple') for _s, ph in plan.get('phases') or [])):
                        self.twin.ex._c_nut_nock = False
                        _xd, _vd = self.twin.build(w, pr['joint_pos'], pr['gripper'], self.motion.target, step, ordered=ordered)
                        if _xd is not None:
                            p2 = self.twin.plan(_xd, expert)
                            p2['goals'] = goals
                            p2['ctx'] = plan['ctx']
                            if p2.get('checkpoint'):
                                self.log(f'[agent] nut topple plan not robust ({self._robust_base[0]}/{self._robust_base[1]}): checkpoint after the topple instead')
                                return self._try_side_insert(p2, w, pr, step, ordered, expert)
                    rb.setdefault('goals', goals)
                    return rb
                if ordered:
                    return plan
                if best is None:
                    best = plan
            elif tuple(goals) not in tried and fallback is None and plan['actions']:
                fallback = (tuple(goals), plan)
        if best is None and _t.time() - _0d < cap and (os.environ.get('RCP_HOMEFIRST', '1') == '1'):
            w = copy.copy(world)
            w.goals = options[0]
            env, _wd = self.twin.build(w, pr['joint_pos'], pr['gripper'], self.motion.target, step, ordered=ordered)
            if env is not None:
                el = self.twin.el

                def home_first(ctl, _x=expert, _el=el):
                    import numpy as _np
                    ctl.joint_move(_np.array(_el.HOME_Q, float), grip=1.0)
                    _x(ctl)
                plan = self.twin.plan(env, home_first)
                plan['goals'] = options[0]
                self.log(f'[agent] twin plan from HOME {options[0]}: {len(plan['actions'])} steps, success {plan['success']}, err {plan['err']}')
                if plan.get('checkpoint') or plan['success']:
                    return plan
        if best is not None:
            if best.get('goals') and best['goals'][0] != goals_all[0] and (os.environ.get('RCP_RELOC', '1') == '1') and (self._reloc_count(goals_all[0][1]) < 2):
                _zd = self._relocate_plan(world, pr, step)
                if _zd is not None:
                    return _zd
            return best
        from .twin import perturb_world, replay
        rng = np.random.default_rng(int(step) + 11)
        for _ in range(4):
            if _t.time() - _0d > cap + 3.0 or self.budget_left() < 15.0:
                break
            _2d = perturb_world(world, rng)
            _2d.goals = options[0]
            env, _ = self.twin.build(_2d, pr['joint_pos'], pr['gripper'], self.motion.target, step, ordered=ordered)
            if env is None:
                continue
            alt = self.twin.plan(env, expert)
            if not alt['success']:
                continue
            w = copy.copy(world)
            w.goals = options[0]
            _yd, _ = self.twin.build(w, pr['joint_pos'], pr['gripper'], self.motion.target, step, ordered=ordered)
            if _yd is not None and replay(_yd, alt['actions']):
                alt['goals'] = options[0]
                self.log('[agent] plan from a perturbed twin also holds in the nominal twin')
                return alt
        del fallback
        return None

    def _run_live(self, world, goals, obs):
        import copy
        from .twin import LiveRun, generic_expert
        ordered = bool(getattr(self.perceiver, 'ordered', False))
        w = copy.copy(world)
        w.goals = goals
        _5d = obs['proprio']
        env, _ = self.twin.build(w, _5d['joint_pos'], _5d['gripper'], self.motion.target, obs.get('step', 0), ordered=ordered)
        if env is None:
            return None
        run = LiveRun(self.twin, env, generic_expert(self.twin.ex, self.twin.el, ordered=ordered))
        _3d, _4d = ([], 0)
        try:
            while True:
                kind, *rest = run.next_item()
                if kind == 'act':
                    d, g = rest[0]
                    self.motion.target = self.motion.target + np.clip(np.asarray(d, float), -0.05, 0.05)
                    self.motion.grip = float(g)
                    _3d.append((d, g))
                    if len(_3d) >= 16:
                        yield _3d
                        _3d = []
                elif kind == 'sync':
                    _4d += 1
                    if _3d:
                        yield _3d
                        _3d = []
                    obs = (yield _b)
                    run.give_obs(obs)
                else:
                    _6d = rest[0]
                    if _3d:
                        yield _3d
                    self.log(f'[agent] live run done: twin success {_6d['success']} checkpoint {_6d['checkpoint']} err {_6d['err']} diverged {_6d.get('diverged')} (syncs {_4d})')
                    if _6d.get('checkpoint'):
                        _6d['success'] = True
                    return _6d
        finally:
            run.stop()

    def _robust(self, plan, world, pr, step, ordered, expert, k: int=3, verify_bolt=None):
        import time as _t
        from .twin import perturb_world, replay
        if self.budget_left() < 25.0:
            return None if verify_bolt is not None else plan
        _ae = _t.time()
        rng = np.random.default_rng(int(step) + 7)
        worlds = [perturb_world(world, rng) for _ in range(k)]
        if verify_bolt is not None:
            import copy
            from .robot import rot_y, rot_z
            for degrees in (-3.0, 3.0):
                w = copy.deepcopy(world)
                part = w.parts[verify_bolt]
                _7d = math.atan2(part.rot[1, 0], part.rot[0, 0])
                part.rot = rot_z(_7d) @ rot_y(math.radians(degrees)) @ rot_z(-_7d) @ part.rot
                worlds.append(w)
            for i, w in enumerate(worlds):
                if self.budget_left() < 25.0:
                    return None
                env, _ = self.twin.build(w, pr['joint_pos'], pr['gripper'], self.motion.target, step, ordered=ordered)
                if env is None or not replay(env, plan['actions']) or env.safety_peaks['tcp_force_n'] > 90.0:
                    self.log(f'[agent] side grip rejected on pose check {i + 1}/{len(worlds)}')
                    return None
            return plan

        def score(p):
            n = 0
            for w in worlds:
                env, _ = self.twin.build(w, pr['joint_pos'], pr['gripper'], self.motion.target, step, ordered=ordered)
                if env is not None and replay(env, p['actions']):
                    n += 1
            return n
        base = score(plan)
        self._robust_base = (base, k)
        best, _8d = (plan, base)
        if base < k:
            for w in worlds:
                if _t.time() - _ae > 8.0:
                    break
                env, _ = self.twin.build(w, pr['joint_pos'], pr['gripper'], self.motion.target, step, ordered=ordered)
                if env is None:
                    continue
                alt = self.twin.plan(env, expert)
                if not alt['success'] or alt.get('checkpoint'):
                    continue
                n = score(alt)
                _9d, _ = self.twin.build(world, pr['joint_pos'], pr['gripper'], self.motion.target, step, ordered=ordered)
                if _9d is not None and replay(_9d, alt['actions']) and (n > _8d):
                    best, _8d = (alt, n)
        self.log(f'[agent] robustness: plan holds in {base}/{k} perturbed twins; chosen {_8d}/{k} ({_t.time() - _ae:.1f}s)')
        if os.environ.get('RCP_SPEEDSEARCH', '1') == '1' and _8d == k and best.get('success') and (not best.get('checkpoint')) and (self.budget_left() > 25.0):
            best = self._speed_search(best, world, pr, step, ordered, expert, score, k)
        if os.environ.get('RCP_RETIME', '0') == '1' and _8d == k and best.get('success') and (not best.get('checkpoint')) and (self.budget_left() > 20.0):
            try:
                best = self._retime(best, world, pr, step, ordered, score, k)
            except Exception as exc:
                self.log(f'[agent] retime failed: {exc!r}'[:200])
        return best
    RETIME_LEVELS = [dict(empty=(99.0, 0.0), carry=(1.5, 0.5), contact=(1.0, 1.0), H=8), dict(empty=(99.0, 0.0), carry=(1.25, 1.0), contact=(1.0, 1.0), H=8), dict(empty=(99.0, 0.0), carry=(1.0, 1.0), contact=(1.0, 1.0), H=10)]
    RETIME_EMPTY = ('approach', 'retreat', 'home', 'recentre approach')
    RETIME_CARRY = ('transit',)

    def _retime_actions(self, plan, step0, level):
        acts = plan['actions']
        N = len(acts)
        A = np.array([a_[0] for a_ in acts], float)
        G = np.array([a_[1] for a_ in acts], float)
        start = np.asarray(self.motion.target, float)
        T = start + np.cumsum(A, axis=0)
        cls = np.full(N, 2)
        ph = list(plan.get('phases') or [])
        for _ce, (ps, name) in enumerate(ph):
            a_ = max(0, ps - int(step0))
            _be = max(0, ph[_ce + 1][0] - int(step0) if _ce + 1 < len(ph) else N)
            if str(name).startswith(self.RETIME_EMPTY):
                cls[a_:_be] = 0
            elif str(name).startswith(self.RETIME_CARRY):
                cls[a_:_be] = 1
        par = [level['empty'], level['carry'], level['contact']]
        m = np.array([par[c][0] for c in cls])
        keep = np.array([par[c][1] for c in cls])
        H = level['H']
        dq = np.abs(A).max(axis=1)
        v = np.array([self.robot.flange_speed(T[i], A[i]) for i in range(N)])
        _ee = np.maximum(dq / 0.047, v / 0.5)
        moving = dq > 1e-05
        _de = np.zeros(N, bool)
        for i in np.nonzero(np.abs(np.diff(G, prepend=G[0])) > 0.001)[0]:
            _de[max(0, i - 1):i + H] = True
        d = np.where(moving, np.minimum(1.0, np.maximum(_ee, 1.0 / m)), keep)
        d[_de] = 1.0
        tau = np.concatenate([[0.0], np.cumsum(d)])
        total = float(tau[-1])
        n = max(1, int(math.ceil(total - 1e-09)))
        ticks = np.linspace(0.0, total, n + 1)[1:]
        Tf = np.vstack([start, T])
        newT = np.column_stack([np.interp(ticks, tau, Tf[:, j]) for j in range(6)])
        idx = np.clip(np.searchsorted(tau, ticks - 1e-09, side='left') - 1, 0, N - 1)
        newA = np.diff(np.vstack([start, newT]), axis=0)
        out = [([float(x) for x in newA[i]], float(G[idx[i]])) for i in range(n)]
        _fe = max((self.robot.flange_speed(newT[i], newA[i]) for i in range(n)))
        remap = lambda i: int(step0) + int(min(n, math.floor(tau[min(max(i, 0), N)] / max(total, 1e-09) * n)))
        phases = [(remap(ps - int(step0)), name) for ps, name in ph]
        return (out, phases, float(_fe), float(np.abs(newA).max()))

    def _retime(self, plan, world, pr, step, ordered, score, k):
        import time as _t
        from .twin import replay_rec
        _ne = _t.time()
        _me = len(plan['actions'])
        tol = float(os.environ.get('RCP_RETIME_TOL', '0.0008'))
        for _le, level in enumerate(self.RETIME_LEVELS):
            if _t.time() - _ne > 12.0 or self.budget_left() < 20.0:
                break
            acts, phases, _oe, _ke = self._retime_actions(plan, step, level)
            if len(acts) > _me - max(4, int(0.04 * _me)) or _oe >= 0.53 or _ke > 0.0491:
                continue
            env, _ = self.twin.build(world, pr['joint_pos'], pr['gripper'], self.motion.target, step, ordered=ordered)
            if env is None:
                continue
            r = replay_rec(env, acts)
            if not r['success'] or r['force'] > max(plan.get('force', 0), 135.0):
                continue
            f0, f1 = (plan.get('final') or {}, r['final'])
            _he = max([float(np.linalg.norm(np.asarray(f1[n_]) - np.asarray(f0[n_]))) for n_, _s in plan.get('goals') or [] if n_ in f0 and n_ in f1] or [0.0])
            if _he > tol and (not all((sg in ('tray', 'tray:standing') for _n, sg in plan.get('goals') or []))):
                continue
            alt = dict(plan)
            alt.update(actions=r['actions'], pred=r['pred'], phases=phases, final=dict(r['final'], _seats=f0.get('_seats', {})), force=r['force'], inhand=[], fcap=min(0.55, max(plan.get('fcap', type(self).FLANGE_CAP), _oe + 0.02)))
            if score(alt) < k:
                continue
            from .twin import perturb_world
            _pe = perturb_world(world, np.random.default_rng(int(step) + 11))
            fin = []
            for _ge in (plan['actions'], alt['actions']):
                _je, _ = self.twin.build(_pe, pr['joint_pos'], pr['gripper'], self.motion.target, step, ordered=ordered)
                fin.append(replay_rec(_je, _ge)['final'] if _je is not None else {})
            _ie = max([float(np.linalg.norm(np.asarray(fin[1][n_]) - np.asarray(fin[0][n_]))) for n_, _s in plan.get('goals') or [] if n_ in fin[0] and n_ in fin[1]] or [0.0])
            if _ie > tol and (not all((sg in ('tray', 'tray:standing') for _n, sg in plan.get('goals') or []))):
                continue
            self.log(f'[agent] retime level {_le}: {_me} -> {len(alt['actions'])} steps (peak flange {_oe:.2f} m/s, final shift {1000 * _he:.2f} mm, force {r['force']:.0f} N, holds {k}/{k}, {_t.time() - _ne:.1f}s)')
            return alt
        self.log(f'[agent] retime: no faster plan held ({_t.time() - _ne:.1f}s)')
        return plan
    SPEED_PROFILES = [(0.55, dict(corner_tol=0.06, servo_max_high=6, v_near=0.32, approach_h=0.045, lift_h=0.06)), (0.55, dict(corner_tol=0.05, servo_max_high=8)), (0.52, dict())]
    IDLE_PROFILES = [(0.52, dict(close_steps=5, open_steps=3, servo_max_high=6, servo_max_pre=20, servo_max_ins=15, corner_tol=0.05)), (0.52, dict(close_steps=6, open_steps=3, servo_max_high=8, servo_max_pre=30, servo_max_ins=20))]

    def _speed_search(self, plan, world, pr, step, ordered, expert, score, k):
        import time as _t
        from . import twin as T
        _ue = _t.time()
        P = self.twin.ex.P
        _se = T.FLANGE_CAP
        profiles = list(self.SPEED_PROFILES)
        if os.environ.get('RCP_IDLETRIM', '0') == '1':
            profiles = self.IDLE_PROFILES + profiles
        for cap, knobs in profiles:
            if _t.time() - _ue > 8.0 or self.budget_left() < 25.0:
                break
            old = {k_: getattr(P, k_) for k_ in knobs}
            try:
                T.FLANGE_CAP = cap
                for k_, _we in knobs.items():
                    setattr(P, k_, type(old[k_])(_we))
                env, _ = self.twin.build(world, pr['joint_pos'], pr['gripper'], self.motion.target, step, ordered=ordered)
                if env is None:
                    continue
                alt = self.twin.plan(env, expert)
            finally:
                T.FLANGE_CAP = _se
                for k_, _we in old.items():
                    setattr(P, k_, _we)
            if not alt['success'] or alt.get('checkpoint') or len(alt['actions']) >= len(plan['actions']) - 3:
                continue
            if alt.get('force', 0) > max(plan.get('force', 0), 135.0):
                continue
            _te = np.asarray(self.motion.target, float)
            _xe = 0.0
            for _re, _qe, _ve in alt['pred']:
                _xe = max(_xe, self.robot.flange_speed(_ve, np.asarray(_ve) - _te))
                _te = np.asarray(_ve, float)
            if _xe >= 0.53:
                continue
            n = score(alt)
            if n < k:
                continue
            alt['fcap'] = min(0.55, max(cap, _xe + 0.02))
            alt['goals'] = plan.get('goals')
            self.log(f'[agent] speed search: {len(plan['actions'])} -> {len(alt['actions'])} steps (cap {cap}, peak flange {_xe:.2f} m/s, holds {n}/{k}, {_t.time() - _ue:.1f}s)')
            return alt
        return plan

    def _f3_retype(self, plan, i, g):
        from .twin import safe_name
        w0 = plan['ctx'][0]
        s0 = plan['ctx'][3]
        ph = list(plan.get('phases') or [])
        close = [nm[len('close '):] for ps, nm in ph if nm.startswith('close ') and ps - s0 < i]
        if not close:
            return
        _ze = [n for n in w0.parts if safe_name(n) == close[-1]]
        if not _ze or w0.parts[_ze[0]].part_id not in ('nut_m24', 'nut_m30', 'nut_m36'):
            return
        name = _ze[0]
        _1e = ['nut_m24', 'nut_m30', 'nut_m36']
        cur = w0.parts[name].part_id
        k = _1e.index(cur)
        _ye = plan['pred'][i - 1][1]
        if g > _ye:
            best = 'nut_m36' if g >= 0.47 else _1e[min(2, k + 1)]
        else:
            best = _1e[max(0, k - 1)]
        if best == cur:
            return
        pos = w0.parts[name].pos
        perc = self.perceiver
        reg = getattr(perc, 'registry', {}) or {}
        for rp in reg.values():
            if np.linalg.norm(rp.pos[:2] - pos[:2]) < 0.03:
                rp.part_id = best
        others = [rp for rp in reg.values() if rp.part_id == cur and np.linalg.norm(rp.pos[:2] - pos[:2]) >= 0.03]
        spec = getattr(perc, 'goal_spec', None)
        seat = next((sg for n_, sg in plan.get('goals') or [] if n_ == name), None)
        if spec and (not others):
            for _0e, (_2e, pid) in enumerate(spec):
                if pid == cur and (seat is None or _2e == seat):
                    spec[_0e] = (G.PART_SEAT[best] if _2e in G.SEAT_PART else _2e, best)
                    break
        self.log(f'[agent] {name} is {best}, not {cur} (grip {g:.2f} vs {_ye:.2f}): retyped' + ('' if others else ', its goal follows'))

    def press_seats(self, world):
        spec = getattr(self.perceiver, 'goal_spec', None) or []
        seats = G.seats(world.fixture)
        for _6e, pid in spec:
            if _6e not in seats or _6e == 'tray':
                continue
            st = seats[_6e]
            k = G.KIT[pid]
            if k['shape'] == 'bolt':
                top = st.top_z - G.head_sink(pid, st) + k['hh']
            elif k['shape'] == 'nut':
                top = st.floor_z + k['th']
            else:
                top = st.top_z + k['th']
            reach = GR.depth_for_gap(0.0) + GR.PAD_HALF
            _5e, _3e = self.motion.pose()
            yaw = math.atan2(_3e[1, 1], _3e[0, 1])
            _4e = topdown_R(yaw)
            try:
                yield self.motion.line(np.array([st.xy[0], st.xy[1], top + reach + 0.05]), _4e, vmax=0.8, grip=0.0)
                yield self.motion.line(np.array([st.xy[0], st.xy[1], top + reach + 0.004]), _4e, vmax=0.1, grip=0.0)
                yield self.motion.line(np.array([st.xy[0], st.xy[1], top + reach - 0.001]), _4e, vmax=0.02, grip=0.0)
                yield self.motion.hold(4, grip=0.0)
                yield self.motion.line(np.array([st.xy[0], st.xy[1], top + reach + 0.06]), _4e, vmax=0.4, grip=0.0)
            except IKError:
                continue
        yield self.motion.hold(2, grip=1.0)

    def _trayfix_on(self) -> bool:
        return os.environ.get('RCP_TRAYFIX', '0') == '1' and (not self.robot.real_cam)

    def _trayfix_sweep(self, world):
        spec = getattr(self.perceiver, 'goal_spec', None) or []
        if not any((st_ == 'tray' and str(pid).startswith('bolt') for st_, pid in spec)):
            return False
        ep = getattr(self, '_placed_ep', None)
        done = self.__dict__.setdefault('_trayfix_done', {}).setdefault(ep, [])
        if len(done) >= 2:
            return False
        tray = G.seats(world.fixture)['tray']
        c = np.asarray(tray.xy, float)[:2]
        _if = np.array([math.cos(tray.yaw), math.sin(tray.yaw)])
        _ff = np.array([-_if[1], _if[0]])
        h0, h1 = (float(tray.half[0]), float(tray.half[1]))
        _df = []
        for r in getattr(self.perceiver, 'goalres', None) or []:
            if r.get('kind') != 'extra':
                continue
            d = np.asarray(r['xy'], float)[:2] - c
            u, v = (float(d @ _if), float(d @ _ff))
            if -h0 - 0.04 < u < h0 and abs(v) < h1 + 0.04 and (not any((np.hypot(u - u2, v - v2) < 0.03 for u2, v2 in done))):
                _df.append((int(r.get('px', 0)), u, v))
        if not _df:
            self.log('[trayfix] tray goals look done, episode runs on, side views show nothing to push')
            return False
        _af, u, v = max(_df)
        _9e, _7e = self.motion.pose()
        _ef = math.atan2(_ff[1], _ff[0])
        yaw = _ef + round((math.atan2(_7e[1, 1], _7e[0, 1]) - _ef) / math.pi) * math.pi
        _8e = topdown_R(yaw)
        z = tray.top_z + 0.014 + GR.depth_for_gap(0.0) + GR.PAD_HALF
        if u + h0 <= h1 - abs(v):
            _lf = float(np.clip(v, -h1 + 0.02, h1 - 0.02))
            _bf, _cf = ((-h0 - 0.05, _lf), (-h0 + 0.045, _lf))
        else:
            _jf = 1.0 if v > 0 else -1.0
            _kf = float(np.clip(u, -h0 + 0.02, h0 - 0.04))
            _bf, _cf = ((_kf, _jf * (h1 + 0.05)), (_kf, _jf * (h1 - 0.05)))
        _gf = c + _if * _bf[0] + _ff * _bf[1]
        _hf = c + _if * _cf[0] + _ff * _cf[1]
        self.log(f'[trayfix] push at tray (u {u * 1000:.0f}, v {v * 1000:.0f}) mm: {np.round(_gf, 3).tolist()} -> {np.round(_hf, 3).tolist()}')
        done.append((u, v))
        try:
            yield self.motion.line(np.array([_gf[0], _gf[1], z + 0.09]), _8e, vmax=0.5, grip=0.0)
            yield self.motion.line(np.array([_gf[0], _gf[1], z]), _8e, vmax=0.2, grip=0.0)
            yield self.motion.line(np.array([_hf[0], _hf[1], z]), _8e, vmax=0.08, grip=0.0)
            yield self.motion.hold(3, grip=0.0)
            yield self.motion.line(np.array([_hf[0], _hf[1], z + 0.1]), _8e, vmax=0.4, grip=0.0)
        except IKError:
            self.log('[trayfix] push not reachable')
        yield self.motion.hold(2, grip=1.0)
        return True

    def _grasp_miss(self, plan, s0: int, i: int, world) -> None:
        from .twin import safe_name
        _mf = [(ps, nm) for ps, nm in plan.get('phases') or [] if ps - s0 <= i and nm.startswith('close ')]
        if not _mf:
            return
        sn = _mf[-1][1][len('close '):]
        name = next((n_ for n_ in world.parts if safe_name(n_) == sn), None)
        if name is None:
            return
        p_ = world.parts[name]
        if p_.extra.get('pose') in ('leaning', 'standing'):
            return
        mem = self.perceiver._epmem()
        mem.misses = getattr(mem, 'misses', [])
        k = sum((1 for xy in mem.misses if np.linalg.norm(xy - p_.pos[:2]) < 0.03))
        mem.misses.append(np.asarray(p_.pos[:2], float).copy())
        self.log(f'[mem] grasp on {name} at {np.round(p_.pos[:2], 3).tolist()} closed on nothing (miss {k + 1})')
        if k + 1 >= 2:
            mem.ghost(p_.part_id, p_.pos, 0)
            self.log(f'[mem] {name} place is a ghost for the rest of the episode')

    def twin_script(self, obs):
        world = (yield from self._init_world(obs))
        self.world = world
        _wg = set()
        _jg = False
        fails: dict = {}
        _xf = self.fixer
        for _qf in range(14 if _xf is None or _xf.dry else 40):
            if self.budget_left() < 5.0:
                self.log(f'[agent] /act compute budget used ({self.act_time:.0f} s): holding')
                return
            if _xf is not None and _qf > 0 and _xf.check(int((self.obs or {}).get('step', 0))) and (not _xf.dry):
                fails.clear()
                _wg.clear()
                _jg = False
                for k_ in [k_ for k_ in self.__dict__.get('_divsig', {}) if k_[0] == getattr(self, '_placed_ep', None)]:
                    del self._divsig[k_]
                world = (yield from self._init_world((yield _b)))
                self.world = world
            if world.goals and fails:
                world.goals = sorted(world.goals, key=lambda g: fails.get(g[1], 0) >= 2)
                keep = [g for g in world.goals if fails.get(g[1], 0) < 3]
                if keep:
                    world.goals = keep
            ep = obs.get('episode_id') if isinstance(obs, dict) else None
            if getattr(self, '_placed_ep', None) != ep:
                self._placed_ep, self._placed = (ep, set())
            if os.environ.get('RCP_F1', '1') == '1':
                _uf = [g for g in world.goals if g[0].endswith('@last') and g[1] != 'on' and ((g[1], _d(g[0])) in self._placed)]
            else:
                _uf = [g for g in world.goals if g[0].endswith('@last') and g[1] in self._placed and (g[1] != 'on')]
            for n_, _og in _uf:
                world.goals.remove((n_, _og))
                world.parts.pop(n_, None)
                self.log(f'[agent] {n_} unseen but {_og} was filled by a completed plan: goal done')
            if self._trayfix_on() and (not world.goals or getattr(self, '_trayfix_cov', None) == self._placed_ep) and (_qf > 0):
                self._trayfix_cov = None
                if (yield from self._trayfix_sweep(world)):
                    world = (yield from self._init_world((yield _b)))
                    self.world = world
                    continue
            if not world.goals:
                if _xf is not None:
                    _xf.idle()
                if _jg:
                    self.log('[agent] no goals left: re-check after a pause')
                    for k_ in list(fails):
                        fails[k_] = max(0, fails[k_] - 1)
                    yield self.motion.hold(16 * (10 if _xf is None or _xf.dry else 2), grip=1.0)
                    world = (yield from self._init_world((yield _b)))
                    self.world = world
                    continue
                self.log('[agent] seats look full but the episode runs on: look again')
                _jg = True
                world = (yield from self._init_world((yield _b)))
                self.world = world
                continue
            _cg = []
            _yg = os.environ.get('RCP_WASHFIX', '0') == '1' and bool(world.goals) and all((seat == 'on' for _n, seat in world.goals)) and (not self.robot.real_cam) and hasattr(self.perceiver, '_refine')
            if _yg:
                yield from self._wash_looks(world, _cg)
            for _1f, (_ig, seat) in enumerate([] if _yg else list(world.goals)):
                if _ig in world.parts and hasattr(self.perceiver, 'refine'):
                    _9f = getattr(self, '_lay_div', {}).get((getattr(self, '_placed_ep', None), seat), 0)
                    _7f = {'height': float(os.environ['RCP_REFINE_H'])} if os.environ.get('RCP_REFINE_H') else {}
                    _bg = os.environ.get('RCP_LEANFIT', '1') == '1' and _9f >= 1 and (world.parts[_ig].extra.get('pose') == 'leaning')
                    _wf = 'lean_fit' if _bg else 'lying' if _9f >= 2 else None
                    _zg = world.parts[_ig]
                    if _wf is None and os.environ.get('RCP_MV2', '0') == '1' and (_zg.extra.get('side_pose') == 'lying') and (_zg.extra.get('pose') == 'standing') and (not getattr(self, '_posealt', {}).get((getattr(self, '_placed_ep', None), seat))):
                        _wf = 'lying'
                        self.log(f'[mv2] {_ig}: side views say lying, wrist said standing: close look as lying')
                    if _wf is None and _zg.extra.get('lc_ok') and (os.environ.get('RCP_LEARNCORR', '0') == '1') and (os.environ.get('RCP_LC_SKIP', '1') == '1') and (not self.robot.real_cam) and (not getattr(self, '_posealt', {}).get((getattr(self, '_placed_ep', None), seat))) and (_9f == 0) and (fails.get(seat, 0) == 0) and (not _zg.part_id.startswith('bolt') or seat == 'tray' or os.environ.get('RCP_LC_SKIPBOLT', '0') == '1'):
                        self.log(f'[lc] {_ig}: confident from the survey view, no close look')
                        continue
                    st = (yield from self.perceiver.refine(self, _zg, force=_wf, **_7f))
                    nb = os.environ.get('RCP_NUTBIAS', '')
                    if nb and st.part_id.startswith('nut') and (not st.extra.get('on_edge')):
                        _sf, by = (float(v) for v in nb.split(':'))
                        st.pos = np.asarray(st.pos, float) - np.array([_sf, by, 0.0]) * 0.001
                    if getattr(self, '_posealt', {}).get((getattr(self, '_placed_ep', None), seat)) and st.part_id.startswith('bolt'):
                        alt = 'lying' if st.extra.get('pose') == 'standing' else 'standing'
                        if os.environ.get('RCP_LEANFIT', '1') == '1' and st.extra.get('pose') == 'leaning':
                            alt = 'lean_fit'
                        st = (yield from self.perceiver.refine(self, st, force=alt))
                        self.log(f'[agent] {_ig} re-measured as {alt}')
                    world.parts[_ig] = st
                    if st.extra.get('lost') and os.environ.get('RCP_F2', '1') == '1':
                        _cg.append((_ig, seat))
                    _3f = getattr(self.perceiver, 'goal_view_filled', set())
                    if _xf is not None and st.extra.get('retyped_from') and (seat in G.SEAT_PART) and (seat in _3f) and (G.PART_SEAT.get(st.part_id) not in _3f):
                        if _xf.has('gvtrust'):
                            st.part_id = G.SEAT_PART[seat]
                            st.extra.pop('retyped_from', None)
                            self.log(f'[fix] {_ig}: goal view seat {seat} kept over the re-measured size')
                        else:
                            _xf.gv_conflict()
                    if st.extra.get('retyped_from') and seat in G.SEAT_PART:
                        world.goals[_1f] = (_ig, G.PART_SEAT[st.part_id])
                        self.log(f'[agent] goal re-targeted: {_ig} is {st.part_id} -> {G.PART_SEAT[st.part_id]}')
            for g_ in _cg:
                _8f = self.__dict__.setdefault('_lost_n', {})
                _5f = (self._placed_ep, g_)
                if g_ in world.goals and (len(world.goals) > 1 or _8f.get(_5f, 0) < 2):
                    if len(world.goals) == 1:
                        _8f[_5f] = _8f.get(_5f, 0) + 1
                    world.goals.remove(g_)
                    self.log(f'[agent] {g_[0]} not found near its last place: goal set aside this round')
            if _cg and (not world.goals):
                if _xf is not None:
                    _xf.idle()
                yield self.motion.hold(16 * 4, grip=1.0)
                world = (yield from self._init_world((yield _b)))
                self.world = world
                continue
            if not _yg and any((seat == 'on' for _n, seat in world.goals)):
                bolts = [n for n, p in world.parts.items() if p.part_id.startswith('bolt') and (not p.extra.get('on_fixture'))]
                if bolts:
                    b = max(bolts, key=lambda n: G.KIT[world.parts[n].part_id]['L'])
                    st = (yield from self.perceiver.refine(self, world.parts[b], force='standing'))
                    st = (yield from self.perceiver.refine(self, st, force='standing'))
                    k = G.KIT[st.part_id]
                    _vg = k['L'] + k['hh']
                    st.rot = np.array([[0, 0, 1.0], [0, 1.0, 0], [-1.0, 0, 0]])
                    st.pos = np.array([st.pos[0], st.pos[1], TABLE_Z + 0.5 * _vg])
                    st.extra['pose'] = 'standing'
                    world.parts[b] = st
            if os.environ.get('RCP_ORACLE') and getattr(self, '_truth_env', None) is not None:
                self._oracle(world, 'final')
            obs = (yield _b)
            _rg = obs.get('step', 0)
            if os.environ.get('RCP_FORCEDBG') == '1':
                self.log('[agent] yaws ' + str([(n_, np.round(p_.pos[:2], 4).tolist(), round(math.degrees(math.atan2(p_.rot[1][0], p_.rot[0][0])), 1)) for n_, p_ in world.parts.items()]))
            from . import c2plan
            c2plan.OBSTACLES = [np.asarray(p_.pos[:2], float) for n_, p_ in world.parts.items() if p_.part_id not in G.TARGET_PARTS]
            plan = self._twin_plan(world, obs['proprio'], _rg, _wg)
            if plan is None and os.environ.get('RCP_RELOC', '1') == '1':
                plan = self._relocate_plan(world, obs['proprio'], obs.get('step', 0))
            if plan is None:
                if _xf is not None:
                    _xf.plan_fail()
                self.log('[agent] no twin plan succeeds: escalate (skip that goal for now) and look again')
                for _n, sg in world.goals[:1]:
                    fails[sg] = fails.get(sg, 0) + 3
                _wg.clear()
                world = (yield from self._init_world((yield _b)))
                self.world = world
                continue
            if not self.reading_lag and os.environ.get('RCP_LIVE', '0') == '1' and plan.get('goals') is not None:
                _mg = (yield from self._run_live(world, plan['goals'], obs))
                if _mg is None or _mg.get('diverged') or (not _mg.get('success')):
                    for _n, sg in plan['goals'][:1]:
                        fails[sg] = fails.get(sg, 0) + 1
                p, _nf = self.motion.pose()
                yield self.motion.hold(4, grip=1.0)
                try:
                    yield self.motion.line(p + np.array([0, 0, 0.1]), _nf, vmax=0.6, grip=1.0)
                except IKError:
                    pass
                world = (yield from self._init_world((yield _b)))
                self.world = world
                continue
            if os.environ.get('RCP_RETARGET', '0') == '1' and self.twin is not None:
                try:
                    plan = self._retarget(plan, world, obs['proprio'], _rg)
                except Exception as exc:
                    self.log(f'[agent] retarget failed: {exc!r}'[:200])
            acts, pred = (plan['actions'], plan['pred'])
            self.FLANGE_CAP = plan.get('fcap', type(self).FLANGE_CAP)
            self._last_plan = (plan, {n_: p_.part_id for n_, p_ in world.parts.items()})
            guard = np.zeros(len(acts), bool)
            if os.environ.get('RCP_GUARD', '1') == '1':
                _hg = list(plan.get('phases') or [])
                _ng = int(_rg)
                for k_, (_kg, name) in enumerate(_hg):
                    _gg = _hg[k_ + 1][0] if k_ + 1 < len(_hg) else _ng + len(acts)
                    _pf, _rf = (_kg - _ng, _gg - _ng)
                    if name.startswith(('descend', 'seat', 'release', 'insert', 'place', 'laydown', 'topple')):
                        guard[max(0, _pf):max(0, _rf)] = True
                    elif name.startswith('transit'):
                        guard[max(0, _rf - 20):max(0, _rf)] = True
            checks = set()
            for k in range(1, len(acts)):
                if acts[k][1] < 0.05 and acts[k - 1][1] >= 0.05:
                    checks.add(min(len(acts), k + 8))
            ih = {c['i']: c for c in plan.get('inhand') or [] if 0 < c['i'] < len(acts)}
            if ih:
                acts, pred = (list(acts), list(pred))
            i = 0
            diverged = False
            _pg = False
            while i < len(acts):
                if i in ih:
                    _tf = ih.pop(i)
                    obs = (yield _b)
                    _yf = os.environ.get('RCP_INHAND_FIXED', '')
                    if _yf:
                        kind, _zf, _0f = _yf.split(':')
                        fix = np.array([float(_zf), float(_0f), 0.0]) * 0.001 if _tf['part'].startswith(kind) else None
                    else:
                        fix = self._inhand_offset(obs, _tf)
                        if os.environ.get('RCP_INHAND_MEASURE') == '1':
                            fix = None
                    if fix is not None:
                        acts, pred = self._shift_rest(acts, pred, i, fix, plan.get('phases'), _rg, _tf['part'])
                n = min(16, len(acts) - i)
                if guard[i:i + n].any():
                    n = min(n, 4)
                _dg = [c for c in ih if i < c < i + n]
                if _dg:
                    n = min(_dg) - i
                _eg = [c for c in checks if i < c <= i + n]
                if _eg:
                    n = min(_eg) - i
                chunk = acts[i:i + n]
                for d, g in chunk:
                    self.motion._act(self.motion.target + np.asarray(d), g)
                self.motion.target = pred[i + n - 1][2].copy()
                yield chunk
                i += n
                _rgwas = obs
                _rgany = False
                obs = (yield _b)
                q = np.array(obs['proprio']['joint_pos'])
                g = obs['proprio']['gripper']
                if os.environ.get('RCP_REALGRIP', '0') == '1':
                    _rgw, _rgc, _rgn = (_rgwas['proprio']['gripper'], chunk[-1][1], 0)
                    while i in checks and _rgn < 28 and (abs(g - _rgw) > 0.005):
                        _rgw, _rgn = (g, _rgn + 2)
                        yield self.motion.hold(2, grip=_rgc)
                        obs = (yield _b)
                        q = np.array(obs['proprio']['joint_pos'])
                        g = obs['proprio']['gripper']
                    _rgraw, _rgtw = (g, pred[i - 1][1])
                    _rgfirm = i in checks and abs(g - _rgw) <= 0.005 and (g - _rgc > 0.03)
                    g = GR.either_scale(g, _rgc, _rgtw)
                    if _rgc < 0.05 and _rgraw - _rgc <= 0.03 and (_rgtw < 0.12):
                        _rgany = True
                    if i == n:
                        self._g_plan0 = _rgwas['proprio']['gripper']
                    if i not in checks:
                        _rgcm = [getattr(self, '_g_plan0', _rgwas['proprio']['gripper'])] + [a_[1] for a_ in acts[:i]]
                        _rgj = next((k_ for k_ in range(i, max(0, i - 40), -1) if abs(_rgcm[k_] - _rgcm[k_ - 1]) > 0.02), None)
                        if _rgj is not None and i - _rgj + 1 < abs(_rgcm[_rgj] - _rgcm[_rgj - 1]) / 0.04 + 4:
                            g = _rgtw
                            _rgany = True
                    if _rgfirm and plan.get('goals') and all((sg == 'tray' for _n, sg in plan['goals'])):
                        g = _rgtw
                        _rgany = True
                        self.log(f'[agent] tray goal: any firm grasp will do (gripper reads {_rgraw:.3f}, twin {_rgtw:.3f})')
                    if i in checks:
                        self.log(f'[agent] grasp check at plan step {i}: gripper reads {_rgraw:.3f}, taken as {g:.3f} (twin {_rgtw:.3f}), waited {_rgn} steps')
                _lg, _2f, _of = pred[i - 1]
                _tg = 0.06 if i in checks else 0.1
                _ug = 0.025 if guard[i - 1] else 0.08
                _lagm = abs(g - _2f) > _tg or np.max(np.abs(q - _lg)) > _ug
                if _lagm and self.reading_lag:
                    from .lag_reading import matching_age
                    _lage = pred[max(0, i - 1 - self.reading_lag):i - 1]
                    _lagm = matching_age(_lage, q, g, _ug, float('inf') if _rgany else _tg) is None
                if _lagm:
                    self.log(f'[agent] diverged at plan step {i}: grip {g:.2f} vs {_2f:.2f}, dq {np.max(np.abs(q - _lg)):.3f}')
                    diverged = True
                    if _xf is not None:
                        _xf.divergence(next((sg for _n, sg in (plan.get('goals') or [])[:1]), None), air=bool(i in checks and g < _2f - 0.08))
                    if hasattr(self.perceiver, '_rcache'):
                        self.perceiver._rcache = None
                    if os.environ.get('RCP_F3', '1') == '1' and i in checks and (g >= 0.12) and (abs(g - _2f) > _tg) and plan.get('ctx'):
                        try:
                            self._f3_retype(plan, i, g)
                        except Exception as exc:
                            self.log(f'[agent] grip size check failed: {exc!r}')
                    if os.environ.get('RCP_EPMEM', '0') == '1' and i in checks and (g < _2f - 0.08) and hasattr(self.perceiver, '_epmem'):
                        self._grasp_miss(plan, int(_rg), i, world)
                    _qg = (tuple(plan.get('goals') or ()), i, plan.get('checkpoint'))
                    _vf = self.__dict__.setdefault('_divsig', {})
                    _vf[self._placed_ep, _qg] = _vf.get((self._placed_ep, _qg), 0) + 1
                    for _n, sg in (plan.get('goals') or [])[:1]:
                        fails[sg] = fails.get(sg, 0) + 1
                        if _vf[self._placed_ep, _qg] >= 2:
                            fails[sg] += 3
                            _fg = self.__dict__.setdefault('_posealt', {})
                            _fg[self._placed_ep, sg] = not _fg.get((self._placed_ep, sg), False)
                            self.log(f'[agent] same divergence twice ({sg} at step {i}): skip that goal this round and measure the bolt with the other pose (standing <-> lying)')
                        lean_miss = os.environ.get('RCP_LEANSIZE', '0') == '1' and g < 0.12 and (_2f > g + 0.08) and any((_d(n2).startswith('bolt') and world.parts.get(n2) is not None and (world.parts[n2].extra.get('pose') == 'leaning') for n2, _s2 in plan.get('goals') or ()))
                        if os.environ.get('RCP_DBGLEAN'):
                            self.log(f'[dbg] lean_miss {lean_miss} goals {plan.get('goals')} poses {[(n2, world.parts[n2].extra.get('pose') if n2 in world.parts else None) for n2, _ in plan.get('goals') or ()]}')
                        if plan.get('checkpoint') == 'bolt laid down' or lean_miss:
                            _ag = self.__dict__.setdefault('_lay_div', {})
                            _6f = {sg}
                            if os.environ.get('RCP_LEANFIT', '1') == '1':
                                _6f |= {sg2 for n2, sg2 in plan.get('goals') or () if _d(n2).startswith('bolt')}
                            for _4f in _6f:
                                _ag[self._placed_ep, _4f] = _ag.get((self._placed_ep, _4f), 0) + 1
                    break
            if _xf is not None and (not diverged) and (plan.get('success') or plan.get('checkpoint')):
                _xf.placed(int(obs.get('step', 0)))
            if os.environ.get('RCP_F1', '1') == '1':
                if not diverged and plan.get('success') and plan.get('goals') and (os.environ.get('RCP_PLACEDG', '1') == '1') and ({tuple(g_) for g_ in plan['goals']} >= {tuple(g_) for g_ in world.goals}):
                    self.log('[agent] plan covered all goals but the episode continues: no goal counted as placed')
                    _pg = os.environ.get('RCP_SETTLE_WAIT', '0') == '1' and (not self.robot.real_cam)
                    self._trayfix_cov = self._placed_ep
                    if _xf is not None:
                        _xf.idle()
                elif not diverged and plan.get('success') and plan.get('goals'):
                    self._placed.update(((sg, _d(n_)) for n_, sg in plan['goals']))
                elif diverged and plan.get('goals'):
                    for n_, sg in _c(plan, int(_rg), i):
                        self._placed.add((sg, _d(n_)))
                        self.log(f'[agent] {n_} -> {sg} finished before the divergence: counted as placed')
            elif not diverged and plan.get('success') and plan.get('goals'):
                self._placed.update((sg for _n, sg in plan['goals']))
            self.FLANGE_CAP = type(self).FLANGE_CAP
            if not diverged and (not plan.get('checkpoint')):
                self.log('[agent] plan finished but episode continues: re-survey')
            if diverged and os.environ.get('RCP_RESYNC', '1') == '1':
                yield self.motion.joint_move(np.array(obs['proprio']['joint_pos']), grip=None)
            p, _nf = self.motion.pose()
            yield self.motion.hold(4, grip=1.0)
            try:
                yield self.motion.line(p + np.array([0, 0, 0.1]), _nf, vmax=0.3 if diverged else 0.6, grip=1.0)
            except IKError:
                pass
            if _pg:
                self.log('[agent] settle wait before the re-survey')
                yield self.motion.hold(int(os.environ.get('RCP_SETTLE_N', '16')), grip=1.0)
            obs = (yield _b)
            if os.environ.get('RCP_MV2', '0') == '1' and (not diverged) and plan.get('checkpoint') and plan.get('goals'):
                for n_, sg in _c(plan, int(_rg), len(acts)):
                    self._placed.add((sg, _d(n_)))
            if os.environ.get('RCP_MV2', '0') == '1' and (not diverged) and plan.get('checkpoint') and (self.perceiver is not None):
                _xg = self._mv2_update(world, plan, int(_rg), obs)
                if _xg is not None:
                    world = self.world = _xg
                    continue
            world = (yield from self._init_world(obs))
            self.world = world

    def _mv2_update(self, world, plan, step0: int, obs):
        import copy
        from .twin import safe_name
        _4g = self.perceiver
        _8g = getattr(_4g, 'side', None)
        _2g = plan.get('final_ck') or {}
        if _8g is None or _8g.ep != obs.get('episode_id') or (not _2g) or (not world.goals):
            return None
        done = _c(plan, step0, len(plan['actions']))
        done_n = {n for n, _s in done}
        moved, ignore = ({}, [])
        for n, _0g in plan.get('goals') or []:
            if n not in world.parts:
                continue
            f = _2g.get(safe_name(n))
            if f is None:
                return None
            old = np.asarray(world.parts[n].pos, float)
            if n in done_n or np.linalg.norm(f[0][:2] - old[:2]) > 0.004 or (not np.allclose(f[1], world.parts[n].rot, atol=0.2)):
                moved[n] = f
                ignore += [old[:2], np.asarray(f[0][:2])]
        if not moved:
            return None
        try:
            _1g = _8g.changes(obs, world.fixture, ignore, robot=self.robot)
        except Exception as exc:
            self.log(f'[mv2] side change check failed: {exc!r}')
            return None
        if _1g is None:
            self.log('[mv2] side views cannot judge the scene: wrist re-survey')
            return None
        if _1g:
            self.log(f'[mv2] side views see unexpected changes {_1g}: wrist re-survey')
            return None
        w = copy.copy(world)
        w.parts = {n: copy.deepcopy(p) for n, p in world.parts.items()}
        w.goals = list(world.goals)
        for n, _7g in done:
            if (n, _7g) in w.goals:
                w.goals.remove((n, _7g))
            w.parts.pop(n, None)
            self._placed.add((_7g, _d(n)))
        for n, (pos, rot) in moved.items():
            if n in done_n or n not in w.parts:
                continue
            p = w.parts[n]
            old = p.pos.copy()
            p.pos, p.rot = (np.asarray(pos, float).copy(), np.asarray(rot, float).copy())
            for k in ('on_edge', 'lean_fit'):
                p.extra.pop(k, None)
            if p.part_id.startswith('bolt'):
                p.extra['pose'] = 'lying' if abs(p.rot[2, 0]) < 0.5 else p.extra.get('pose')
            cache = getattr(_4g, '_rcache', None)
            if cache is not None:
                cache[1][:] = [e for e in cache[1] if np.linalg.norm(e[0][:2] - old[:2]) > 0.03]
            for _3g, _9g in list(getattr(_4g, 'goal_last', {}).items()):
                if np.linalg.norm(np.asarray(_9g)[:2] - old[:2]) < 0.01:
                    _4g.goal_last[_3g] = p.pos.copy()
            for _5g, _6g in getattr(_4g, 'registry', {}).items():
                if np.linalg.norm(_6g.pos[:2] - old[:2]) < 0.01:
                    _6g.pos = p.pos.copy()
        _8g.accept()
        self.log(f"[mv2] side views: scene as planned after '{plan.get('checkpoint')}': no wrist re-survey; placed {sorted(done_n)}, moved {[(n, np.round(m[0], 3).tolist()) for n, m in moved.items() if n not in done_n]}")
        return w

    def script(self, obs):
        if self.twin is not None:
            yield from self.twin_script(obs)
            return
        world = self.perceiver.initial(self, obs)
        if hasattr(world, '__next__'):
            world = (yield from world)
        self.world = world
        self.log(f'[agent] goals {world.goals}')
        for _ah, _bh in world.goals:
            part = world.parts[_ah]
            if hasattr(self.perceiver, 'refine'):
                part = (yield from self.perceiver.refine(self, part))
                world.parts[_ah] = part
            if _bh not in G.seats(world.fixture):
                self.log(f'[agent] goal seat {_bh} not supported yet')
                continue
            seat = G.seats(world.fixture)[_bh]
            ok = (yield from self.pick(part))
            if not ok:
                continue
            yield from self.place(part, seat)
        yield from self.retreat()

    def retreat(self):
        p, _ch = self.motion.pose()
        yield self.motion.line(p + np.array([0, 0, 0.08]), _ch, vmax=0.6, grip=1.0)

    def pick(self, part: G.PartState):
        k = G.KIT[part.part_id]
        if part.shape == 'bolt':
            axis = part.rot[:, 0]
            if axis[2] < -0.95:
                return (yield from self.pick_standing_bolt(part))
            if axis[2] < -0.3:
                return (yield from self.pick_leaning_bolt(part))
            s = 0.15 * (k['L'] + k['hh'])
            p = part.pos + axis * s
            width = k['d']
            _eh = np.array([axis[0], axis[1]])
            _eh /= np.linalg.norm(_eh) + 1e-09
            yaw = math.atan2(-_eh[0], _eh[1])
            _fh = TABLE_Z
        elif part.shape == 'nut':
            yaw = math.atan2(part.rot[1, 0], part.rot[0, 0])
            width = k['af']
            p = part.pos.copy()
            _fh = TABLE_Z
        else:
            yaw = 0.0
            width = k['od']
            p = part.pos.copy()
            _fh = TABLE_Z
        yaw = self.grip_yaw(yaw)
        _dh = topdown_R(yaw)
        _gh = min(1.0, GR.opening_for_gap(width + 0.035))
        site_z = _fh + GR.pad_bottom(width) + 0.003
        above = np.array([p[0], p[1], site_z + 0.12])
        try:
            yield self.motion.line(above, _dh, vmax=0.8, grip=_gh)
            yield self.motion.line(np.array([p[0], p[1], site_z]), _dh, vmax=0.3, grip=_gh)
        except IKError as exc:
            self.log(f'[agent] pick IK: {exc}')
            return False
        yield from self.settle()
        yield self.motion.hold(max(8, int(os.environ.get('RCP_REALCLOSE', '0') or 0)), grip=0.0)
        obs = (yield _b)
        g = obs['proprio']['gripper']
        if os.environ.get('RCP_REALGRIP', '0') == '1':
            g = GR.either_scale(g, 0.0, GR.opening_for_gap(width))
        self.log(f'[agent] grasp {part.name}: gripper {g:.3f} (expect gap {width * 1000:.0f} mm)')
        yield self.motion.line(np.array([p[0], p[1], site_z + 0.15]), _dh, vmax=0.5, grip=0.0)
        self.held = dict(part=part, width=width, grasp_p=p, site_z=site_z, yaw=yaw)
        return True

    def pick_standing_bolt(self, part):
        k = G.KIT[part.part_id]
        _jh = k['L'] + k['hh']
        top = part.pos[2] + 0.5 * _jh
        width = k['d']
        yaw = self.grip_yaw(math.pi / 2)
        _hh = topdown_R(yaw)
        site_z = top - 0.025 + GR.depth_for_gap(width)
        p = part.pos
        _ih = GR.opening_for_gap(width + 0.04)
        yield self.motion.line(np.array([p[0], p[1], site_z + 0.1]), _hh, vmax=0.8, grip=_ih)
        yield self.motion.line(np.array([p[0], p[1], site_z]), _hh, vmax=0.3, grip=_ih)
        yield from self.settle()
        yield self.motion.hold(max(8, int(os.environ.get('RCP_REALCLOSE', '0') or 0)), grip=0.0)
        yield self.motion.line(np.array([p[0], p[1], site_z + 0.15]), _hh, vmax=0.5, grip=0.0)
        self.held = dict(part=part, width=width, grasp_p=p, site_z=site_z, yaw=yaw, standing=True)
        return True

    def pick_leaning_bolt(self, part):
        k = G.KIT[part.part_id]
        _nh = k['L'] + k['hh']
        a = part.rot[:, 0]
        down = min(0.045, 0.4 * _nh)
        g = part.pos + a * (-0.5 * _nh + down)
        width = k['d']
        _lh = np.array([a[0], a[1]])
        _lh /= np.linalg.norm(_lh) + 1e-09
        yaw = self.grip_yaw(math.atan2(-_lh[0], _lh[1]))
        _kh = topdown_R(yaw)
        site_z = g[2] + GR.depth_for_gap(width)
        _mh = GR.opening_for_gap(width + 0.04)
        yield self.motion.line(np.array([g[0], g[1], site_z + 0.1]), _kh, vmax=0.8, grip=_mh)
        yield self.motion.line(np.array([g[0], g[1], site_z]), _kh, vmax=0.3, grip=_mh)
        yield from self.settle()
        yield self.motion.hold(max(8, int(os.environ.get('RCP_REALCLOSE', '0') or 0)), grip=0.0)
        yield self.motion.line(np.array([g[0], g[1], site_z + 0.15]), _kh, vmax=0.5, grip=0.0)
        self.held = dict(part=part, width=width, grasp_p=g, site_z=site_z, yaw=yaw, standing=True)
        return True

    def place(self, part: G.PartState, seat: G.Seat):
        if seat.kind == 'tray':
            yield from self.place_tray(part, seat)
        else:
            self.log(f'[agent] place in {seat.kind} needs the twin: skipped (never seat blind)')
            yield self.motion.hold(2, grip=1.0)

    def place_tray(self, part, seat):
        h = self.held
        if part.shape == 'bolt' and (not h.get('standing')):
            yaw = self.grip_yaw(seat.yaw)
        else:
            yaw = h['yaw']
        _oh = topdown_R(yaw)
        c = seat.xy
        _ph = seat.top_z + 0.03 + (h['site_z'] - TABLE_Z)
        yield self.motion.line(np.array([c[0], c[1], _ph + 0.05]), _oh, vmax=0.8, grip=0.0)
        yield self.motion.line(np.array([c[0], c[1], _ph]), _oh, vmax=0.4, grip=0.0)
        yield from self.settle()
        yield self.motion.hold(max(6, int(os.environ.get('RCP_REALOPEN', '0') or 0)), grip=1.0)
        yield self.motion.line(np.array([c[0], c[1], _ph + 0.1]), _oh, vmax=0.6, grip=1.0)
