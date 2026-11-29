from __future__ import annotations
import json
import os
from pathlib import Path
_f = 1200
_b = 10
_e = {'look': {'RCP_RCACHE': '0', 'RCP_S2SKIP': '0'}, 'verify': {'RCP_VERIFY': '1'}, 'side': {'RCP_SIDECAM': '1', 'RCP_EPMEM': '1'}, 'r2c': {'RCP_R2C': '1', 'RCP_R2C_MODE': 'refine', 'RCP_RETARGET': '1'}, 'segflip': {}, 'safe': {'RCP_SPEEDSEARCH': '0', 'RCP_IDLETRIM': '0'}, 'push': {'RCP_VERIFY': '1', 'RCP_PUSH': '1'}, 'reparse': {}, 'goalalt': {}, 'noplaus': {'RCP_PLAUSIBLE': '0'}, 'gvtrust': {}}
_c = ['look', 'verify', 'side', 'r2c', 'segflip', 'safe', 'push', 'reparse', 'noplaus', 'goalalt']
_d = {'div': ['look', 'side', 'r2c', 'verify', 'safe', 'push', 'segflip'], 'air': ['look', 'side', 'r2c', 'verify', 'segflip', 'push'], 'planfail': ['look', 'reparse', 'push', 'safe', 'r2c', 'side'], 'conflict': ['reparse', 'look', 'goalalt'], 'missing': ['look', 'side', 'noplaus', 'reparse'], 'idle': ['look', 'side', 'reparse', 'noplaus', 'segflip', 'goalalt'], 'noprog': ['look', 'verify', 'side', 'r2c', 'segflip', 'safe', 'reparse', 'goalalt']}
_a = 'look,side,gvtrust,reparse'

def enabled() -> bool:
    return os.environ.get('RCP_FIXER', '0') == '1'

def _g(name, d):
    try:
        return int(os.environ.get(name, d))
    except ValueError:
        return int(d)

class Fixer:

    def __init__(self, log=print) -> None:
        self.log = log
        self.dry = os.environ.get('RCP_FIXER_DRY', '0') == '1'
        self.noprog = _g('RCP_FIXER_NOPROG', 0)
        self.cool = _g('RCP_FIXER_COOL', 120)
        self.allowed = [r for r in os.environ.get('RCP_FIXER_RUNGS', _a).split(',') if r in _e]
        self.changed: dict = {}
        self.tasks: dict[str, list[dict]] = {}
        self.cur: dict | None = None
        self.path = Path(os.environ.get('RC_SCRATCH', '/scratch')) / 'rc_fixer.json'
        try:
            if self.path.is_file():
                self.tasks = json.loads(self.path.read_text()).get('tasks', {})
        except Exception:
            self.tasks = {}

    def start(self, agent, task_id: str, episode_id) -> None:
        if self.cur is not None and self.cur['ep'] == episode_id:
            return
        self._close()
        self._restore_env()
        self.cur = {'task': str(task_id), 'ep': episode_id, 'rungs': [], 'stalls': [], 'last_step': 0, 'last_n': 0, 'goals0': None, 'best': None, 'prog_step': 0, 'esc_step': -10 ** 6, 'div': {}, 'air': 0, 'planfail': 0, 'idle': 0, 'conflict': False, 'gv': False, 'jumped': False}
        self.agent = agent
        _j = self.preferred(str(task_id))
        hist = self.tasks.get(str(task_id), [])
        self.log(f'[fix] task {task_id} rep {len(hist) + 1}: history {[(h['rungs'], h['finished']) for h in hist]}, rungs that finished a rep {_j}')
        if _j and os.environ.get('RCP_FIXER_PRE', '0') == '1' and (not self.dry):
            for r in _j:
                self._apply(r)
            self.cur['jumped'] = True

    def _restore_env(self) -> None:
        for k, v in self.changed.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self.changed = {}

    def _close(self) -> None:
        c = self.cur
        if not c:
            return
        end = c['last_step'] + c['last_n']
        _k = end < _f - _b
        _l = {'rungs': list(c['rungs']), 'finished': bool(_k), 'end': int(end), 'stalls': list(c['stalls'])}
        self.tasks.setdefault(c['task'], []).append(_l)
        self.log(f'[fix] task {c['task']} rep closed at step {end}: {('finished' if _k else 'ran to cap')}, rungs {c['rungs']}, stalls {c['stalls']}')
        self.cur = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps({'tasks': self.tasks}))
        except Exception:
            pass

    def note_act(self, step: int, n: int) -> None:
        if self.cur is not None and step >= self.cur['last_step']:
            self.cur['last_step'], self.cur['last_n'] = (int(step), int(n))

    def preferred(self, task: str) -> list:
        score: dict = {}
        for h in self.tasks.get(task, []):
            if not h['rungs']:
                continue
            for r in h['rungs']:
                score[r] = score.get(r, 0) + (1 if h['finished'] else -1)
        best = [r for r in self.allowed if score.get(r, 0) > 0]
        return best

    def progress(self, n_goals: int, step: int) -> None:
        c = self.cur
        if c is None:
            return
        _o = getattr(self.agent, 'perceiver', None)
        spec = getattr(_o, 'goal_spec', None) or []
        _m = id(spec) != c.get('spec_id')
        c['spec_id'] = id(spec)
        _n = _i([(p, s) for s, p in spec], getattr(_o, 'last_mentions', None), first=_m)
        if _n:
            self.log(f'[fix] goal invariants violated: {_n}')
        if 'seat_twice' in _n:
            c['conflict'] = True
        if 'type_seat' in _n:
            c['hint'] = 'conflict'
        elif 'missing_kind' in _n and (not c.get('hint')):
            c['hint'] = 'missing'
        if c['goals0'] is None:
            c['goals0'], c['best'], c['prog_step'] = (n_goals, n_goals, step)
        elif n_goals < c['best']:
            c['best'], c['prog_step'] = (n_goals, step)

    def placed(self, step: int) -> None:
        if self.cur is not None:
            self.cur['prog_step'] = step

    def divergence(self, seat, air: bool) -> None:
        c = self.cur
        if c is None:
            return
        c['div'][seat] = c['div'].get(seat, 0) + 1
        if air:
            c['air'] += 1

    def gv_conflict(self) -> None:
        if self.cur is not None:
            self.cur['gv'] = True

    def plan_fail(self) -> None:
        if self.cur is not None:
            self.cur['planfail'] += 1

    def idle(self) -> None:
        if self.cur is not None:
            self.cur['idle'] += 1

    def check(self, step: int) -> str | None:
        c = self.cur
        if c is None:
            return None
        kind = None
        if c['conflict']:
            kind = 'conflict'
        elif c['idle'] >= 2:
            kind = 'idle'
        elif c['gv'] and 'gvtrust' not in c['rungs'] and (c['air'] >= 3):
            kind = 'air'
        elif c['gv'] and 'gvtrust' not in c['rungs'] and c['div'] and (max(c['div'].values()) >= 3):
            kind = 'div'
        elif c['planfail'] >= 2:
            kind = 'planfail'
        elif self.noprog > 0 and step - c['prog_step'] >= self.noprog and (step - c['esc_step'] >= self.noprog):
            kind = 'noprog'
        if kind is None:
            return None
        if kind == 'noprog' and step - c['esc_step'] < self.cool:
            return None
        c['stalls'].append((kind, int(step)))
        c['div'], c['air'], c['planfail'], c['idle'], c['conflict'] = ({}, 0, 0, 0, False)
        c['esc_step'] = step
        c['prog_step'] = max(c['prog_step'], step)
        if self.dry:
            self.log(f"[fix] stall '{kind}' at step {step} (dry run: no rung)")
            return kind
        _t = []
        if c['gv'] and 'gvtrust' not in c['rungs'] and ('gvtrust' in self.allowed):
            _t = ['gvtrust', 'reparse']
        if not _t and (not c['jumped']):
            c['jumped'] = True
            _t = [r for r in self.preferred(c['task']) if r not in c['rungs']]
        if not _t:
            pk = c.get('hint') or kind
            _q = next((r for r in _d[pk] + _d[kind] + _c if r not in c['rungs'] and r in self.allowed), None)
            _t = [_q] if _q else []
        if not _t:
            self.log(f"[fix] stall '{kind}' at step {step}: ladder used up")
            return kind
        for r in _t:
            self._apply(r)
        _r = getattr(self.agent, 'perceiver', None)
        if _r is not None and getattr(_r, 'goal_spec', None) == []:
            _r.goal_spec = None
        self.log(f"[fix] stall '{kind}' at step {step}: rungs now {c['rungs']}")
        return kind

    def _apply(self, r: str) -> None:
        c = self.cur
        a = self.agent
        _u = getattr(a, 'perceiver', None)
        if r in c['rungs'] or r not in self.allowed:
            return
        if set(_e[r]) & getattr(self.agent, '_real_off', set()):
            return
        c['rungs'].append(r)
        for k, v in _e[r].items():
            self.changed.setdefault(k, os.environ.get(k))
            os.environ[k] = v
        if _u is None:
            return
        if hasattr(_u, '_rcache'):
            _u._rcache = None
        if r == 'look':
            _u._want_survey2 = True
        elif r == 'segflip':
            seg = getattr(_u, 'seg', None)
            if seg is not None and hasattr(seg, 'robust') and (getattr(seg, 'mode', '') == 'auto'):
                seg.active = 'robust' if seg.active == 'plain' else 'plain'
                self.log(f'[fix] segmenter flipped to {seg.active}')
        elif r in ('reparse', 'goalalt', 'gvtrust'):
            _u.goal_spec = None
            if r == 'goalalt':
                _u.variant = 1

    def has(self, r: str) -> bool:
        return self.cur is not None and r in self.cur['rungs']

    def pre_survey(self) -> None:
        if self.has('look'):
            _v = getattr(self.agent, 'perceiver', None)
            if _v is not None:
                _v._want_survey2 = True

def _h(pid: str) -> str:
    return 'bolt' if pid.startswith('bolt') else 'nut' if pid.startswith('nut') else 'washer' if pid.startswith('washer') else 'other'

def _i(goals, mentions=None, first: bool=False) -> list:
    from . import geometry as G
    out = []
    seats = [s.split('+')[0] for _p, s in goals if s not in ('tray', 'on') and (not s.endswith('+washer'))]
    seats += [s.split('+')[0] + '+w' for _p, s in goals if s.endswith('+washer')]
    if len(seats) != len(set(seats)):
        out.append('seat_twice')
    for pid, s in goals:
        if s in ('tray',):
            continue
        sh = _h(pid)
        base = s.split('+')[0]
        if s == 'on':
            ok = sh == 'washer'
        elif s.endswith('+washer'):
            ok = sh == 'bolt'
        elif base.startswith('bore'):
            ok = sh == 'washer' or (sh == 'bolt' and G.SEAT_PART.get(base) in (None, pid))
        elif base.startswith('hex'):
            ok = sh == 'nut' and G.SEAT_PART.get(base) in (None, pid)
        else:
            ok = True
        if not ok:
            out.append('type_seat')
            break
    if first and mentions:
        kinds = {_h(p) for p, _s in goals}
        for m in mentions:
            if m.get('kind') in ('bolt', 'nut', 'washer') and m['kind'] not in kinds and (not m.get('exclude')):
                out.append('missing_kind')
                break
    return out
