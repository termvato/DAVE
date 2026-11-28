from __future__ import annotations
import json
import os
from pathlib import Path
STEP_CAP = 1200
EARLY_MARGIN = 10
ACT_BUDGET_GUARD = 85.0
N_VARIANTS = 2

def enabled() -> bool:
    return os.environ.get('RCP_MEMORY', '0') == '1'

class TaskMemory:

    def __init__(self, log=print, path: str | None=None) -> None:
        self.log = log
        root = Path(os.environ.get('RC_SCRATCH', '/scratch'))
        self.path = Path(path) if path else root / 'rc_memory.json'
        self.tasks: dict[str, list[dict]] = {}
        self.cur: dict | None = None
        try:
            if self.path.is_file():
                d = json.loads(self.path.read_text())
                self.tasks = d.get('tasks', {})
                self.cur = d.get('cur')
        except Exception:
            self.tasks, self.cur = ({}, None)

    def _save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps({'tasks': self.tasks, 'cur': self.cur}))
        except Exception:
            pass

    def start(self, task_id: str, episode_id: str) -> int:
        if self.cur is not None and self.cur.get('episode_id') == episode_id:
            return int(self.cur['variant'])
        self._close()
        hist = self.tasks.get(str(task_id), [])
        v = self.choose(hist)
        self.cur = {'task_id': str(task_id), 'episode_id': episode_id, 'variant': v, 'last_step': 0, 'last_n': 0, 'act_s': 0.0, 'believed_done': False}
        self.log(f'[mem] task {task_id} rep {len(hist) + 1}: variant {v} (history {[(h['variant'], h['early']) for h in hist]})')
        self._save()
        return v

    def _close(self) -> None:
        c = self.cur
        if not c:
            return
        end = c['last_step'] + c['last_n']
        early = end < STEP_CAP - EARLY_MARGIN and c['act_s'] < ACT_BUDGET_GUARD
        self.tasks.setdefault(c['task_id'], []).append({'variant': c['variant'], 'early': bool(early), 'end': int(end), 'believed_done': c['believed_done']})
        self.log(f'[mem] task {c['task_id']} episode closed at step {end}: {('early (success)' if early else 'ran to cap')}')
        self.cur = None

    def note_act(self, step: int, n: int, dt: float) -> None:
        if self.cur is None:
            return
        if step >= self.cur['last_step']:
            self.cur['last_step'], self.cur['last_n'] = (int(step), int(n))
        self.cur['act_s'] += float(dt)
        if step % 200 == 0:
            self._save()

    def note(self, **kw) -> None:
        if self.cur is not None:
            self.cur.update(kw)

    @staticmethod
    def choose(hist: list[dict]) -> int:
        if not hist:
            return 0
        last = hist[-1]
        if last['early']:
            return int(last['variant'])
        score = {v: 0 for v in range(N_VARIANTS)}
        for h in hist:
            score[h['variant']] += 1 if h['early'] else -1
        order = [(last['variant'] + k) % N_VARIANTS for k in range(1, N_VARIANTS + 1)]
        for v in order:
            if score[v] >= 0 and v != last['variant']:
                return v
        return max(order, key=lambda v: (score[v], -order.index(v)))
