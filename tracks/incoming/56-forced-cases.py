"""Test-only copies for the forced cases of incoming 56 (not part of the diff): tree + default switch + a wrong label
set after the goals of the episode are resolved (so the goal view cannot undo it). Usage: mkforce.py <src tree> <dst tree> <RCP_REALGRIP value> <nut36|m24>"""
import shutil, sys
from pathlib import Path
src, dst, rg, force = sys.argv[1:5]
shutil.rmtree(dst, ignore_errors=True); shutil.copytree(src, dst)
a = Path(dst) / "rcpolicy" / "agent.py"; s = a.read_text()
old = "from . import gripper as GR\n"; assert s.count(old) == 1
a.write_text(s.replace(old, old + f"os.environ.setdefault('RCP_REALGRIP', '{rg}')\nos.environ.setdefault('RCP_TEST_FORCE', '{force}')\n"))
p = Path(dst) / "rcpolicy" / "perception.py"; s = p.read_text()
old = "            self.goal_episode = obs.get('episode_id')\n        elif self._clear_all(mentions):\n"; assert s.count(old) == 1
p.write_text(s.replace(old, """            self.goal_episode = obs.get('episode_id')
            _tf = os.environ.get('RCP_TEST_FORCE', '')
            if _tf == 'nut36':
                for _n, _p in parts.items():
                    if _p.part_id == 'nut_m30':
                        _p.part_id = 'nut_m36'
                        self.registry[_n].part_id = 'nut_m36'
                goals = [(n, 'hex_m36' if seat == 'hex_m30' else seat) for n, seat in goals]
                self.goal_spec = [('hex_m36', 'nut_m36') if s_ == 'hex_m30' else (s_, pid_) for s_, pid_ in self.goal_spec]
            if _tf == 'm24':
                _b = {p_.part_id: n for n, p_ in parts.items()}
                n24, n16 = (_b['bolt_m24x70'], _b['bolt_m16x50'])
                for _d in (parts, self.registry):
                    _d[n24].pos, _d[n16].pos = (_d[n16].pos, _d[n24].pos)
                    _d[n24].rot, _d[n16].rot = (_d[n16].rot, _d[n24].rot)
            if _tf:
                self.log(f'[test] forced after goal resolution ({_tf}): goals {goals} spec {self.goal_spec}')
        elif self._clear_all(mentions):
"""))
