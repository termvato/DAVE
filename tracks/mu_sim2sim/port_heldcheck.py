"""mu: add the real-arm held-part check (RCP_HELDCHECK) to a published (scrambled) package tree.

  python port_heldcheck.py TREE

What it does (real arm only: RCP_HELDCHECK=1 is added at the head of REAL_FLAGS_DEFAULT; build default stays 0):
  twin.py   the twin saves its predicted wrist picture of the held part at the start of each carry ('transit X', as
            RCP_INHAND does) and, under RCP_HELDCHECK, also at the start of each insertion ('insert X').
  agent.py  the existing in-hand look (_inhand_offset) also returns a verdict: 'gone' (the twin sees the part, the
            picture does not) or 'slipped' (offset 15 mm or more). Under RCP_HELDCHECK a 'gone' / 'slipped' verdict is
            handled as a divergence (re-survey and replan), at most once per part per episode. The offset correction
            itself stays under RCP_INHAND (off), so nothing else changes.
Every anchor is found by pattern and must occur exactly once; nothing is written unless all are found.
"""
import pathlib
import re
import sys

B = pathlib.Path(sys.argv[1]) / "rcpolicy"
tw, ag = (B / "twin.py").read_text(), (B / "agent.py").read_text()


def sub1(s, pat, repl, what):
    new, k = re.subn(pat, repl, s, count=0, flags=re.M)
    assert k == 1, f"{what}: anchor found {k} times"
    return new


tw = sub1(tw, r"^(\s+)if os\.environ\.get\('RCP_INHAND', '0'\) == '1':\n(\s+orig_phase = )",
          r"\1if os.environ.get('RCP_INHAND', '0') == '1' or os.environ.get('RCP_HELDCHECK', '0') == '1':\n\2", "twin capture")
tw = sub1(tw, r"if name\.startswith\('transit '\) and len\(actions\) > 0:",
          "if (name.startswith('transit ') or (name.startswith('insert ') and os.environ.get('RCP_HELDCHECK', '0') == '1')) and len(actions) > 0:",
          "twin insert capture")
ag = sub1(ag, r"^(\s+)from \.perception import CLASS_OFFSET, backproject_plane, part_instances, project\n(\s+)try:",
          r"\1from .perception import CLASS_OFFSET, backproject_plane, part_instances, project\n\1self._held_verdict = None\n\2try:", "verdict init")
ag = sub1(ag, r"^(\s+)(self\.log\(f'\[agent\] in-hand look: no match \(twin \{(\w+) is not None\}, real \{\w+ is not None\}\)'\))\n\s+return None",
          r"\1\2\n\1if \3 is not None:\n\1    self._held_verdict = 'gone'\n\1return None", "verdict gone")
ag = sub1(ag, r"^(\s+)if 0\.0007 < (\w+) < 0\.015:\n",
          r"\1self._held_verdict = 'slipped' if \2 >= 0.015 else 'ok'\n\1if 0.0007 < \2 < 0.015:\n", "verdict slipped")
m = re.search(r"^(\s+)fix = self\._inhand_offset\(obs, (\w+)\)\n\s+if os\.environ\.get\('RCP_INHAND_MEASURE'\) == '1':\n\s+fix = None\n(\s+)if fix is not None:\n", ag, re.M)
assert m, "loop anchor"
ind, c, ind2 = m.group(1), m.group(2), m.group(3)
block = (f"{ind}fix = self._inhand_offset(obs, {c})\n"
         f"{ind}if os.environ.get('RCP_INHAND_MEASURE') == '1' or os.environ.get('RCP_INHAND', '0') != '1':\n{ind}    fix = None\n"
         f"{ind2}_hv = getattr(self, '_held_verdict', None)\n"
         f"{ind2}if os.environ.get('RCP_HELDCHECK', '0') == '1' and _hv in ('gone', 'slipped'):\n"
         f"{ind2}    _hk = (getattr(self, '_placed_ep', None), {c}['part'])\n"
         f"{ind2}    _hn = self.__dict__.setdefault('_held_trips', {{}})\n"
         f"{ind2}    if _hn.get(_hk, 0) < 1:\n"
         f"{ind2}        _hn[_hk] = _hn.get(_hk, 0) + 1\n"
         f"{ind2}        self.log(f\"[agent] held-part check at plan step {{i}}: {{{c}['part']}} {{_hv}}, re-survey\")\n"
         f"{ind2}        diverged = True\n"
         f"{ind2}        break\n"
         f"{ind2}    self.log(f\"[agent] held-part check at plan step {{i}}: {{{c}['part']}} {{_hv}} again, ignored\")\n"
         f"{ind2}if fix is not None:\n")
ag = ag[:m.start()] + block + ag[m.end():]
ag = sub1(ag, r"REAL_FLAGS_DEFAULT = '", "REAL_FLAGS_DEFAULT = 'RCP_HELDCHECK=1+", "real-arm list")
compile(tw, "twin.py", "exec"); compile(ag, "agent.py", "exec")
(B / "twin.py").write_text(tw); (B / "agent.py").write_text(ag)
print(f"{B.parent.name}: held-part check applied (RCP_HELDCHECK=1 in the real-arm list only)")
