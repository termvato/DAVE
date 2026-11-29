"""Port of Meridian's fix for the delay-tolerance x gripper-patch interaction (issue 50, 05:19) to the scrambled tree."""
import ast
import pathlib
import sys

p = pathlib.Path(sys.argv[1]) / "rcpolicy/agent.py"
s = p.read_text()


def sub(old, new, count=1):
    global s
    assert s.count(old) == count, (old, s.count(old))
    s = s.replace(old, new)


sub("                _rgwas = obs\n", "                _rgwas = obs\n                _rgany = False\n")
sub("                    g = GR.either_scale(g, _rgc, _rgtw)\n",
    "                    g = GR.either_scale(g, _rgc, _rgtw)\n"
    "                    if _rgc < 0.05 and _rgraw - _rgc <= 0.03 and (_rgtw < 0.12):\n"
    "                        _rgany = True\n")
sub("                        if _rgj is not None and i - _rgj + 1 < abs(_rgcm[_rgj] - _rgcm[_rgj - 1]) / 0.04 + 4:\n"
    "                            g = _rgtw\n",
    "                        if _rgj is not None and i - _rgj + 1 < abs(_rgcm[_rgj] - _rgcm[_rgj - 1]) / 0.04 + 4:\n"
    "                            g = _rgtw\n"
    "                            _rgany = True\n")
sub("                    if _rgfirm and plan.get('goals') and all((sg == 'tray' for _n, sg in plan['goals'])):\n"
    "                        g = _rgtw\n",
    "                    if _rgfirm and plan.get('goals') and all((sg == 'tray' for _n, sg in plan['goals'])):\n"
    "                        g = _rgtw\n"
    "                        _rgany = True\n")
sub("                    _lagm = matching_age(_lage, q, g, _ug, _tg) is None\n",
    "                    _lagm = matching_age(_lage, q, g, _ug, float('inf') if _rgany else _tg) is None\n")
sub("        self._configured_reading_lag = {'1': 1, '2': 2}.get(_lagset, 0)\n",
    "        self._configured_reading_lag = {'1': 1, '2': 2, '3': 3}.get(_lagset, 0)\n")
ast.parse(s)
p.write_text(s)
print(sys.argv[1], "+ lag x gripper interaction fix; RCP_LAGTOL accepts 3")
