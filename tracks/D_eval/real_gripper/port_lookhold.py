"""Prototype of the look hold on the scrambled tree: hold RCP_REALLOOK steps before every observation that the
perception code uses as a picture (wait_obs). Optional second argument: force the value in the build defaults."""
import ast
import pathlib
import sys

B = pathlib.Path(sys.argv[1]) / "rcpolicy"
p = B / "agent.py"
s = p.read_text()
old = "    def wait_obs(self):\n        obs = (yield _b)\n        return obs\n"
assert s.count(old) == 1
s = s.replace(old, "    def wait_obs(self):\n"
                   "        _lk = int(os.environ.get('RCP_REALLOOK', '0') or 0)\n"
                   "        if _lk > 0:\n"
                   "            yield self.motion.hold(_lk)\n"
                   "        obs = (yield _b)\n"
                   "        return obs\n")
ast.parse(s)
p.write_text(s)
if len(sys.argv) > 2:
    p = B / "policy.py"
    t = p.read_text()
    a = "'RCP_SETTLE_WAIT': '1'"
    assert t.count(a) == 1
    t = t.replace(a, "'RCP_SETTLE_WAIT': '1', 'RCP_REALLOOK': '%s'" % sys.argv[2])
    ast.parse(t)
    p.write_text(t)
print(sys.argv[1], "+ look hold", *(sys.argv[2:] and ["forced to", sys.argv[2]]))
