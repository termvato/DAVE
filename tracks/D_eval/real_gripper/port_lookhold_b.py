"""Look hold, variant B, on the scrambled tree: before every observation that perception uses as a picture, first wait
until the joint readings have reached the target (settle), then hold RCP_REALLOOK steps so the pictures catch up."""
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
                   "            yield from self.settle(max_steps=16, tol=0.002)\n"
                   "            yield self.motion.hold(_lk)\n"
                   "        obs = (yield _b)\n"
                   "        return obs\n")
a = "+RCP_REALCLOSE=12+RCP_REALOPEN=8'\n"
assert s.count(a) == 1
s = s.replace(a, "+RCP_REALCLOSE=12+RCP_REALOPEN=8+RCP_REALLOOK=%s'\n" % sys.argv[2])
ast.parse(s)
p.write_text(s)
print(sys.argv[1], "+ look hold B (settle, then hold %s) in the real-arm list" % sys.argv[2])
