"""Real-arm tray release height on the scrambled tree: RCP_TRAYDROP metres are added to the height from which a part is
released into the tray (lying bolts, nuts, washers; not the standing-bolt placement). Second argument: the value to
put in the real-arm switch list."""
import ast
import pathlib
import sys

B = pathlib.Path(sys.argv[1]) / "rcpolicy"
p = B / "bexpert/experts.py"
s = p.read_text()
a = "def _rh(key: str, base: int) -> int:\n"
assert s.count(a) == 1
s = s.replace(a, "def _rf(key: str) -> float:\n"
                 "    try:\n"
                 "        return max(0.0, float(os.environ.get(key, '0') or 0))\n"
                 "    except ValueError:\n"
                 "        return 0.0\n\n" + a)
b = "        drop = 0.008\n    _cc = _gc\n"
assert s.count(b) == 1
s = s.replace(b, "        drop = 0.008\n    drop += _rf('RCP_TRAYDROP')\n    _cc = _gc\n")
ast.parse(s)
p.write_text(s)
p = B / "agent.py"
s = p.read_text()
c = "+RCP_REALLOOK=3'\n"
assert s.count(c) == 1
s = s.replace(c, "+RCP_REALLOOK=3+RCP_TRAYDROP=%s'\n" % sys.argv[2])
ast.parse(s)
p.write_text(s)
print(sys.argv[1], "+ real-arm tray release", sys.argv[2], "m higher")
