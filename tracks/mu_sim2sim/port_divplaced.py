"""mu: real-arm only, do not count goals as placed after a divergence (RCP_DIVPLACED=0); the re-survey's seat check
decides instead, as it already does when a plan ends without a divergence.

  python port_divplaced.py TREE

Build default stays RCP_DIVPLACED=1 (today's behaviour); RCP_DIVPLACED=0 is added at the head of REAL_FLAGS_DEFAULT.
"""
import pathlib
import re
import sys

p = pathlib.Path(sys.argv[1]) / "rcpolicy" / "agent.py"
s = p.read_text()
pat = r"^(\s+)elif diverged and plan\.get\('goals'\):\n(\s+)for (\w+), (\w+) in _c\("
m = list(re.finditer(pat, s, re.M))
assert len(m) == 1, f"divergence anchor found {len(m)} times"
ind = m[0].group(1)
s = s[:m[0].start()] + (f"{ind}elif diverged and plan.get('goals') and os.environ.get('RCP_DIVPLACED', '1') != '1':\n"
                        f"{ind}    self.log('[agent] diverged: no goal counted as placed, the re-survey checks the seats')\n") + s[m[0].start():]
k = s.count("REAL_FLAGS_DEFAULT = '")
assert k == 1, f"real-arm list found {k} times"
s = s.replace("REAL_FLAGS_DEFAULT = '", "REAL_FLAGS_DEFAULT = 'RCP_DIVPLACED=0+")
compile(s, "agent.py", "exec")
p.write_text(s)
print(f"{p.parents[1].name}: RCP_DIVPLACED=0 in the real-arm list only")
