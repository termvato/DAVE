"""Sanity tests for alphaeq.compare: it must accept consistent renames and reject inconsistent ones."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from alphaeq import compare
A = '''
import os
K = 3
def f(a, b):
    x = a + K
    y = [x * t for t in range(b)]
    def g(z):
        nonlocal x
        x += z
        return x
    return g(y[0]) + len(os.sep)
class C:
    v = 1
    def m(self):
        w = self.v
        return w
'''
cases = {
 "identity": (A, True),
 "local rename": (A.replace("w", "q9"), True),
 "module private rename": (A.replace("K", "_k"), True),
 "merge two locals": (A.replace("y", "x"), False),
 "rename param use only": (A.replace("x = a + K", "x = b + K"), False),
 "builtin changed": (A.replace("len(", "abs("), False),
 "attr changed": (A.replace("os.sep", "os.linesep"), False),
 "const changed": (A.replace("v = 1", "v = 2"), False),
 "capture global by local": (A.replace("w = self.v\n        return w", "K = self.v\n        return K"), True),
 "local shadows global": ("K=1\ndef f():\n    zz = 2\n    return zz + K\n", None),
}
bad = 0
for name, (b, want) in cases.items():
    if want is None:
        ok1 = compare(b, b.replace("zz", "K"))[0]      # t -> K merges local with global: must fail
        print(name, "rejected" if not ok1 else "ACCEPTED (BAD)"); bad += ok1
        continue
    ok, problems, ren = compare(A, b)
    print(f"{name}: {'equivalent' if ok else 'different'} (want {'equivalent' if want else 'different'}) {ren[:3]} {problems[:1]}")
    bad += (ok != want)
print("SELFCHECK", "OK" if not bad else f"FAILED {bad}")
