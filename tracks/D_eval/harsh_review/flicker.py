"""Class flicker between surveys of one episode: a part at (nearly) the same place reported with a different class."""
import json, re, sys, collections
sys.path.insert(0, sys.argv[0].rsplit('/', 1)[0])
from loss import analyse
flips = collections.Counter(); eps_with = collections.Counter(); eps_total = 0; fail_with = 0; fail_total = 0
for path in sys.argv[1:]:
    rep, rows = analyse(path)
    for r in rows:
        eps_total += 1
        fail_total += (not r['ok'])
        surveys = []
        for l in r['log']:
            if l.startswith('[perc] parts '):
                items = re.findall(r"\('([^']+)', \[([-\d.]+), ([-\d.]+), ([-\d.]+)\]", l)
                surveys.append([(n.split('#')[0], float(x), float(y)) for n, x, y, z in items])
        seen = set()
        for a, b in zip(surveys, surveys[1:]):
            for n1, x1, y1 in a:
                for n2, x2, y2 in b:
                    if n1 != n2 and (x1 - x2) ** 2 + (y1 - y2) ** 2 < 0.02 ** 2:
                        # same place (within 2 cm), different class, and n1 no longer reported there
                        if not any(n3 == n1 and (x1 - x3) ** 2 + (y1 - y3) ** 2 < 0.02 ** 2 for n3, x3, y3 in b):
                            seen.add((n1, n2))
        for k in seen: flips[k] += 1
        if seen:
            eps_with['any'] += 1
            fail_with += (not r['ok'])
print(f"episodes {eps_total}; with a class flip at an unmoved place between consecutive surveys: {eps_with['any']} ({fail_with} of them failed; failures overall {fail_total})")
for (a, b), c in flips.most_common(14):
    print(f"   {c:3d} episodes  {a:14s} -> {b}")
