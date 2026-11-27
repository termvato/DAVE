"""Pool modal_libero_eval.py result JSONs: per-condition success + Wilson 95 %, per-task counts, paired exact McNemar.

Usage: env -u PYTHONPATH .venv/bin/python libero_analyze.py <results_dir> [suite:condA suite:condB ...]
"""
import glob
import json
import math
import sys
from collections import defaultdict


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def mcnemar_p(b, c):
    # exact two-sided binomial test on discordant pairs
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * p)


rows = []
for f in sorted(glob.glob(sys.argv[1] + "/*.json")):
    d = json.load(open(f))
    if "rows" in d:
        rows += d["rows"]
by = defaultdict(dict)
for r in rows:
    by[(r["suite"], r["condition"])][(r["task_id"], r["episode"])] = r
for (suite, cond), eps in sorted(by.items()):
    k = sum(r["success"] for r in eps.values())
    n = len(eps)
    lo, hi = wilson(k, n)
    line = f"{suite:12} {cond:10} {k:3}/{n:<3} {100 * k / n:5.1f}% [{lo:4.1f}, {hi:4.1f}]"
    if any(r.get("alt_success") is not None for r in eps.values()):
        ka = sum(bool(r["alt_success"]) for r in eps.values())
        lo2, hi2 = wilson(ka, n)
        line += f"  swapped-goal {ka}/{n} {100 * ka / n:.1f}% [{lo2:.1f}, {hi2:.1f}]"
    per_task = defaultdict(int)
    for (t, e), r in eps.items():
        per_task[t] += r["success"]
    line += "  per-task " + " ".join(str(per_task[t]) for t in sorted(per_task))
    print(line)
print()
pairs = [(sys.argv[i], sys.argv[i + 1]) for i in range(2, len(sys.argv) - 1, 2)]
for a, b in pairs:
    sa, ca = a.split(":")
    sb, cb = b.split(":")
    A, B = by[(sa, ca)], by[(sb, cb)]
    keys = set(A) & set(B)
    only_a = sum(A[k]["success"] and not B[k]["success"] for k in keys)
    only_b = sum(B[k]["success"] and not A[k]["success"] for k in keys)
    print(f"{a} vs {b}: paired n={len(keys)}, {ca}-only {only_a}, {cb}-only {only_b}, exact McNemar p={mcnemar_p(only_a, only_b):.2g}")
