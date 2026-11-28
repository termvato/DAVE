"""Per-task differences between two Modal eval jsons: python dev/c3_cmp.py data/eval_A.json data/eval_B.json"""
import json, sys
a, b = (json.load(open(p)) for p in sys.argv[1:3])
for t in sorted({r["task"] for r in a}):
    x = [r for r in a if r["task"] == t]; y = [r for r in b if r["task"] == t]
    sx, sy = sum(r["success"] for r in x), sum(r["success"] for r in y)
    mx, my = sum(r["score"] for r in x) / len(x), sum(r["score"] for r in y) / max(1, len(y))
    if sx != sy or abs(mx - my) > 1.0:
        print(f"{t:26s} {sx}/{len(x)} {mx:6.1f} -> {sy}/{len(y)} {my:6.1f}")
for n, rs in (("A", a), ("B", b)):
    print(n, f"{sum(r['success'] for r in rs)}/{len(rs)} mean {sum(r['score'] for r in rs) / len(rs):.2f} "
          f"stops {sum(1 for r in rs if r.get('stop'))} max act {max(r['act_s'] for r in rs):.1f}")
