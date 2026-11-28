"""Compare Modal eval jsons per task: success, mean score, stops, max act_s.  python dev/c2_sum.py data/eval_A.json data/eval_B.json"""
import json
import sys
from collections import defaultdict

runs = [(p.split("eval_")[-1].replace(".json", ""), json.load(open(p))) for p in sys.argv[1:]]
tasks = sorted({r["task"] for _, rs in runs for r in rs})
print("task".ljust(26) + "".join(f"{n[:18]:>22}" for n, _ in runs))
tot = defaultdict(list)
for t in tasks:
    row = t[:25].ljust(26)
    for n, rs in runs:
        x = [r for r in rs if r["task"] == t]
        if not x:
            row += f"{'-':>22}"
            continue
        s = sum(r["success"] for r in x)
        m = sum(r["score"] for r in x) / len(x)
        st = sum(1 for r in x if r.get("stop"))
        a = max(r["act_s"] for r in x)
        tot[n] += [r["score"] for r in x]
        row += f"{f'{s}/{len(x)} {m:5.1f} s{st} a{a:.0f}':>22}"
    print(row)
print("MEAN".ljust(26) + "".join(f"{(sum(tot[n]) / max(1, len(tot[n]))):>22.2f}" for n, _ in runs))
print("SUCC".ljust(26) + "".join(f"{sum(r['success'] for r in rs):>18}/{len(rs):<3}" for n, rs in runs))
