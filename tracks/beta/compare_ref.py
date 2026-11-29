"""Side-by-side table of two bench runs (each normal + enforce): compare.py B_normal B_enforce S_normal S_enforce"""
import json
import sys


def load(p):
    return {s["task"]: s for s in json.load(open(p))["summary"]}


bn, be, sn, se = (load(p) for p in sys.argv[1:5])
print(f"{'pairing':<26}|{'B normal':>22} |{'skills normal':>22} |{'B enforce':>14} |{'skills enforce':>15}")
tot = [0.0] * 4
rows = 0
for t in sorted(set(bn) | set(sn)):
    if t not in bn or t not in sn or t not in be or t not in se:
        continue
    def c(s):
        return f"{s['ok']:>2}/{s['n']} {s['points']:5.1f} ov{s['over']:>2}"
    def e(s):
        return f"{s['ok']:>2}/{s['n']} {s['points']:5.1f}"
    flag = "  <" if sn[t]["points"] - bn[t]["points"] > 3 or se[t]["points"] - be[t]["points"] > 3 else (
        "  !" if sn[t]["points"] - bn[t]["points"] < -3 else "")
    print(f"{t:<26}|{c(bn[t]):>22} |{c(sn[t]):>22} |{e(be[t]):>14} |{e(se[t]):>15}{flag}")
    for i, s in enumerate((bn[t], sn[t], be[t], se[t])):
        tot[i] += s["points"]
    rows += 1
print(f"{'mean points':<26}|{tot[0]/rows:>22.1f} |{tot[1]/rows:>22.1f} |{tot[2]/rows:>14.1f} |{tot[3]/rows:>15.1f}")
print("ok totals:", [sum(d[t]["ok"] for t in d if t in sn) for d in (bn, sn, be, se)],
      "over-limit reps:", [sum(d[t]["over"] for t in d if t in sn) for d in (bn, sn)])
