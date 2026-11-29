import json, sys
import harness as H
from cases3 import CASES, SC

def true_filled(exp, parts):
    f = set()
    for n, seat in exp:
        if seat.startswith("tray"):
            f.add("tray")
        elif seat.endswith("+washer"):
            f.add(seat.split("+")[0])
        elif seat == "on":
            pass
        elif parts[n].part_id.startswith("washer"):
            if seat not in f:
                f.add(seat + ":washer")
        else:
            f.add(seat)
    # a bolt through a washer hides the washer ring test (the head covers the mouth disc first)
    for n, seat in exp:
        if seat.endswith("+washer"):
            f.discard(seat.split("+")[0] + ":washer")
    return f

def verdict(res, exp, gold_ordered):
    got = res["goals"]
    if not got:
        return "NO GOAL"
    if set(got) != set(exp):
        gp, ep = {g[0] for g in got}, {e[0] for e in exp}
        if gp != ep:
            return "WRONG PART" if len(got) == len(exp) else ("EXTRA GOAL" if len(got) > len(exp) else "MISSING GOAL")
        return "WRONG SEAT"
    if gold_ordered:
        if list(got) != list(exp):
            return "WRONG ORDER"
        if not res["ordered"]:
            return "ORDER FLAG MISSED"
    return "ok"

rows = []
for text, key, exp, gold_ordered in CASES:
    parts = H.scene(SC[key])
    r0 = H.run(text, parts, None)
    r1 = H.run(text, parts, true_filled(exp, parts))
    rows.append(dict(text=text, scene=key, exp=exp, gold_ordered=gold_ordered,
                     mentions=[H.short(m) for m in r0["mentions"]],
                     text_only=r0["goals"], v0=verdict(r0, exp, gold_ordered), ordered=r0["ordered"],
                     with_goal=r1["goals"], v1=verdict(r1, exp, gold_ordered), filled=sorted(true_filled(exp, parts)),
                     retyped=r1["retyped"], log=[l for l in r1["log"] if "goal view seats" not in l]))
json.dump(rows, open("out3.json", "w"), indent=1, default=str)
n = len(rows)
bad0 = [r for r in rows if r["v0"] != "ok"]
bad1 = [r for r in rows if r["v1"] != "ok"]
print(f"{n} instructions; text only: {n - len(bad0)} ok, {len(bad0)} wrong; with a correct goal view: {n - len(bad1)} ok, {len(bad1)} wrong")
for i, r in enumerate(rows):
    if r["v0"] == "ok" and r["v1"] == "ok" and "-a" not in sys.argv:
        continue
    print(f"\n[{i:3d}] {r['text']}   (scene {r['scene']})")
    print(f"      parse      {r['mentions']}  ordered={r['ordered']}")
    print(f"      want       {r['exp']}{'  ORDERED' if r['gold_ordered'] else ''}")
    print(f"      text only  {r['v0']:18s} {r['text_only']}")
    print(f"      +goal view {r['v1']:18s} {r['with_goal']}   filled={r['filled']}" + (f" retyped={r['retyped']}" if r['retyped'] else ""))
    for l in r["log"]:
        print(f"          {l}")
