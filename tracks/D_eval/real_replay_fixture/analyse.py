"""Per arm: what the first look of each real episode reports. Usage: python analyse.py replay_A.json replay_B.json ..."""
import json, re, sys, collections
TASK = {0: "tray", 1: "nut", 2: "bolt"}
def first(log, key):
    m = re.search(r"\[perc\] " + key + r" (\[.*\])", log)
    return m.group(1) if m else ""
def parts_of(s):
    return [(k, float(x), float(y)) for k, x, y in re.findall(r"\('(\w+?)(?:#\d+)?', \[([\d.-]+), ([\d.-]+),", s)]
rows = {}
for f in sys.argv[1:]:
    arm = f.split("replay_")[1][:-5]
    for r in json.load(open(f)):
        log = r["log"]
        ps = parts_of(first(log, "parts")); gs = re.findall(r"\('(\w+?)(?:#\d+)?', '(\w+)'\)", first(log, "goals"))
        rows[(arm, r["ep"])] = dict(task=TASK[r["task"]], parts=ps, goals=gs, real="real arm (" in log, err=log.count("act error"),
                                    head=re.findall(r"bolt head width ([\d.]+) mm -> (\w+)", log)[:1],
                                    dropped=sum(int(x) for x in re.findall(r"real arm: dropped (\d+)", log)[:1]))
arms = sorted({a for a, _ in rows})
print("arm | real detected | errors | eps with any part | bolt at (0.65,-0.17) | parts per ep | nut eps: nut seen | typed m30 / m36 / m24 | nut-task goal is a bolt | tray-task goal count")
for a in arms:
    R = {e: v for (x, e), v in rows.items() if x == a}
    ph = [e for e, v in R.items() if any(k.startswith("bolt") and abs(x - 0.65) < 0.03 and abs(y + 0.17) < 0.03 for k, x, y in v["parts"])]
    nut = {e: v for e, v in R.items() if v["task"] == "nut"}
    seen = [e for e, v in nut.items() if any(k.startswith("nut") for k, _, _ in v["parts"])]
    typ = collections.Counter(k for v in nut.values() for k, _, _ in v["parts"] if k.startswith("nut"))
    bg = [e for e, v in nut.items() if v["goals"] and v["goals"][0][0].startswith("bolt")]
    tray = {e: v for e, v in R.items() if v["task"] == "tray"}
    print(a, "|", sum(v["real"] for v in R.values()), "/", len(R), "|", sum(v["err"] for v in R.values()), "|", sum(bool(v["parts"]) for v in R.values()), "|", len(ph), "|",
          round(sum(len(v["parts"]) for v in R.values()) / len(R), 2), "|", len(seen), "/", len(nut), "|", typ.get("nut_m30", 0), typ.get("nut_m36", 0), typ.get("nut_m24", 0), "|", len(bg), "|",
          sum(bool(v["goals"]) for v in tray.values()), "/", len(tray))
if len(arms) >= 2:
    for a, b in [(arms[i], arms[j]) for i in range(len(arms)) for j in range(i + 1, len(arms))]:
        d = [e for (x, e) in rows if x == a and (b, e) in rows and (rows[(a, e)]["parts"], rows[(a, e)]["goals"]) != (rows[(b, e)]["parts"], rows[(b, e)]["goals"])]
        kd = [e for e in d if sorted(k for k, _, _ in rows[(a, e)]["parts"]) != sorted(k for k, _, _ in rows[(b, e)]["parts"])]
        print(f"{a} vs {b}: episodes with different parts or goals {len(d)} of 90; with a different SET of part types {len(kd)}: {kd[:25]}")
