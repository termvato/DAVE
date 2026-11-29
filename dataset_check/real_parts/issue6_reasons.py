import json, sys, re, collections, numpy as np
rows = json.load(open(sys.argv[1] + "/rows.json"))
def near(p, r, d=0.06): return np.hypot(p["xy"][0] - r["pick_xy"][0], p["xy"][1] - r["pick_xy"][1]) <= d
def rule(w): return re.sub(r"[-0-9.]+", "#", re.sub(r"\(.*?\)", "", w or "?")).strip()
for seg in ("plain", "robust"):
    R = [r for r in rows if r["seg"] == seg]; vis = [r for r in R if r["pick_in_view"] and r["vertical"]]
    found = [r for r in vis if any(near(p, r) for p in r["parts"])]
    lost = [r for r in found if not any(near(p, r) and p["plausible"] for p in r["parts"])]
    print(f"\n== {seg}: real part in view {len(vis)}, detected {len(found)}, kept by plausible.py {len(found) - len(lost)}, LOST {len(lost)} ==")
    why = collections.Counter(); by_tag = collections.Counter(); rows_out = []
    for r in lost:
        c = max((p for p in r["parts"] if near(p, r)), key=lambda p: p["px"])
        why[rule(c["plaus_why"])] += 1; by_tag[r["tag"]] += 1
        rows_out.append((r["ep"], r["tag"], round(r["cam_height"], 2), c["cls"], c["px"], c["bbox"], c["plaus_why"]))
    for k, v in why.most_common(): print(f"   {v:2d} x {k}")
    tot = collections.Counter(r["tag"] for r in found)
    print("   by frame: " + ", ".join(f"{t}: lost {by_tag[t]} of {tot[t]} detected" for t in ("f0", "mid", "near")))
    hi = [r for r in found if r["cam_height"] >= 0.45]; lo = [r for r in found if r["cam_height"] < 0.45]
    lh = sum(1 for r in lost if r["cam_height"] >= 0.45); ll = len(lost) - lh
    print(f"   by camera height: >= 0.45 m (survey-like) lost {lh} of {len(hi)}; < 0.45 m (approach) lost {ll} of {len(lo)}")
    for x in sorted(rows_out, key=lambda x: -x[2])[:18]: print("     ", x)
    # false detections each rule removes (context for any loosening)
    fw = collections.Counter(rule(p["plaus_why"]) for r in vis for p in r["parts"] if not near(p, r) and not p["plausible"])
    print("   false detections removed, by rule:", dict(fw.most_common(8)))
