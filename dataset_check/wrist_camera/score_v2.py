import json, sys, numpy as np
new = json.load(open(sys.argv[1] + "/rows.json")); old = json.load(open(sys.argv[2] + "/rows.json"))
def parts(rows, seg):
    out = []
    for r in rows:
        if r["seg"] != seg or not r["vertical"]: continue
        c = [p for p in r["parts"] if np.hypot(p["xy"][0] - r["pick_xy"][0], p["xy"][1] - r["pick_xy"][1]) <= 0.09 and p["px"] >= 150 and not p["on_fixture"]]
        if c:
            p = min(c, key=lambda p: np.hypot(p["xy"][0] - r["pick_xy"][0], p["xy"][1] - r["pick_xy"][1]))
            out.append((1000 * (p["xy"][0] - r["pick_xy"][0]), 1000 * (p["xy"][1] - r["pick_xy"][1]), r["cam_height"], r["ep"]))
    return np.array(out)
for seg in ("robust", "plain"):
    print(f"== {seg} segmenter: part seen vs where the arm picked it ==")
    for label, rows in (("shipped correction (sub-08..14)", old), ("v2 branch (fitted camera, nominal fixture)", new)):
        a = parts(rows, seg); d = np.hypot(a[:, 0], a[:, 1])
        print(f"  {label:44s} n={len(a)} | dx {np.median(a[:,0]):+6.1f} dy {np.median(a[:,1]):+5.1f} mm | distance median {np.median(d):5.1f}, 90th pct {np.percentile(d,90):5.1f} | within 10 mm {int((d<=10).sum())}, 15 mm {int((d<=15).sum())}, 25 mm {int((d<=25).sum())} | rollouts dx {np.median(a[a[:,3]>=59][:,0]):+.1f} | high cam dx {np.median(a[a[:,2]>0.45][:,0]):+.1f}, low {np.median(a[a[:,2]<0.3][:,0]):+.1f}")
R = [r for r in new if r["seg"] == "robust" and r["tag"] == "f0"]
off = np.array([r["fixture_off_mm"] + [r["fixture_yaw_deg"]] for r in R if r["fixture_found"]])
dist = np.hypot(off[:, 0], off[:, 1])
print(f"\nv2: fixture silhouette fit at home with the new camera ({len(off)} of {len(R)} frames found): dx median {np.median(off[:,0]):+.1f} (range {off[:,0].min():+.0f}..{off[:,0].max():+.0f}), dy median {np.median(off[:,1]):+.1f}, |yaw| median {np.median(np.abs(off[:,2])):.1f} deg (max {np.abs(off[:,2]).max():.1f})")
print(f"    'not the real cell' check (more than 60 mm or 10 deg from nominal) would trip in {int(((dist > 60) | (np.abs(off[:,2]) > 10)).sum())} of {len(off)} home frames; the old 30 mm / 6 deg check in {int(((dist > 30) | (np.abs(off[:,2]) > 6)).sum())}")
for tag in ("mid", "near"):
    o = np.array([r["fixture_off_mm"] + [r["fixture_yaw_deg"]] for r in new if r["seg"] == "robust" and r["tag"] == tag and r["fixture_found"]])
    dd = np.hypot(o[:, 0], o[:, 1]); print(f"    frames '{tag}' (arm moving, hands in view): would trip in {int(((dd > 60) | (np.abs(o[:,2]) > 10)).sum())} of {len(o)}")
