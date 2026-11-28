import json, sys, numpy as np
rows = json.load(open(sys.argv[1] + "/rows.json"))
def near(p, r, d=0.06): return np.hypot(p["xy"][0] - r["pick_xy"][0], p["xy"][1] - r["pick_xy"][1]) <= d
g = [r["gate"] for r in rows if r["gate"] and r["tag"] == "f0"]
if g: print(f"colour gate on the 90 real home frames: plain net chosen in {sum(x['plain_chosen'] for x in g)}/{len(g)} (cyan score median {np.median([x['cyan'] for x in g]):.2f}, grey score median {np.median([x['grey'] for x in g]):.2f})")
for seg in ("plain", "robust"):
    R = [r for r in rows if r["seg"] == seg]
    if not R: continue
    vis = [r for r in R if r["pick_in_view"] and r["vertical"]]
    print(f"\n== segmenter: {seg} ({len(R)} frames; real part in view in {len(vis)}) ==")
    for label, f in (("as built (no filter)", lambda p: True), ("with the real-arm filter", lambda p: p["keep"])):
        n = np.array([sum(f(p) for p in r["parts"]) for r in R])
        hit = sum(any(near(p, r) and f(p) for p in r["parts"]) for r in vis)
        false = sum(sum(f(p) and not near(p, r) for p in r["parts"]) for r in vis)
        by = {t: np.array([sum(f(p) for p in r["parts"]) for r in R if r["tag"] == t]) for t in ("f0", "mid", "near")}
        print(f"  {label:26s} detections per frame median {np.median(n):.0f} (mean {n.mean():.1f}); frames with 1-3: {int(((n>=1)&(n<=3)).sum())}/{len(R)}; with 0: {int((n==0).sum())}; real part found {hit}/{len(vis)} ({100*hit/len(vis):.0f} %); false per frame {false/len(vis):.1f} | home {np.median(by['f0']):.0f}, mid {np.median(by['mid']):.0f}, near {np.median(by['near']):.0f}")
    lost = [(r["ep"], r["tag"], round(r["cam_height"], 2), max((p for p in r["parts"] if near(p, r)), key=lambda p: p["px"])) for r in vis if any(near(p, r) for p in r["parts"]) and not any(near(p, r) and p["keep"] for p in r["parts"])]
    print("  real parts the filter drops:", [(e, t, h, p["cls"], p["px"], round(p["sat"]), round(p["val"]), round(p["area_m2"] * 1e4, 1), [round(x) for x in p["uv"]]) for e, t, h, p in lost][:14])
    kept_false = [p for r in vis for p in r["parts"] if p["keep"] and not near(p, r)]
    print(f"  false detections that survive: {len(kept_false)}; on the fixture {np.mean([p['on_fixture'] for p in kept_false]):.2f}; area cm2 p10/50/90 {np.percentile([p['area_m2']*1e4 for p in kept_false],[10,50,90]).round(1)}")
    off = np.array([r["fixture_off_mm"] for r in R if r["tag"] == "f0"])
    print(f"  fixture at home with this segmenter: |dx| median {np.median(np.abs(off[:,0])):.1f} mm, |dy| median {np.median(np.abs(off[:,1])):.1f} mm; within 10 mm: {int(((np.abs(off[:,0])<=10)&(np.abs(off[:,1])<=10)).sum())}/{len(off)}")
