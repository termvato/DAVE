import json, sys, numpy as np
rows = json.load(open(sys.argv[1] + "/rows.json"))
def near(p, r, d=0.06): return np.hypot(p["xy"][0] - r["pick_xy"][0], p["xy"][1] - r["pick_xy"][1]) <= d
print("plausible flag present:", sum(p["plausible"] is not None for r in rows for p in r["parts"]), "of", sum(len(r["parts"]) for r in rows))
for seg in ("plain", "robust"):
    R = [r for r in rows if r["seg"] == seg]
    vis = [r for r in R if r["pick_in_view"] and r["vertical"]]
    print(f"\n== segmenter: {seg} ({len(R)} frames; real part in view in {len(vis)}) ==")
    for label, f in (("no filter", lambda p: True), ("Track C's filter (plausible.py)", lambda p: p["plausible"]),
                     ("mine only (real_arm_keep)", lambda p: p["keep"]), ("both", lambda p: p["plausible"] and p["keep"])):
        n = np.array([sum(bool(f(p)) for p in r["parts"]) for r in R])
        hit = sum(any(near(p, r) and f(p) for p in r["parts"]) for r in vis)
        false = sum(sum(bool(f(p)) and not near(p, r) for p in r["parts"]) for r in vis)
        print(f"  {label:32s} per frame median {np.median(n):.0f} mean {n.mean():.1f} | frames with 1-3: {int(((n>=1)&(n<=3)).sum())}/{len(R)}, with 0: {int((n==0).sum())} | real part found {hit}/{len(vis)} ({100*hit/len(vis):.0f} %) | false per frame {false/len(vis):.1f}")
    lostC = sum(any(near(p, r) for p in r["parts"]) and not any(near(p, r) and p["plausible"] for p in r["parts"]) for r in vis)
    print(f"  real parts Track C's filter loses that were detected: {lostC}")
