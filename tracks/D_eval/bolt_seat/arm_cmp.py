"""Pair test arms against the plain sub-24 baseline on the bolt tasks (normal mode), pooled and per task."""
import json, glob, statistics as st, sys, math, collections
R = "tracks/D_eval/results/"
def load(pat, mode="norm"):
    out = {}
    for f in sorted(glob.glob(R + pat)):
        d = json.load(open(f))
        for job in d["raw"]:
            if isinstance(job, dict) and job.get("episodes"):
                m = "enf" if job.get("safety") else "norm"
                if m != mode: continue
                for e in job["episodes"]:
                    out[(e["task"], e["seed"])] = (e, job.get("gpu"))
    return out
B = load("exp-ione24a_*_r8_safe_s24base_*.json")
SIZE = {"g_b16_hole_d24": "M16", "g_b16n24": "M16", "g_b24_hole": "M24", "g_b24n36_bf": "M24", "g_b30_hole_d16": "M30", "g_b30n30_nf": "M30",
        "syn_two_bolts": "M30", "syn_bolt_nut_big": "M30", "hd_b30_stand_d24": "M30", "hd_b30_thru_w33": "M30", "hd_b30n36_nf": "M30"}
def lostq(e): return (1 - e["quality"]) * (5 + 10 * math.log2(1200 / e["steps"])) if e["success"] else 0.0
arms = sys.argv[1:]
print(f"{'arm':9s} {'set':10s} {'n':>3s} {'gpu ok':>6s} {'fin':>9s} {'points':>15s} {'d':>6s} {'Q':>13s} {'steps':>9s} {'pts lost to Q':>13s} better/worse")
for a in arms:
    M = load(f"exp-ione24{a}_*_s24{a}_*.json")
    keys = sorted(k for k in B if k in M)
    groups = collections.OrderedDict()
    groups["all"] = keys
    for sz in ("M16", "M24", "M30"):
        groups[sz] = [k for k in keys if SIZE.get(k[0]) == sz]
    groups["mixed"] = [k for k in keys if k[0].startswith("hd_") and k[0] not in SIZE]
    groups["public"] = [k for k in keys if k[0] in ("bolt_and_nut_to_fixture", "bolt_to_tray")]
    for g, ks in groups.items():
        if not ks: continue
        same = sum(1 for k in ks if B[k][1] == M[k][1])
        both = [k for k in ks if B[k][0]["success"] and M[k][0]["success"]]
        d = [M[k][0]["score"] - B[k][0]["score"] for k in ks]
        se = st.pstdev(d) / math.sqrt(len(d)) if len(d) > 1 else 0
        print(f"{a:9s} {g:10s} {len(ks):3d} {same:6d} {sum(B[k][0]['success'] for k in ks):3d}->{sum(M[k][0]['success'] for k in ks):3d}  {st.mean(B[k][0]['score'] for k in ks):6.2f}->{st.mean(M[k][0]['score'] for k in ks):6.2f} {st.mean(d):+6.2f}±{se:.2f}  "
              f"{st.mean(B[k][0]['quality'] for k in both):.3f}->{st.mean(M[k][0]['quality'] for k in both):.3f} {st.mean(B[k][0]['steps'] for k in both):4.0f}->{st.mean(M[k][0]['steps'] for k in both):4.0f}  "
              f"{st.mean(lostq(B[k][0]) for k in both):5.2f}->{st.mean(lostq(M[k][0]) for k in both):5.2f}   {sum(1 for x in d if x > 0.05)}/{sum(1 for x in d if x < -0.05)}")
    if "-t" in sys.argv: pass
    print()
