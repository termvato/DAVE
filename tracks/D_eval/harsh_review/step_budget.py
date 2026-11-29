"""Camera policy step budget from the policy logs: clean episodes (one plan) against episodes with a pose-change
checkpoint (standing or leaning bolt laid down, on-edge nut toppled). Finished episodes only."""
import json, re, statistics as st, sys
PS = re.compile(r"\[policy\] step (\d+) act ([0-9.]+)s")
PL = re.compile(r"\[agent\] twin plan(?: from HOME)? (\[.*?\]): (\d+) steps, success (True|False)")
SS = re.compile(r"\[agent\] speed search: (\d+) -> (\d+) steps")
ex = json.load(open("tracks/D_eval/harsh_review/expert_phases_sub22.json"))["arms"]["S22"]
E = {(r["task"], r["seed"]): r for r in ex if r["success"]}
A, B, C = {}, {}, {}
for f in sys.argv[1:]:
    d = json.load(open(f))
    for job in d["raw"]:
        if not isinstance(job, dict) or job.get("safety") or not job.get("episodes"): continue
        for e in job["episodes"]:
            if not e["success"]: continue
            log = e["log"]
            # this episode = from the last "[fix] task ... rep N:" header on
            i0 = max([i for i, l in enumerate(log) if re.match(r"\[fix\] task .* rep \d+: history", l)] or [0])
            log = log[i0:]
            plans, acts, ck, cur, looks, surveys, div = [], [], 0, None, 0, 0, 0
            pending = []
            for l in log:
                m = PL.search(l)
                if m: pending.append([int(m.group(2)), m.group(3) == "True", None])
                m = SS.search(l)
                if m and pending: pending[-1][0] = int(m.group(2))
                if "twin checkpoint" in l:
                    ck += 1
                    if pending: pending[-1][1] = "ck"
                m = PS.search(l)
                if m and pending:
                    pending[-1][2] = int(m.group(1)); plans += pending; pending = []
                if re.match(r"\[perc\] refine \w+: inst", l): looks += 1
                if l.startswith("[perc] parts ["): surveys += 1
                if "diverged at plan" in l: div += 1
            plans += pending
            if not plans or plans[-1][2] is None: continue
            rec = dict(T=e["steps"], last_act=plans[-1][2], last_len=plans[-1][0], ck=ck, looks=looks, surveys=surveys,
                       ck_len=sum(p[0] for p in plans if p[1] == "ck"), nplans=len(plans), div=div, Q=e["quality"],
                       E=E.get((e["task"], e["seed"]), {}).get("steps"))
            clean = ck == 0 and div == 0 and surveys == 1
            (A if clean else B if (ck and not div) else C).setdefault(e["task"], []).append(rec)
def mean(rs, k):
    v = [r[k] for r in rs if r[k] is not None]
    return st.mean(v) if v else float("nan")
print("CLEAN episodes (one survey, no checkpoint, no divergence): total = before the plan + plan")
print(f"{'task':24s} {'n':>2s} {'total':>5s} {'before':>6s} {'plan':>5s} {'looks':>5s} {'expert':>6s} {'Q':>5s}")
for t in sorted(A, key=lambda t: mean(A[t], "T")):
    rs = A[t]
    print(f"{t:24s} {len(rs):2d} {mean(rs,'T'):5.0f} {mean(rs,'last_act'):6.0f} {mean(rs,'last_len'):5.0f} {mean(rs,'looks'):5.1f} {mean(rs,'E'):6.0f} {mean(rs,'Q'):5.2f}")
alla = [r for rs in A.values() for r in rs]
print(f"{'ALL clean':24s} {len(alla):2d} {mean(alla,'T'):5.0f} {mean(alla,'last_act'):6.0f} {mean(alla,'last_len'):5.0f} {mean(alla,'looks'):5.1f} {mean(alla,'E'):6.0f}")
print("\nEpisodes with a pose-change CHECKPOINT (no divergence): total = before the final plan + final plan")
print(f"{'task':24s} {'n':>2s} {'total':>5s} {'before':>6s} {'ckplan':>6s} {'final':>5s} {'surv':>4s} {'looks':>5s} | clean total {'extra':>5s}")
for t in sorted(B, key=lambda t: mean(B[t], "T")):
    rs = B[t]; ca = mean(A[t], "T") if t in A else float("nan")
    print(f"{t:24s} {len(rs):2d} {mean(rs,'T'):5.0f} {mean(rs,'last_act'):6.0f} {mean(rs,'ck_len'):6.0f} {mean(rs,'last_len'):5.0f} {mean(rs,'surveys'):4.1f} {mean(rs,'looks'):5.1f} | {ca:11.0f} {mean(rs,'T')-ca:5.0f}")
allb = [r for rs in B.values() for r in rs]
print(f"{'ALL checkpoint':24s} {len(allb):2d} {mean(allb,'T'):5.0f} {mean(allb,'last_act'):6.0f} {mean(allb,'ck_len'):6.0f} {mean(allb,'last_len'):5.0f} {mean(allb,'surveys'):4.1f} {mean(allb,'looks'):5.1f}")
allc = [r for rs in C.values() for r in rs]
print(f"\nother finished episodes (a divergence or an extra survey without checkpoint): {len(allc)}, mean total {mean(allc,'T'):.0f}, plans {mean(allc,'nplans'):.1f}, surveys {mean(allc,'surveys'):.1f}, divergences {mean(allc,'div'):.1f}")
print(f"share of finished episodes: clean {len(alla)}, checkpoint {len(allb)}, other {len(allc)}")
