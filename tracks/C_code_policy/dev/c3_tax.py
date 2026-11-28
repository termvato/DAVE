"""Failure taxonomy of a Modal eval json with logs (C2_LOG=1): python dev/c3_tax.py data/eval_X.json [-v]"""
import json, re, sys
from collections import Counter, defaultdict

DIV = re.compile(r"diverged at plan step (\d+): grip ([\d.]+) vs ([\d.]+), dq ([\d.]+)")


def feats(r):
    f = Counter()
    for l in r.get("log", []):
        m = DIV.search(l)
        if m:
            g, gp, dq = float(m[2]), float(m[3]), float(m[4])
            if g < gp - 0.06:
                f["div_empty" if g < 0.12 else "div_narrow"] += 1
            elif g > gp + 0.06:
                f["div_wide"] += 1
            else:
                f["div_contact"] += 1
        if "no twin plan succeeds" in l: f["noplan"] += 1
        if "err protective_stop" in l: f["twin_pstop"] += 1
        if "compute budget used" in l: f["budget"] += 1
        if "no goals left" in l or "seats look full" in l: f["thinks_done"] += 1
        if "plan finished but episode continues" in l: f["plan_done"] += 1
        if "re-targeted" in l or "re-measured" in l: f["remeasure"] += 1
        if "script error" in l and "EpisodeDone" not in l: f["script_err"] += 1
    return f


def cause(r, f):
    if r.get("stop"):
        return "force/protective stop"
    if f["budget"] or r["act_s"] > 85:
        return "timeout/budget"
    grasp = f["div_empty"] + f["div_narrow"] + f["div_wide"]
    if f["thinks_done"] and not grasp and not f["noplan"]:
        return "perception wrong"
    if grasp and grasp >= f["div_contact"] and grasp >= f["noplan"]:
        return "grasp miss/slip"
    if f["noplan"] and f["noplan"] >= f["div_contact"]:
        return "no twin plan"
    if f["div_contact"] or f["plan_done"]:
        return "placement/seating miss"
    if f["script_err"]:
        return "other"
    return "other"


if __name__ == "__main__":
    rs = json.load(open(sys.argv[1]))
    v = "-v" in sys.argv
    by = defaultdict(list)
    for r in rs:
        if r["success"]:
            continue
        f = feats(r)
        c = cause(r, f)
        by[c].append(r["task"])
        if v:
            print(f"{r['task'][:20]:20s} s{r['seed']} {r['score']:5.1f} act{r['act_s']:4.0f} {c:24s} "
                  + " ".join(f"{k}={n}" for k, n in sorted(f.items())) + f" goals={[g[1] for g in r['goals'] or []]}")
    n = sum(len(x) for x in by.values())
    print(f"failed {n}/{len(rs)}")
    for c, ts in sorted(by.items(), key=lambda x: -len(x[1])):
        print(f"{len(ts):3d} {c:24s} {Counter(ts).most_common(5)}")
