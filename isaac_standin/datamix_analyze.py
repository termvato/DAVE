"""Data-mix rehearsal, stage 5: tables from closed-loop eval JSONs (standin_gen.py --policy_url ... --eval_json).

  env -u PYTHONPATH .venv/bin/python isaac_standin/datamix_analyze.py data/datamix/eval_*.json --baseline A1_s1 \
      [--md out.md]

Policy names are "<arm>_s<seed>@<step>". For each policy: success k/n with Wilson 95 %, failure types, median
time-to-success, an event-score proxy, split nominal / out-of-range states. Paired comparison against the baseline
arm at the same step: exact McNemar on discordant pairs, Holm-corrected across arms. Pairing is verified from the
per-state fingerprints (initial part and fixture xy) before any paired test.
"""
import argparse
import json
import math
from collections import Counter, defaultdict

FAILS = ["never_started", "grasp_fail", "drop", "insert_fail", "timeout_holding"]


def wilson(k, n, z=1.959964):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value: binomial test of b vs c discordant pairs at p=0.5."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def score_proxy(e):
    """Event formula for a finished run with precision = 1 (unknown here); unfinished = 0 (event: < 15)."""
    if not e["success"]:
        return 0.0
    t = max(e["t_success_s"], 0.05)
    return 70 + 1.0 * (5 + 10 * math.log2(60 / t))


def median(xs):
    xs = sorted(xs)
    if not xs:
        return None
    m = len(xs) // 2
    return xs[m] if len(xs) % 2 else 0.5 * (xs[m - 1] + xs[m])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("evals", nargs="+")
    ap.add_argument("--baseline", default="A1_s1")
    ap.add_argument("--md", default=None)
    ap.add_argument("--json_out", default=None)
    a = ap.parse_args()
    eps = []
    for f in a.evals:
        eps += json.load(open(f))["episodes"]
    by_pol = defaultdict(dict)
    for e in eps:
        by_pol[e["policy"]][e["state_id"]] = e
    pols = sorted(by_pol, key=lambda p: (p.split("@")[1] if "@" in p else "", p))
    # pairing check: the same state_id must have the same initial fingerprint in every policy's eval
    fp = {}
    bad = 0
    for p in pols:
        for sid, e in by_pol[p].items():
            ref = fp.setdefault(sid, e["fingerprint"])
            if max(abs(x - y) for x, y in zip(ref, e["fingerprint"])) > 1e-3:
                bad += 1
    lines = [f"Pairing check: {len(fp)} states, {bad} fingerprint mismatches (> 1 mm) across {len(pols)} policies.", ""]
    hdr = ("| policy | success k/n | Wilson 95% | nominal k/n | out-of-range k/n | never_started | grasp_fail | drop | "
           "insert_fail | timeout_holding | median t_success (s) | score proxy (mean) |")
    lines += [hdr, "|" + "|".join(["---"] * (hdr.count("|") - 1)) + "|"]
    rows = {}
    for p in pols:
        E = list(by_pol[p].values())
        n, k = len(E), sum(e["success"] for e in E)
        lo, hi = wilson(k, n)
        nom = [e for e in E if not e["kind"].startswith("ood")]
        ood = [e for e in E if e["kind"].startswith("ood")]
        fc = Counter(e["fail"] for e in E if e["fail"])
        ts = [e["t_success_s"] for e in E if e["success"]]
        sc = sum(score_proxy(e) for e in E) / max(1, n)
        rows[p] = dict(n=n, k=k, wilson=(lo, hi), nominal=(sum(e["success"] for e in nom), len(nom)),
                       ood=(sum(e["success"] for e in ood), len(ood)), fails=dict(fc), median_t=median(ts),
                       score_proxy=sc)
        lines.append(f"| {p} | {k}/{n} ({100 * k / n:.0f}%) | {100 * lo:.0f} to {100 * hi:.0f}% | "
                     f"{rows[p]['nominal'][0]}/{rows[p]['nominal'][1]} | {rows[p]['ood'][0]}/{rows[p]['ood'][1]} | "
                     + " | ".join(str(fc.get(f, 0)) for f in FAILS)
                     + f" | {median(ts) if ts else '-'} | {sc:.1f} |")
    # paired comparisons vs the baseline at the same step
    lines += ["", "Paired vs baseline (same logged states): b = baseline-only successes, c = arm-only successes; "
              "exact McNemar; Holm across arms at each step.", "",
              "| arm vs baseline | step | baseline | arm | diff (pts) | b | c | p (exact) | p (Holm) | reading |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    steps = sorted({p.split("@")[1] for p in pols if "@" in p}, key=lambda s: int(s))
    comps = {}
    for st in steps:
        base = f"{a.baseline}@{st}"
        if base not in by_pol:
            continue
        cl = []
        for p in pols:
            if not p.endswith("@" + st) or p == base:
                continue
            common = sorted(set(by_pol[p]) & set(by_pol[base]))
            b = sum(by_pol[base][s]["success"] and not by_pol[p][s]["success"] for s in common)
            c = sum(by_pol[p][s]["success"] and not by_pol[base][s]["success"] for s in common)
            kb = sum(by_pol[base][s]["success"] for s in common)
            kp = sum(by_pol[p][s]["success"] for s in common)
            cl.append(dict(policy=p, step=st, n=len(common), kb=kb, kp=kp, b=b, c=c, p=mcnemar_exact(b, c)))
        # Holm
        order = sorted(range(len(cl)), key=lambda i: cl[i]["p"])
        m, run = len(cl), 0.0
        for r, i in enumerate(order):
            run = max(run, min(1.0, (m - r) * cl[i]["p"]))
            cl[i]["p_holm"] = run
        for c_ in cl:
            diff = 100 * (c_["kp"] - c_["kb"]) / c_["n"]
            if c_["p_holm"] < 0.05 and abs(diff) >= 15:
                reading = "large effect (" + ("better" if diff > 0 else "worse") + ")"
            elif c_["p_holm"] < 0.05:
                reading = "significant but < 15 pts"
            else:
                reading = "no information"
            c_["diff_pts"], c_["reading"] = diff, reading
            lines.append(f"| {c_['policy'].split('@')[0]} vs {a.baseline} | {st} | {c_['kb']}/{c_['n']} | "
                         f"{c_['kp']}/{c_['n']} | {diff:+.0f} | {c_['b']} | {c_['c']} | {c_['p']:.3g} | "
                         f"{c_['p_holm']:.3g} | {reading} |")
        comps[st] = cl
    # mean over checkpoints per arm/seed (15_data_mix 4.2: score the last checkpoints, never the max)
    lines += ["", "Mean over the evaluated checkpoints of each run (success %, score proxy):", ""]
    runs = defaultdict(list)
    for p in pols:
        runs[p.split("@")[0]].append(p)
    for r, ps in sorted(runs.items()):
        s = sum(rows[p]["k"] / rows[p]["n"] for p in ps) / len(ps)
        sp = sum(rows[p]["score_proxy"] for p in ps) / len(ps)
        lines.append(f"- {r}: {100 * s:.1f}% success, score proxy {sp:.1f} (checkpoints: "
                     + ", ".join(f"{p.split('@')[-1]}={rows[p]['k']}/{rows[p]['n']}" for p in ps) + ")")
    txt = "\n".join(lines)
    print(txt)
    if a.md:
        open(a.md, "w").write(txt + "\n")
    if a.json_out:
        json.dump(dict(rows=rows, comparisons=comps, pairing_mismatches=bad), open(a.json_out, "w"), indent=1)


if __name__ == "__main__":
    main()
