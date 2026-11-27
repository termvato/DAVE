"""Data-mix rehearsal, stage 5: tables from closed-loop eval JSONs (standin_gen.py --policy_url ... --eval_json).

  env -u PYTHONPATH .venv/bin/python isaac_standin/datamix_analyze.py data/datamix/eval_*.json --baseline A1_s1 \
      [--md out.md]

Policy names are "<arm>_s<seed>@<step>". For each policy: success k/n with Wilson 95 %, failure types, median
time-to-success, an event-score proxy, split nominal / out-of-range states. Paired comparison against the baseline
arm at the same step: exact McNemar on discordant pairs, Holm-corrected across arms. Pairing is verified from the
per-state fingerprints (initial part and fixture xy) before any paired test.

Three per-episode outcomes are analysed the same way (Wilson, paired McNemar, curve trend), because with weak policies
success alone is all zeros: success; lifted (the part was lifted in the hand at least once); reached (success or
insert_fail: the part was carried to the fixture and released there).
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

METRICS = {
    "success": lambda e: bool(e["success"]),
    "lifted": lambda e: bool(e["lifted"]),
    "reached": lambda e: bool(e["success"]) or e["fail"] == "insert_fail",
}


def paired(A, B, f):
    """A, B: dict state_id -> episode. Returns n, kA, kB, b (A only), c (B only), exact McNemar p."""
    common = sorted(set(A) & set(B))
    b = sum(f(A[s]) and not f(B[s]) for s in common)
    c = sum(f(B[s]) and not f(A[s]) for s in common)
    return len(common), sum(f(A[s]) for s in common), sum(f(B[s]) for s in common), b, c, mcnemar_exact(b, c)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("evals", nargs="+")
    ap.add_argument("--baseline", default="A1_s1")
    ap.add_argument("--md", default=None)
    ap.add_argument("--json_out", default=None)
    ap.add_argument("--train_summaries", nargs="*", default=[],
                    help="trainer summaries (modal_datamix_train.py or local): GPU type, trainer wall time, steps")
    ap.add_argument("--plot", default=None, help="png: metrics vs cumulative GPU-hours and vs steps, all runs")
    a = ap.parse_args()
    eps = []
    for f in a.evals:
        eps += json.load(open(f))["episodes"]
    by_pol = defaultdict(dict)
    for e in eps:
        by_pol[e["policy"]][e["state_id"]] = e
    pols = sorted(by_pol, key=lambda p: (p.split("@")[0], int(p.split("@")[1]) if "@" in p else 0))
    fp, bad = {}, 0
    for p in pols:
        for sid, e in by_pol[p].items():
            ref = fp.setdefault(sid, e["fingerprint"])
            if max(abs(x - y) for x, y in zip(ref, e["fingerprint"])) > 1e-3:
                bad += 1
    L = [f"Pairing check: {len(fp)} states, {bad} fingerprint mismatches (> 1 mm) across {len(pols)} policies.", ""]
    hdr = ("| policy | n | success k (Wilson 95%) | lifted k (Wilson) | reached fixture k (Wilson) | nominal success | "
           "out-of-range success | never_started | grasp_fail | drop | insert_fail | timeout_holding | "
           "median t_success (s) | score proxy |")
    L += [hdr, "|" + "|".join(["---"] * (hdr.count("|") - 1)) + "|"]
    rows = {}
    for p in pols:
        E = list(by_pol[p].values())
        n = len(E)
        R = dict(n=n)
        for m, f in METRICS.items():
            k = sum(f(e) for e in E)
            R[m] = (k, wilson(k, n))
        nom = [e for e in E if not e["kind"].startswith("ood")]
        ood = [e for e in E if e["kind"].startswith("ood")]
        fc = Counter(e["fail"] for e in E if e["fail"])
        ts = [e["t_success_s"] for e in E if e["success"]]
        R.update(fails=dict(fc), median_t=median(ts), score_proxy=sum(score_proxy(e) for e in E) / max(1, n),
                 nominal=(sum(e["success"] for e in nom), len(nom)), ood=(sum(e["success"] for e in ood), len(ood)))
        rows[p] = R
        cell = lambda m: f"{R[m][0]} ({100 * R[m][1][0]:.0f} to {100 * R[m][1][1]:.0f}%)"
        L.append(f"| {p} | {n} | {cell('success')} | {cell('lifted')} | {cell('reached')} | "
                 f"{R['nominal'][0]}/{R['nominal'][1]} | {R['ood'][0]}/{R['ood'][1]} | "
                 + " | ".join(str(fc.get(x, 0)) for x in FAILS)
                 + f" | {R['median_t'] if R['median_t'] is not None else '-'} | {R['score_proxy']:.1f} |")
    # paired comparisons vs the baseline run at the same step, every metric, Holm within (step, metric)
    L += ["", f"Paired vs {a.baseline} at the same step (same logged states). b = baseline-only, c = arm-only; exact "
          "McNemar; Holm across arms within each step and metric. Reading per 15_data_mix 7.4: 'large effect' needs "
          "Holm p < 0.05 and >= 15 points.", "",
          "| arm | step | metric | n | baseline k | arm k | diff (pts) | b | c | p | p Holm | reading |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    steps = sorted({int(p.split("@")[1]) for p in pols if "@" in p})
    comps = []
    for st in steps:
        base = f"{a.baseline}@{st}"
        if base not in by_pol:
            continue
        for m, f in METRICS.items():
            cl = []
            for p in pols:
                if p == base or not p.endswith(f"@{st}"):
                    continue
                n, kb, kp, b, c, pv = paired(by_pol[base], by_pol[p], f)
                cl.append(dict(policy=p, step=st, metric=m, n=n, kb=kb, kp=kp, b=b, c=c, p=pv))
            order = sorted(range(len(cl)), key=lambda i: cl[i]["p"])
            run = 0.0
            for r, i in enumerate(order):
                run = max(run, min(1.0, (len(cl) - r) * cl[i]["p"]))
                cl[i]["p_holm"] = run
            for c_ in cl:
                d = 100 * (c_["kp"] - c_["kb"]) / max(1, c_["n"])
                rd = ("large effect (" + ("better" if d > 0 else "worse") + ")") if c_["p_holm"] < 0.05 and abs(d) >= 15 \
                    else ("significant, < 15 pts" if c_["p_holm"] < 0.05 else "no information")
                c_.update(diff=d, reading=rd)
                L.append(f"| {c_['policy'].split('@')[0]} | {st} | {m} | {c_['n']} | {c_['kb']} | {c_['kp']} | {d:+.0f} | "
                         f"{c_['b']} | {c_['c']} | {c_['p']:.3g} | {c_['p_holm']:.3g} | {rd} |")
            comps += cl
    # learning curves
    el = {}
    for f in a.train_summaries:
        js = json.load(open(f))
        for _, r in (js["results"].items() if "results" in js else [(js["arm"], js)]):
            el[f"{r['arm']}_s{r['seed']}"] = (r.get("gpu", "?"), r["train_wall_s"], r["steps"])

    def gpu_h(run, step):
        # LeRobot logs the step rounded to thousands, so scale the measured trainer wall time linearly by step
        if run not in el:
            return None
        return el[run][1] * step / el[run][2] / 3600

    L += ["", "Learning curves: every checkpoint closed loop on the same bank (n = 64 for early points = the first two "
          "bank batches, 160 otherwise). GPU-h = trainer wall time x step / total steps (excludes container start and "
          "data copy). Trend = paired exact McNemar between the last two checkpoints on their common states.", "",
          "| run | step | GPU | GPU-h | n | success | lifted (Wilson) | half-width lifted (pts) | reached (Wilson) | "
          "median t_success (s) |", "|---|---|---|---|---|---|---|---|---|---|"]
    runs = defaultdict(list)
    for p in pols:
        if "@" in p:
            runs[p.split("@")[0]].append(p)
    curves = {}
    for r, ps in sorted(runs.items()):
        ps = sorted(ps, key=lambda p: int(p.split("@")[1]))
        pts = []
        for p in ps:
            st, R, gh = int(p.split("@")[1]), rows[p], gpu_h(r, int(p.split("@")[1]))
            pts.append(dict(step=st, gpu_h=gh, n=R["n"], **{m: R[m][0] for m in METRICS},
                            **{m + "_ci": R[m][1] for m in METRICS}, median_t=R["median_t"]))
            lw = R["lifted"][1]
            L.append(f"| {r} | {st} | {el.get(r, ('?',))[0]} | {gh:.3f} | " if gh is not None else f"| {r} | {st} | ? | ? | ")
            L[-1] += (f"{R['n']} | {R['success'][0]} | {R['lifted'][0]} ({100 * lw[0]:.0f} to {100 * lw[1]:.0f}%) | "
                      f"{50 * (lw[1] - lw[0]):.0f} | {R['reached'][0]} ({100 * R['reached'][1][0]:.0f} to "
                      f"{100 * R['reached'][1][1]:.0f}%) | {R['median_t'] if R['median_t'] is not None else '-'} |")
        trends = {}
        if len(ps) >= 2:
            for m, f in METRICS.items():
                n, k1, k2, b, c, pv = paired(by_pol[ps[-2]], by_pol[ps[-1]], f)
                d = 100 * (k2 - k1) / max(1, n)
                if pv < 0.05:
                    t = ("still rising" if d > 0 else "falling")
                elif abs(d) < 8:
                    t = "flat"
                else:
                    t = "noisy, not significant"
                trends[m] = f"{t} ({d:+.0f} pts from {ps[-2].split('@')[1]} to {ps[-1].split('@')[1]}, p={pv:.2g}, n={n})"
        curves[r] = dict(points=pts, trends=trends)
    L += ["", "Trend at the end of each run (last two checkpoints):", ""]
    for r, c in curves.items():
        L.append(f"- {r}: " + "; ".join(f"{m} {t}" for m, t in c["trends"].items()) if c["trends"] else f"- {r}: one point")
    if a.plot and curves:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(1, 3, figsize=(15, 4.4))
        for r, c in curves.items():
            P = c["points"]
            for ax, m in zip(axs, ["lifted", "reached", "success"]):
                xs = [q["gpu_h"] if q["gpu_h"] is not None else float("nan") for q in P]
                ys = [100 * q[m] / q["n"] for q in P]
                err = [[100 * (q[m] / q["n"] - q[m + "_ci"][0]) for q in P], [100 * (q[m + "_ci"][1] - q[m] / q["n"]) for q in P]]
                ax.errorbar(xs, ys, yerr=err, marker="o", capsize=3, label=r)
        for ax, m in zip(axs, ["part lifted", "part carried to fixture (success or insert fail)", "success"]):
            ax.set_xlabel("cumulative training GPU-hours (one GPU)")
            ax.set_ylabel(f"% episodes: {m} (Wilson 95%)")
            ax.set_xscale("log")
            ax.set_ylim(-2, 102)
            ax.grid(alpha=0.3)
        axs[0].legend(fontsize=8)
        fig.suptitle("Isaac stand-in, ACT on relative joint actions: closed-loop metrics vs training compute "
                     "(rehearsal; 160 logged states, early points 64)")
        fig.tight_layout()
        fig.savefig(a.plot, dpi=110)
        L.append(f"\nPlot: {a.plot}")
    txt = "\n".join(L)
    print(txt)
    if a.md:
        open(a.md, "w").write(txt + "\n")
    if a.json_out:
        json.dump(dict(rows=rows, comparisons=comps, curves=curves, pairing_mismatches=bad), open(a.json_out, "w"),
                  indent=1, default=str)


if __name__ == "__main__":
    main()
