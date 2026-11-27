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
    ap.add_argument("--train_summaries", nargs="*", default=[],
                    help="modal_datamix_train.py summaries (elapsed wall time at each step, GPU type)")
    ap.add_argument("--plot", default=None, help="png: success vs cumulative GPU-hours, all arms")
    a = ap.parse_args()
    eps = []
    for f in a.evals:
        eps += json.load(open(f))["episodes"]
    by_pol = defaultdict(dict)
    for e in eps:
        by_pol[e["policy"]][e["state_id"]] = e
    pols = sorted(by_pol, key=lambda p: (int(p.split("@")[1]) if "@" in p else 0, p))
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
           "insert_fail | timeout_holding | median t_success (s) | score proxy (mean) | lifted k/n (Wilson) |")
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
        kl = sum(e["lifted"] for e in E)
        llo, lhi = wilson(kl, n)
        rows[p] = dict(n=n, k=k, wilson=(lo, hi), lifted=kl, lifted_wilson=(llo, lhi), nominal=(sum(e["success"] for e in nom), len(nom)),
                       ood=(sum(e["success"] for e in ood), len(ood)), fails=dict(fc), median_t=median(ts),
                       score_proxy=sc)
        lines.append(f"| {p} | {k}/{n} ({100 * k / n:.0f}%) | {100 * lo:.0f} to {100 * hi:.0f}% | "
                     f"{rows[p]['nominal'][0]}/{rows[p]['nominal'][1]} | {rows[p]['ood'][0]}/{rows[p]['ood'][1]} | "
                     + " | ".join(str(fc.get(f, 0)) for f in FAILS)
                     + f" | {median(ts) if ts else '-'} | {sc:.1f} | {kl}/{n} ({100 * llo:.0f} to {100 * lhi:.0f}%) |")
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
    # learning curves: success and time-to-success vs steps and vs cumulative GPU-hours, per run
    el = {}
    for f in a.train_summaries:
        js = json.load(open(f))
        for arm, r in (js["results"].items() if "results" in js else [(js["arm"], js)]):
            el[f"{r['arm']}_s{r['seed']}"] = (r.get("gpu", "?"), r["train_wall_s"], r["steps"])

    def gpu_h(run, step):
        # LeRobot logs the step rounded to thousands, so use the measured trainer wall time scaled linearly by step
        # (step time is constant within a run: 0.090 s/step on A10G, saves every 1000 steps included)
        if run not in el:
            return None
        _, wall, total = el[run]
        return wall * step / total / 3600

    lines += ["", "Learning curves (each checkpoint evaluated closed loop; n = states evaluated; GPU-hours = trainer "
              "wall time on one GPU x step / total steps, excluding container start and data copy). Trend = paired exact McNemar "
              "between the last two checkpoints on their common states.", "",
              "| run | step | GPU | GPU-h | success k/n | Wilson 95% | half-width (pts) | median t_success (s) | lifted k/n |",
              "|---|---|---|---|---|---|---|---|---|"]
    runs = defaultdict(list)
    for p in pols:
        if "@" in p:
            runs[p.split("@")[0]].append(p)
    curves = {}
    for r, ps in sorted(runs.items()):
        ps = sorted(ps, key=lambda p: int(p.split("@")[1]))
        pts = []
        for p in ps:
            st = int(p.split("@")[1])
            R = rows[p]
            gh = gpu_h(r, st)
            pts.append(dict(step=st, gpu_h=gh, k=R["k"], n=R["n"], lo=R["wilson"][0], hi=R["wilson"][1],
                            median_t=R["median_t"], lifted=R["lifted"]))
            lines.append(f"| {r} | {st} | {el.get(r, ('?',))[0]} | {gh:.3f} | " if gh is not None else
                         f"| {r} | {st} | ? | ? | ")
            lines[-1] += (f"{R['k']}/{R['n']} ({100 * R['k'] / R['n']:.0f}%) | {100 * R['wilson'][0]:.0f} to "
                          f"{100 * R['wilson'][1]:.0f}% | {50 * (R['wilson'][1] - R['wilson'][0]):.0f} | "
                          f"{R['median_t'] if R['median_t'] is not None else '-'} | {R['lifted']}/{R['n']} |")
        trend = "single point"
        if len(ps) >= 2:
            p1, p2 = ps[-2], ps[-1]
            common = sorted(set(by_pol[p1]) & set(by_pol[p2]))
            b = sum(by_pol[p1][x]["success"] and not by_pol[p2][x]["success"] for x in common)
            c = sum(by_pol[p2][x]["success"] and not by_pol[p1][x]["success"] for x in common)
            pv = mcnemar_exact(b, c)
            d = 100 * (c - b) / max(1, len(common))
            if pv < 0.05:
                trend = ("still rising" if d > 0 else "falling") + f" ({d:+.0f} pts, p={pv:.3g}, n={len(common)})"
            elif abs(d) < 8:
                trend = f"flat ({d:+.0f} pts, p={pv:.2g}, n={len(common)})"
            else:
                trend = f"noisy, not significant ({d:+.0f} pts, p={pv:.2g}, n={len(common)})"
        curves[r] = dict(points=pts, trend=trend)
    lines += ["", "Trend at the end of training (last two checkpoints):", ""]
    lines += [f"- {r}: {c['trend']}" for r, c in curves.items()]
    if a.plot and curves:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
        for r, c in curves.items():
            P = [q for q in c["points"]]
            xs = [q["gpu_h"] if q["gpu_h"] is not None else float("nan") for q in P]
            ys = [100 * q["k"] / q["n"] for q in P]
            err = [[100 * (q["k"] / q["n"] - q["lo"]) for q in P], [100 * (q["hi"] - q["k"] / q["n"]) for q in P]]
            axs[0].errorbar(xs, ys, yerr=err, marker="o", capsize=3, label=r)
            axs[1].errorbar([q["step"] for q in P], ys, yerr=err, marker="o", capsize=3, label=r)
        axs[0].set_xlabel("cumulative GPU-hours (A10G, training only)")
        axs[1].set_xlabel("gradient steps (batch 16)")
        axs[1].set_xscale("log")
        axs[0].set_xscale("log")
        for ax in axs:
            ax.set_ylabel("closed-loop success % (Wilson 95%)")
            ax.set_ylim(-2, 102)
            ax.grid(alpha=0.3)
        axs[0].legend(fontsize=8)
        fig.suptitle("Isaac stand-in, ACT per data arm: success vs training compute (rehearsal)")
        fig.tight_layout()
        fig.savefig(a.plot, dpi=110)
        lines.append(f"\nPlot: {a.plot}")
    txt = "\n".join(lines)
    print(txt)
    if a.md:
        open(a.md, "w").write(txt + "\n")
    if a.json_out:
        json.dump(dict(rows=rows, comparisons=comps, curves=curves, pairing_mismatches=bad), open(a.json_out, "w"), indent=1)


if __name__ == "__main__":
    main()
