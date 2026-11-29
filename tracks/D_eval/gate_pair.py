"""Paired gate of a candidate build against a base build, from dave_eval result files.

  python tracks/D_eval/gate_pair.py "BASE_GLOB[,BASE_GLOB...]" "CAND_GLOB[,CAND_GLOB...]" [--all-gpu] [--diff]

Episodes are paired by (set file kind, task, seed, mode); only pairs whose two jobs recorded the same GPU model
count (the GPU model changes pixels, so runs on different models differ on their own; --all-gpu keeps every pair).
Prints: finishes, lost and gained episodes, paired mean with its standard error, steps and quality, per mode;
the two public tasks; enforced stops; per task rows for every task that changed; and the pass rule:
  1. net finishes not lower (lost <= gained); every lost episode is listed, and a lost clean finish (not a late
     recovery) should be read as a failure by whoever decides;
  2. the paired mean is not lower, in normal and in enforced mode;
  3. no more enforced protective stops than the base;
  4. neither public task is lower (mean points, normal mode);
  5. no job errored (the evaluator runs the judged loader, so this is the self-test).
A lost episode or a lower mean inside one standard error is reported as MARGINAL, not hidden.
--diff lists every changed episode with the first policy log line that differs once wall-clock figures are
removed (two runs of one build can differ where a time budget cut a search short).
"""
from __future__ import annotations

import glob
import json
import math
import re
import statistics as st
import sys

PUBLIC = ("bolt_to_tray", "bolt_and_nut_to_fixture")
_TIME = re.compile(r"\b\d+(?:\.\d+)?s\b")


def first_difference(eb: dict, ec: dict) -> str:
    """Where the two policy logs of one episode first differ once wall-clock figures are taken out. Wall-clock
    budgets steer the policy (speed search, retimer, remaining /act budget), so two runs of the SAME build can
    differ on a slow container; such a pair typically first differs at a search or budget line."""
    lb = [_TIME.sub("Ts", l) for l in (eb.get("log") or []) if not l.startswith("[policy] step")]
    lc = [_TIME.sub("Ts", l) for l in (ec.get("log") or []) if not l.startswith("[policy] step")]
    for x, y in zip(lb, lc):
        if x != y:
            return f"base: {x[:95]} | candidate: {y[:95]}"
    return "one log is a prefix of the other" if len(lb) != len(lc) else "logs equal apart from timings"


def load(pats: str) -> tuple[dict, int]:
    out, errors = {}, 0
    for pat in pats.split(","):
        for f in sorted(glob.glob(pat.strip())):
            d = json.load(open(f))
            for job in d["raw"]:
                if not isinstance(job, dict) or not job.get("episodes"):
                    errors += 1
                    continue
                mode = "enforced" if job.get("safety") else "normal"
                for e in job["episodes"]:
                    out[(mode, e["task"], e["seed"])] = (e, job.get("gpu"))
    return out, errors


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    all_gpu = "--all-gpu" in sys.argv
    base, eb = load(args[0])
    cand, ec = load(args[1])
    keys = sorted(k for k in base if k in cand)
    same = [k for k in keys if base[k][1] == cand[k][1]]
    use = keys if all_gpu else same
    print(f"pairs: {len(keys)} (same GPU model: {len(same)}); used: {len(use)}; errored jobs base {eb}, candidate {ec}")
    verdict = []
    for mode in ("normal", "enforced"):
        ks = [k for k in use if k[0] == mode]
        if not ks:
            continue
        b = {k: base[k][0] for k in ks}
        c = {k: cand[k][0] for k in ks}
        lost = [k for k in ks if b[k]["success"] and not c[k]["success"]]
        gained = [k for k in ks if not b[k]["success"] and c[k]["success"]]
        d = [c[k]["score"] - b[k]["score"] for k in ks]
        se = st.pstdev(d) / math.sqrt(len(d)) if len(d) > 1 else 0.0
        both = [k for k in ks if b[k]["success"] and c[k]["success"]]
        stops_b = sum(1 for k in ks if (b[k].get("end_reason") or "") == "protective_stop")
        stops_c = sum(1 for k in ks if (c[k].get("end_reason") or "") == "protective_stop")
        changed = sum(1 for x in d if abs(x) > 1e-9)
        print(f"== {mode}: {len(ks)} pairs | finishes {sum(b[k]['success'] for k in ks)} -> {sum(c[k]['success'] for k in ks)} "
              f"(lost {len(lost)}, gained {len(gained)}) | mean {st.mean(b[k]['score'] for k in ks):.2f} -> "
              f"{st.mean(c[k]['score'] for k in ks):.2f} ({st.mean(d):+.2f} +- {se:.2f}) | episodes changed {changed}"
              + (f" | steps {st.mean(b[k]['steps'] for k in both):.0f} -> {st.mean(c[k]['steps'] for k in both):.0f}, "
                 f"quality {st.mean(b[k]['quality'] for k in both):.3f} -> {st.mean(c[k]['quality'] for k in both):.3f}" if both else "")
              + (f" | protective stops {stops_b} -> {stops_c}" if mode == "enforced" else ""))
        if "--diff" in sys.argv:
            for k in ks:
                if abs(c[k]["score"] - b[k]["score"]) > 1e-9:
                    print(f"     changed {k[1]} {k[2]}: {b[k]['score']:.2f} at {b[k]['steps']} -> {c[k]['score']:.2f} at {c[k]['steps']} | "
                          f"first difference: {first_difference(b[k], c[k])}")
        for k in lost:
            print(f"     LOST   {k[1]} {k[2]}: {b[k]['score']:.1f} at {b[k]['steps']} steps -> {c[k]['score']:.1f}")
        for k in gained:
            print(f"     gained {k[1]} {k[2]}: {b[k]['score']:.1f} -> {c[k]['score']:.1f} at {c[k]['steps']} steps")
        for t in sorted({k[1] for k in ks}):
            kt = [k for k in ks if k[1] == t]
            if all(abs(c[k]["score"] - b[k]["score"]) < 1e-9 for k in kt):
                continue
            bt = [k for k in kt if b[k]["success"] and c[k]["success"]]
            row = (f"     {t:26s} n {len(kt):2d} fin {sum(b[k]['success'] for k in kt)}->{sum(c[k]['success'] for k in kt)} "
                   f"pts {st.mean(b[k]['score'] for k in kt):6.2f} -> {st.mean(c[k]['score'] for k in kt):6.2f}")
            if bt:
                row += (f" | steps {st.mean(b[k]['steps'] for k in bt):4.0f} -> {st.mean(c[k]['steps'] for k in bt):4.0f}"
                        f" | Q {st.mean(b[k]['quality'] for k in bt):.3f} -> {st.mean(c[k]['quality'] for k in bt):.3f}")
            row += (f" | better {sum(1 for k in kt if c[k]['score'] > b[k]['score'] + 0.05)}"
                    f" worse {sum(1 for k in kt if c[k]['score'] < b[k]['score'] - 0.05)}")
            print(row)
        if len(lost) > len(gained):
            verdict.append(f"FAIL {mode}: finishes {len(gained) - len(lost):+d} net ({len(lost)} lost, {len(gained)} gained)")
        elif lost:
            verdict.append(f"MARGINAL {mode}: {len(lost)} lost, {len(gained)} gained (look at the lost ones)")
        if st.mean(d) < -se:
            verdict.append(f"FAIL {mode}: paired mean lower ({st.mean(d):+.2f} +- {se:.2f})")
        elif st.mean(d) < 0:
            verdict.append(f"MARGINAL {mode}: paired mean {st.mean(d):+.2f} +- {se:.2f}")
        if mode == "enforced" and stops_c > stops_b:
            verdict.append(f"FAIL enforced: protective stops {stops_b} -> {stops_c}")
        if mode == "normal":
            for t in PUBLIC:
                kt = [k for k in ks if k[1] == t]
                if kt:
                    mb, mc = st.mean(b[k]["score"] for k in kt), st.mean(c[k]["score"] for k in kt)
                    print(f"     public {t}: {mb:.2f} -> {mc:.2f} ({len(kt)} pairs)")
                    if mc < mb - 0.05:
                        verdict.append(f"FAIL public {t}: {mb:.2f} -> {mc:.2f}")
    if eb or ec:
        verdict.append(f"CHECK errored jobs: base {eb}, candidate {ec}")
    print("VERDICT:", "PASS" if not verdict else "; ".join(verdict))


if __name__ == "__main__":
    main()
