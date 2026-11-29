"""Table of dave_eval runs on the two public tasks, with what the policy logged about the real arm.

  python tracks/D_eval/real_gripper/pub_runs.py LABEL=GLOB [LABEL=GLOB ...]

Per run and mode: finishes, mean points, steps and quality of the finished episodes, then from the episode logs:
the real-arm switch list (if the policy took the scene for the real arm), grasp-check lines of the real-gripper
patch, divergences per episode with the most common ones, and any error lines.
"""
from __future__ import annotations

import collections
import glob
import json
import re
import statistics as st
import sys

TASKS = ("bolt_to_tray", "bolt_and_nut_to_fixture")
ERR = re.compile(r"Traceback|Error\b|Exception|NameError|AttributeError|KeyError|TypeError")


def main() -> None:
    for arg in sys.argv[1:]:
        label, pat = arg.split("=", 1)
        eps, gpus = [], collections.Counter()
        for f in sorted(glob.glob(pat)):
            for job in json.load(open(f))["raw"]:
                if not isinstance(job, dict) or not job.get("episodes"):
                    print(f"  {label}: errored job in {f}")
                    continue
                gpus[job.get("gpu")] += 1
                for e in job["episodes"]:
                    eps.append(("enforced" if job.get("safety") else "normal", e))
        if not eps:
            print(f"== {label}: no episodes ({pat})")
            continue
        print(f"== {label}: {len(eps)} episodes, GPU {dict(gpus)}")
        for mode in ("normal", "enforced"):
            for t in TASKS:
                es = [e for m, e in eps if m == mode and e["task"] == t]
                if not es:
                    continue
                fin = [e for e in es if e["success"]]
                row = f"   {mode:8s} {t:24s} {len(fin)} of {len(es)} | points {st.mean(e['score'] for e in es):6.2f}"
                if fin:
                    row += (f" | steps {st.mean(e['steps'] for e in fin):4.0f} | quality {st.mean(e['quality'] for e in fin):.3f}"
                            f" (min {min(e['quality'] for e in fin):.2f})")
                stops = sum(1 for e in es if (e.get("end_reason") or "") == "protective_stop")
                print(row + (f" | protective stops {stops}" if stops else ""))
        logs = [e.get("log") or [] for _m, e in eps]
        sw = collections.Counter(l.split("real arm switches ", 1)[1] for lg in logs for l in lg if "real arm switches " in l)
        print(f"   real-arm mode in {sum(1 for lg in logs if any('real arm switches' in l for l in lg))} of {len(logs)} episodes"
              + "".join(f"\n     switches: {k} ({n} lines)" for k, n in sw.items()))
        gc = [l for lg in logs for l in lg if "grasp check at plan step" in l]
        any_firm = sum(1 for lg in logs for l in lg if "any firm grasp will do" in l)
        print(f"   grasp-check lines of the gripper patch: {len(gc)}; 'any firm grasp' lines: {any_firm}"
              + (f"\n     e.g. {gc[0][8:150]}" if gc else ""))
        waits = collections.Counter(re.search(r"waited (\d+) steps", l).group(1) for l in gc if re.search(r"waited (\d+) steps", l))
        if waits:
            print("     steps waited at a grasp check: " + ", ".join(f"{k}: {n}" for k, n in sorted(waits.items(), key=lambda kv: int(kv[0]))))
        dv = [l for lg in logs for l in lg if "diverged at plan step" in l or "twin diverged" in l]
        kinds = collections.Counter(re.sub(r"dq [0-9.]+", "dq x", l.split("] ", 1)[-1])[:60] for l in dv)
        print(f"   divergences: {len(dv) / len(logs):.1f} per episode"
              + "".join(f"\n     {n:3d} x {k}" for k, n in kinds.most_common(5)))
        er = collections.Counter(l[:150] for lg in logs for l in lg if ERR.search(l))
        print("   error lines: " + ("none" if not er else "".join(f"\n     {n} x {k}" for k, n in er.most_common(6))))


if __name__ == "__main__":
    main()
