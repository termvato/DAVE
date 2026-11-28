"""Compare the wording arms of one build: same tasks, same seeds, only the instruction text differs.

  python3 tracks/D_eval/phrasing_test/compare.py BASE.json MILD.json HARD.json

Inputs are dave_eval.py result files run with --phrasing-arm base / mild / hard. Prints, per arm: successes with a
Wilson 95 % interval, mean points, the proxy, and the paired change against base on the same (task, seed).
For the off-pool arms it also splits the episodes by whether the build's parser read the drawn wording like one of
the task's own wordings (parse_check_<tag>.json), which is the part a text normaliser could fix.
"""
import json
import math
import statistics
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def wilson(k, n, z=1.96):
    if not n:
        return (0.0, 1.0)
    c = (k + z * z / 2) / (n + z * z)
    h = z * math.sqrt(k * (n - k) / n + z * z / 4) / (n + z * z)
    return (c - h, c + h)


def drawn(seed: int, pool: list) -> str:
    """The wording the engine draws for this seed (variation.choose_instruction; these pools have no conditions)."""
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(seed), 0x7661, 1])))
    return pool[int(rng.permutation(len(pool))[0])]


def episodes(path):
    d = json.loads(Path(path).read_text())
    eps = {}
    for r in d["raw"]:
        if not isinstance(r, dict) or r.get("safety"):
            continue
        for e in r.get("episodes", []):
            eps[(r["task"], e["seed"])] = e
    return d["report"], eps


def line(name, es):
    n, k = len(es), sum(1 for e in es if e.get("success"))
    lo, hi = wilson(k, n)
    pts = statistics.mean(e["score"] for e in es) if es else 0.0
    return f"{name:34s} {k:3d}/{n:<3d} succ [{lo:.2f}, {hi:.2f}]  {pts:6.2f} pts"


def main():
    phr = json.loads((HERE / "phrasings.json").read_text())
    files = sys.argv[1:]
    base_rep, base = episodes(files[0])
    tag = base_rep["build"]
    pc = HERE / f"parse_check_{tag}.json"
    bad = {arm: {(m["task"], m["text"]) for m in v["mismatches"]}
           for arm, v in json.loads(pc.read_text())["arms"].items()} if pc.exists() else {}
    print(f"build {tag}; base proxy {base_rep['variants']['normal']['proxy']}")
    print(line("base (each task's own wordings)", list(base.values())))
    out = {"build": tag, "arms": {}}
    for f in files[1:]:
        rep, eps = episodes(f)
        arm = next(a for a in phr if f"_phr-{a}_" in Path(f).name)
        both = sorted(set(base) & set(eps))
        print(f"\n{arm}: proxy {rep['variants']['normal']['proxy']} (base {base_rep['variants']['normal']['proxy']})")
        print(line(f"{arm}, all", [eps[k] for k in both]))
        print(line("base, same task+seed", [base[k] for k in both]))
        lost = sum(1 for k in both if base[k].get("success") and not eps[k].get("success"))
        won = sum(1 for k in both if eps[k].get("success") and not base[k].get("success"))
        d = [eps[k]["score"] - base[k]["score"] for k in both]
        se = statistics.stdev(d) / math.sqrt(len(d)) if len(d) > 1 else 0.0
        print(f"paired: {lost} episodes lost, {won} gained; mean change {statistics.mean(d):+.2f} pts "
              f"(95 % {statistics.mean(d) - 1.96 * se:+.2f} to {statistics.mean(d) + 1.96 * se:+.2f})")
        split = {"parser reads it": [], "parser misreads it": []}
        for (task, seed) in both:
            key = f"{task}#{seed % 2}" if task == "bolt_to_tray" else task
            text = drawn(seed, phr[arm][key])
            split["parser misreads it" if (key, text) in bad.get(arm, ()) else "parser reads it"].append((task, seed))
        for name, ks in split.items():
            if ks:
                print(line(f"  {name}: {arm}", [eps[k] for k in ks]))
                print(line("  " + " " * len(name) + "  base", [base[k] for k in ks]))
        per = {}
        for (task, seed) in both:
            t = per.setdefault(task, [0, 0, 0])
            t[0] += 1
            t[1] += bool(base[(task, seed)].get("success"))
            t[2] += bool(eps[(task, seed)].get("success"))
        print("  per task (n, base, " + arm + "): " + "  ".join(f"{t} {n}/{b}/{a}" for t, (n, b, a) in per.items()))
        out["arms"][arm] = {"n": len(both), "lost": lost, "gained": won, "mean_change_pts": round(statistics.mean(d), 2),
                            "proxy": rep["variants"]["normal"]["proxy"], "per_task_n_base_arm": per}
    (HERE / f"compare_{tag}.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
