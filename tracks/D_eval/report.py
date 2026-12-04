"""Reports on dave_eval result files (tracks/D_eval/results/*.json), normal variant only. No Modal, no engine.

  python tracks/D_eval/report.py factors RESULT.json [MORE.json ...]   success by start pose, part, table side, ...
  python tracks/D_eval/report.py split RESULT.json                     points lost to failures, precision, speed
  python tracks/D_eval/report.py pair A.json B.json                    build A against build B on the SAME seeds
  python tracks/D_eval/report.py bank                                  every episode that ever failed -> fail_bank.json
  python tracks/D_eval/report.py cal DEV.json HARD.json                the default 'cal' proxy from older dev + hard runs
  python tracks/D_eval/report.py judged --base B.json --cand C.json --anchor sub-25    predicted judged total of C

factors  One line per value of a scene factor, worst first. The factors come from the task definition and the seed
         (start poses as the engine draws them, seeds.py): a task average hides that, say, every leaning M16 fails.
split    Three what-if proxies: every failure finishes like its task's average success; every success has
         precision 1; every success takes half the steps. The gains say which of the three to work on.
pair     Episodes are matched on (task, seed, profile). Only the scenes where exactly one build finishes carry
         information; the sign test gives the probability of a split at least this uneven if the builds were equal.
         Also the mean per-scene score difference with a bootstrap interval, and the seeds to open in the viewer.
judged   The judged total a candidate would get, anchored on a build we have a judged total for: judged(anchor) +
         the candidate's change against that build on the look-alike tasks of each judged task (like_set.json),
         weighted like the contest. Both result files should be `--set like` runs of the same seeds (dev, hard and
         sweep files of one build can be given together instead). The change counts scenes both builds finish,
         because the 24 judged starts are fixed and we finish all of them since sub-24; a finish won or lost
         locally is listed apart with what one judged repetition would cost.
bank     The regression set: (set, task, seed, profile) of every failed episode in every result file (not the
         sealed and blind sets). Replay it for a new build: `modal run tracks/D_eval/dave_eval.py --set SET --bank`.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import seeds as strat  # noqa: E402

RESULTS = HERE / "results"
PUBLIC_TASKS = HERE.parents[1] / "reality-check-contestant-pack/reality-check-practice/engine/rc_engine/assets/tasks"
PUBLIC = ("bolt_to_tray", "bolt_and_nut_to_fixture")
GROUPS = ("H1", "H2", "H3", "H4")


def load(path: str) -> tuple[dict, list[dict]]:
    """(report, episodes of the normal variant with task group and set added)."""
    d = json.loads(Path(path).read_text())
    rep = d["report"]
    tasks = rep["variants"]["normal"]["tasks"]
    eps = []
    for r in d["raw"]:
        if not isinstance(r, dict) or r.get("safety") or "episodes" not in r:
            continue
        for e in r["episodes"]:
            eps.append({**e, "group": tasks[e["task"]]["group"], "set": rep["set"]})
    return rep, eps


def spec_path(set_name: str, task: str) -> Path | None:
    for f in (PUBLIC_TASKS / f"{task}.json", HERE / f"packs_{set_name}" / f"{task}.json",
              HERE / f"packs_{set_name}" / "packs" / f"{task}.json", HERE.parent / "B_data" / "tasks_gen" / f"{task}.json"):
        if f.exists():
            return f
    return None


def spec(set_name: str, task: str) -> dict:
    f = spec_path(set_name, task)
    if f is None:
        raise FileNotFoundError(f"no task definition for {task} of set {set_name}")
    return json.loads(f.read_text())


def proxy(scores: dict[str, list[float]], group_of: dict[str, str]) -> float:
    m = {t: statistics.mean(x) for t, x in scores.items()}
    grp = [statistics.mean(v) for g in GROUPS if (v := [m[t] for t in m if group_of[t] == g])]
    return (sum(m[t] for t in PUBLIC) + 1.5 * sum(grp) * 4 / len(grp)) / 8


# ------------------------------------------------------------------------------------------------------- factors
def episode_factors(e: dict) -> dict[str, list[str]]:
    task = spec(e["set"], e["task"])
    scenes = task.get("variants") or [task]
    sig = strat.signature(task, e["seed"])
    scene = scenes[sig[0]]
    parts = {p["id"]: p for p in scene["parts"]}
    goals = [parts[g["part"]] for g in scene["goals"]]
    poses = [f"{p['part']} {pose}" for p, pose in zip(goals, sig[1:])]
    hard = sorted({pose for pose in sig[1:] if pose != "lying"})
    return {"start pose": [" + ".join(hard) if hard else "all lying"],
            "goal part and pose": poses,
            "goal part": [p["part"] for p in goals],
            "seat": [g["seat"] if "seat" in g else "on " + g.get("on", "?") for g in scene["goals"]],
            "placements": [str(len(scene["goals"]))],
            "ordered": [str(bool(task.get("ordered")))],
            "decoys": [str(len(scene.get("decoys", [])))],
            "table side": sorted({"+y" if p["spawn"]["xy"][1] > 0 else "-y" for p in goals}),
            "variation": ["wide" if e["profile"] == "eval" else "public"],
            "group": [e["group"]]}


def factors(paths: list[str]) -> None:
    table: dict[tuple[str, str], list[dict]] = defaultdict(list)
    n = 0
    for path in paths:
        for e in load(path)[1]:
            n += 1
            for factor, values in episode_factors(e).items():
                for v in values:
                    table[(factor, v)].append(e)
    print(f"{n} episodes from {len(paths)} file(s). An episode with two goal parts counts under each part.\n")
    print(f"{'factor':20s} {'value':28s} {'n':>4s} {'finished':>9s} {'rate':>5s} {'points':>7s}")
    last = None
    for (factor, v), eps in sorted(table.items(), key=lambda kv: (kv[0][0], sum(e["success"] for e in kv[1]) / len(kv[1]))):
        if factor != last:
            print()
            last = factor
        k = sum(1 for e in eps if e["success"])
        print(f"{factor:20s} {v:28s} {len(eps):4d} {k:9d} {k / len(eps):5.2f} {statistics.mean(e['score'] for e in eps):7.1f}")


# --------------------------------------------------------------------------------------------------------- split
def split(path: str) -> None:
    rep, eps = load(path)
    group_of = {e["task"]: e["group"] for e in eps}
    good = [e for e in eps if e["success"]]
    overall = statistics.mean(e["score"] for e in good)
    by_task: dict[str, list[dict]] = defaultdict(list)
    for e in eps:
        by_task[e["task"]].append(e)

    def total(score) -> float:
        return proxy({t: [score(e, x) for e in x] for t, x in by_task.items()}, group_of)

    def finished(e: dict, task_eps: list[dict]) -> float:
        ok = [x["score"] for x in task_eps if x["success"]]
        return e["score"] if e["success"] else (statistics.mean(ok) if ok else overall)

    def precise(e: dict, _x) -> float:
        return 75 + 10 * math.log2(1200 / e["steps"]) if e["success"] else e["score"]

    def fast(e: dict, _x) -> float:
        return e["score"] + 10 * e["quality"] if e["success"] else e["score"]

    base = total(lambda e, _x: e["score"])
    print(f"{rep['build']} [{rep['set']}]: proxy {base:.2f}; {len(good)}/{len(eps)} episodes finished; on finished "
          f"episodes: precision {statistics.mean(e['quality'] for e in good):.2f}, "
          f"{statistics.mean(e['steps'] for e in good):.0f} steps ({statistics.mean(e['steps'] for e in good) / 20:.1f} s)\n")
    for label, fn in (("every failure finishes like its task's average success", finished),
                      ("every finished episode has precision 1.0", precise),
                      ("every finished episode takes half the steps", fast)):
        print(f"  if {label:58s} proxy {total(fn):6.2f}  ({total(fn) - base:+.2f})")
    print("\nper task (finished/n, precision, steps on finished episodes, gain on the task's points from each what-if):")
    for t, x in sorted(by_task.items(), key=lambda kv: statistics.mean(e["score"] for e in kv[1])):
        ok = [e for e in x if e["success"]]
        pts = statistics.mean(e["score"] for e in x)
        gains = [statistics.mean(fn(e, x) for e in x) - pts for fn in (finished, precise, fast)]
        q = f"{statistics.mean(e['quality'] for e in ok):.2f}" if ok else "  - "
        st = f"{statistics.mean(e['steps'] for e in ok):4.0f}" if ok else "   -"
        print(f"  {group_of[t]:6s} {t:26s} {len(ok)}/{len(x)}  Q {q}  steps {st}  {pts:6.1f} pts"
              f"   finish {gains[0]:+5.1f}  precision {gains[1]:+5.1f}  speed {gains[2]:+5.1f}")


# ---------------------------------------------------------------------------------------------------------- pair
def sign_test(a: int, b: int) -> float:
    """Two-sided probability of a split at least as uneven as a against b under a fair coin."""
    n, k = a + b, min(a, b)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def pair(path_a: str, path_b: str) -> None:
    (ra, ea), (rb, eb) = load(path_a), load(path_b)
    key = lambda e: (e["task"], e["seed"], e["profile"])  # noqa: E731
    a, b = {key(e): e for e in ea}, {key(e): e for e in eb}
    both = sorted(set(a) & set(b))
    print(f"A = {Path(path_a).name}\nB = {Path(path_b).name}")
    print(f"{len(both)} matched episodes (A has {len(a)}, B has {len(b)}).")
    if not both:
        raise SystemExit("No shared (task, seed, profile): run both builds with the same set and seed setting.")
    only_a = [k for k in both if a[k]["success"] and not b[k]["success"]]
    only_b = [k for k in both if b[k]["success"] and not a[k]["success"]]
    n_both = sum(1 for k in both if a[k]["success"] and b[k]["success"])
    print(f"\n  both finish {n_both}   only A finishes {len(only_a)}   only B finishes {len(only_b)}   "
          f"neither {len(both) - n_both - len(only_a) - len(only_b)}")
    print(f"  sign test: a split this uneven has probability {sign_test(len(only_a), len(only_b)):.3f} if A and B were equal")
    diffs = [b[k]["score"] - a[k]["score"] for k in both]
    rng = random.Random(0)
    boot = sorted(statistics.mean(rng.choices(diffs, k=len(diffs))) for _ in range(4000))
    print(f"  mean score difference B - A per episode: {statistics.mean(diffs):+.2f} points "
          f"[95 % {boot[100]:+.2f}, {boot[3899]:+.2f}] (unweighted over matched episodes, not the proxy)")
    for label, keys, win, lose in (("only A finishes", only_a, a, b), ("only B finishes", only_b, b, a)):
        print(f"\n{label}:")
        for k in keys:
            print(f"  {k[0]:26s} seed {k[1]:<11d} {'wide' if k[2] == 'eval' else 'public':6s} "
                  f"{win[k]['score']:6.1f} vs {lose[k]['score']:5.1f}")


# ---------------------------------------------------------------------------------------------------------- bank
def bank(out: Path) -> None:
    found: dict[str, dict[str, dict[str, set[int]]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(set)))
    files = 0
    for f in sorted(RESULTS.glob("*.json")):
        d = json.loads(f.read_text())
        if "report" not in d or d["report"].get("noise"):  # other tools' files; noisy runs are not regressions
            continue
        if d["report"]["set"] in ("sealed", "blind"):  # those sets stay hidden from tuning: no seeds in the repo
            continue
        files += 1
        for e in load(str(f))[1]:
            if not e["success"]:
                found[e["set"]][e["task"]][e.get("profile", "public")].add(e["seed"])
    doc = {s: {t: {p: sorted(x) for p, x in sorted(pr.items())} for t, pr in sorted(ts.items())}
           for s, ts in sorted(found.items())}
    out.write_text(json.dumps(doc, indent=1))
    for s, ts in doc.items():
        print(f"{s:9s} {sum(len(x) for pr in ts.values() for x in pr.values()):4d} failed episodes over {len(ts)} tasks")
    print(f"from {files} result files -> {out}")


# ----------------------------------------------------------------------------------------------------------- cal
def cal(dev_path: str, hard_path: str) -> None:
    """The default 'cal' proxy from a dev run and a hard run of the same build (same seeds as a --set cal run)."""
    comp = json.loads((HERE / "cal_set.json").read_text())["groups"]
    scores: dict[str, list[float]] = defaultdict(list)
    for path in (dev_path, hard_path):
        for e in load(path)[1]:
            scores[e["task"]].append(e["score"])
    public = [e for e in load(dev_path)[1] if e["task"] in PUBLIC]
    scores.update({t: [e["score"] for e in public if e["task"] == t] for t in PUBLIC})
    group_of = {t: g for g, v in comp.items() for t in v["tasks"]} | {t: "public" for t in PUBLIC}
    keep = {t: x for t, x in scores.items() if t in group_of}
    rng = random.Random(0)
    boot = sorted(proxy({t: rng.choices(x, k=len(x)) for t, x in keep.items()}, group_of) for _ in range(2000))
    print(f"cal proxy {proxy(keep, group_of):.2f} [95 % {boot[50]:.2f}, {boot[1949]:.2f}]   "
          + "  ".join(f"{g} {statistics.mean(statistics.mean(keep[t]) for t in v['tasks']):.1f}" for g, v in comp.items())
          + f"  public {statistics.mean(keep[PUBLIC[0]]):.1f} / {statistics.mean(keep[PUBLIC[1]]):.1f}")


# -------------------------------------------------------------------------------------------------------- judged
WEIGHT = {**{t: 1 / 8 for t in PUBLIC}, **{g: 1.5 / 8 for g in GROUPS}}


def judged_change(base: list[dict], cand: list[dict], groups: dict[str, list[str]], draws: int = 0) -> dict:
    """Change of the judged total expected from candidate against base: per judged task (the two public tasks and
    the look-alike group of each hidden one), the mean score difference over scenes both builds finish (a group =
    mean of its tasks), times the contest weight. 'flips' = finishes won minus lost. draws > 0 adds a 95 % interval
    (matched scenes resampled within each task)."""
    key = lambda e: (e["task"], e["seed"], e["profile"])  # noqa: E731
    a, b = {key(e): e for e in base}, {key(e): e for e in cand}
    rows_tasks = {**{t: [t] for t in PUBLIC}, **groups}
    diffs: dict[str, list[float]] = {}
    rows = {}
    for row, tasks in rows_tasks.items():
        flips = 0
        for t in tasks:
            ks = [k for k in a if k in b and k[0] == t]
            diffs[t] = [b[k]["score"] - a[k]["score"] for k in ks if a[k]["success"] and b[k]["success"]]
            flips += sum(b[k]["success"] - a[k]["success"] for k in ks)
            if not diffs[t]:
                raise SystemExit(f"no scene of {t} finished by both builds on the same seed")
        rows[row] = {"change": statistics.mean(statistics.mean(diffs[t]) for t in tasks), "flips": flips,
                     "n": sum(len(diffs[t]) for t in tasks)}

    def total(d: dict[str, list[float]]) -> float:
        return sum(WEIGHT[row] * statistics.mean(statistics.mean(d[t]) for t in tasks) for row, tasks in rows_tasks.items())

    out = {"rows": rows, "total": total(diffs)}
    if draws:
        rng = random.Random(0)
        boot = sorted(total({t: rng.choices(x, k=len(x)) for t, x in diffs.items()}) for _ in range(draws))
        out["interval95"] = [boot[int(0.025 * draws)], boot[int(0.975 * draws) - 1]]
    return out


def judged(base: list[str], cand: list[str], anchor: str) -> None:
    table = json.loads((HERE / "judged.json").read_text())["builds"]
    groups = json.loads((HERE / "like_set.json").read_text())["groups"]
    out = judged_change([e for f in base for e in load(f)[1]], [e for f in cand for e in load(f)[1]], groups, draws=4000)
    j = table[anchor]["total"]
    lo, hi = out["interval95"]
    print(f"base = {', '.join(Path(f).name for f in base)} (judged as {anchor}: {j:.2f})\ncand = {', '.join(Path(f).name for f in cand)}")
    for row, r in out["rows"].items():
        note = f"   finishes {r['flips']:+d} locally: one judged repetition of this task is worth {WEIGHT[row] * 22:.1f} on the total" if r["flips"] else ""
        print(f"  {row:24s} {r['change']:+6.2f} points over {r['n']:3d} scenes both finish -> {WEIGHT[row] * r['change']:+.2f} on the total{note}")
    print(f"predicted judged total {j + out['total']:.2f} [95 % {j + lo:.2f}, {j + hi:.2f}]   change {out['total']:+.2f} "
          f"[{lo:+.2f}, {hi:+.2f}]\n(local sampling noise only; the fixed judged scenes add their own, see docs/team/TOOLS.md)")


def headline(eps: list[dict], groups: dict[str, list[str]], cal: dict) -> float:
    """The one number we report for a build: an estimate of its judged total. Per task: mean of the episode scores
    minus cal["sd"] standard deviations (uneven episodes are what costs on the judge's 4 fixed starts); a judged row
    is the mean of its tasks; contest weights; then the straight line cal["intercept"] + cal["slope"] * x."""
    scores: dict[str, list[float]] = defaultdict(list)
    for e in eps:
        scores[e["task"]].append(e["score"])
    rows = {**{t: [t] for t in PUBLIC}, **groups}
    x = sum(WEIGHT[r] * statistics.mean(statistics.mean(scores[t]) - cal["sd"] * statistics.pstdev(scores[t]) for t in ts)
            for r, ts in rows.items())
    return cal["intercept"] + cal["slope"] * x


def headline_fit() -> None:
    """Refit the straight line of headline.json on its listed builds (result file per judged build) and print each
    build's headline next to its judged total, with the error when that build is left out of the fit."""
    path = HERE / "headline.json"
    cal = json.loads(path.read_text())
    judged_total = {b: j["total"] for b, j in json.loads((HERE / "judged.json").read_text())["builds"].items()}
    groups = json.loads((HERE / "like_set.json").read_text())["groups"]
    builds = sorted(cal["fitted_on"])
    x = [headline(load(str(HERE / "results" / cal["fitted_on"][b]))[1], groups, {"sd": cal["sd"], "intercept": 0.0, "slope": 1.0})
         for b in builds]
    y = [judged_total[b] for b in builds]

    def line(xs: list[float], ys: list[float]) -> tuple[float, float]:
        mx, my = statistics.mean(xs), statistics.mean(ys)
        slope = sum((a - mx) * (b - my) for a, b in zip(xs, ys)) / sum((a - mx) ** 2 for a in xs)
        return my - slope * mx, slope

    cal["intercept"], cal["slope"] = line(x, y)
    path.write_text(json.dumps(cal, indent=1) + "\n")
    print(f"headline = {cal['intercept']:.2f} + {cal['slope']:.3f} x weighted (task mean - {cal['sd']} standard deviations), {len(builds)} builds")
    for i, b in enumerate(builds):
        ic, sl = line(x[:i] + x[i + 1:], y[:i] + y[i + 1:])
        print(f"  {b}: headline {cal['intercept'] + cal['slope'] * x[i]:6.2f}   judged {y[i]:6.2f}   left out of the fit: {ic + sl * x[i] - y[i]:+.2f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("factors").add_argument("files", nargs="+")
    sub.add_parser("split").add_argument("file")
    p = sub.add_parser("pair")
    p.add_argument("a")
    p.add_argument("b")
    sub.add_parser("bank").add_argument("--out", type=Path, default=HERE / "fail_bank.json")
    p = sub.add_parser("cal")
    p.add_argument("dev")
    p.add_argument("hard")
    p = sub.add_parser("judged")
    p.add_argument("--base", nargs="+", required=True)
    p.add_argument("--cand", nargs="+", required=True)
    p.add_argument("--anchor", required=True, help="the build of judged.json that --base is")
    sub.add_parser("headline").add_argument("files", nargs="+")
    sub.add_parser("headline-fit")
    args = ap.parse_args()
    if args.cmd == "headline-fit":
        return headline_fit()
    if args.cmd == "headline":
        cal = json.loads((HERE / "headline.json").read_text())
        groups = json.loads((HERE / "like_set.json").read_text())["groups"]
        return print(f"headline (estimated judged total) {headline([e for f in args.files for e in load(f)[1]], groups, cal):.2f}")
    if args.cmd == "judged":
        return judged(args.base, args.cand, args.anchor)
    if args.cmd == "cal":
        return cal(args.dev, args.hard)
    if args.cmd == "factors":
        factors(args.files)
    elif args.cmd == "split":
        split(args.file)
    elif args.cmd == "pair":
        pair(args.a, args.b)
    else:
        bank(args.out)


if __name__ == "__main__":
    main()
