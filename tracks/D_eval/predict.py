"""Predict the JUDGED contest total of a build from dave_eval results, calibrated on our judged submissions (track D).

Model (fit per evaluation set, normal runs only; judging does not enforce the safety stop):
  public task  -> judged public = local public points (pooled episodes)
  hidden, --model:
    logit  (default) judged success share q = sigmoid(alpha + beta * logit(local hidden-like success share)),
           judged hidden mean = q * S_SUCCESS (success = episode score >= 70). Fits the convex jump of sub-05.
    origin judged hidden mean = a * local hidden-like mean points      affine  = a * local + b
  total        = (pub1 + pub2 + 1.5 * 4 * hidden_pred) / 8
Every model also prints leave-one-out errors over the judged builds (fit on the others, predict the one left out).
Interval: bootstrap over episodes (within each task) of BOTH the candidate's and the calibration builds' results,
so the fit's own noise is included. Judged numbers carry their own 4-rep noise, not modelled (stated in the output).

  env -u PYTHONPATH .venv/bin/python tracks/D_eval/predict.py --set hard --cand sub-05 [--cal sub-03,sub-04]
Results JSONs are found as tracks/D_eval/results/<build>_<set>_r4*.json (newest valid one; normal variant).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
JUDGED = {  # judged leaderboard results (STATUS.md / feed): total, public, hidden 1-4
    "sub-03": {"total": 14.80, "bolt_to_tray": 104.6, "bolt_and_nut_to_fixture": 4.4, "hidden": [0.0, 1.9, 0.0, 4.4]},
    "sub-04": {"total": 31.06, "bolt_to_tray": 103.5, "bolt_and_nut_to_fixture": 64.4,
               "hidden": [19.6, 3.7, 24.8, 5.6]},
    "sub-05": {"total": 52.40, "bolt_to_tray": 104.08, "bolt_and_nut_to_fixture": 62.37,
               "hidden": [60.44, 3.67, 41.88, 62.52]},
    "sub-08": {"total": 71.39, "bolt_to_tray": 102.76, "bolt_and_nut_to_fixture": 46.48,
               "hidden": [81.34, 94.00, 61.24, 44.68]},
    "sub-10": {"total": 79.89, "bolt_to_tray": 102.76, "bolt_and_nut_to_fixture": 64.31,
               "hidden": [81.34, 94.00, 61.24, 78.10]},
}
JUDGED["sub08"] = JUDGED["sub-08"]  # the 8-repetition files of that build are named sub08_*
S_SUCCESS = 95.0  # typical points of a finished hidden episode (judged q = hidden mean / S_SUCCESS)
PUBLIC = ("bolt_to_tray", "bolt_and_nut_to_fixture")


def _valid(build: str, set_name: str) -> list[tuple[Path, dict]]:
    out = []
    for f in sorted((HERE / "results").glob(f"{build}_{set_name}_r*.json"), key=lambda p: p.stat().st_mtime,
                    reverse=True):
        if "_cam" in f.name or "_phr-" in f.name:  # camera-jitter and reworded-instruction columns
            continue
        d = json.loads(f.read_text())
        if d["report"].get("noise") or d["report"].get("seeds") in ("only", "bank"):  # noise column, partial replays
            continue
        v = d["report"]["variants"].get("normal")
        if v and not v["errors"]:
            out.append((f, d))
    return out


def _tasks(d: dict) -> dict:
    v = d["report"]["variants"]["normal"]
    groups = {t: x["group"] for t, x in v["tasks"].items()}
    return {r["task"]: {"group": groups.get(r["task"]), "scores": [float(e["score"]) for e in r["episodes"]]}
            for r in d["raw"] if isinstance(r, dict) and r.get("episodes") and not r.get("safety")}


def load(build: str, set_name: str, pool_sets: tuple[str, ...] = ()) -> dict:
    """task -> {"group", "scores"}: hidden-like tasks from the newest valid file of the set that has them; public
    episodes pooled over every valid file of this set and of pool_sets (public tasks are the same in every set)."""
    files = _valid(build, set_name)
    hid = next(((f, d) for f, d in files if any(t not in PUBLIC for t in _tasks(d))), None)
    if hid is None:
        raise SystemExit(f"no valid normal results with hidden-like tasks for {build} on set {set_name}")
    out = {t: x for t, x in _tasks(hid[1]).items() if t not in PUBLIC}
    names = [hid[0].name]
    pub = {t: [] for t in PUBLIC}
    for sname in (set_name, *pool_sets):
        for f, d in _valid(build, sname):
            tk = _tasks(d)
            if all(t in tk for t in PUBLIC):
                for t in PUBLIC:
                    pub[t] += tk[t]["scores"]
                if f.name not in names:
                    names.append(f.name)
            if sname != set_name:
                break  # newest file only from the pooled sets
    for t in PUBLIC:
        out[t] = {"group": "public", "scores": pub[t]}
    return {"file": " + ".join(names), "tasks": out, "n_pub": len(pub[PUBLIC[1]])}


def stats(tasks: dict, rng: random.Random | None = None, feature: str = "points") -> tuple[float, float, float]:
    """(pub1, pub2, hidden-like feature averaged over groups): feature 'points' = mean score, 'success' = share of
    episodes scoring >= 70. Optionally on an episode bootstrap resample."""
    def m(sc, f="points"):
        if rng:
            sc = [rng.choice(sc) for _ in sc]
        return statistics.mean(sc) if f == "points" else sum(1 for v in sc if v >= 70) / len(sc)
    pub = [m(tasks[t]["scores"]) for t in PUBLIC]
    grp: dict[str, list[float]] = {}
    for t, x in tasks.items():
        if t not in PUBLIC:
            grp.setdefault(x["group"], []).append(m(x["scores"], feature))
    return pub[0], pub[1], statistics.mean(statistics.mean(v) for v in grp.values())


def _logit(p: float) -> float:
    p = min(max(p, 0.01), 0.99)
    return math.log(p / (1 - p))


def fit(model: str, xs: list[float], ys: list[float]):
    """Returns f(x) -> judged hidden mean."""
    if model == "logit":
        lx = [_logit(x) for x in xs]
        ly = [_logit(y / S_SUCCESS) for y in ys]
        a, b = _ls(lx, ly)
        return lambda x: S_SUCCESS / (1 + math.exp(-(a * _logit(x) + b)))
    if model == "affine":
        a, b = _ls(xs, ys)
        return lambda x: max(0.0, a * x + b)
    sxx = sum(x * x for x in xs)
    a = sum(x * y for x, y in zip(xs, ys)) / sxx if sxx else 0.0
    return lambda x: a * x


def _ls(xs, ys):
    if len(xs) < 2:
        return 0.0, statistics.mean(ys)
    mx, my = statistics.mean(xs), statistics.mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    a = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx else 0.0
    return a, my - a * mx


def total(p1: float, p2: float, h: float) -> float:
    return (p1 + p2 + 6.0 * h) / 8.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="hard")
    ap.add_argument("--cand", required=True, help="comma list of builds to predict")
    ap.add_argument("--cal", default=",".join(b for b in JUDGED if b != "sub-08"))  # sub-08 files are sub08_*
    ap.add_argument("--model", default="logit", choices=("logit", "origin", "affine"))
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--bar", type=float, default=max(j["total"] for j in JUDGED.values()), help="best judged total")
    ap.add_argument("--pool", default="dev", help="other sets whose newest valid file adds public episodes ('' = none)")
    a = ap.parse_args()
    feat = "success" if a.model == "logit" else "points"
    pool = tuple(x for x in a.pool.split(",") if x)
    cal = {b: load(b, a.set, pool) for b in a.cal.split(",")}
    lines = [f"Judged-score prediction, set '{a.set}', model {a.model}, calibration "
             + ", ".join(f"{b} ({c['file']})" for b, c in cal.items())]
    xs, ys, pubs = [], [], []
    for b, c in cal.items():
        p1, p2, h = stats(c["tasks"], feature=feat)
        j = JUDGED[b]
        xs.append(h)
        ys.append(statistics.mean(j["hidden"]))
        pubs.append((p1, p2))
        lines.append(f"  cal {b}: local pub {p1:.1f} / {p2:.1f} (judged {j['bolt_to_tray']} / {j['bolt_and_nut_to_fixture']}), "
                     f"local hidden-like {feat} {h:.3f} -> judged hidden mean {ys[-1]:.2f} (total {j['total']})")
    f = fit(a.model, xs, ys)
    for (b, (p1, p2), x, y) in zip(cal, pubs, xs, ys):
        pred = total(p1, p2, f(x))
        lines.append(f"  in-sample {b}: predicted {pred:.2f} vs judged {JUDGED[b]['total']} ({pred - JUDGED[b]['total']:+.2f})")
    if len(xs) >= 3:  # leave-one-out
        errs = []
        for i, b in enumerate(cal):
            fi = fit(a.model, xs[:i] + xs[i + 1:], ys[:i] + ys[i + 1:])
            pred = total(*pubs[i], fi(xs[i]))
            errs.append(pred - JUDGED[b]["total"])
            lines.append(f"  leave-one-out {b}: predicted {pred:.2f} vs judged {JUDGED[b]['total']} ({errs[-1]:+.2f})")
        lines.append(f"  leave-one-out RMS {math.sqrt(statistics.mean(e * e for e in errs)):.2f}")
    rng = random.Random(7)
    for cand in a.cand.split(","):
        cd = load(cand, a.set, pool)
        p1, p2, h = stats(cd["tasks"], feature=feat)
        point = total(p1, p2, f(h))
        boots = []
        for _ in range(a.boot):
            bx = [stats(c["tasks"], rng, feat)[2] for c in cal.values()]
            fb = fit(a.model, bx, ys)
            q1, q2, qh = stats(cd["tasks"], rng, feat)
            boots.append(total(q1, q2, fb(qh)))
        boots.sort()
        lo80, hi80 = boots[int(0.1 * len(boots))], boots[int(0.9 * len(boots))]
        lo95, hi95 = boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots))]
        p_above = sum(1 for v in boots if v > a.bar) / len(boots)
        lines.append(f"  PREDICT {cand} ({cd['file']}; {cd['n_pub']} public eps/task): local pub {p1:.1f} / {p2:.1f}, "
                     f"hidden-like {feat} {h:.3f} -> judged total {point:.2f} [80 % {lo80:.1f}-{hi80:.1f}; "
                     f"95 % {lo95:.1f}-{hi95:.1f}], P(> {a.bar}) {p_above:.0%}")
    lines.append("  [measured] local scores; [inference] the map. Judged numbers are 4 reps per task (not modelled).")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
