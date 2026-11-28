"""Predict the JUDGED contest total of a build from dave_eval results, calibrated on our judged submissions (track D).

Model (fit per evaluation set, normal runs only; judging does not enforce the safety stop):
  public task  -> judged public = local public points (residuals printed)
  hidden       -> judged hidden mean = a * local hidden-like mean (+ b with --affine), fit on the calibration builds
  total        = (pub1 + pub2 + 1.5 * 4 * hidden_pred) / 8
Interval: bootstrap over episodes (within each task) of BOTH the candidate's and the calibration builds' results,
so the fit's own noise is included. Judged numbers carry their own 4-rep noise, not modelled (stated in the output).

  env -u PYTHONPATH .venv/bin/python tracks/D_eval/predict.py --set hard --cand sub-05 [--cal sub-03,sub-04]
Results JSONs are found as tracks/D_eval/results/<build>_<set>_r4*.json (newest valid one; normal variant).
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
JUDGED = {  # judged leaderboard results (STATUS.md / feed): total, public, hidden 1-4
    "sub-03": {"total": 14.80, "bolt_to_tray": 104.6, "bolt_and_nut_to_fixture": 4.4, "hidden": [0.0, 1.9, 0.0, 4.4]},
    "sub-04": {"total": 31.06, "bolt_to_tray": 103.5, "bolt_and_nut_to_fixture": 64.4,
               "hidden": [19.6, 3.7, 24.8, 5.6]},
}
PUBLIC = ("bolt_to_tray", "bolt_and_nut_to_fixture")


def _valid(build: str, set_name: str) -> list[tuple[Path, dict]]:
    out = []
    for f in sorted((HERE / "results").glob(f"{build}_{set_name}_r*.json"), key=lambda p: p.stat().st_mtime,
                    reverse=True):
        if "_cam" in f.name:
            continue
        d = json.loads(f.read_text())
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


def stats(tasks: dict, rng: random.Random | None = None) -> tuple[float, float, float]:
    """(pub1, pub2, hidden-like mean over groups), optionally on an episode bootstrap resample."""
    def m(sc):
        if rng:
            sc = [rng.choice(sc) for _ in sc]
        return statistics.mean(sc)
    pub = [m(tasks[t]["scores"]) for t in PUBLIC]
    grp: dict[str, list[float]] = {}
    for t, x in tasks.items():
        if t not in PUBLIC:
            grp.setdefault(x["group"], []).append(m(x["scores"]))
    return pub[0], pub[1], statistics.mean(statistics.mean(v) for v in grp.values())


def fit(xs: list[float], ys: list[float], affine: bool) -> tuple[float, float]:
    if affine and len(xs) >= 2:
        mx, my = statistics.mean(xs), statistics.mean(ys)
        sxx = sum((x - mx) ** 2 for x in xs)
        a = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx else 0.0
        return a, my - a * mx
    sxx = sum(x * x for x in xs)
    return (sum(x * y for x, y in zip(xs, ys)) / sxx if sxx else 0.0), 0.0


def total(p1: float, p2: float, h: float) -> float:
    return (p1 + p2 + 6.0 * h) / 8.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="hard")
    ap.add_argument("--cand", required=True, help="comma list of builds to predict")
    ap.add_argument("--cal", default="sub-03,sub-04")
    ap.add_argument("--affine", action="store_true")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--bar", type=float, default=31.06, help="best judged total so far")
    ap.add_argument("--pool", default="dev", help="other sets whose newest valid file adds public episodes ('' = none)")
    a = ap.parse_args()
    pool = tuple(x for x in a.pool.split(",") if x)
    cal = {b: load(b, a.set, pool) for b in a.cal.split(",")}
    lines = [f"Judged-score prediction, set '{a.set}', calibration {', '.join(f'{b} ({c['file']})' for b, c in cal.items())}"]
    xs, ys = [], []
    for b, c in cal.items():
        p1, p2, h = stats(c["tasks"])
        j = JUDGED[b]
        xs.append(h)
        ys.append(statistics.mean(j["hidden"]))
        lines.append(f"  cal {b}: local pub {p1:.1f} / {p2:.1f} (judged {j['bolt_to_tray']} / {j['bolt_and_nut_to_fixture']}), "
                     f"hidden-like mean {h:.2f} (judged hidden mean {ys[-1]:.2f}), raw proxy {total(p1, p2, h):.2f} "
                     f"(judged {j['total']})")
    ah, bh = fit(xs, ys, a.affine)
    lines.append(f"  fit: judged hidden mean = {ah:.3f} x local{'' if not a.affine else f' + {bh:.2f}'}")
    for b, c, x, y in zip(cal, cal.values(), xs, ys):
        p1, p2, _ = stats(c["tasks"])
        pred = total(p1, p2, ah * x + bh)
        lines.append(f"  residual {b}: predicted {pred:.2f} vs judged {JUDGED[b]['total']} ({pred - JUDGED[b]['total']:+.2f}); "
                     f"hidden {ah * x + bh:.2f} vs {y:.2f}")
    rng = random.Random(7)
    for cand in a.cand.split(","):
        cd = load(cand, a.set, pool)
        p1, p2, h = stats(cd["tasks"])
        point = total(p1, p2, ah * h + bh)
        boots = []
        for _ in range(a.boot):
            bx = [stats(c["tasks"], rng)[2] for c in cal.values()]
            aa, bb = fit(bx, ys, a.affine)
            q1, q2, qh = stats(cd["tasks"], rng)
            boots.append(total(q1, q2, aa * qh + bb))
        boots.sort()
        lo80, hi80 = boots[int(0.1 * len(boots))], boots[int(0.9 * len(boots))]
        lo95, hi95 = boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots))]
        p_above = sum(1 for v in boots if v > a.bar) / len(boots)
        lines.append(f"  PREDICT {cand} ({cd['file']}; {cd['n_pub']} public episodes per task): local pub {p1:.1f} / {p2:.1f}, hidden-like {h:.2f} -> judged total "
                     f"{point:.2f} [80 % {lo80:.1f}-{hi80:.1f}; 95 % {lo95:.1f}-{hi95:.1f}], P(> {a.bar}) {p_above:.0%}")
    lines.append("  [measured] local scores; [inference] the map. Judged numbers are 4 reps per task (not modelled).")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
