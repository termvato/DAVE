"""Failure miner (track D): classify every failed episode of a dave_eval results JSON by stage, rank the causes.

Stages (first that applies):
  crash     the runner recorded a failure code (policy error, infra)       timeout  act budget exceeded / planning guard
  safety    protective stop ended it (RC_SAFETY_STOP=enforce)
  perceive  fixture not fitted, or a goal part type not seen at all          size     goal part seen as another size of
            the same kind                                                    goal     instruction/goal image read wrong
            (wrong seat, missing goal, unsupported seat)                     decoy    a decoy / non-goal part was planned
  plan      the twin found no plan or planned a failure, policy held         grasp    goal part never moved (progress 0)
  transport part moved but ended outside the seat region                     insert   part in the seat region, not seated
  verify    every goal was met at some point but the success hold failed (displaced, not at rest, or the policy
            believed it was done)
The physical stages come from the engine's incomplete score: s = (15 k + 4.2857 sum(progress)) / n (engine-v2, score.py),
so k (goals met) and the unmet goal's progress (0 = never moved, 1 = inside the seat region) are recovered exactly.

Episode ids: <task>:<seed>:<profile>[:safe]. Per-episode lines come from the policy log kept by dave_eval (last 600
lines per task container), split on the policy's "[perc] instruction:" lines (warmup segments dropped, restarts merged).

Sealed and blind sets are refused (never tune on them; only their totals are reported).

  env -u PYTHONPATH .venv/bin/python tracks/D_eval/fail_mine.py RESULTS.json [MORE.json ...] [--out FILE.md]
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PACK_DIRS = [HERE / "packs_dev", ROOT / "tracks" / "B_data" / "tasks_gen", HERE / "packs_hard" / "packs", HERE / "packs_sweep" / "packs"]
PUBLIC_N = {"bolt_to_tray": 1, "bolt_and_nut_to_fixture": 2}
STAGES = ("crash", "timeout", "safety", "perceive", "size", "goal", "decoy", "plan", "grasp", "transport", "insert",
          "verify", "unknown")
HINT = {
    "crash": "policy exception / runner failure code: read the traceback lines",
    "timeout": "act budget or planning time guard: cap twin planning by remaining steps",
    "safety": "protective stop (>150 N etc.): slower contact, check transit clearance with the held part",
    "perceive": "fixture fit or part detection missed the goal part",
    "size": "part size misclassified (same kind, other size): size measurement / identity lock",
    "goal": "instruction or goal image read wrong (seat, count, washer/on, order)",
    "decoy": "a non-goal part was planned (decoy taken as the goal part: size swap between the two, or modifier read wrong)",
    "plan": "twin found no plan / predicted failure and the policy held",
    "grasp": "goal part never moved: grasp missed or plan never executed",
    "transport": "part moved but ended outside its seat region (dropped, knocked, mis-placed)",
    "insert": "part in the seat region but not seated (tilt, jam, not released)",
    "verify": "policy believed the task done but it was not (goal part lost from view, seat looked occupied), or goals met but not held",
    "unknown": "no log segment for this episode",
}


def spec_for(task: str) -> dict | None:
    for d in PACK_DIRS:
        f = d / f"{task}.json"
        if f.exists():
            return json.loads(f.read_text())
    return None


def split_log(lines: list[str]) -> list[list[str]]:
    """Per-episode segments, oldest first (the first one may be cut by the 600-line tail)."""
    segs, cur = [], []
    for ln in lines:
        if ln.startswith("[perc] instruction:"):
            if cur:
                segs.append(cur)
            cur = [ln]
        elif cur or not segs:
            cur.append(ln)
    if cur:
        segs.append(cur)
    # C's policy re-logs the instruction on every re-survey; an episode's FIRST survey is the one that refines
    # the fixture ("fixture refined" / "fixture refine rejected"), so later segments merge into it
    def fix(seg):
        for x in seg:
            m = re.match(r"\[perc\] fixture \[\s*([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s*\]", x)
            if m:
                return [float(v) for v in m.groups()]
        return None

    out: list[list[str]] = []
    last = None
    for s in segs:
        if not s or not s[0].startswith("[perc] instruction:"):
            continue  # preamble (load lines)
        f = fix(s)
        jump = f is not None and last is not None and (abs(f[0] - last[0]) + abs(f[1] - last[1]) > 0.012
                                                        or abs(f[2] - last[2]) > 0.03)
        first = any(x.startswith("[perc] fixture refine") for x in s) or jump or (f is not None and last is None)
        if f is not None:
            last = f
        if first:
            out.append(s)
        elif out:
            out[-1] += s
        # else: warmup acts or a segment cut by the log tail before the first full episode: dropped
    return out


def _lit(text: str):
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return None


def parse_seg(seg: list[str]) -> dict:
    info = {"goals": None, "goals_last": None, "parts": None, "iou": None, "plans": 0, "plan_fail": 0, "hold": 0,
            "diverged": 0, "errors": 0, "guard": 0, "no_goals": 0, "unsupported": 0, "instruction": None}
    for ln in seg:
        if ln.startswith("[perc] instruction:"):
            m = re.match(r"\[perc\] instruction: (.*) -> (\[.*\])$", ln)
            if m and info["instruction"] is None:
                info["instruction"] = _lit(m.group(1))
                info["mentions"] = _lit(m.group(2))
        elif ln.startswith("[perc] goals "):
            g = _lit(ln[len("[perc] goals "):])
            if info["goals"] is None:
                info["goals"] = g
            info["goals_last"] = g
        elif ln.startswith("[perc] parts "):
            p = _lit(ln[len("[perc] parts "):])
            names = [x[0].split("#")[0] for x in p] if isinstance(p, list) else None
            if info["parts"] is None:
                info["parts"] = names
            info["parts_last"] = names
        elif ln.startswith("[perc] fixture ") and " iou " in ln and info["iou"] is None:
            try:
                info["iou"] = float(ln.rsplit(" iou ", 1)[1])
            except ValueError:
                pass
            if "fixture None" in ln:
                info["iou"] = 0.0
        elif "[agent] twin plan" in ln:
            info["plans"] += 1
            m = re.search(r"twin plan (\[.*?\]): ", ln)
            if m and info.get("planned") is None:
                info["planned"] = _lit(m.group(1))
            if "success False" in ln:
                info["plan_fail"] += 1
            info["last_plan_ok"] = "success True" in ln
        elif "no new twin plan: holding" in ln:
            info["hold"] += 1
        elif "[agent] diverged" in ln:
            info["diverged"] += 1
        elif "script error" in ln or "act error" in ln:
            info["errors"] += 1
        elif "planning time guard" in ln:
            info["guard"] += 1
        elif "[agent] no goals left" in ln or "seats look full" in ln:
            info["no_goals"] += 1
        elif "not supported yet" in ln or "needs the twin: skipped" in ln:
            info["unsupported"] += 1
    return info


def decompose(score: float, n: int) -> tuple[int, float]:
    """engine-v2 incomplete score -> (goals met k, summed progress of the unmet goals)."""
    tot = score * n
    k = int((tot + 1e-6) // 15.0)
    k = min(k, n)
    return k, max(0.0, (tot - 15.0 * k) / (15.0 * 0.2 / 0.7))


def true_goals(spec: dict) -> tuple[list[tuple[str, str]], set[str]]:
    types = {p["id"]: p["part"] for p in spec.get("parts", [])}
    goals = []
    for g in spec.get("goals", []):
        seat = g.get("seat") or ("on" if g.get("on") else None)
        goals.append((types.get(g["part"], g["part"]), seat))
    decoys = {types.get(d["part"], d["part"]) for d in spec.get("decoys") or []}
    return goals, decoys


def classify(ep: dict, info: dict | None, spec: dict | None, task: str) -> tuple[str, str]:
    fc, er = ep.get("failure_code"), ep.get("end_reason")
    if fc == "policy_timeout" or er == "act_budget_exceeded":
        return "timeout", f"{fc or er}"
    if fc:
        return "crash", fc
    if er == "protective_stop":
        f = (ep.get("safety_peaks") or {}).get("tcp_force_n")
        return "safety", f"protective stop, peak TCP force {f:.0f} N" if f else "protective stop"
    if info is None:
        return "unknown", "no log segment"
    if info["errors"]:
        note = f"{info['errors']} policy exceptions (restarted)"
    else:
        note = ""
    if info["guard"]:
        return "timeout", "planning time guard hit"
    n = len(spec["goals"]) if spec else PUBLIC_N.get(task, 1)
    k, prog = decompose(float(ep.get("score") or 0.0), n)
    detail = f"k {k}/{n}, progress {prog:.2f}, plans {info['plans']}" + (f", {note}" if note else "")
    if info["iou"] is not None and info["iou"] < 0.6:
        return "perceive", f"fixture iou {info['iou']:.2f}; " + detail
    if spec:
        tg, decoys = true_goals(spec)
        pg = info["goals"] or []
        ptypes = [g[0] for g in pg if isinstance(g, (list, tuple))]
        seen = info["parts"] or []
        for t, seat in tg:
            if t in ptypes:
                pseat = [g[1] for g in (info.get("planned") or pg) if g[0] == t] or [g[1] for g in pg if g[0] == t]
                if seat and seat != "on" and pseat and not any(str(x).startswith(seat) for x in pseat) and pseat[0] != "on":
                    return "goal", f"{t} planned to {pseat[0]}, task wants {seat}; " + detail
                continue
            kind = t.split("_")[0]
            same_kind = [p for p in ptypes if p.split("_")[0] == kind]
            if same_kind:
                wrong = same_kind[0]
                if wrong in decoys or wrong in seen and t in seen:
                    return "decoy", f"planned {wrong} (the decoy: size swap or modifier misread) instead of {t}; " + detail
                return "size", f"goal part {t} planned as {wrong}; seen {seen}; " + detail
            if t not in seen and not any(p.split("_")[0] == kind for p in seen):
                return "perceive", f"goal part {t} not detected; seen {seen}; " + detail
            if t not in seen:
                return "size", f"goal part {t} seen only as another size; seen {seen}; " + detail
            return "goal", f"goal {t}->{seat} missing from planned goals {pg}; " + detail
        extra = [p for p in ptypes if p not in [t for t, _ in tg]]
        if extra:
            return "decoy", f"planned extra part(s) {extra}; " + detail
    elif not info["goals"]:
        return "goal", "no goals read; " + detail
    if k >= n:
        return "verify", detail
    if info["unsupported"] or (info["hold"] and info["plans"] == info["plan_fail"]):
        return "plan", f"holds {info['hold']}, failed plans {info['plan_fail']}; " + detail
    unmet = n - k
    p = prog / unmet if unmet else 0.0
    if info["no_goals"] and p >= 0.95:
        return "insert", "policy believed done; " + detail
    if info["no_goals"]:
        why = "policy believed done but goal not met"
        if spec:
            gone = [t for t, _ in true_goals(spec)[0] if t not in (info.get("parts_last") or [])]
            if gone:
                why += f" (goal part {gone[0]} not seen in the last survey)"
        if info["plan_fail"]:
            why += f"; twin predicted failure for {info['plan_fail']} plan(s) in this episode"
        return "verify", why + "; " + detail
    if p < 0.02:
        if info["plans"] == 0:
            return "plan", "no plan executed; " + detail
        return "grasp", (f"diverged {info['diverged']}; " if info["diverged"] else "") + detail
    if p < 0.95:
        return "transport", detail
    return "insert", detail


def mine(paths: list[str]) -> tuple[list[dict], dict]:
    rows, meta = [], {"files": [], "episodes": 0, "failed": 0, "builds": set(), "sets": set()}
    for path in paths:
        d = json.loads(Path(path).read_text())
        rep = d["report"]
        if rep.get("set") in ("sealed", "blind"):
            raise SystemExit(f"{path}: set {rep['set']} is for gating only; not mined (report totals only)")
        meta["files"].append(Path(path).name)
        meta["builds"].add(rep["build"])
        meta["sets"].add(rep["set"])
        for r in d["raw"]:
            if not isinstance(r, dict) or not r.get("episodes"):
                continue
            task, safe = r["task"], r.get("safety", False)
            spec = spec_for(task)
            segs = split_log(r.get("policy_log") or [])
            eps = r["episodes"]
            off = len(segs) - len(eps)  # align from the end (the log tail may be cut at the start)
            good = [e for e in eps if e.get("success")]
            ref = statistics.mean(e["score"] for e in good) if good else 95.0
            for i, e in enumerate(eps):
                meta["episodes"] += 1
                if e.get("success"):
                    continue
                meta["failed"] += 1
                j = i + off
                if e.get("log") is not None:  # exact per-episode log (dave_eval runs one seed per runner call)
                    info, j = parse_seg(e["log"]), None
                else:  # older files: split the task's log (approximate)
                    info = parse_seg(segs[j]) if 0 <= j < len(segs) else None
                sp = spec
                if spec and spec.get("variants"):  # the engine picks variant seed % count
                    sp = {**spec, **spec["variants"][int(e["seed"]) % len(spec["variants"])]}
                stage, why = classify(e, info, sp, task)
                weight = 1.0 if task in PUBLIC_N else 1.5
                rows.append({"id": f"{task}:{e['seed']}:{e.get('profile', 'public')}" + (":safe" if safe else ""),
                             "task": task, "build": rep["build"], "safety": safe, "stage": stage, "why": why,
                             "score": round(float(e.get("score") or 0.0), 2), "steps": e.get("steps"),
                             "lost": round((ref - float(e.get("score") or 0.0)) * weight / 8, 2),
                             "force": round((e.get("safety_peaks") or {}).get("tcp_force_n") or 0.0),
                             "instruction": (info or {}).get("instruction"), "align": "exact" if (off == 0 or e.get("log") is not None) else
                             ("tail" if off < 0 else f"+{off}")})
    return rows, meta


def report(rows: list[dict], meta: dict) -> str:
    by = defaultdict(list)
    for r in rows:
        by[r["stage"]].append(r)
    reps_per_task = Counter((r["build"], r["safety"]) for r in rows)
    ranked = sorted(by.items(), key=lambda kv: -sum(x["lost"] for x in kv[1]))
    out = [f"# Failure mining: {', '.join(sorted(meta['builds']))} ({', '.join(sorted(meta['sets']))})", "",
           f"Files: {', '.join(meta['files'])}. Episodes {meta['episodes']}, failed {meta['failed']}. "
           "[measured] stages from engine score decomposition + policy log; "
           "'lost' = contest-total points lost per episode-equivalent (task success mean minus score, x1.5 hidden, /8), "
           "summed. Normal and RC_SAFETY_STOP=enforce episodes both counted (':safe' ids).", "",
           "## Ranked causes", "", "| # | stage | episodes | normal / safe | lost (sum) | tasks | what it means |",
           "|---|---|---|---|---|---|---|"]
    for i, (st, rs) in enumerate(ranked, 1):
        nn = sum(1 for r in rs if not r["safety"])
        tasks = Counter(r["task"] for r in rs).most_common(4)
        out.append(f"| {i} | {st} | {len(rs)} | {nn} / {len(rs) - nn} | {sum(r['lost'] for r in rs):.1f} | "
                   + ", ".join(f"{t} x{c}" for t, c in tasks) + f" | {HINT[st]} |")
    out += ["", "## Episodes by stage", ""]
    for st, rs in ranked:
        out.append(f"### {st} ({len(rs)})")
        for r in sorted(rs, key=lambda x: -x["lost"]):
            out.append(f"- `{r['id']}` score {r['score']} steps {r['steps']} force {r['force']} N: {r['why']}"
                       + (f" | instr {r['instruction']!r}" if r["instruction"] else "")
                       + ("" if r["align"] == "exact" else f" (log align {r['align']})"))
        out.append("")
    _ = reps_per_task
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="+")
    ap.add_argument("--out", default="")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    rows, meta = mine(a.results)
    md = report(rows, meta)
    out = Path(a.out) if a.out else HERE / "results" / f"failures_{'_'.join(sorted(meta['builds']))}.md"
    out.write_text(md + "\n")
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1, default=str))
    print(md.split("## Episodes by stage")[0])
    print("saved", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
