"""Split a bolt's offset from the true hole axis at release into (a) the hole position the policy believes (believed
fixture pose against the true one, at that bore) and (b) the rest (bolt against where the policy wants it).
usage: tap_split.py TAP_RUN_DIR RESULT_FILE_GLOB   (policy logs come from the result file: same build, seeds, GPU model)"""
import json, re, math, glob, sys, statistics as st
import numpy as np
from pathlib import Path
DIMS = {"bolt_m30x100": (0.100, 0.0187), "bolt_m24x70": (0.070, 0.015), "bolt_m16x50": (0.050, 0.010)}
BORE = {"bore_m30": (0.0072, -0.0825), "bore_m24": (0.0072, 0.0860), "bore_m16": (0.0072, 0.0035)}
NUM = r"([-+]?\d*\.?\d+(?:e[-+]?\d+)?)"
def R3(a): return np.asarray(a, float).reshape(3, 3)
def pts(part, pid):
    L, hh = DIMS[pid]; pos, R = np.asarray(part[0], float), R3(part[1]); ax = R[:, 0]
    return {"tip": pos - ax * 0.5 * (L + hh), "under": pos + ax * 0.5 * (L - hh), "axis": ax}
def seat_world(fx, loc):
    c, s = math.cos(fx[2]), math.sin(fx[2])
    return np.array([fx[0] + c * loc[0] - s * loc[1], fx[1] + s * loc[0] + c * loc[1]])
def beliefs(ep):
    """every fixture pose the log reports, in order, with its source"""
    out = []
    for l in ep:
        if l.startswith("[agent] twin plan"):
            out.append(("PLAN", None))
        m = re.search(r"\[lc\] fixture \w+: \[[^\]]*\] -> \[\s*" + NUM + r",\s*" + NUM + r",\s*" + NUM + r"\s*\]", l)
        if m: out.append(("lc", [float(m.group(i)) for i in (1, 2, 3)])); continue
        m = re.search(r"\[perc\] fixture refined .*-> \[\s*" + NUM + r"\s+" + NUM + r"\s+" + NUM + r"\s*\]", l)
        if m: out.append(("refined", [float(m.group(i)) for i in (1, 2, 3)])); continue
        m = re.search(r"\[perc\] (?:survey fixture .*-> close-look fixture|fixture) \[\s*" + NUM + r"\s+" + NUM + r"\s+" + NUM + r"\s*\]", l)
        if m: out.append(("perc", [float(m.group(i)) for i in (1, 2, 3)]))
    return out
run = Path(sys.argv[1])
logs = {}
for f in sorted(glob.glob(sys.argv[2])):
    base = json.load(open(f))
    for job in base["raw"]:
        if isinstance(job, dict) and job.get("episodes") and not job.get("safety"):
            for e in job["episodes"]:
                log = e["log"]; idx = [i for i, l in enumerate(log) if l.startswith("[fix] task") and "history" in l]
                logs[(job["task"], e["seed"])] = log[(idx[-1] + 1) if idx else 0:]
out = {}
print(f"{'task':15s} {'seed':>10s} {'Q':>5s} {'steps':>5s} | belief source, fixture error (mm, mm, deg) | seat error (x, y) norm | head at release (x, y) norm | rest (x, y) norm | end: head, tip, worst")
for f in sorted(run.glob("*.json")):
    d = json.loads(f.read_text()); task = d.get("task_id", f.stem)
    for e in d.get("episodes", []):
        truth = e.get("truth") or []; resets = [i for i, r in enumerate(truth) if "reset" in r]
        if not resets: continue
        rs = truth[resets[-1]]; steps = [r for r in truth[resets[-1] + 1:] if "tcp" in r]
        goal = next((g for g in rs["goals"] if rs["parts"].get(g[0], [""])[0] in DIMS and g[1]), None)
        if goal is None or not steps: continue
        b, seat_id = goal[0], goal[1]; pid = rs["parts"][b][0]; H = np.asarray(rs["seats"][seat_id]["xy"], float)
        ti = [i for i, r in enumerate(steps) if b in r["touch"]]
        if not ti or not e["success"]: continue
        p0 = pts(steps[ti[-1]]["parts"][b], pid); p1 = pts(steps[-1]["parts"][b], pid)
        head0 = (p0["under"][:2] - H) * 1000; head1 = (p1["under"][:2] - H) * 1000; tip1 = (p1["tip"][:2] - H) * 1000
        bl = beliefs(logs.get((task, e["seed"]), []))
        # the belief in force for the last plan: the last fixture pose reported before the last twin plan line
        last_plan = max([i for i, x in enumerate(bl) if x[0] == "PLAN"], default=len(bl))
        cand = [x for x in bl[:last_plan] if x[0] != "PLAN"]
        if not cand: continue
        src, bel = cand[-1]
        fx_true = rs["fixture"]
        dfx = np.array([(bel[0] - fx_true[0]) * 1000, (bel[1] - fx_true[1]) * 1000, math.degrees(bel[2] - fx_true[2])])
        se = (seat_world(bel, BORE[seat_id]) - seat_world(fx_true, BORE[seat_id])) * 1000
        rem = head0 - se
        worst = max(np.linalg.norm(head1), np.linalg.norm(tip1))
        out.setdefault(task, []).append(dict(se=np.linalg.norm(se), h0=np.linalg.norm(head0), rem=np.linalg.norm(rem), worst=worst, q=e["quality"], src=src, yaw=abs(dfx[2])))
        print(f"{task[:15]:15s} {e['seed']:>10d} {e['quality']:5.2f} {e['steps']:5d} | {src:7s} ({dfx[0]:+.2f}, {dfx[1]:+.2f}, {dfx[2]:+.2f}) | ({se[0]:+.2f}, {se[1]:+.2f}) {np.linalg.norm(se):.2f} | ({head0[0]:+.2f}, {head0[1]:+.2f}) {np.linalg.norm(head0):.2f} | ({rem[0]:+.2f}, {rem[1]:+.2f}) {np.linalg.norm(rem):.2f} | {np.linalg.norm(head1):.2f}, {np.linalg.norm(tip1):.2f}, {worst:.2f}")
for t, v in out.items():
    print(f"{t}: n {len(v)} Q {st.mean(x['q'] for x in v):.3f} | seat error mean {st.mean(x['se'] for x in v):.2f} (max {max(x['se'] for x in v):.2f}), yaw error mean {st.mean(x['yaw'] for x in v):.2f} deg | head at release {st.mean(x['h0'] for x in v):.2f} | rest {st.mean(x['rem'] for x in v):.2f} | worst at the end {st.mean(x['worst'] for x in v):.2f} | belief from {sorted(set(x['src'] for x in v))}")
