"""Read a diag_modal.py run (truth tap) and print, per episode, how the bolt ends: offsets of tip and bearing face from
the true hole axis in the gripper's axes at release (f = finger axis, a = approach axis, both horizontal parts), the
drop height, tilt, and the timeline around the release.  usage: tap_bolt.py RUN_DIR [--traj]"""
import json, sys, math
from pathlib import Path
import numpy as np
DIMS = {"bolt_m30x100": (0.100, 0.0187), "bolt_m24x70": (0.070, 0.015), "bolt_m16x50": (0.050, 0.010)}
def R3(a): return np.asarray(a, float).reshape(3, 3)
def pts(part, pid):
    L, hh = DIMS[pid]; pos, R = np.asarray(part[0], float), R3(part[1]); ax = R[:, 0]
    return {"tip": pos - ax * 0.5 * (L + hh), "under": pos + ax * 0.5 * (L - hh), "axis": ax}
def qof(err, tol): return 1.0 if err <= 0.25 * tol else max(0.0, (tol - err) / (0.75 * tol))
run = Path(sys.argv[1]); traj = "--traj" in sys.argv
rows = []
for f in sorted(run.glob("*.json")):
    d = json.loads(f.read_text())
    for e in d.get("episodes", []):
        truth = e.get("truth") or []
        resets = [i for i, r in enumerate(truth) if "reset" in r]
        if not resets: continue
        rs = truth[resets[-1]]; steps = [r for r in truth[resets[-1] + 1:] if "tcp" in r]
        goal = next((g for g in rs["goals"] if rs["parts"].get(g[0], [""])[0] in DIMS and g[1]), None)
        if goal is None or not steps: continue
        b, seat_id = goal[0], goal[1]; pid = rs["parts"][b][0]; seat = rs["seats"][seat_id]
        H = np.asarray(seat["xy"], float); c = 0.5 * (seat["diameter"] - {"bolt_m30x100": 0.030, "bolt_m24x70": 0.024, "bolt_m16x50": 0.016}[pid])
        # release = last step at which the robot touches the bolt before the end
        touch_idx = [i for i, r in enumerate(steps) if b in r["touch"]]
        if not touch_idx: continue
        i_rel = touch_idx[-1]
        pre = steps[i_rel]; fin = steps[-1]
        Rt = R3(pre["tcpR"]); fax = Rt[:, 1].copy(); aax = Rt[:, 2].copy()
        fh = fax[:2] / (np.linalg.norm(fax[:2]) + 1e-9); ah = aax[:2] / (np.linalg.norm(aax[:2]) + 1e-9)
        def st(r):
            p = pts(r["parts"][b], pid)
            tip, und = (p["tip"][:2] - H) * 1000, (p["under"][:2] - H) * 1000
            tilt = math.degrees(math.acos(min(1.0, abs(p["axis"][2]))))
            lean = (p["tip"][:2] - p["under"][:2]) * 1000   # tip relative to head, horizontal
            return dict(tip=tip, und=und, h=(p["under"][2] - seat["top_z"]) * 1000, tilt=tilt, lean=lean)
        s0, s1 = st(pre), st(fin)
        comp = lambda v: (float(v @ fh), float(v @ ah))
        rest_h = s1["h"]
        row = dict(task=d.get("task_id", f.stem), seed=e["seed"], Q=e["quality"], limit=e["quality_limit"], steps=e["steps"], ok=e["success"], pid=pid, c=c * 1000,
                   approach_tilt=math.degrees(math.asin(min(1.0, abs(aax[2])))), finger_tilt=math.degrees(math.asin(min(1.0, abs(fax[2])))),
                   drop=s0["h"] - rest_h, pre_tilt=s0["tilt"], pre_lean=comp(s0["lean"]), pre_und=comp(s0["und"]), pre_tip=comp(s0["tip"]),
                   fin_und=comp(s1["und"]), fin_tip=comp(s1["tip"]), fin_tilt=s1["tilt"], rest_h=rest_h,
                   fin_err=max(np.linalg.norm(s1["und"]), np.linalg.norm(s1["tip"])), i_rel=i_rel, n=len(steps),
                   hold_start=next((r["step"] for r in steps[i_rel:] if r["hold"] >= 1), None), rel_step=pre["step"])
        rows.append(row)
        if traj:
            print(f"-- {row['task']} {row['seed']} Q {row['Q']:.2f}")
            for r in steps[max(0, i_rel - 2): i_rel + 12]:
                s = st(r); u, t = comp(s["und"]), comp(s["tip"])
                print(f"   step {r['step']:4d} grip {r['grip']:.2f} touch {int(b in r['touch'])} h {s['h']:6.2f} tilt {s['tilt']:.2f} head f/a {u[0]:+.2f}/{u[1]:+.2f} tip f/a {t[0]:+.2f}/{t[1]:+.2f} hold {r['hold']} q {r['quality']:.2f}")
print(f"{'task':16s} {'seed':>10s} {'Q':>5s} {'limit':10s} {'drop':>5s} {'appr tilt':>9s} | before release: tilt, lean of tip (f, a), head (f, a) | at the end: head (f, a), tip (f, a), tilt, worst mm, rest h | clearance")
for r in rows:
    print(f"{r['task'][:16]:16s} {r['seed']:>10d} {r['Q']:5.2f} {str(r['limit'] or '-').split(' ')[-1][:10]:10s} {r['drop']:5.1f} {r['approach_tilt']:9.1f} | {r['pre_tilt']:.2f} deg, lean ({r['pre_lean'][0]:+.2f}, {r['pre_lean'][1]:+.2f}), head ({r['pre_und'][0]:+.2f}, {r['pre_und'][1]:+.2f}) "
          f"| head ({r['fin_und'][0]:+.2f}, {r['fin_und'][1]:+.2f}) tip ({r['fin_tip'][0]:+.2f}, {r['fin_tip'][1]:+.2f}) tilt {r['fin_tilt']:.2f} worst {r['fin_err']:.2f} rest {r['rest_h']:+.1f} | {r['c']:.1f}")
