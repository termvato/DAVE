"""Where the precision loss of a bolt in its hole comes from: reads a diag_modal.py run (truth tap + policy
diagnostics) and prints, per episode, the bolt's offset from the true hole axis just before the fingers open and
after it settles, split into its sources.

  python analyse_bolt.py RUN_DIR [--bolt bolt_m30x100] [--json OUT.json] [--traj]

World xy in mm. P = a point of the bolt (tip, bearing face "under", or their midpoint "mid"), H = hole axis.
Just before the fingers open:
  P_real - H_true = (P_twin - H_twin) + (H_twin - H_true) + (tool_real - tool_twin) + ((P - tool)_real - (P - tool)_twin)
                  =  twin's own offset +  seat error      +  tool shift            +  in-hand error
tool shift = the policy's retarget shift (it moves the release by minus the twin's own residual) plus arm tracking.
Then settle = (P_real - H_true) at the end minus the same just before opening.
Engine score (tabletop.py _bolt_in_hole_measures): position = the larger of tip and bearing face off the hole
axis, tolerance max(3 mm, clearance + 0.5 mm); height = bearing face off its rest, 3 mm; tilt, 10 degrees. Full
marks inside 25 % of the tolerance, linear to 0 at the tolerance; Q is the lowest over the 6 samples of the hold.
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import numpy as np

DIMS = {"bolt_m30x100": (0.100, 0.0187), "bolt_m24x70": (0.070, 0.015), "bolt_m16x50": (0.050, 0.010)}
BORE_LOCAL = {"bore_m30": (0.0072, -0.0825), "bore_m24": (0.0072, 0.0860), "bore_m16": (0.0072, 0.0035)}  # fixture_v3.json


def R3(a) -> np.ndarray:
    return np.asarray(a, float).reshape(3, 3)


def pts(part, pid) -> dict:
    L, hh = DIMS[pid]
    pos, R = np.asarray(part[0], float), R3(part[1])
    ax = R[:, 0]
    return {"tip": pos - ax * 0.5 * (L + hh), "under": pos + ax * 0.5 * (L - hh), "axis": ax, "centre": pos}


def mm(v) -> list:
    return [round(float(x) * 1000, 2) for x in np.asarray(v).ravel()[:2]]


def nmm(v) -> float:
    return round(float(np.linalg.norm(np.asarray(v).ravel()[:2])) * 1000, 2)


def q_of(err: float, tol: float) -> float:
    return 1.0 if err <= 0.25 * tol else max(0.0, (tol - err) / (0.75 * tol))


def episode(e: dict, bolt_id: str) -> dict | None:
    truth = e["truth"]
    resets = [i for i, r in enumerate(truth) if "reset" in r]
    if not resets:
        return None
    rs = truth[resets[-1]]
    steps = {r["step"]: r for r in truth[resets[-1] + 1:] if "tcp" in r}
    if not steps or "seats" not in rs:
        return None
    goal = next((g for g in rs["goals"] if rs["parts"].get(g[0], [""])[0] == bolt_id and g[1]), None)
    if goal is None:
        return None
    bname, seat_id = goal[0], goal[1]
    seat = rs["seats"][seat_id]
    H = np.asarray(seat["xy"], float)
    rest_z = seat["top_z"]  # M30 / M24 / M16 heads rest on the top face or a little in the chamfer (see head_sink)
    last = steps[max(steps)]
    out = {"seed": e["seed"], "profile": e["profile"], "success": e["success"], "steps": e["steps"],
           "quality": round(e["quality"], 3), "limit": e["quality_limit"], "score": round(e["score"], 1),
           "force": round(e["safety_peaks"].get("tcp_force_n", 0.0), 1), "bolt": bname, "seat": seat_id,
           "seat_diameter_mm": round(seat["diameter"] * 1000, 1)}
    R0 = R3(rs["parts"][bname][2])
    out["start_pose"] = "standing" if R0[2, 0] < -0.9 else ("lying" if abs(R0[2, 0]) < 0.35 else "leaning")
    out["engine_final"] = {m[0].split(" ", 1)[1]: [round(m[1] * (1000 if "tilt" not in m[0] else 57.2958), 3),
                                                  round(m[2] * (1000 if "tilt" not in m[0] else 57.2958), 2)]
                           for m in (last["meas"].get(bname) or [])}

    def state(rec, part=None, hole=H, pid=bolt_id) -> dict:
        p = pts(part if part is not None else rec["parts"][bname], pid)
        return {"tip": (p["tip"][:2] - hole), "under": (p["under"][:2] - hole),
                "mid": (0.5 * (p["tip"] + p["under"])[:2] - hole), "height": float(p["under"][2] - rest_z),
                "tilt": math.degrees(math.acos(max(-1.0, min(1.0, p["axis"][2])))), "p": p}

    fin = state(last)
    out.update(final_tip=mm(fin["tip"]), final_under=mm(fin["under"]), final_pos_err=max(nmm(fin["tip"]), nmm(fin["under"])),
               final_height=round(fin["height"] * 1000, 2), final_tilt=round(fin["tilt"], 2))
    # the plan that released the bolt
    plans = [d for d in e["diag"] if d.get("kind") == "plan" and not d.get("none") and d.get("trace")]
    out["plans"] = [(p["step0"], p["n"], p["success"], p.get("checkpoint")) for p in plans]
    chosen = None
    for p in plans:
        rel = [s for s, nm in p["phases"] if nm.startswith("release ") and bolt_id in nm]
        if rel and rel[-1] in steps:
            chosen = (p, rel[-1])
    if chosen is None:
        out["note"] = "no plan with a release of the bolt inside the episode"
        return out
    p, s_rel = chosen
    tw = {t[0]: t for t in p["trace"]}
    tname = next(n for n in p["trace"][0][3] if n.startswith(bolt_id))
    out["step0"], out["plan_n"] = p["step0"], p["n"]
    out["phases"] = [(s - p["step0"], nm) for s, nm in p["phases"]]
    # the step just before the fingers open (after the expert's centring and pre-lower inside "release")
    s_open = next((s for s in range(s_rel, max(steps)) if s + 1 in steps and steps[s + 1]["cmd_grip"] > steps[s]["cmd_grip"] + 0.05), s_rel)
    out["s_rel"], out["s_open"] = s_rel - p["step0"], s_open - p["step0"]
    r, t = steps[s_open], tw.get(s_open)
    if t is None:
        out["note"] = "twin trace does not reach the opening step"
        return out
    if p.get("seats_twin"):
        Ht = np.asarray(p["seats_twin"][seat_id], float)[:2]
    else:  # a plan that ended in a checkpoint keeps no seats: the twin's seat from the believed fixture pose
        fx, fy, fyaw = p["fixture"]
        lx, ly = BORE_LOCAL[seat_id]
        Ht = np.array([fx + math.cos(fyaw) * lx - math.sin(fyaw) * ly, fy + math.sin(fyaw) * lx + math.cos(fyaw) * ly])
    out["seat_err"] = mm(Ht - H) if Ht is not None else None
    out["fixture_true"], out["fixture_believed"] = rs["fixture"], p["fixture"]
    out["fixture_err_mm_deg"] = [round((p["fixture"][0] - rs["fixture"][0]) * 1000, 2), round((p["fixture"][1] - rs["fixture"][1]) * 1000, 2),
                                 round(math.degrees(p["fixture"][2] - rs["fixture"][2]), 3)]
    pre = state(r)
    tpre = state(None, part=t[3][tname], hole=Ht)
    tcp_r, tcp_t = np.asarray(r["tcp"], float), np.asarray(t[1], float)
    out["tool_shift"] = mm(tcp_r - tcp_t)
    for key in ("tip", "under", "mid"):
        P_r = pre["p"][key] if key != "mid" else 0.5 * (pre["p"]["tip"] + pre["p"]["under"])
        P_t = tpre["p"][key] if key != "mid" else 0.5 * (tpre["p"]["tip"] + tpre["p"]["under"])
        inhand = (P_r - tcp_r) - (P_t - tcp_t)
        out[f"pre_{key}"] = mm(pre[key])
        out[f"twin_{key}"] = mm(tpre[key])
        out[f"inhand_{key}"] = mm(inhand)
        out[f"sum_{key}"] = mm(tpre[key] + (Ht - H) + (tcp_r - tcp_t)[:2] + inhand[:2])
        out[f"settle_{key}"] = mm(fin[key] - pre[key])
    out.update(pre_height=round(pre["height"] * 1000, 2), pre_tilt=round(pre["tilt"], 2),
               twin_pre_height=round(tpre["height"] * 1000, 2), twin_pre_tilt=round(tpre["tilt"], 2))
    # bolt axis relative to the tool, real against twin (degrees between the two in-hand axes)
    a_r, a_t = R3(r["tcpR"]).T @ pre["p"]["axis"], R3(t[2]).T @ tpre["p"]["axis"]
    out["inhand_axis_deg"] = round(math.degrees(math.acos(max(-1.0, min(1.0, float(a_r @ a_t))))), 2)
    out["pre_axis_xy"] = [round(float(x), 4) for x in pre["p"]["axis"][:2]]
    out["twin_axis_xy"] = [round(float(x), 4) for x in tpre["p"]["axis"][:2]]
    # the twin's own end state
    tl = p["trace"][-1]
    tfin = state(None, part=tl[3][tname], hole=Ht)
    out.update(twin_final_tip=mm(tfin["tip"]), twin_final_under=mm(tfin["under"]), twin_final_height=round(tfin["height"] * 1000, 2),
               twin_final_tilt=round(tfin["tilt"], 2), twin_settle_mid=mm(tfin["mid"] - tpre["mid"]))
    # retarget line from the policy log, if any
    rt = [ln for ln in e["log"] if "[agent] retarget" in ln]
    out["retarget_log"] = rt[-1][-150:] if rt else None
    # after opening: when the robot lets go, when the hold starts, what the engine measured in the hold
    traj = []
    for s in range(s_open - 2, max(steps) + 1):
        if s not in steps:
            continue
        st = state(steps[s])
        prev = steps.get(s - 1)
        speed = float(np.linalg.norm(np.asarray(steps[s]["parts"][bname][0]) - np.asarray(prev["parts"][bname][0])) / 0.05) if prev else 0.0
        ms = {m[0].split(" ", 1)[1]: m[1] for m in (steps[s]["meas"].get(bname) or [])}
        traj.append((s - s_open, max(nmm(st["tip"]), nmm(st["under"])), round(st["height"] * 1000, 2), round(st["tilt"], 2),
                     round(speed, 3), steps[s]["grip"], int(bname in steps[s]["touch"]), steps[s]["hold"],
                     mm(st["tip"]), mm(st["under"]), round(ms.get("position", 0) * 1000, 2), round(ms.get("height", 0) * 1000, 2)))
    out["traj"] = traj
    hold = [x for x in traj if x[7] >= 1]
    if hold:
        out["hold_first"] = {"step_after_open": hold[0][0], "pos_err": hold[0][1], "height": hold[0][2], "tilt": hold[0][3],
                             "speed_m_s": hold[0][4]}
        out["hold_worst"] = {"pos_err": max(x[1] for x in hold), "height": max(abs(x[2]) for x in hold), "tilt": max(x[3] for x in hold)}
        tol_pos = max(3.0, 0.5 * (seat["diameter"] * 1000 - {"bolt_m30x100": 30, "bolt_m24x70": 24, "bolt_m16x50": 16}[bolt_id]) + 0.5)
        out["q_parts"] = {"position": round(q_of(out["hold_worst"]["pos_err"], tol_pos), 3),
                          "height": round(q_of(out["hold_worst"]["height"], 3.0), 3),
                          "tilt": round(q_of(out["hold_worst"]["tilt"], 10.0), 3), "tol_pos_mm": tol_pos}
    out["released_after_open"] = next((x[0] for x in traj if x[0] > 0 and x[6] == 0), None)
    return out


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    run = Path(args[0])
    bolt_id = sys.argv[sys.argv.index("--bolt") + 1] if "--bolt" in sys.argv else "bolt_m30x100"
    rows = []
    for f in sorted(run.glob("*.json")):
        if f.name.startswith("analysis"):
            continue
        d = json.loads(f.read_text())
        print(f"== {f.stem}  code {d.get('code')}  gpu {d.get('gpu')}  env {d.get('pol_env')}")
        for e in d.get("episodes", []):
            o = episode(e, bolt_id)
            if o is None:
                print("  (no bolt goal)", e["seed"])
                continue
            o["task"] = f.stem
            rows.append(o)
    print("task seed prof start ok steps Q limit | engine final: pos height tilt | Q by part (pos, height, tilt) | hold starts +n after open at pos/height")
    for o in rows:
        ef = o["engine_final"]
        print(f"{o['task'][:16]:16s} {o['seed']:>10d} {o['profile'][:3]} {o['start_pose'][:5]:5s} {int(o['success'])} {o['steps']:4d} {o['quality']:.3f} "
              f"{str(o['limit'])[-8:]:8s} | {ef.get('position', [0])[0]:5.2f} {ef.get('height', [0])[0]:5.2f} {ef.get('tilt', [0])[0]:5.2f} | "
              f"{o.get('q_parts')} | {o.get('hold_first')}")
    print("\nJust before the fingers open (mm): real offset of tip / bearing face from the TRUE hole axis, and its parts for the midpoint")
    print("task seed | pre tip, pre under | twin own (mid) + seat err + tool shift + in-hand (mid) = sum (mid) vs pre mid | in-hand tip, under, axis deg | settle tip, under | final tip, under")
    for o in rows:
        if "pre_tip" not in o:
            print(o["task"], o["seed"], o.get("note"), o["plans"])
            continue
        print(f"{o['task'][:12]:12s} {o['seed']:>10d} | {o['pre_tip']} {o['pre_under']} | {o['twin_mid']} + {o['seat_err']} + {o['tool_shift']} + {o['inhand_mid']} = "
              f"{o['sum_mid']} vs {o['pre_mid']} | {o['inhand_tip']} {o['inhand_under']} {o['inhand_axis_deg']} | {o['settle_tip']} {o['settle_under']} | "
              f"{o['final_tip']} {o['final_under']}")
    print("\nheight above rest and tilt: before opening real / twin, final real / twin; fixture error (dx mm, dy mm, dyaw deg); retarget")
    for o in rows:
        if "pre_tip" not in o:
            continue
        print(f"{o['task'][:12]:12s} {o['seed']:>10d} | pre h {o['pre_height']:6.2f}/{o['twin_pre_height']:6.2f} tilt {o['pre_tilt']:.2f}/{o['twin_pre_tilt']:.2f} | "
              f"final h {o['final_height']:6.2f}/{o['twin_final_height']:6.2f} tilt {o['final_tilt']:.2f}/{o['twin_final_tilt']:.2f} | fixture {o['fixture_err_mm_deg']} | "
              f"twin final tip {o['twin_final_tip']} under {o['twin_final_under']} | released +{o['released_after_open']} | {o['retarget_log']}")
    if "--traj" in sys.argv:
        for o in rows:
            if "traj" not in o:
                continue
            print(f"\n{o['task']} {o['seed']} Q {o['quality']} {o['limit']}  phases {o['phases']}")
            print("  step-after-open pos_err height tilt speed grip touch hold tip under | engine pos, height")
            for x in o["traj"]:
                print("  ", x)
    if "--json" in sys.argv:
        Path(sys.argv[sys.argv.index("--json") + 1]).write_text(json.dumps(rows, indent=1, default=str))
    ok = [o for o in rows if "pre_tip" in o and o["success"]]
    if ok:
        def col(k):
            return np.array([np.linalg.norm(o[k]) for o in ok])

        def vec(k):
            return np.round(np.mean([o[k] for o in ok], 0), 2).tolist()
        print(f"\nmeans over {len(ok)} finished episodes (norm mm; mean vector): pre mid {col('pre_mid').mean():.2f} {vec('pre_mid')}  twin own {col('twin_mid').mean():.2f} {vec('twin_mid')}  "
              f"seat err {col('seat_err').mean():.2f} {vec('seat_err')}  tool shift {col('tool_shift').mean():.2f} {vec('tool_shift')}  in-hand mid {col('inhand_mid').mean():.2f} {vec('inhand_mid')}  "
              f"settle tip {col('settle_tip').mean():.2f} under {col('settle_under').mean():.2f}  final pos err {np.mean([o['final_pos_err'] for o in ok]):.2f}  Q {np.mean([o['quality'] for o in ok]):.3f}")


if __name__ == "__main__":
    main()
