"""Where the washer-on-bolt eccentricity comes from: reads a diag_modal.py run (truth tap + policy diagnostics)
and prints, per episode, the error budget at the moment of release and after everything settles.

  python analyse.py RUN_DIR [--json OUT.json] [--verbose]

All vectors are world xy in mm (the robot base frame has the same xy). offset = washer centre - bolt bearing-face
centre (what the engine's "washer position" measures). At the release step:
  offset_real = offset_twin + bolt_err + inhand_err + track_err
    bolt_err   = bolt where the twin has it (the policy's belief) - true bolt
    inhand_err = (washer - tool) in the real run - the same in the twin
    track_err  = real tool - twin tool at the same plan step
and then release_shift = offset_real(final) - offset_real(release).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

UNDER_X = 0.5 * (0.100 + 0.0187) - 0.0187  # body x of an M30x100's bearing face (head toward +x)
TOL, IDEAL = 2.5, 0.625  # mm: washer position pass tolerance and ideal band (engine score.py)


def R3(a) -> np.ndarray:
    return np.asarray(a, float).reshape(3, 3)


def under(rec_part) -> np.ndarray:
    pos, rot = np.asarray(rec_part[0], float), R3(rec_part[1])
    return pos + rot[:, 0] * UNDER_X


def tilt_deg(rec_part) -> float:
    return math.degrees(math.acos(min(1.0, max(-1.0, -R3(rec_part[1])[2, 0]))))


def q_of(err_mm: float) -> float:
    return 1.0 if err_mm <= IDEAL else max(0.0, (TOL - err_mm) / (TOL - IDEAL))


def mm(v) -> list:
    return [round(float(x) * 1000, 2) for x in np.asarray(v).ravel()[:2]]


def norm_mm(v) -> float:
    return round(float(np.linalg.norm(np.asarray(v)[:2])) * 1000, 2)


def episode(e: dict, verbose: bool = False) -> dict | None:
    truth = e["truth"]
    resets = [i for i, r in enumerate(truth) if "reset" in r]
    if not resets:
        return None
    rs = truth[resets[-1]]
    steps = {r["step"]: r for r in truth[resets[-1] + 1:] if "tcp" in r}
    if not steps:
        return None
    last = steps[max(steps)]
    washer = next(n for n, v in rs["parts"].items() if v[0].startswith("washer"))
    bolt = next(n for n, v in rs["parts"].items() if v[0].startswith("bolt"))
    out = {"seed": e["seed"], "profile": e["profile"], "success": e["success"], "steps": e["steps"],
           "quality": round(e["quality"], 3), "limit": e["quality_limit"], "score": round(e["score"], 1),
           "force": round(e["safety_peaks"].get("tcp_force_n", 0.0), 1)}
    b0 = np.asarray(rs["parts"][bolt][1], float)
    out["bolt_start_tilt_deg"] = round(tilt_deg(rs["parts"][bolt][1:]), 2)

    def off(rec) -> np.ndarray:
        return (np.asarray(rec["parts"][washer][0], float) - under(rec["parts"][bolt]))[:2]

    # ---- the looks
    looks = []
    for d in e["diag"]:
        if d.get("kind") != "refine" or "cp" not in d or d.get("step") not in steps:
            continue
        rec = steps[d["step"]]
        pid = d.get("part_id") or ""
        if pid.startswith("bolt"):
            true = under(rec["parts"][bolt])[:2]
            true_c = np.asarray(rec["parts"][bolt][0], float)[:2]
        elif pid.startswith("washer"):
            true = true_c = np.asarray(rec["parts"][washer][0], float)[:2]
        else:
            continue
        est = np.asarray(d["pos_out"], float)[:2]
        cam = np.asarray(d["cp"], float)[:2]
        err = est - true
        view = cam - true  # from the part toward the point under the camera
        dist = float(np.linalg.norm(view))
        u = view / max(dist, 1e-9)
        looks.append({"part": pid, "force": d.get("force"), "step": d["step"], "est": [round(float(x), 5) for x in est],
                      "err_mm": mm(err), "err_norm": norm_mm(err), "cam_off_mm": round(dist * 1000, 1),
                      "toward_cam_mm": round(float(err @ u) * 1000, 2),
                      "across_mm": round(float(err[0] * u[1] - err[1] * u[0]) * 1000, 2),
                      "err_vs_centre_mm": norm_mm(est - true_c), "file": d.get("file"), "pose": d.get("pose")})
    out["looks"] = looks
    # ---- the plan that released the washer
    plans = [d for d in e["diag"] if d.get("kind") == "plan" and not d.get("none") and d.get("trace")]
    out["plans"] = [(p["step0"], p["n"], p["success"], p.get("checkpoint")) for p in plans]
    chosen = None
    for p in plans:
        rel = [s for s, nm in p["phases"] if nm.startswith("release ") and "washer" in nm]
        if rel and rel[-1] in steps:
            chosen = (p, rel[-1])
    if chosen is None:
        out["note"] = "no plan with a washer release inside the episode"
        return out
    p, s_rel = chosen
    tw = {t[0]: t for t in p["trace"]}
    tname_w = next(n for n in p["trace"][0][3] if "washer" in n)
    tname_b = next(n for n in p["trace"][0][3] if "bolt" in n)
    out["step0"], out["s_rel"], out["plan_n"] = p["step0"], s_rel, p["n"]
    out["phases"] = [(s - p["step0"], nm) for s, nm in p["phases"]]
    r, t = steps[s_rel], tw[s_rel]
    out["target_diff_rad"] = round(float(np.max(np.abs(np.asarray(r["target"]) - np.asarray(t[5])))), 6)
    # belief
    bel = np.asarray(p["world"][next(n for n in p["world"] if p["world"][n][0].startswith("bolt"))][1], float)[:2]
    belw = np.asarray(p["world"][next(n for n in p["world"] if p["world"][n][0].startswith("washer"))][1], float)[:2]
    r0 = steps.get(p["step0"]) or steps[min(steps)]
    out["bolt_belief_err_mm"] = mm(bel - under(r0["parts"][bolt])[:2])
    out["washer_belief_err_mm"] = mm(belw - np.asarray(r0["parts"][washer][0], float)[:2])
    # twin at release
    tw_w, tw_b = t[3][tname_w], t[3][tname_b]
    off_twin = (np.asarray(tw_w[0], float) - under(tw_b))[:2]
    off_real = off(r)
    bolt_err = (under(tw_b) - under(r["parts"][bolt]))[:2]
    tcp_r, tcp_t = np.asarray(r["tcp"], float), np.asarray(t[1], float)
    Rr, Rt = R3(r["tcpR"]), R3(t[2])
    hand_r = np.asarray(r["parts"][washer][0], float) - tcp_r
    hand_t = np.asarray(tw_w[0], float) - tcp_t
    inhand = (hand_r - hand_t)[:2]
    track = (tcp_r - tcp_t)[:2]
    out.update(off_twin_rel=mm(off_twin), off_real_rel=mm(off_real), bolt_err=mm(bolt_err), inhand_err=mm(inhand),
               track_err=mm(track), sum_check=mm(off_twin + bolt_err + inhand + track),
               inhand_tool_real=mm(Rr.T @ hand_r), inhand_tool_twin=mm(Rt.T @ hand_t),
               inhand_tool_err=mm(Rr.T @ hand_r - Rt.T @ hand_t),
               finger_axis_world=[round(float(x), 3) for x in Rr[:2, 1]],
               washer_tilt_rel_deg=round(math.degrees(math.acos(min(1.0, abs(R3(r["parts"][washer][1])[2, 2])))), 2),
               washer_z_above_face_mm=round((r["parts"][washer][0][2] - 0.0025 - under(r["parts"][bolt])[2]) * 1000, 2),
               twin_washer_z_above_face_mm=round((tw_w[0][2] - 0.0025 - under(tw_b)[2]) * 1000, 2))
    # final
    off_fin = off(last)
    t_last = p["trace"][-1]
    off_twin_fin = (np.asarray(t_last[3][tname_w][0], float) - under(t_last[3][tname_b]))[:2]
    eng = next((m for m in (last["meas"].get(washer) or []) if m[0].endswith("position")), None)
    out.update(off_real_fin=mm(off_fin), off_real_fin_norm=norm_mm(off_fin), off_twin_fin=mm(off_twin_fin),
               off_twin_fin_norm=norm_mm(off_twin_fin), release_shift=mm(off_fin - off_real),
               twin_release_shift=mm(off_twin_fin - off_twin),
               engine_pos_err_mm=round(eng[1] * 1000, 3) if eng else None,
               engine_meas_final={m[0].split(" ", 1)[1]: [round(m[1] * 1000, 3), round(m[2] * 1000, 3)]
                                  for m in (last["meas"].get(washer) or [])},
               q_from_final=round(q_of(norm_mm(off_fin)), 3))
    # bolt motion and contacts
    bxy = lambda rec: np.asarray(rec["parts"][bolt][0], float)[:2]  # noqa: E731
    out["bolt_moved_start_to_rel_mm"] = norm_mm(bxy(r) - b0[:2])
    out["bolt_moved_rel_to_final_mm"] = norm_mm(bxy(last) - bxy(r))
    out["bolt_under_moved_rel_to_final_mm"] = norm_mm(under(last["parts"][bolt]) - under(r["parts"][bolt]))
    out["bolt_tilt_final_deg"] = round(tilt_deg(last["parts"][bolt]), 2)
    touch = [s for s in sorted(steps) if any(set(pr) == {washer, bolt} for pr in steps[s]["pp"])]
    out["first_washer_bolt_contact"] = (touch[0] - p["step0"]) if touch else None
    out["contact_before_release"] = bool(touch and touch[0] < s_rel)
    held = [s for s in sorted(steps) if s >= s_rel and washer in steps[s]["touch"]]
    out["released_at"] = (held[-1] + 1 - p["step0"]) if held else None
    # offset trajectory around the release (every step from 3 before to 14 after)
    out["offset_traj"] = [(s - s_rel, mm(off(steps[s])), round((steps[s]["parts"][washer][0][2] - 0.0025
                                                                 - under(steps[s]["parts"][bolt])[2]) * 1000, 2),
                           steps[s]["grip"], int(washer in steps[s]["touch"]),
                           int(any(set(pr) == {washer, bolt} for pr in steps[s]["pp"])))
                          for s in range(s_rel - 3, min(max(steps), s_rel + 16) + 1) if s in steps]
    return out


def main() -> None:
    run = Path(sys.argv[1])
    verbose = "--verbose" in sys.argv
    rows = []
    for f in sorted(run.glob("*.json")):
        if f.name.startswith("analysis"):
            continue
        d = json.loads(f.read_text())
        print(f"== {f.stem}  code {d.get('code')}  gpu {d.get('gpu')}  env {d.get('pol_env')}  safety {d.get('safety')}")
        for e in d.get("episodes", []):
            o = episode(e, verbose)
            if o is None:
                continue
            o["task"] = f.stem
            rows.append(o)
    hdr = ("task seed prof ok steps Q limit | final_mm | twin_fin bolt_err inhand track rel_shift | "
           "bolt_err_xy inhand_xy rel_shift_xy final_xy")
    print(hdr)
    for o in rows:
        if "s_rel" not in o:
            print(o["task"], o["seed"], o["profile"], o["success"], o["steps"], o["quality"], o["limit"], "|", o.get("note"), o["plans"])
            continue
        print(f"{o['task'][:14]:14s} {o['seed']:>10d} {o['profile'][:3]} {int(o['success'])} {o['steps']:4d} "
              f"{o['quality']:.3f} {str(o['limit'])[-8:]:8s} | {o['off_real_fin_norm']:5.2f} | "
              f"{np.linalg.norm(o['off_twin_fin']):5.2f} {np.linalg.norm(o['bolt_err']):5.2f} "
              f"{np.linalg.norm(o['inhand_err']):5.2f} {np.linalg.norm(o['track_err']):5.2f} "
              f"{np.linalg.norm(o['release_shift']):5.2f} | {o['bolt_err']} {o['inhand_err']} {o['release_shift']} "
              f"{o['off_real_fin']}")
    print("\nlooks (err = estimate - truth, mm; toward_cam = component toward the point under the camera)")
    for o in rows:
        for lk in o.get("looks", []):
            print(f"{o['task'][:14]:14s} {o['seed']:>10d} {lk['part'][:6]:6s} force {str(lk['force']):8s} step {lk['step']:3d} "
                  f"err {lk['err_mm']} |{lk['err_norm']:.2f}| cam_off {lk['cam_off_mm']:5.1f} toward_cam {lk['toward_cam_mm']:+.2f} "
                  f"across {lk['across_mm']:+.2f} {lk['file']}")
    if verbose:
        for o in rows:
            print(json.dumps({k: v for k, v in o.items() if k not in ("looks",)}, indent=None))
    if "--json" in sys.argv:
        Path(sys.argv[sys.argv.index("--json") + 1]).write_text(json.dumps(rows, indent=1))
    ok = [o for o in rows if "s_rel" in o]
    if ok:
        def col(k):
            return np.array([np.linalg.norm(o[k]) for o in ok])
        print(f"\nmeans over {len(ok)} episodes (mm): final {np.mean([o['off_real_fin_norm'] for o in ok]):.2f}  "
              f"bolt_err {col('bolt_err').mean():.2f}  inhand {col('inhand_err').mean():.2f}  track {col('track_err').mean():.2f}  "
              f"release_shift {col('release_shift').mean():.2f}  twin_final {col('off_twin_fin').mean():.2f}  "
              f"Q {np.mean([o['quality'] for o in ok]):.3f}  steps {np.mean([o['steps'] for o in ok]):.1f}")


if __name__ == "__main__":
    main()
