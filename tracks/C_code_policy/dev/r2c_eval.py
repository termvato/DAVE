"""R2C offline test: heuristic vs render-and-compare pose on recorded close looks (dev/r2c_collect.py).

  python dev/r2c_eval.py frames1.pkl frames2.pkl ... [--truthmode]
"""
from __future__ import annotations

import math
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sim  # noqa: E402,F401  (engine on sys.path)
import numpy as np  # noqa: E402

from rcpolicy import geometry as G  # noqa: E402
from rcpolicy import r2c  # noqa: E402


def truth_mode(pid, R):
    k = G.KIT[pid]
    if k["shape"] == "bolt":
        az = R[2, 0]  # body x (head) z component
        if az < -0.95:
            return "standing"
        if az < -0.3:
            return "leaning"
        return "lying"
    if k["shape"] == "nut":
        return "on_edge" if abs(R[2, 2]) < 0.5 else "flat"
    return "washer"


def errs(pid, mode, pos, R, tpos, tR):
    e = {"xy": 1000 * float(np.linalg.norm(pos[:2] - tpos[:2])), "z": 1000 * float(pos[2] - tpos[2])}
    k = G.KIT[pid]
    if k["shape"] == "bolt":
        e["ax"] = math.degrees(math.acos(np.clip(R[:, 0] @ tR[:, 0], -1, 1)))
        e["tilt"] = math.degrees(math.acos(min(1, abs(R[2, 0])))) - math.degrees(math.acos(min(1, abs(tR[2, 0]))))
        # bolt head centre and tip (what grasps and inserts use)
        h = 0.5 * (k["L"] + k["hh"])
        e["head"] = 1000 * float(np.linalg.norm((pos + R[:, 0] * h) - (tpos + tR[:, 0] * h)))
        e["tip"] = 1000 * float(np.linalg.norm((pos - R[:, 0] * h) - (tpos - tR[:, 0] * h)))
    elif k["shape"] == "nut" and mode == "flat":
        d = (math.atan2(R[1, 0], R[0, 0]) - math.atan2(tR[1, 0], tR[0, 0])) % (math.pi / 3)
        e["yaw"] = math.degrees(min(d, math.pi / 3 - d))
    elif k["shape"] == "nut":
        e["ax"] = math.degrees(math.acos(min(1, abs(R[:, 2] @ tR[:, 2]))))
    return e


def main():
    files = [a for a in sys.argv[1:] if not a.startswith("-")]
    truthmode = "--truthmode" in sys.argv
    recs = [r for f in files for r in pickle.load(open(f, "rb"))]
    rows = defaultdict(list)
    t_all = []
    for r in recs:
        pid, pos, R, extra = r["heur"]
        # matching truth part: same kind nearest in xy
        best = None
        for n, tp in r["truth"]["parts"].items():
            if G.KIT.get(tp["part_id"], {}).get("shape") != G.KIT.get(pid, {}).get("shape"):
                continue
            d = np.linalg.norm(tp["pos"][:2] - pos[:2])
            if best is None or d < best[0]:
                best = (d, n, tp)
        if best is None or best[0] > 0.04:
            continue
        tp = best[2]
        tmode = truth_mode(tp["part_id"], tp["rot"])
        st = G.PartState("p", pid, pos, R, extra=dict(extra))
        if truthmode:
            if tp["part_id"] != pid:
                st.part_id = pid = tp["part_id"]
            st.extra["pose"] = tmode if G.KIT[pid]["shape"] == "bolt" else None
            st.extra["on_edge"] = tmode == "on_edge"
        hmode = (extra.get("pose") or "lying") if G.KIT[pid]["shape"] == "bolt" else (
            ("on_edge" if extra.get("on_edge") else "flat") if G.KIT[pid]["shape"] == "nut" else "washer")
        t0 = time.time()
        if "--modes" in sys.argv:
            from rcpolicy import perception as PC
            from rcpolicy.robot import TABLE_Z
            near = r["fixture"] is not None and PC.min_fixture_dist(
                r["fixture"], PC.mask_points(r["mask"], r["K"], r["cp"], r["cR"], TABLE_Z)) < 0.02
            st2 = r2c.refine_state(st, r["mask"], r["lab"], r["K"], r["cp"], r["cR"], r["fixture"], force=r["force"],
                                   near_fixture=near)
            info = {"iou": st2.extra.get("r2c_iou", 0)}
            fm = st2.extra.get("pose") or "-"
            if G.KIT[pid]["shape"] == "bolt" and fm != tmode:
                print("MODE MISS", r["task"], r.get("seed"), pid, "truth", tmode, "heur", extra.get("pose"), "fit", fm)
        else:
            st2, info = r2c.fit_state(st, r["mask"], r["lab"], r["K"], r["cp"], r["cR"], r["fixture"])
        dt = time.time() - t0
        t_all.append(dt)
        key = f"{tp['part_id'][:11]} {tmode}" + ("" if hmode == tmode else f" (heur {hmode})") + ("" if pid == tp["part_id"] else f" [heur id {pid}]")
        eh = errs(tp["part_id"], tmode, pos, R, tp["pos"], tp["rot"])
        ef = errs(tp["part_id"], tmode, st2.pos, st2.rot, tp["pos"], tp["rot"])
        rows[key].append((eh, ef, info.get("iou", 0), info.get("evals", 0), r["task"], r.get("seed")))
    print(f"frames {len(t_all)} fit time median {1000 * np.median(t_all):.0f} ms max {1000 * max(t_all):.0f} ms")
    for key, rs in sorted(rows.items()):
        ks = [k for k in rs[0][0] if k != "z"] + ["z"]
        line = f"{key:44s} n={len(rs):3d} iou {np.median([x[2] for x in rs]):.3f} |"
        for k in ks:
            h = np.median([abs(x[0][k]) for x in rs])
            f_ = np.median([abs(x[1][k]) for x in rs])
            h9 = np.percentile([abs(x[0][k]) for x in rs], 90)
            f9 = np.percentile([abs(x[1][k]) for x in rs], 90)
            line += f" {k} {h:.2f}/{h9:.1f} -> {f_:.2f}/{f9:.1f} |"
        print(line)
        if "-v" in sys.argv:
            for x in rs:
                print("    ", x[4], x[5], {k: (round(x[0][k], 2), round(x[1][k], 2)) for k in x[0]}, round(x[2], 3))


if __name__ == "__main__":
    main()
