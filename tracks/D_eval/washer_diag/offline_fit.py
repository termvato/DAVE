"""Offline test of standing-bolt axis estimators on the close looks a diag_modal.py run saved (image, labels,
camera pose) against the truth tap. Light: numpy + cv2 on ~30 small masks, no simulator (mujoco is stubbed; only
the build's projection, heuristic and render-and-compare code is imported).

  python offline_fit.py RUN_DIR [--build DIR] [--part bolt|washer] [-v]

Estimators (error = estimate - true bearing-face centre, world xy, mm):
  logged   what the policy logged for that look (its heuristic: mask centroid on the half-height plane)
  heur     the same heuristic recomputed here (must equal `logged`: checks this script)
  heur+px  the heuristic with pixel centres at i + 0.5 (MuJoCo's convention; the build uses i)
  r2c      the build's render-and-compare fit in "standing" mode (x, y, yaw), started from `heur`
"""
from __future__ import annotations

import json
import math
import sys
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
FASTENERS = (ROOT / "reality-check-contestant-pack" / "reality-check-practice" / "engine" / "rc_engine" / "assets"
             / "fasteners")
UNDER_X = 0.5 * (0.100 - 0.0187)


def load_build(build: str):
    sys.modules.setdefault("mujoco", types.ModuleType("mujoco"))
    sys.path.insert(0, build)
    from rcpolicy import geometry as G
    from rcpolicy import perception as PC
    from rcpolicy import r2c

    r2c._mesh_path = lambda pid: FASTENERS / f"{pid}.obj"
    return G, PC, r2c


def looks(run: Path, want: str):
    for f in sorted(run.glob("*.json")):
        if f.name.startswith("analysis"):
            continue
        d = json.loads(f.read_text())
        for e in d.get("episodes", []):
            truth = e["truth"]
            i0 = max(i for i, r in enumerate(truth) if "reset" in r)
            rs = truth[i0]
            steps = {r["step"]: r for r in truth[i0 + 1:] if "tcp" in r}
            names = {v[0].split("_")[0]: n for n, v in rs["parts"].items()}
            k = 0
            for rec in e["diag"]:
                if rec.get("kind") != "refine" or "cp" not in rec or not (rec.get("part_id") or "").startswith(want):
                    continue
                if rec["step"] not in steps:
                    continue
                tp = steps[rec["step"]]["parts"][names[want]]
                pos, R = np.asarray(tp[0], float), np.asarray(tp[1], float).reshape(3, 3)
                true = (pos + R[:, 0] * UNDER_X)[:2] if want == "bolt" else pos[:2]
                k += 1
                yield dict(task=f.stem, seed=e["seed"], k=k, rec=rec, true=true, true_R=R, true_c=pos,
                           npz=run / "images" / f"{f.stem}__{rec['file']}")


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    run = Path(args[0])
    build = sys.argv[sys.argv.index("--build") + 1] if "--build" in sys.argv else \
        "/tmp/claude-1000/-home-danb-git-DAVE/088d4990-764c-42e8-9ce6-45de9624e0df/scratchpad/builds/sub22"
    want = sys.argv[sys.argv.index("--part") + 1] if "--part" in sys.argv else "bolt"
    verbose = "-v" in sys.argv
    G, PC, r2c = load_build(build)
    from rcpolicy.robot import TABLE_Z, backproject_plane, project

    rows = []
    for lk in looks(run, want):
        rec = lk["rec"]
        z = np.load(lk["npz"])
        lab = z["lab"]
        K = np.asarray(rec["K"], float).reshape(3, 3)
        cp, cR = np.asarray(rec["cp"], float), np.asarray(rec["cR"], float).reshape(3, 3)
        pid = rec["part_id"]
        expect = project(K, cp, cR, np.asarray(rec["pos_in"], float)[None])[0]
        best, bd = None, 1e9
        for inst in PC.part_instances(lab):
            if inst["cls"] == "clutter":
                continue
            d = np.linalg.norm(inst["centroid"] - expect) + (0 if inst["cls"] == pid else 80)
            if d < bd:
                best, bd = inst, d
        if best is None:
            continue
        true = lk["true"]
        cam = cp[:2]
        u = (cam - true) / max(np.linalg.norm(cam - true), 1e-9)
        out = dict(task=lk["task"], seed=lk["seed"], k=lk["k"], cam_off=1000 * float(np.linalg.norm(cam - true)),
                   px=int(best["px"]), cls=best["cls"], purity=round(best["purity"], 3))
        est = {"logged": np.asarray(rec["pos_out"], float)[:2]}
        if want == "bolt":
            st = PC.estimate_part(dict(best, cls=pid), K, cp, cR, None, force="standing")
            est["heur"] = st.pos[:2]
            k_ = G.KIT[pid]
            ys, xs = np.nonzero(best["mask"])
            uv = np.stack([xs + 0.5, ys + 0.5], 1).astype(float)
            est["heur+px"] = backproject_plane(K, cp, cR, uv, TABLE_Z + 0.5 * (k_["L"] + k_["hh"]))[:, :2].mean(0)
            fit = r2c.fit_part(best["mask"], lab, K, cp, cR, pid, "standing", st.pos, st.rot)
            est["r2c"] = fit[0][:2]
            out["iou"] = round(fit[3], 4)
            out["yaw_fit"] = round(math.degrees(fit[2][2]) % 60, 1)
            Rt = lk["true_R"]
            out["yaw_true"] = round(math.degrees(math.atan2(Rt[1, 2], Rt[0, 2])) % 60, 1)
        else:
            st = PC.estimate_part(dict(best, cls=pid), K, cp, cR, None)
            est["heur"] = st.pos[:2]
            fit = r2c.fit_part(best["mask"], lab, K, cp, cR, pid, "washer", st.pos, st.rot)
            est["r2c"] = fit[0][:2]
            out["iou"] = round(fit[3], 4)
        for name, e in est.items():
            err = (np.asarray(e, float) - true) * 1000
            out[name] = [round(float(err[0]), 2), round(float(err[1]), 2)]
            out[name + "_n"] = float(np.linalg.norm(err))
            out[name + "_cam"] = float(err @ u)
        rows.append(out)
    names = [n for n in ("logged", "heur", "heur+px", "r2c") if n in rows[0]]
    print(f"{len(rows)} looks of the {want}; error norms in mm (and the component toward the camera's nadir)")
    for o in rows:
        print(f"{o['task'][:13]:13s} {o['seed']:>10d} look {o['k']} cam_off {o['cam_off']:5.1f} px {o['px']:5d} "
              + " ".join(f"{n} {o[n + '_n']:.2f}({o[n + '_cam']:+.2f})" for n in names)
              + (f" iou {o.get('iou')} yaw fit/true {o.get('yaw_fit')}/{o.get('yaw_true')}" if want == "bolt" else f" iou {o.get('iou')}")
              + (f" r2c_xy {o['r2c']}" if verbose else ""))
    for sel, lab_ in ((lambda o: True, "all looks"), (lambda o: o["k"] == 1, "first look"), (lambda o: o["k"] == 2, "second look")):
        rs = [o for o in rows if sel(o)]
        if not rs:
            continue
        print(f"{lab_:12s} n={len(rs):2d} " + "  ".join(
            f"{n}: mean {np.mean([o[n + '_n'] for o in rs]):.2f} max {np.max([o[n + '_n'] for o in rs]):.2f} "
            f"bias {np.round(np.mean([o[n] for o in rs], 0), 2).tolist()}" for n in names))


if __name__ == "__main__":
    main()
