"""Side-camera poses on REAL frames: fixture silhouette IoU (fixture at its nominal pose, as on the real cell) for
the sim cell's camera poses vs Aymeric's measured poses (photoreal/measured/cameras.json), before and after our
per-episode self-calibration. First frame of each episode (arm at home).

  env -u PYTHONPATH .venv/bin/python tracks/D_eval/side_calib_real.py --repo <bNN/repo> --weights <bNN/weights>
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path("/home/termvato/VatoLabs/reality-check-hack")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--eps", default=",".join(str(i) for i in range(0, 90, 3)))
    ap.add_argument("--out", default="/tmp/claude-1000/side_calib_real.json")
    a = ap.parse_args()
    os.environ.setdefault("MUJOCO_GL", "egl")
    sys.path.insert(0, a.repo)
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from rcpolicy import sidecam, geometry as G
    from rcpolicy.robot import xyaxes_to_rot
    from rcpolicy.segnet import Segmenter
    seg = Segmenter(str(Path(a.weights) / "segnet.safetensors"))
    robust = Segmenter(str(Path(a.weights) / "segnet_robust.safetensors")) \
        if (Path(a.weights) / "segnet_robust.safetensors").is_file() else None
    nom = sidecam.nominal_cams()
    meas = json.load(open(ROOT / "photoreal/measured/cameras.json"))["cameras"]
    # measured poses are in the MuJoCo world (table top z 0, base at z 0.187); ours are in the base frame
    nominal_world = None
    try:
        from rc_engine.cell import CELL
        nominal_world = {n: np.asarray(CELL["cameras"][n]["pos"], float) for n in ("left", "right")}
    except Exception:  # noqa: BLE001
        pass
    ds = LeRobotDataset("w3joe/reality-check-dataset", root=str(ROOT / "data" / "reality-check-dataset"))
    ep_from = ds.meta.episodes["dataset_from_index"]
    fx = G.NOMINAL
    rows = []
    for e in [int(x) for x in a.eps.split(",")]:
        it = ds[int(ep_from[e])]
        for c in ("left", "right"):
            img = (it[f"observation.images.{c}"].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            Kc = sidecam.K(c)
            p_sim, R_sim = nom[c]
            m = meas[c]
            p_me = np.asarray(m["pos"], float) - np.array([0, 0, 0.187])
            R_me = xyaxes_to_rot(m["xyaxes"])
            from rcpolicy.robot import side_camera_K; Km = side_camera_K(float(m["fovy"]))
            for nn, net in [("plain", seg)] + ([("robust", robust)] if robust else []):
                lab = net(img)
                r = {"ep": e, "cam": c, "net": nn}
                for tag, p0, R0, KK in (("sim", p_sim, R_sim, Kc), ("meas", p_me, R_me, Km)):
                    pc, Rc, i0, i1 = sidecam.calibrate(lab, fx, p0, R0, KK)
                    r[tag] = [round(i0, 3), round(i1, 3), round(1000 * float(np.linalg.norm(pc - p0)), 1),
                              [round(float(v), 4) for v in pc]]
                rows.append(r)
    Path(a.out).write_text(json.dumps(rows))
    for c in ("left", "right"):
        for nn in ("plain", "robust"):
            rr = [r for r in rows if r["cam"] == c and r["net"] == nn]
            if not rr:
                continue
            for tag in ("sim", "meas"):
                i0 = np.median([r[tag][0] for r in rr]); i1 = np.median([r[tag][1] for r in rr])
                ok = sum(r[tag][1] >= 0.80 for r in rr)
                print(f"{c:5s} {nn:6s} {tag:4s} iou start {i0:.3f} after calib {i1:.3f}  accepted (>=0.80) {ok}/{len(rr)}"
                      f"  median shift {np.median([r[tag][2] for r in rr]):.0f} mm")
        if nominal_world is not None:
            print(f"{c}: sim cell pos (world) {nominal_world[c].round(4).tolist()}  measured {meas[c]['pos']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
