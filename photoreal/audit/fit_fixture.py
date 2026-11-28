"""Fixture pose (x, y, yaw; optional table-height offset dz) from cyan masks, with known camera poses.

Per episode (default) or jointly. The wrist camera pose comes from forward kinematics alone, so a wrist-only
fit measures the fixture in the robot base frame without trusting the side-camera calibration.

    uv run --with opencv-python python audit/fit_fixture.py --cams wrist --frames 0,2,4 [--dz] [--side-calib]
"""
from __future__ import annotations

import argparse
import json
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import cv2  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

from common import *  # noqa: E402,F403
from fixture_masks import fixture_mask  # noqa: E402
from rc_engine import cell  # noqa: E402

NOM = cell.FIXTURE_NOMINAL


def apply_side_calib(sim: Sim, tag: str) -> None:
    for cam in ("left", "right"):
        c = json.loads((TMP / f"calib_{cam}{tag}.json").read_text())
        sim.set_camera(cam, np.array(c["world_pos"]), np.array(c["world_R_cols_xyz"]), c["fovy"])


def set_dz(sim: Sim, dz: float, z0) -> None:
    """Raise the table top (and so the fixture) by dz relative to the robot: move the fixture body."""
    mid = sim.m.body_mocapid[sim.fixture_body]
    sim.d.mocap_pos[mid][2] = z0 + dz
    mujoco.mj_kinematics(sim.m, sim.d)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cams", default="wrist")
    ap.add_argument("--frames", default="0,3,6")
    ap.add_argument("--episodes", default="all")
    ap.add_argument("--dz", action="store_true", help="also fit a table-height offset (one per episode)")
    ap.add_argument("--side-calib", default="", help="suffix of calib_<cam><suffix>.json to use, e.g. _lag0")
    ap.add_argument("--out", default="fixture_fit")
    ap.add_argument("--picks", default="", help="json {episode: [[frame, ...], ...]} (pick_wrist_frames.py)")
    ap.add_argument("--fovy", action="store_true", help="also fit the wrist camera fovy (per episode)")
    a = ap.parse_args()
    sim = Sim()
    if a.side_calib:
        apply_side_calib(sim, a.side_calib)
    cams = a.cams.split(",")
    eps = sorted(episodes()) if a.episodes == "all" else [int(x) for x in a.episodes.split(",")]
    fr = [int(x) for x in a.frames.split(",")]
    mid = sim.m.body_mocapid[sim.fixture_body]
    z0 = float(sim.d.mocap_pos[mid][2])
    results = {}
    picks = json.loads((TMP / a.picks).read_text()) if a.picks else None
    if picks:
        eps = [int(e) for e in picks if len(picks[e]) >= 2]
    wid = sim.m.camera("wrist").id
    fovy0 = float(sim.m.cam_fovy[wid])
    for ep in eps:
        st = states(ep)
        if picks:
            fr = [c[0] for c in picks[str(ep)]]
        real = {}
        for cam in cams:
            imgs = frames(ep, cam, fr)
            for f, im in zip(fr, imgs):
                real[(cam, f)] = fixture_mask(im)
        # keep blobs touching the nominal sim fixture (dilated): drops windows and other cyan things
        sim.set_fixture(NOM["xy"][0], NOM["xy"][1], NOM["yaw_deg"])
        for (cam, f), m in real.items():
            sim.set_state(st[f])
            near = cv2.dilate((sim.segment(cam) == 2).astype(np.uint8), np.ones((61, 61)))
            n, lab = cv2.connectedComponents(m)
            keep = np.zeros_like(m)
            for i in range(1, n):
                blob = lab == i
                if (near[blob] > 0).mean() > 0.5:
                    keep[blob] = 1
            real[(cam, f)] = keep

        def score(p):
            sim.set_fixture(p[0], p[1], p[2])
            if a.dz:
                set_dz(sim, p[3], z0)
            if a.fovy:
                sim.m.cam_fovy[wid] = p[4]
            vals = []
            for (cam, f), m in real.items():
                sim.set_state(st[f])
                s = sim.segment(cam) == 2
                vals.append((s & (m > 0)).sum() / max((s | (m > 0)).sum(), 1))
            return float(np.mean(vals))

        p0 = [NOM["xy"][0], NOM["xy"][1], NOM["yaw_deg"]] + ([0.0] if a.dz else []) + ([fovy0] if a.fovy else [])
        steps = [0.02, 0.02, 3.0] + ([0.01] if a.dz else []) + ([2.0] if a.fovy else [])
        x0 = np.array(p0)
        simplex = [x0] + [x0 + np.eye(len(x0))[i] * steps[i] for i in range(len(x0))]
        best = minimize(lambda p: -score(p), x0, method="Nelder-Mead",
                        options={"initial_simplex": np.array(simplex), "xatol": 1e-4, "fatol": 1e-5, "maxfev": 400})
        nominal = score(p0)
        results[ep] = {"x": best.x[0], "y": best.x[1], "yaw_deg": best.x[2], "dz": best.x[3] if a.dz else 0.0,
                       "fovy": best.x[4] if a.fovy else fovy0, "frames": fr,
                       "iou": -best.fun, "iou_nominal": nominal, "task": episodes()[ep]["tasks"][0][:30]}
        r = results[ep]
        print(f"ep {ep:2d} x {r['x']*1000:6.1f} y {r['y']*1000:6.1f} yaw {r['yaw_deg']:7.2f} dz {r['dz']*1000:5.1f} mm "
              f"fovy {r['fovy']:.2f} IoU {r['iou_nominal']:.3f} -> {r['iou']:.3f}", flush=True)
        sim.set_fixture(NOM["xy"][0], NOM["xy"][1], NOM["yaw_deg"])
        set_dz(sim, 0.0, z0)
        sim.m.cam_fovy[wid] = fovy0
    (TMP / f"{a.out}.json").write_text(json.dumps(results, indent=1))
    arr = np.array([[r["x"], r["y"], r["yaw_deg"], r["dz"], r["fovy"], r["iou"]] for r in results.values()])
    print("median", np.median(arr, 0).round(4), "std", arr.std(0).round(4))


if __name__ == "__main__":
    main()
