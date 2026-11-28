"""Offline side-camera accuracy vs sim truth (track MV).

Per episode at the start pose: self-calibrate left/right from the fixture silhouette (fixture pose = truth, or the
wrist survey fit with --wrist), then detect + fuse part blobs; report camera reprojection error of the true part
centres (nominal vs calibrated) and, per true part, the side-camera xy error and z.

  python dev/side_eval.py --tasks s_all_tray4,s_wash_ypos_tray --seeds 0-7 --segnet data/segnet_v1.safetensors
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sim  # noqa: E402

import numpy as np  # noqa: E402

from rcpolicy.segnet import Segmenter  # noqa: E402
from rcpolicy import sidecam  # noqa: E402
from rcpolicy.robot import project  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="s_all_tray4")
    ap.add_argument("--seeds", default="0-3")
    ap.add_argument("--segnet", required=True)
    ap.add_argument("--wrist", action="store_true", help="fixture from the wrist survey fit, not truth")
    args = ap.parse_args()
    from run import parse_seeds
    segm = Segmenter(args.segnet)
    nom = sidecam.nominal_cams()
    for task in args.tasks.split(","):
        env = sim.make(task)
        for s in parse_seeds(args.seeds):
            raw = env.reset(s)
            d = env.data
            tr = sim.truth(env)
            fixture = tr["fixture"]
            if args.wrist:
                import mujoco
                from rcpolicy.robot import Robot
                from rcpolicy import views
                from rcpolicy.perception import fit_fixture_any
                robot = Robot(str(sim.ASSETS))
                q = views.survey_q(robot)
                d.qpos[:6] = q
                mujoco.mj_forward(env.model, d)
                img = env._grab(d, "wrist", (640, 360))
                cp, cR = robot.wrist_cam(q)
                fixture, _ = fit_fixture_any(img, segm(img), robot.K_wrist, cp, cR)
                raw_imgs = {c: env._grab(d, c, (640, 360)) for c in ("left", "right")}
            else:
                raw_imgs = raw.images
            pts = np.array([p["pos"] for p in tr["parts"].values()])
            vw = {}
            rec = dict(task=task, seed=s)
            for c in ("left", "right"):
                Kc = sidecam.K(c)
                cid = env.model.camera(c).id
                tp = d.cam_xpos[cid] - np.array([0, 0, sim.BASE_Z])
                tR = d.cam_xmat[cid].reshape(3, 3)
                lab = segm(raw_imgs[c])
                p0, R0 = nom[c]
                pc, Rc, i0, i1 = sidecam.calibrate(lab, fixture, p0, R0, Kc)
                uv_t = project(Kc, tp, tR, pts)
                e0 = np.linalg.norm(project(Kc, p0, R0, pts) - uv_t, axis=1)
                e1 = np.linalg.norm(project(Kc, pc, Rc, pts) - uv_t, axis=1)
                rec[c] = dict(iou=(round(i0, 3), round(i1, 3)), reproj_px_nom=round(float(np.median(e0)), 1),
                              reproj_px_cal=round(float(np.median(e1)), 1))
                vw[c] = (sidecam.blobs(lab, pc, Rc, Kc, fixture), pc, Rc, Kc)
            dets = sidecam.fuse(vw)
            per = {}
            for n, p in tr["parts"].items():
                if not dets:
                    per[n] = None
                    continue
                dd = [np.linalg.norm(x["xy"] - p["pos"][:2]) for x in dets]
                k = int(np.argmin(dd))
                x = dets[k]
                per[n] = dict(pid=p["part_id"], err_mm=round(1000 * dd[k], 1), seen=x["seen_by"],
                              z=None if x["xyz"] is None else round(float(x["xyz"][2] + 0.187), 3),
                              true_z=round(float(p["pos"][2] + 0.187), 3), cls=x["cls"],
                              xy=np.round(p["pos"][:2], 3).tolist())
            rec["parts"] = per
            rec["n_dets"] = len(dets)
            print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
