"""Leaning-bolt tilt from the side cameras vs truth (track MV, offline).

At the survey pose: wrist survey -> fixture fit + the leaning bolt's blob; side cameras self-calibrated on the
fixture; then perception._lean_fit (silhouette search over tilt and place along the face) run on each view's mask.
Reports the bolt axis error (deg) of: the engine's default lean (top of range, what the policy assumes before a
close look), the wrist survey view fit, the left fit, the right fit, and the close-look fit (camera 0.36 m above).

  python dev/side_lean.py --tasks s_b24_leaning,c2_lean16 --seeds 0-7
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sim  # noqa: E402

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from rcpolicy.segnet import Segmenter, DualSegmenter  # noqa: E402
from rcpolicy import sidecam, views  # noqa: E402
from rcpolicy import perception as P  # noqa: E402
from rcpolicy.robot import Robot, project, TABLE_Z  # noqa: E402


def ang(R1, R2) -> float:
    a = R1[:, 0] @ R2[:, 0]
    return math.degrees(math.acos(min(1.0, abs(a))))


def nearest_mask(lab, K, cp, cR, pos, exclude_robot=True):
    uv = project(K, cp, cR, pos[None])[0]
    best, bd = None, 1e9
    for inst in P.part_instances(lab, min_px=15):
        if inst["cls"] == "clutter":
            continue
        ys, xs = np.nonzero(inst["mask"])
        d = float(np.min(np.hypot(xs - uv[0], ys - uv[1])))
        if d < bd:
            best, bd = inst, d
    return (best, bd) if best is not None and bd < 25 else (None, bd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="s_b24_leaning")
    ap.add_argument("--seeds", default="0-3")
    args = ap.parse_args()
    from run import parse_seeds
    plain = Segmenter("data/segnet_v1.safetensors")
    segm = DualSegmenter(plain, Segmenter("data/segnet_v3.safetensors"))
    robot = Robot(str(sim.ASSETS))
    for task in args.tasks.split(","):
        env = sim.make(task)
        for s in parse_seeds(args.seeds):
            env.reset(s)
            d = env.data
            tr = sim.truth(env)
            q = views.survey_q(robot)
            d.qpos[:6] = q
            mujoco.mj_forward(env.model, d)
            img = env._grab(d, "wrist", (640, 360))
            cp, cR = robot.wrist_cam(q)
            K = robot.K_wrist
            lab = plain(img)
            fixture, _ = P.fit_fixture_any(img, lab, K, cp, cR)
            obs = {"images_np": {c: env._grab(d, c, (640, 360)) for c in ("left", "right")}}
            sv = sidecam.SideViews(segm, log=lambda m: None)
            sv.views(obs, fixture, sidecam._get_image)
            for n, p in tr["parts"].items():
                if not p["part_id"].startswith("bolt"):
                    continue
                ax = p["rot"][:, 0]
                if not (0.25 < abs(ax[2]) < 0.92):
                    continue  # not leaning
                rec = dict(task=task, seed=s, part=p["part_id"],
                           true_tilt=round(math.degrees(math.acos(abs(ax[2]))), 1))
                eng = P._engine_lean(p["part_id"], fixture, p["pos"][:2])
                if eng is not None:
                    rec["default_err"] = round(ang(eng[1], p["rot"]), 1)
                inst, _ = nearest_mask(lab, K, cp, cR, p["pos"])
                if inst is not None:
                    c = P.mask_points(inst["mask"], K, cp, cR, TABLE_Z + 0.01).mean(0)
                    f = P._lean_fit(p["part_id"], fixture, c, inst["mask"], K, cp, cR)
                    rec["wrist_survey"] = None if f is None else (round(ang(f[1], p["rot"]), 1), f[2])
                    xy0 = c
                else:
                    xy0 = p["pos"][:2]
                for cam in ("left", "right"):
                    cal = sv.cal.get(cam)
                    if cal is None:
                        rec[cam] = "uncal"
                        continue
                    pc, Rc, net = cal
                    Kc = sidecam.K(cam)
                    lab_c = net(obs["images_np"][cam])
                    inst_c, bd = nearest_mask(lab_c, Kc, pc, Rc, p["pos"])
                    if inst_c is None:
                        rec[cam] = f"no blob ({bd:.0f}px)"
                        continue
                    f = P._lean_fit(p["part_id"], fixture, xy0, inst_c["mask"], Kc, pc, Rc)
                    rec[cam] = None if f is None else (round(ang(f[1], p["rot"]), 1), f[2])
                # close look from 0.36 m straight above (the policy's refine view)
                pt, Rt = views.tcp_for_cam(robot, np.array([p["pos"][0], p["pos"][1], TABLE_Z + 0.36]))
                q2, ok = robot.ik(pt, Rt, q, iters=300)
                if ok:
                    d.qpos[:6] = q2
                    mujoco.mj_forward(env.model, d)
                    img2 = env._grab(d, "wrist", (640, 360))
                    cp2, cR2 = robot.wrist_cam(q2)
                    lab2 = plain(img2)
                    inst2, _ = nearest_mask(lab2, K, cp2, cR2, p["pos"])
                    if inst2 is not None:
                        f = P._lean_fit(p["part_id"], fixture, xy0, inst2["mask"], K, cp2, cR2)
                        rec["close"] = None if f is None else (round(ang(f[1], p["rot"]), 1), f[2])
                    d.qpos[:6] = q
                    mujoco.mj_forward(env.model, d)
                print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
