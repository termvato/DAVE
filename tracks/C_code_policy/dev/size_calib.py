"""Metric size calibration of part masks per segmenter: survey short side (bolts, nuts), refine head width (bolts),
refine nut across-flats error. Prints one JSON line per (view, true part) match.

  python dev/size_calib.py TASK SEED0 SEED1 SEGNET [tint]
"""
import json
import math
import os
import sys

sys.path.insert(0, "dev")
import cv2  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

import sim  # noqa: E402
from run import install_tint, jpeg_roundtrip  # noqa: E402
from rcpolicy import geometry as G, perception as P, views  # noqa: E402
from rcpolicy.robot import TABLE_Z, Robot  # noqa: E402
from rcpolicy.segnet import Segmenter  # noqa: E402

task, s0, s1, segp = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
if len(sys.argv) > 5 and sys.argv[5] == "tint":
    os.environ["RCP_TINT"] = "1"
robot = Robot(str(sim.ASSETS))
sg = Segmenter(segp)
env = sim.make(task)
install_tint(env)


def short_long(mask, cp, cR, z):
    pts = P.mask_points(mask, robot.K_wrist, cp, cR, z)
    if len(pts) < 8:
        return None
    (w, h) = cv2.minAreaRect(pts.astype(np.float32) * 1000)[1]
    return sorted((w, h))


def head_width(mask, cp, cR):
    pts = P.mask_points(mask, robot.K_wrist, cp, cR, TABLE_Z + 0.02)
    if len(pts) <= 30:
        return None
    q_ = pts - pts.mean(0)
    ev, evec = np.linalg.eigh(q_.T @ q_ / len(q_))
    perp, along = q_ @ evec[:, 0], q_ @ evec[:, 1]
    bins = np.linspace(along.min(), along.max() + 1e-9, 9)
    widths = [np.ptp(perp[(along >= bins[i]) & (along < bins[i + 1])]) for i in range(8)
              if ((along >= bins[i]) & (along < bins[i + 1])).sum() > 5]
    return 1000 * max(widths) if widths else None


def nut_errs(mask, cp, cR):
    errs = {}
    for cand in ("nut_m24", "nut_m30", "nut_m36"):
        kc = G.KIT[cand]
        pts = P.mask_points(mask, robot.K_wrist, cp, cR, TABLE_Z + kc["th"])
        if len(pts) < 30:
            continue
        (w, h) = cv2.minAreaRect(pts.astype(np.float32) * 1000)[1]
        lo, hi = sorted((w, h))
        if hi / max(lo, 1e-6) >= 1.35:
            return None
        yaw = P.hex_yaw(pts, kc["af"])
        ns = np.array([[math.cos(yaw + k * math.pi / 3), math.sin(yaw + k * math.pi / 3)] for k in range(3)])
        proj = pts @ ns.T
        errs[cand] = round(float(np.mean(proj.max(0) - proj.min(0))) * 1000 - kc["af"] * 1000, 2)
    return errs


def fill_ratio(mask):
    m = mask.astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    f = np.zeros_like(m)
    cv2.drawContours(f, cs, -1, 1, -1)
    return round(float(m.sum()) / max(1, int(f.sum())), 3)


def pose_of(v):
    return [round(float(v["rot"][2, 0]), 2), round(float(v["rot"][2, 2]), 2)]


def _unused(v):
    ax = v["rot"][:, 0] if v["shape"] == "bolt" else v["rot"][:, 2]
    if v["shape"] == "bolt":
        return "standing" if abs(ax[2]) > 0.8 else ("lying" if abs(ax[2]) < 0.3 else "leaning")
    return "flat" if abs(v["rot"][2, 2]) > 0.8 else "edge"


d = env.data
for s in range(s0, s1 + 1):
    env.reset(s)
    t = sim.truth(env)
    truth = dict(t["parts"])
    for view in ("survey", "survey2"):
        q = views.survey_q(robot) if view == "survey" else views.survey_q(robot, views.SURVEY2_TCP)
        d.qpos[:6] = q
        mujoco.mj_forward(env.model, d)
        img = env._grab(d, "wrist", (640, 360))
        img = jpeg_roundtrip(img)
        lab = sg(img)
        cp, cR = robot.wrist_cam(q)
        insts = P.part_instances(lab)
        for name, v in truth.items():
            uv = P.project(robot.K_wrist, cp, cR, v["pos"][None])[0]
            if not (0 <= uv[0] < 640 and 0 <= uv[1] < 360):
                continue
            if not insts:
                print(json.dumps(dict(task=task, seed=s, view=view, part=v["part_id"], miss=True)))
                continue
            b = min(insts, key=lambda i: np.linalg.norm(i["centroid"] - uv))
            dist = float(np.linalg.norm(b["centroid"] - uv))
            rec = dict(task=task, seed=s, view=view, part=v["part_id"], pose=pose_of(v), cls=b["cls"], px=b["px"],
                       dpx=round(dist, 1))
            if dist > 40:
                rec["miss"] = True
            else:
                bl = short_long(b["mask"], cp, cR, TABLE_Z + 0.015)
                nl = short_long(b["mask"], cp, cR, TABLE_Z + 0.01)
                rec["bolt_lo_hi"] = [round(x, 1) for x in bl] if bl else None
                rec["fill"] = fill_ratio(b["mask"])
                rec["nut_lo_hi"] = [round(x, 1) for x in nl] if nl else None
            print(json.dumps(rec))
    # refine views: camera 0.36 m straight above each part
    for name, v in truth.items():
        if v["shape"] not in ("bolt", "nut") or name.startswith("clutter"):
            continue
        cam = np.array([v["pos"][0], v["pos"][1], TABLE_Z + 0.36])
        p, R = views.tcp_for_cam(robot, cam)
        q, ok = robot.ik(p, R, views.survey_q(robot), iters=300)
        if not ok:
            continue
        d.qpos[:6] = q
        mujoco.mj_forward(env.model, d)
        img = env._grab(d, "wrist", (640, 360))
        img = jpeg_roundtrip(img)
        lab = sg(img)
        cp, cR = robot.wrist_cam(q)
        insts = [i for i in P.part_instances(lab) if i["cls"] != "clutter"]
        uv = P.project(robot.K_wrist, cp, cR, v["pos"][None])[0]
        if not insts:
            continue
        b = min(insts, key=lambda i: np.linalg.norm(i["centroid"] - uv))
        rec = dict(task=task, seed=s, view="refine", part=v["part_id"], pose=pose_of(v), cls=b["cls"], px=b["px"])
        if v["shape"] == "bolt":
            rec["head_w"] = head_width(b["mask"], cp, cR)
        else:
            rec["nut_errs"] = nut_errs(b["mask"], cp, cR)
        print(json.dumps(rec))
