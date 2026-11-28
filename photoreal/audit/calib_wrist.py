"""Refine the wrist camera mount (pose in its tool0 body frame, and fovy) on the cyan fixture.

The fixture stands at the cell.json nominal pose (supported by the forward-kinematics release points and the
side cameras) or at per-episode poses from a fit_fixture.py output (--fixture). Frames: pick_wrist_frames.py
(whole fixture in view, gripper open, camera 0.33-0.69 m above the table).

    uv run --with opencv-python python audit/calib_wrist.py [--fixture fixture_side.json] [--no-fovy]
"""
from __future__ import annotations

import argparse
import json
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import cv2  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

from common import *  # noqa: E402,F403
from fixture_masks import fixture_mask  # noqa: E402
from rc_engine import cell  # noqa: E402

NOM = cell.FIXTURE_NOMINAL


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixture", default="")
    ap.add_argument("--no-fovy", action="store_true")
    ap.add_argument("--out", default="calib_wrist")
    a = ap.parse_args()
    sim = Sim(320, 180)
    m = sim.m
    wid = m.camera("wrist").id
    pos0, quat0, fovy0 = m.cam_pos[wid].copy(), m.cam_quat[wid].copy(), float(m.cam_fovy[wid])
    R0 = np.zeros(9)
    mujoco.mju_quat2Mat(R0, quat0)
    R0 = R0.reshape(3, 3)
    picks = json.loads((TMP / "wrist_picks.json").read_text())
    fix = json.loads((TMP / a.fixture).read_text()) if a.fixture else {}
    items = []
    for ep_s, lst in picks.items():
        ep = int(ep_s)
        if a.fixture and ep_s not in fix:
            continue
        st = states(ep)
        fp = fix.get(ep_s, {"x": NOM["xy"][0], "y": NOM["xy"][1], "yaw_deg": NOM["yaw_deg"]})
        fr = [c[0] for c in lst]
        for f, im in zip(fr, frames(ep, "wrist", fr)):
            mask = cv2.resize(fixture_mask(im), (320, 180), interpolation=cv2.INTER_NEAREST)
            items.append((ep, f, st[f], (fp["x"], fp["y"], fp["yaw_deg"]), mask))
    # blob filter against the nominal render, generous
    keep_items = []
    for ep, f, s, fp, mask in items:
        sim.set_fixture(*fp)
        sim.set_state(s)
        near = cv2.dilate((sim.segment("wrist") == 2).astype(np.uint8), np.ones((61, 61)))
        n, lab = cv2.connectedComponents(mask)
        keep = np.zeros_like(mask)
        for i in range(1, n):
            if (near[lab == i] > 0).mean() > 0.5:
                keep[lab == i] = 1
        if keep.sum() > 100:
            keep_items.append((ep, f, s, fp, keep))
    items = keep_items
    print(len(items), "frames", flush=True)

    def setp(p):
        R = R0 @ Rotation.from_rotvec(np.radians(p[:3])).as_matrix()
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, R.ravel())
        m.cam_pos[wid] = pos0 + R0 @ (np.asarray(p[3:6]) / 1000)
        m.cam_quat[wid] = q
        m.cam_fovy[wid] = fovy0 + (p[6] if len(p) > 6 else 0.0)

    def score(p, idx=None):
        setp(p)
        vals = []
        for i in (range(len(items)) if idx is None else idx):
            ep, f, s, fp, mask = items[i]
            sim.set_fixture(*fp)
            sim.set_state(s)
            seg = sim.segment("wrist") == 2
            vals.append((seg & (mask > 0)).sum() / max((seg | (mask > 0)).sum(), 1))
        return float(np.mean(vals))

    train = list(range(0, len(items), 2))
    test = list(range(1, len(items), 2))
    k = 6 if a.no_fovy else 7
    p0 = np.zeros(k)
    steps = np.array([2, 2, 2, 15, 15, 15, 2.0])[:k]
    simplex = [p0] + [p0 + np.eye(k)[i] * steps[i] for i in range(k)]
    r = minimize(lambda p: -score(p, train), p0, method="Nelder-Mead",
                 options={"initial_simplex": np.array(simplex), "xatol": 0.02, "fatol": 1e-5, "maxfev": 900})
    simplex = [r.x] + [r.x + np.eye(k)[i] * steps[i] * 0.25 for i in range(k)]
    r = minimize(lambda p: -score(p, train), r.x, method="Nelder-Mead",
                 options={"initial_simplex": np.array(simplex), "xatol": 0.01, "fatol": 1e-6, "maxfev": 600})
    out = {"frames": len(items), "train_iou": [score(p0, train), score(r.x, train)],
           "test_iou": [score(p0, test), score(r.x, test)],
           "rot_deg_cam_frame": r.x[:3].tolist(), "trans_mm_cam_frame": r.x[3:6].tolist(),
           "fovy": fovy0 + (float(r.x[6]) if k > 6 else 0.0),
           "rotation_deg": float(np.linalg.norm(r.x[:3])), "translation_mm": float(np.linalg.norm(r.x[3:6]))}
    setp(r.x)
    out["cam_pos_in_body"] = m.cam_pos[wid].tolist()
    out["cam_quat_in_body"] = m.cam_quat[wid].tolist()
    out["body"] = m.body(m.cam_bodyid[wid]).name
    Rn = np.zeros(9)
    mujoco.mju_quat2Mat(Rn, m.cam_quat[wid])
    Rn = Rn.reshape(3, 3)
    out["xyaxes_in_body"] = [*Rn[:, 0].tolist(), *Rn[:, 1].tolist()]
    (TMP / f"{a.out}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
