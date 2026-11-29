"""Refine the side cameras (left, right) on the robot silhouette.

Real: moving-robot foreground (|frame - episode median| after blur) in the policy-rollout episodes 59-89 (no
hands on the arm). Sim: MuJoCo segmentation of the robot posed with the real joint states. Pixels where the
robot sits in more than 35 % of an episode's frames are ignored (the median holds the robot there).
Score: soft IoU (Gaussian-blurred masks) over all frames; Nelder-Mead over 6 pose parameters (+ fovy).

    uv run --with opencv-python python audit/calib_side.py left [--fovy] [--lag 0]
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

SW, SH = 320, 180
EPISODES = list(range(59, 90))


def real_masks(cam: str, step: int, sim: Sim) -> tuple[list, np.ndarray, np.ndarray]:
    cache = TMP / f"fg_{cam}_{step}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return list(map(tuple, z["picks"])), z["fg"], z["ignore"]
    picks, fgs, ignores = [], [], []
    for ep in EPISODES:
        F = frames(ep, cam)
        st = states(ep)
        bg = np.median(F[::3].astype(np.float32), 0)
        # where the nominal sim robot sits most of the time: the median keeps it, so ignore it
        occ = np.zeros((SH, SW))
        for f in range(0, len(st), 3):
            sim.set_state(st[f])
            occ += sim.segment(cam) == 1
        occ /= len(range(0, len(st), 3))
        ignore = cv2.dilate((occ > 0.35).astype(np.uint8), np.ones((5, 5)))
        moved = np.linalg.norm(st[:, :6] - np.median(st[:, :6], 0), axis=1)
        for f in range(5, len(st) - 5, step):
            if moved[f] < 0.25:
                continue
            d = np.abs(cv2.GaussianBlur(F[f].astype(np.float32), (5, 5), 0) - cv2.GaussianBlur(bg, (5, 5), 0)).max(-1)
            fg = (d > 28).astype(np.uint8)
            fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3)))
            fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((9, 9)))
            picks.append((ep, f))
            fgs.append(cv2.resize(fg, (SW, SH), interpolation=cv2.INTER_AREA))
            ignores.append(ignore)
    np.savez(cache, picks=np.array(picks), fg=np.array(fgs), ignore=np.array(ignores))
    return picks, np.array(fgs), np.array(ignores)


def pose_from(p, base_pos, base_R):
    """p = [rx, ry, rz (deg, camera frame), tx, ty, tz (mm, camera frame), dfovy]."""
    R = base_R @ Rotation.from_rotvec(np.radians(p[:3])).as_matrix()
    pos = base_pos + base_R @ (np.asarray(p[3:6]) / 1000)
    return pos, R


def soft(m: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(m.astype(np.float32), (0, 0), 2.0)


class Scorer:
    def __init__(self, sim, cam, picks, fg, ignore, lag=0.0, use_frames=None):
        self.sim, self.cam = sim, cam
        self.idx = range(len(picks)) if use_frames is None else use_frames
        self.picks = picks
        self.fg = [soft(fg[i]) for i in range(len(picks))]
        self.keep = [(1 - ignore[i]).astype(np.float32) for i in range(len(picks))]
        self.lag = lag
        self.st = {ep: states(ep) for ep in {e for e, _ in picks}}
        self.base_pos, self.base_R, self.base_fovy = sim.camera_pose(cam)

    joint_offsets = np.zeros(7)

    def state(self, ep, f):
        st = self.st[ep]
        t = np.clip(f - self.lag, 0, len(st) - 1)
        i = int(np.floor(t))
        j = min(i + 1, len(st) - 1)
        return st[i] + (t - i) * (st[j] - st[i]) + self.joint_offsets

    def score(self, p, per_frame=False):
        if len(p) > 7:  # camera (6) + offsets (deg) on shoulder_lift, elbow, wrist_1
            self.joint_offsets = np.r_[0.0, np.radians(p[6:9]), 0.0, 0.0, 0.0]
            p = p[:6]
        pos, R = pose_from(p, self.base_pos, self.base_R)
        self.sim.set_camera(self.cam, pos, R, self.base_fovy + (p[6] if len(p) > 6 else 0.0))
        vals = []
        for i in self.idx:
            ep, f = self.picks[i]
            self.sim.set_state(self.state(ep, f))
            s = soft(self.sim.segment(self.cam) == 1)
            a, b, k = s * self.keep[i], self.fg[i] * self.keep[i], self.keep[i]
            vals.append(float(np.minimum(a, b).sum() / max(np.maximum(a, b).sum(), 1e-6)))
        self.sim.set_camera(self.cam, self.base_pos, self.base_R, self.base_fovy)
        return vals if per_frame else float(np.mean(vals))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cam")
    ap.add_argument("--step", type=int, default=12)
    ap.add_argument("--fovy", action="store_true")
    ap.add_argument("--lag", type=float, default=0.0)
    ap.add_argument("--joint-offsets", action="store_true")
    a = ap.parse_args()
    sim = Sim(SW, SH)
    picks, fg, ignore = real_masks(a.cam, a.step, sim)
    n = len(picks)
    train = list(range(0, n, 6))
    test = list(range(3, n, 6))
    sc = Scorer(sim, a.cam, picks, fg, ignore, a.lag, train)
    k = 9 if a.joint_offsets else (7 if a.fovy else 6)
    p0 = np.zeros(k)
    base = sc.score(p0)
    steps0 = [1.5] * 3 + [30] * 3 + ([1.0] * 3 if a.joint_offsets else [2])
    simplex = [p0] + [p0 + np.eye(k)[i] * steps0[i] for i in range(k)]
    res = minimize(lambda p: -sc.score(p), p0, method="Nelder-Mead",
                   options={"initial_simplex": np.array(simplex), "xatol": 0.05, "fatol": 1e-4, "maxfev": 400})
    # refine from the optimum with a smaller simplex
    steps1 = [0.4] * 3 + [8] * 3 + ([0.3] * 3 if a.joint_offsets else [0.5])
    simplex = [res.x] + [res.x + np.eye(k)[i] * steps1[i] for i in range(k)]
    res = minimize(lambda p: -sc.score(p), res.x, method="Nelder-Mead",
                   options={"initial_simplex": np.array(simplex), "xatol": 0.02, "fatol": 2e-5, "maxfev": 300})
    sc.idx = test
    test1 = sc.score(res.x)
    test0 = sc.score(p0)
    pos, R = pose_from(res.x[:6], sc.base_pos, sc.base_R)
    out = {"joint_offsets_deg_lift_elbow_wrist1": res.x[6:9].tolist() if a.joint_offsets else None,"camera": a.cam, "frames": n, "train_iou": [base, -res.fun], "test_iou": [test0, test1],
           "params_cam_frame": {"rot_deg": res.x[:3].tolist(), "trans_mm": res.x[3:6].tolist(),
                                "dfovy": float(res.x[6]) if k == 7 else 0.0},
           "rotation_deg": float(np.degrees(np.linalg.norm(np.radians(res.x[:3])))),
           "translation_mm": float(np.linalg.norm(res.x[3:6])),
           "world_pos": pos.tolist(), "world_R_cols_xyz": R.tolist(),
           "xyaxes": [*R[:, 0].tolist(), *R[:, 1].tolist()],
           "fovy": sc.base_fovy + (float(res.x[6]) if k == 7 else 0.0), "lag_frames": a.lag}
    tag = f"{a.cam}{'_fovy' if a.fovy else ''}{'_joff' if a.joint_offsets else ''}_lag{a.lag:g}"
    (TMP / f"calib_{tag}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
