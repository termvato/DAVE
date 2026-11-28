"""Why does the policy see the real fixture about 48 mm off? Fit the real wrist camera from the recordings.

Input: the fixture's cyan mask in wrist frames taken all through the 90 real episodes, with the joint angles at each
frame (made by `modal run modal_real.py::wristdata`). The fixture does not move, the camera does, so many viewpoints
separate two explanations that look the same from the home pose alone:
  B  the simulator's camera model is right and the fixture stands somewhere else;
  C  the fixture is at its nominal pose and the real camera differs from the model (mount angle, position, focal length).
Each hypothesis is fitted on half the episodes and scored on the other half by silhouette overlap (IoU), the same
measure the policy's own fixture fit uses.

  uv run --no-project --python 3.12 --with mujoco==4.0.1 --with numpy --with scipy --with opencv-python-headless \
      python tracks/E_real_video/wrist_calib.py /tmp/wristcal
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[2]
ENGINE = ROOT / "reality-check-contestant-pack" / "reality-check-practice" / "engine"
sys.path.insert(0, str(ENGINE))
import mujoco  # noqa: E402
from rc_engine import cell  # noqa: E402
from rc_engine import embodiment as E  # noqa: E402

W, H, S = 640, 360, 0.5  # masks are stored at half size
TABLE_Z = float(cell.CELL["table_z_in_base"])
NOMINAL = (0.594, 0.009, math.radians(-90.0))
SPEC = json.loads((ENGINE / "rc_engine" / "assets" / "fixture" / "fixture_v3.json").read_text())
MM = 0.001
VALID_ROWS = int(0.69 * H * S)  # the gripper fingers fill the bottom of the wrist image


def _box(xr, yr, z0, z1):
    return np.array([[x, y, z] for x in xr for y in yr for z in (z0, z1)], float)


BLOCK = _box(np.array(SPEC["block"]["x"]) * MM, np.array(SPEC["block"]["y"]) * MM, 0.0, SPEC["block"]["top_z"] * MM)
TRAY = _box((-0.5 * SPEC["footprint"][0] * MM, SPEC["block"]["x"][0] * MM),
            (-0.5 * SPEC["footprint"][1] * MM, 0.5 * SPEC["footprint"][1] * MM), 0.0, SPEC["tray"]["wall_top_z"] * MM)


def rot(rx, ry, rz):
    cx, sx, cy, sy, cz, sz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
    return (np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
            @ np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]))


class Cams:
    """Model wrist-camera pose (base frame) for each sample, from the engine's own robot model."""

    def __init__(self, qs):
        m = E.robot_spec().compile()
        d = mujoco.MjData(m)
        cam, base = m.camera(E.WRIST_CAMERA).id, m.body("base_link").id
        qadr = [int(m.jnt_qposadr[m.joint(j).id]) for j in E.ARM_JOINTS]
        self.pos, self.R = [], []
        for q in qs:
            d.qpos[qadr] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_camlight(m, d)
            rb = d.xmat[base].reshape(3, 3)
            self.pos.append(rb.T @ (d.cam_xpos[cam] - d.xpos[base]))
            self.R.append(rb.T @ d.cam_xmat[cam].reshape(3, 3))
        self.fy = 0.5 * H / math.tan(math.radians(E.WRIST_CAMERA_FOVY) / 2)


def render(pose, pos, R, fy, cx=W / 2, cy=H / 2):
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    out = np.zeros((int(H * S), int(W * S)), np.uint8)
    for corners in (BLOCK, TRAY):
        pc = (corners @ Rz.T + np.array([x, y, TABLE_Z]) - pos) @ R
        z = -pc[:, 2]
        if (z < 0.02).any():
            continue
        uv = np.stack([fy * pc[:, 0] / z + cx, -fy * pc[:, 1] / z + cy], 1) * S
        hull = cv2.convexHull(uv.astype(np.float32))
        cv2.fillConvexPoly(out, np.round(hull * 16).astype(np.int32), 1, lineType=cv2.LINE_8, shift=4)
    return out.astype(bool)


def corrected(cams, i, cam_p):
    rx, ry, rz, tx, ty, tz, ls = cam_p
    return cams.pos[i] + cams.R[i] @ np.array([tx, ty, tz]), cams.R[i] @ rot(rx, ry, rz), cams.fy * math.exp(ls)


def ious(cams, masks, idx, cam_p, fix):
    out = []
    for i in idx:
        p, R, fy = corrected(cams, i, cam_p)
        r = render(fix, p, R, fy)[:VALID_ROWS]
        m = masks[i][:VALID_ROWS]
        out.append((r & m).sum() / max((r | m).sum(), 1))
    return np.array(out)


ZERO_CAM = np.zeros(7)
SCALE = np.array([0.02, 0.02, 0.02, 0.01, 0.01, 0.01, 0.03, 0.01, 0.01, 0.03])  # one optimiser unit per parameter


def fit(cams, masks, idx, free_cam, free_fix: bool, x0=None):
    def unpack(v):
        v = np.asarray(v) * SCALE[sel]
        full = np.concatenate([ZERO_CAM, NOMINAL]).copy()
        full[sel] += v
        return full[:7], tuple(full[7:])

    cam_sel = list(free_cam) if isinstance(free_cam, (list, tuple)) else ([True] * 7 if free_cam else [False] * 7)
    sel = np.array(cam_sel + ([True] * 3 if free_fix else [False] * 3)).astype(bool)
    if not sel.any():
        return ZERO_CAM, NOMINAL
    start = np.zeros(int(sel.sum())) if x0 is None else x0

    def loss(v):
        c, f = unpack(v)
        return 1.0 - float(ious(cams, masks, idx, c, f).mean())

    best = minimize(loss, start, method="Powell", options={"xtol": 1e-2, "ftol": 1e-4, "maxfev": 4000})
    return unpack(best.x)


def main(folder: str, only: tuple = ()) -> None:
    folder = Path(folder)
    rows = json.loads((folder / "rows.json").read_text())
    n = len(rows)
    masks = np.unpackbits(np.frombuffer((folder / "masks.bits").read_bytes(), np.uint8), count=n * 180 * 320).reshape(n, 180, 320).astype(bool)
    cams = Cams([r["q"] for r in rows])
    speed = np.array([np.abs(r["qd"]).max() for r in rows])
    area = np.array([m[:VALID_ROWS].sum() for m in masks])
    border = np.array([m[0].sum() + m[:VALID_ROWS, 0].sum() + m[:VALID_ROWS, -1].sum() for m in masks])
    ok = (speed < 0.15) & (area > 1200) & (area < 0.5 * VALID_ROWS * 320) & (border < 40)
    ep = np.array([r["ep"] for r in rows])
    height = np.array([p[2] - TABLE_Z for p in cams.pos])
    print(f"{n} samples, {ok.sum()} usable (slow arm, fixture fully in view above the fingers), "
          f"{len(set(ep[ok]))} episodes; camera height above the table {height[ok].min():.2f}-{height[ok].max():.2f} m")
    rng = np.random.default_rng(0)
    train = np.array([i for i in np.flatnonzero(ok) if ep[i] % 2 == 0])
    test = np.array([i for i in np.flatnonzero(ok) if ep[i] % 2 == 1])
    train = rng.choice(train, min(350, len(train)), replace=False)
    results = {}
    for name, fc, ff in (("A model camera, nominal fixture", False, False), ("B model camera, fixture moved", False, True),
                         ("C camera corrected, nominal fixture", True, False), ("D both free", True, True),
                         ("C1 camera turned only, nominal fixture", [1, 1, 1, 0, 0, 0, 0], False),
                         ("C2 camera shifted only, nominal fixture", [0, 0, 0, 1, 1, 1, 0], False),
                         ("C3 camera turned about x and y only, nominal fixture", [1, 1, 0, 0, 0, 0, 0], False)):
        if only and not name.startswith(tuple(only)):
            continue
        c, f = fit(cams, masks, train, fc, ff)
        tr, te = ious(cams, masks, train, c, f), ious(cams, masks, test, c, f)
        results[name] = (c, f, te)
        print(f"\n{name}: IoU train {tr.mean():.3f}, held-out {te.mean():.3f} (median {np.median(te):.3f}, {len(te)} frames)")
        if ff:
            print(f"   fixture: dx {1000 * (f[0] - NOMINAL[0]):+.1f} mm, dy {1000 * (f[1] - NOMINAL[1]):+.1f} mm, yaw {math.degrees(f[2] - NOMINAL[2]):+.2f} deg")
        if fc is not False:
            print(f"   camera: tilt about its x {math.degrees(c[0]):+.2f}, y {math.degrees(c[1]):+.2f}, z {math.degrees(c[2]):+.2f} deg; "
                  f"shift x {1000 * c[3]:+.1f}, y {1000 * c[4]:+.1f}, z {1000 * c[5]:+.1f} mm; focal x{math.exp(c[6]):.3f} "
                  f"(fovy {2 * math.degrees(math.atan(0.5 * H / (cams.fy * math.exp(c[6])))):.1f} deg)")
        lo, hi = height[test] < np.median(height[test]), height[test] >= np.median(height[test])
        print(f"   held-out IoU by camera height: low {te[lo].mean():.3f}, high {te[hi].mean():.3f}")
    json.dump({**(json.load(open(folder / "fit.json")) if (folder / "fit.json").exists() else {}), **{k: {"camera": [float(x) for x in v[0]], "fixture": [float(x) for x in v[1]], "heldout_iou": float(v[2].mean())}
               for k, v in results.items()}}, open(folder / "fit.json", "w"), indent=1)
    # overlays at the home pose for a visual check
    for shot in sorted(folder.glob("ep*_f000.jpg"))[:6]:
        e = int(shot.stem[2:5])
        i = next((k for k, r in enumerate(rows) if r["ep"] == e and r["frame"] == 0), None)
        if i is None:
            continue
        img = cv2.imread(str(shot))
        tiles = []
        for name in ("A model camera, nominal fixture", "C camera corrected, nominal fixture"):
            if name not in results:
                continue
            c, f, _ = results[name]
            p, R, fy = corrected(cams, i, c)
            r = cv2.resize(render(f, p, R, fy).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
            edge = cv2.morphologyEx(r, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(bool)
            t = img.copy()
            t[edge] = (0, 0, 255)
            cv2.putText(t, name[:1], (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            tiles.append(t)
        if tiles:
            cv2.imwrite(str(folder / f"overlay_{shot.stem}.jpg"), np.hstack(tiles))


if __name__ == "__main__":
    main(sys.argv[1], tuple(sys.argv[2].split(",")) if len(sys.argv) > 2 else ())
