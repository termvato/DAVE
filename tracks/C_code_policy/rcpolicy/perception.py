"""Camera-only perception: fixture pose and parts from wrist views with exactly known camera poses.

The wrist camera pose comes from forward kinematics of the measured joints (the camera is fixed to the
bracket), so every wrist image is a calibrated view. The table top is the plane z = TABLE_Z.
"""
from __future__ import annotations

import math
import os

import cv2
import numpy as np

from . import geometry as G
from . import task_parse
from .robot import IMG_H, IMG_W, TABLE_Z, backproject_plane, project

MM = 0.001

# ---------------------------------------------------------------- colour masks


def hsv(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_RGB2HSV)


def cyan_mask(img: np.ndarray, h: np.ndarray | None = None) -> np.ndarray:
    h = hsv(img) if h is None else h
    return ((h[..., 0] >= 82) & (h[..., 0] <= 106) & (h[..., 1] >= 90) & (h[..., 2] >= 50)).astype(np.uint8)


def part_mask(img: np.ndarray, h: np.ndarray | None = None) -> np.ndarray:
    """Grey PLA parts: bright and unsaturated against the dark wood table."""
    h = hsv(img) if h is None else h
    return ((h[..., 1] <= 45) & (h[..., 2] >= 135)).astype(np.uint8)


# ---------------------------------------------------------------- fixture model

SPEC = G.SPEC
_BLOCK = (np.array(SPEC["block"]["x"]) * MM, np.array(SPEC["block"]["y"]) * MM, SPEC["block"]["top_z"] * MM)
_TRAY_X = (-0.5 * SPEC["footprint"][0] * MM, SPEC["block"]["x"][0] * MM)
_TRAY_Y = (-0.5 * SPEC["footprint"][1] * MM, 0.5 * SPEC["footprint"][1] * MM)
_TRAY_Z = SPEC["tray"]["wall_top_z"] * MM


def _box_corners(xr, yr, z0, z1) -> np.ndarray:
    return np.array([[x, y, z] for x in xr for y in yr for z in (z0, z1)])


_BLOCK_C = _box_corners(_BLOCK[0], _BLOCK[1], 0.0, _BLOCK[2])
_TRAY_C = _box_corners(_TRAY_X, _TRAY_Y, 0.0, _TRAY_Z)


def fixture_points(pose, local: np.ndarray) -> np.ndarray:
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    return local @ R.T + np.array([x, y, TABLE_Z])


def render_fixture(pose, K, cam_pos, cam_R, scale: float = 1.0) -> np.ndarray:
    """Binary silhouette of the fixture (block + tray as boxes) at `scale` of the 640x360 image."""
    w, h = int(round(IMG_W * scale)), int(round(IMG_H * scale))
    out = np.zeros((h, w), np.uint8)
    for corners in (_BLOCK_C, _TRAY_C):
        uv = project(K, cam_pos, cam_R, fixture_points(pose, corners)) * scale
        hull = cv2.convexHull(uv.astype(np.float32))
        cv2.fillConvexPoly(out, np.round(hull * 16).astype(np.int32), 1, lineType=cv2.LINE_8, shift=4)
    return out


def _descend(score, p, steps, min_step, iters=40):
    p = list(p)
    s_best = score(p)
    for _ in range(iters):
        improved = False
        for i in range(len(p)):
            for sgn in (1, -1):
                q = list(p)
                q[i] += sgn * steps[i]
                s = score(q)
                if s > s_best:
                    s_best, p, improved = s, q, True
        if not improved:
            steps = [st * 0.5 for st in steps]
            if steps[0] < min_step:
                break
    return tuple(p), s_best


def fit_fixture(img: np.ndarray, K, cam_pos, cam_R, valid: np.ndarray | None = None, init=None,
                scale: float = 0.5, yaw_range=math.radians(30), mask: np.ndarray | None = None) -> tuple[tuple | None, float]:
    """Fit (x, y, yaw) of the fixture's known shape to its silhouette (the segmenter's fixture class when given,
    else the cyan colour mask). Returns (pose, IoU)."""
    m_full = cyan_mask(img) if mask is None else mask.astype(np.uint8)
    m_full = cv2.morphologyEx(m_full, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    if valid is None:
        valid = np.ones_like(m_full)
    sw, sh = int(IMG_W * scale), int(IMG_H * scale)
    mb = cv2.resize(m_full, (sw, sh), interpolation=cv2.INTER_NEAREST).astype(bool)
    v = cv2.resize(valid.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST).astype(bool)
    if mb.sum() < 50:
        return None, 0.0
    if init is None:
        ys, xs = np.nonzero(m_full)
        c = backproject_plane(K, cam_pos, cam_R, np.array([[xs.mean(), ys.mean()]]), TABLE_Z + 0.06)[0]
        init = (c[0], c[1], G.NOMINAL[2])

    def iou(p) -> float:
        r = render_fixture(p, K, cam_pos, cam_R, scale).astype(bool)
        return (r & mb & v).sum() / max(((r | mb) & v).sum(), 1)

    best = (iou(init), tuple(init))
    x0, y0, a0 = best[1]
    for da in np.linspace(-yaw_range, yaw_range, 13):
        for dx in np.linspace(-0.05, 0.05, 6):
            for dy in np.linspace(-0.05, 0.05, 6):
                p = (x0 + dx, y0 + dy, a0 + da)
                s = iou(p)
                if s > best[0]:
                    best = (s, p)
    p, _s = _descend(iou, best[1], [0.01, 0.01, math.radians(2.5)], 0.0005)
    mbf, vf = m_full.astype(bool), valid.astype(bool)

    def iou_full(p) -> float:
        r = render_fixture(p, K, cam_pos, cam_R, 1.0).astype(bool)
        return (r & mbf & vf).sum() / max(((r | mbf) & vf).sum(), 1)

    p, sc = _descend(iou_full, p, [0.002, 0.002, math.radians(0.5)], 0.0002, iters=30)
    # systematic offset of the box silhouette model vs the printed mesh, measured in the fixture frame on 30
    # seeds (survey and close views agree): local x -1.5 mm, y +0.6 mm
    c, s_ = math.cos(p[2]), math.sin(p[2])
    bx, by = FIT_BIAS_LOCAL
    return (p[0] - (c * bx - s_ * by), p[1] - (s_ * bx + c * by), p[2]), sc


FIT_BIAS_LOCAL = (-0.0015, 0.0006)




def fit_fixture_any(img, lab, K, cp, cR, **kw):
    """Colour-agnostic first: the segmenter's fixture class; the cyan mask as a second hypothesis. Best IoU wins."""
    valid = (lab != 2).astype(np.uint8)
    best = (None, 0.0)
    seg_mask = lab == 1
    if seg_mask.sum() > 200:
        best = fit_fixture(img, K, cp, cR, valid=valid, mask=seg_mask, **kw)
    if best[1] < 0.97:
        alt = fit_fixture(img, K, cp, cR, valid=valid, **kw)
        if alt[0] is not None and alt[1] > best[1]:
            best = alt
    return best


# ---------------------------------------------------------------- part instances from a class map

PART_CLASSES = ["bolt_m16x50", "bolt_m24x70", "bolt_m30x100", "nut_m24", "nut_m30", "nut_m36", "washer_m33", "clutter"]
CLASS_OFFSET = 3  # class id of PART_CLASSES[0] in the segmenter output


# Real arm only (robot.real_cam): the segmenter was trained on simulator renders and, on the real table, also marks
# hazard tape, glare on the varnish, the gripper's own fingers and other clutter as parts: 13 to 20 "parts" per
# real frame, about ten false ones for each real part. Printed parts on the real cell are mid-grey, unsaturated
# and of a known minimum size. Measured on 270 real wrist frames (termvato/DAVE dataset_check/REAL_PARTS.md).
REAL_SAT_MAX = 70          # mean HSV saturation (tape and wood are more saturated)
REAL_VAL = (115, 220)      # mean HSV value (dark tape and shadows below, glare above)
REAL_MIN_AREA = 3.5e-4     # m^2 on the table; the smallest target part (M16x50 bolt, M24 nut) is about 1e-3
REAL_GRIPPER_ROW = 240     # blobs centred below this image row and outside the gap between the fingers, or
REAL_FINGER_GAP = (290, 410)  # touching the bottom edge, are the gripper itself (image columns of the gap)


def real_arm_keep(inst: dict, hsv_img: np.ndarray, K, cam_pos, pos) -> bool:
    """True if a detected blob can be a printed part on the REAL table. Never called in the simulator."""
    m = inst["mask"]
    ys = np.nonzero(m)[0]
    u, v = float(inst["centroid"][0]), float(inst["centroid"][1])
    if (v > REAL_GRIPPER_ROW and not REAL_FINGER_GAP[0] <= u <= REAL_FINGER_GAP[1]) or int(ys.max()) >= m.shape[0] - 8:
        return False
    sat, val = float(hsv_img[..., 1][m].mean()), float(hsv_img[..., 2][m].mean())
    if sat >= REAL_SAT_MAX or not (REAL_VAL[0] < val < REAL_VAL[1]):
        return False
    rng = float(np.linalg.norm(np.asarray(cam_pos) - np.asarray(pos)))
    return inst["px"] * (rng / K[0, 0]) ** 2 >= REAL_MIN_AREA


def part_instances(lab: np.ndarray, min_px: int = 6, prob: np.ndarray | None = None) -> list[dict]:
    """Connected blobs of any part class; each gets the majority class. Returns dicts with mask, cls, px."""
    anyp = (lab >= CLASS_OFFSET).astype(np.uint8)
    n, cc, stats, cent = cv2.connectedComponentsWithStats(anyp, connectivity=8)
    out = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < min_px:
            continue
        m = cc == i
        hist = np.bincount(lab[m].ravel(), minlength=CLASS_OFFSET + len(PART_CLASSES))[CLASS_OFFSET:]
        c = int(hist.argmax())
        out.append(dict(mask=m, cls=PART_CLASSES[c], px=int(stats[i, cv2.CC_STAT_AREA]),
                        purity=float(hist[c] / hist.sum()), centroid=cent[i], hist=hist))
    return out


def mask_points(mask: np.ndarray, K, cam_pos, cam_R, z: float, edge_only: bool = False) -> np.ndarray:
    m = mask.astype(np.uint8)
    if edge_only:
        m = m - cv2.erode(m, np.ones((3, 3), np.uint8))
    ys, xs = np.nonzero(m)
    uv = np.stack([xs + 0.5, ys + 0.5], 1).astype(float) - 0.5
    return backproject_plane(K, cam_pos, cam_R, uv, z)[:, :2]


def _yaw_rot(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def hex_yaw(pts: np.ndarray, af: float) -> float:
    """Yaw (mod 60 deg) of a hexagon's flat normal: the three flat-normal directions give the smallest widths."""
    p = pts - pts.mean(0)
    if len(p) > 4000:
        p = p[:: len(p) // 4000]
    best, by = 1e9, 0.0
    for yaw in np.radians(np.arange(0.0, 60.0, 1.0)):
        ns = np.array([[math.cos(yaw + k * math.pi / 3), math.sin(yaw + k * math.pi / 3)] for k in range(3)])
        proj = p @ ns.T
        w = float(np.sum(proj.max(0) - proj.min(0)))
        if w < best:
            best, by = w, yaw
    for step in (math.radians(0.5), math.radians(0.25)):
        for yaw in (by - step, by + step):
            ns = np.array([[math.cos(yaw + k * math.pi / 3), math.sin(yaw + k * math.pi / 3)] for k in range(3)])
            proj = p @ ns.T
            w = float(np.sum(proj.max(0) - proj.min(0)))
            if w < best:
                best, by = w, yaw
    return float(by % (math.pi / 3))


def estimate_part(inst: dict, K, cam_pos, cam_R, fixture=None, force: str | None = None) -> G.PartState | None:
    """Pose of one part instance from a (near) top-down calibrated view."""
    cls = inst["cls"]
    if cls == "clutter":
        pts = mask_points(inst["mask"], K, cam_pos, cam_R, TABLE_Z + 0.005)
        c = pts.mean(0)
        return G.PartState("clutter", "clutter", np.array([c[0], c[1], TABLE_Z + 0.005]), np.eye(3), extra={})
    k = G.KIT[cls]
    if k["shape"] == "washer":
        pts = mask_points(inst["mask"], K, cam_pos, cam_R, TABLE_Z + k["th"])
        c = pts.mean(0)
        return G.PartState(cls, cls, np.array([c[0], c[1], TABLE_Z + k["th"] / 2]), np.eye(3))
    if k["shape"] == "nut":
        pts = mask_points(inst["mask"], K, cam_pos, cam_R, TABLE_Z + k["th"])
        c = pts.mean(0)
        rect = cv2.minAreaRect(pts.astype(np.float32) * 1000)
        (w, h) = rect[1]
        lo, hi = sorted((w, h))
        on_edge = lo < 0.75 * k["af"] * 1000 and hi > 1.4 * lo
        if on_edge:
            # axis along the short side of the rectangle
            ang = math.radians(rect[2]) + (0 if w < h else math.pi / 2)
            ax = np.array([math.cos(ang), math.sin(ang), 0.0])
            pts2 = mask_points(inst["mask"], K, cam_pos, cam_R, TABLE_Z + k["af"] * 0.55)
            c = pts2.mean(0)
            # body z (nut axis) horizontal along ax
            z = ax
            x = np.array([0, 0, 1.0])
            y = np.cross(z, x)
            R = np.stack([x, y, z], 1)
            return G.PartState(cls, cls, np.array([c[0], c[1], TABLE_Z + k["af"] / 2]), R, extra={"on_edge": True})
        yaw = hex_yaw(pts, k["af"])
        return G.PartState(cls, cls, np.array([c[0], c[1], TABLE_Z + k["th"] / 2]), _yaw_rot(yaw))
    # bolt
    af, tot = k["af"], k["L"] + k["hh"]
    pts = mask_points(inst["mask"], K, cam_pos, cam_R, TABLE_Z + af / 2)
    c = pts.mean(0)
    p = pts - c
    cov = p.T @ p / len(p)
    ev, evec = np.linalg.eigh(cov)
    ax = evec[:, 1]
    s = p @ ax
    length = s.max() - s.min()
    near_fixture = fixture is not None and min_fixture_dist(fixture, pts) < 0.015
    compact = length < 0.6 * tot and ev[0] / max(ev[1], 1e-12) > 0.35
    # bolts that are not lying either lean on the block face (always against the fixture) or stand on their head
    if force == "lean_fit" and fixture is not None:
        fit = _lean_fit(cls, fixture, c, inst["mask"], K, cam_pos, cam_R)
        if os.environ.get("RCP_LEANSIZE", "0") == "1":
            # a slipped or mislabelled bolt: fit every bolt size, keep another only if it fits clearly better
            for alt in ("bolt_m16x50", "bolt_m24x70", "bolt_m30x100"):
                if alt == cls:
                    continue
                f2 = _lean_fit(alt, fixture, c, inst["mask"], K, cam_pos, cam_R)
                if f2 is not None and (fit is None or f2[2][1] > fit[2][1] + 0.05):
                    fit, cls = f2, alt
        if fit is not None:
            return G.PartState(cls, cls, fit[0], fit[1], extra={"pose": "leaning", "lean_fit": fit[2]})
        force = "lying"  # no lean silhouette fits: the bolt has fallen on its side
    if force == "lying":
        near_fixture = False  # a grasp for a standing/leaning bolt closed on nothing: it lies (agent retry)
    elif force == "standing" or ((compact or length < 0.85 * tot) and not near_fixture):
        # compact: standing on its head (tip up)
        pts2 = mask_points(inst["mask"], K, cam_pos, cam_R, TABLE_Z + 0.5 * tot)
        c = pts2.mean(0)
        R = np.array([[0, 0, 1.0], [0, 1.0, 0], [-1.0, 0, 0]])  # body +x (head) pointing down
        return G.PartState(cls, cls, np.array([c[0], c[1], TABLE_Z + 0.5 * tot]), R, extra={"pose": "standing"})
    # head end: wider third
    perp = p @ np.array([-ax[1], ax[0]])
    lo_end = s < s.min() + 0.3 * length
    hi_end = s > s.max() - 0.3 * length
    w_lo = np.ptp(perp[lo_end]) if lo_end.sum() > 3 else 0
    w_hi = np.ptp(perp[hi_end]) if hi_end.sum() > 3 else 0
    head_dir = ax if w_hi >= w_lo else -ax
    if near_fixture:
        # leaning: head on the table, shank up toward the fixture; use the lean geometry
        if fixture is not None:
            e_hi, e_lo = c + ax * s.max(), c + ax * s.min()
            d_hi, d_lo = min_fixture_dist(fixture, e_hi[None]), min_fixture_dist(fixture, e_lo[None])
            w_hi, w_lo = (1.0, 0.0) if d_hi > d_lo else (0.0, 1.0)  # head = end away from the block face
            head_dir = ax if w_hi >= w_lo else -ax
        eng = _engine_lean(cls, fixture, c) if fixture is not None else None
        if eng is not None:
            return G.PartState(cls, cls, eng[0], eng[1], extra={"pose": "leaning"})
        lean_tilt = math.radians(30.0)
        a3 = np.array([head_dir[0] * math.sin(lean_tilt), head_dir[1] * math.sin(lean_tilt), -math.cos(lean_tilt)])
        a3 /= np.linalg.norm(a3)
        # head end xy: extreme along head_dir
        head_xy = c + head_dir * (s.max() if w_hi >= w_lo else -s.min())
        centre = np.array([head_xy[0], head_xy[1], TABLE_Z + af / 2]) - a3 * (0.5 * k["L"])
        x = a3
        y = np.cross(np.array([0, 0, 1.0]), x)
        y /= np.linalg.norm(y) + 1e-9
        z = np.cross(x, y)
        return G.PartState(cls, cls, centre, np.stack([x, y, z], 1), extra={"pose": "leaning"})
    centre_xy = c + ax * 0.5 * (s.max() + s.min())
    # a lying bolt rests on a head flat and the shank tip: the axis rises toward the head
    pitch = math.atan2(0.5 * (af - k["d"]), 0.5 * k["L"] + 0.5 * tot)
    x = np.array([head_dir[0] * math.cos(pitch), head_dir[1] * math.cos(pitch), math.sin(pitch)])
    y = np.array([-head_dir[1], head_dir[0], 0.0])
    y /= np.linalg.norm(y)
    z = np.cross(x, y)
    R = np.stack([x, y, z], 1)
    zc = TABLE_Z + 0.5 * (af / 2 + k["d"] / 2) + 0.25 * (af - k["d"]) * 0  # mean of head and tip heights
    return G.PartState(cls, cls, np.array([centre_xy[0], centre_xy[1], zc]), R, extra={"pose": "lying"})


def _engine_lean(cls: str, fixture, c_xy):
    """Leaning bolt pose from the engine's own lean geometry (head edge on the table, tip on the block face),
    at the perceived place along the face and the middle of the engine's lean range. None without rc_engine."""
    try:
        from rc_engine.tasks import tabletop as T
        from rc_engine.tasks.fixture import FIXTURE_SPEC, FixturePose, LEAN_FACE
    except Exception:  # noqa: BLE001
        return None
    part = T.KIT[cls]
    fp = FixturePose(float(fixture[0]), float(fixture[1]), float(fixture[2]))
    loc = fp.to_local(c_xy)
    u = float(loc[1] if LEAN_FACE % 2 == 0 else loc[0])
    theta = T.tip_over_angle(part) + math.radians(T.LEAN_OVER_DEG[1])
    if os.environ.get("RCP_TEST_LEANMID") == "1":  # test hook: the old mid-range tilt (under-estimates)
        theta = T.tip_over_angle(part) + math.radians(0.5 * sum(T.LEAN_OVER_DEG))
    pos, quat = T.lean_pose(part, fp, FIXTURE_SPEC, u, theta)
    R = np.zeros(9)
    import mujoco
    mujoco.mju_quat2Mat(R, quat)
    return np.asarray(pos, float) - np.array([0, 0, 0.187]), R.reshape(3, 3)


def _lean_fit(cls: str, fixture, c_xy, mask, K, cp, cR):
    """Leaning bolt pose whose silhouette best matches the close-look mask: tilt searched over 27-65 deg (and the
    place along the face +-4 mm), the engine's lean geometry otherwise (head edge on the table, tip on the face).
    Returns (pos, R, (tilt_deg, iou)) or None when nothing fits (iou < RCP_LEANFIT_MIN, or the best tilt is at the
    65 deg end with a poor fit: the bolt lies on its side)."""
    try:
        from rc_engine.tasks import tabletop as T
        from rc_engine.tasks.fixture import FIXTURE_SPEC, FixturePose, LEAN_FACE
        import mujoco
    except Exception:  # noqa: BLE001
        return None
    part = T.KIT[cls]
    fp = FixturePose(float(fixture[0]), float(fixture[1]), float(fixture[2]))
    loc = fp.to_local(c_xy)
    u0 = float(loc[1] if LEAN_FACE % 2 == 0 else loc[0])
    m = mask.astype(bool)
    ys, xs = np.nonzero(m)
    if len(xs) < 30:
        return None
    pad = 40
    x0, x1, y0, y1 = max(0, xs.min() - pad), min(m.shape[1], xs.max() + pad), max(0, ys.min() - pad), min(m.shape[0], ys.max() + pad)
    mc = m[y0:y1, x0:x1]
    ang = np.linspace(0, 2 * math.pi, 16, endpoint=False)
    circ = np.stack([np.zeros_like(ang), np.cos(ang), np.sin(ang)], 1)
    L = part.length + part.head_height
    def body_pts(a, b, r, n):
        return np.concatenate([circ * r + np.array([x, 0, 0]) for x in np.linspace(a, b, n)])
    shank = body_pts(part.tip_x, part.under_head_x, 0.5 * part.diameter, 5)
    head = body_pts(part.under_head_x, 0.5 * L, 0.5 * part.across_flats / math.cos(math.pi / 6), 3)
    best = None
    for du in (-0.004, 0.0, 0.004):
        for tdeg in range(27, 66):
            pos, quat = T.lean_pose(part, fp, FIXTURE_SPEC, u0 + du, math.radians(tdeg))
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, quat)
            R = R.reshape(3, 3)
            pos = np.asarray(pos, float) - np.array([0, 0, 0.187])
            sil = np.zeros(mc.shape, np.uint8)
            for pts in (shank, head):
                uv = project(K, cp, cR, pos + pts @ R.T) - np.array([x0, y0])
                cv2.fillConvexPoly(sil, cv2.convexHull(uv.astype(np.float32)).astype(np.int32), 1)
            sb = sil.astype(bool)
            iou = float((sb & mc).sum()) / max(1, float((sb | mc).sum()))
            if best is None or iou > best[0]:
                best = (iou, tdeg, pos, R)
    iou, tdeg, pos, R = best
    if os.environ.get("RCP_DBGLEAN"):
        print(f"[dbg] lean fit {cls}: best tilt {tdeg} iou {iou:.3f} u0 {u0:.3f}")
    if iou < float(os.environ.get("RCP_LEANFIT_MIN", "0.45")) or (tdeg >= 64 and iou < 0.6):
        return None
    return pos, R, (tdeg, round(iou, 3))


def min_fixture_dist(fixture, pts: np.ndarray) -> float:
    """Smallest distance (m) from xy points to the fixture footprint rectangle (0 inside)."""
    loc = np.array([G.to_local(fixture, p) for p in pts[:: max(1, len(pts) // 200)]])
    hx, hy = 0.5 * SPEC["footprint"][0] * MM, 0.5 * SPEC["footprint"][1] * MM
    dx = np.clip(np.abs(loc[:, 0]) - hx, 0, None)
    dy = np.clip(np.abs(loc[:, 1]) - hy, 0, None)
    return float(np.min(np.hypot(dx, dy)))


def _ring_mask(K, cp, cR, centre3, r_in: float, r_out: float, shape) -> np.ndarray:
    def disc(r):
        ring = np.array([centre3 + np.array([r * math.cos(a), r * math.sin(a), 0]) for a in np.linspace(0, 2 * math.pi, 24)])
        uv = project(K, cp, cR, ring)
        m = np.zeros(shape, np.uint8)
        cv2.fillConvexPoly(m, cv2.convexHull(uv.astype(np.float32)).astype(np.int32), 1)
        return m.astype(bool)
    out = disc(r_out)
    if r_in > 0:
        out &= ~disc(r_in)
    return out


def seat_occupied(lab, K, cp, cR, seat, frac: float = 0.5, washer: bool = False, ignore_robot: bool = False) -> bool:
    """Part pixels cover the seat in this calibrated view. Holes: a disc over the mouth (a bolt head is solid).
    Pockets: a ring (a nut has a hole). washer=True: a ring around a hole's mouth (a washer lying over it)."""
    if seat.kind == "hole_vertical" and not washer:
        m = _ring_mask(K, cp, cR, np.array([seat.xy[0], seat.xy[1], seat.top_z + 0.005]), 0, seat.diameter / 2 * 0.6,
                       lab.shape)
    elif seat.kind == "hole_vertical":
        m = _ring_mask(K, cp, cR, np.array([seat.xy[0], seat.xy[1], seat.top_z + 0.003]), 0.019, 0.028, lab.shape)
    else:
        a = seat.across_flats / 2
        m = _ring_mask(K, cp, cR, np.array([seat.xy[0], seat.xy[1], seat.top_z + 0.01]), 0.5 * a, 0.85 * a, lab.shape)
        frac = min(frac, 0.25)  # a smaller nut in a bigger pocket covers only part of the ring
    if ignore_robot:
        # goal views (E2): the gripper finger often hides part of a seat (M30 hole, tray): judge visible pixels only
        vis = m & (lab != 2)
        if vis.sum() < max(4, 0.2 * m.sum()):
            return False
        m = vis
    if m.sum() < 4:
        return False
    return float((lab[m] >= CLASS_OFFSET).mean()) > frac


_BOLT_LEN = {"bolt_m16x50": 0.060, "bolt_m24x70": 0.085, "bolt_m30x100": 0.1187}


def relabel_bolts(insts: list, K, cp, cR) -> list:
    """Bolt types from metric length when the bolt clearly lies on its side (survey view)."""
    for inst in insts:
        if not inst["cls"].startswith("bolt"):
            continue
        pts = mask_points(inst["mask"], K, cp, cR, TABLE_Z + 0.015)
        if len(pts) < 8:
            continue
        (w, h) = cv2.minAreaRect(pts.astype(np.float32) * 1000)[1]
        lo, hi = sorted((w, h))
        inst["dims_mm"] = (round(hi, 1), round(lo, 1))
        # survey-view short side separates the bolt sizes in every pose (measured on 150 views):
        # M16 26-33 mm, M24 42-47 mm, M30 49-59 mm
        inst["cls"] = "bolt_m16x50" if lo < 37.5 else ("bolt_m24x70" if lo < 48.0 else "bolt_m30x100")
    return insts


# survey-view nut cuts per segmenter (dev/size_calib.py, 44 tasks x 8 seeds, plain + tinted): v3 masks are
# slightly smaller for M24 and larger for M36
NUT_CUTS = {"plain": (46.0, 54.5), "robust": (44.5, 56.5) if os.environ.get("RCP_NUTCUT3", "1") == "1" else (46.0, 54.5)}
SEG_ACTIVE = ["plain"]


def relabel_nuts(insts: list, K, cp, cR) -> list:
    """Nut sizes from survey-view metric size (measured: flat short side M24 39-44, M30 47-51 mm; on edge long
    side M30 57-59 mm; clutter nuts/washers <= 37 mm). Washers keep the net's class."""
    for inst in insts:
        if inst["cls"] not in ("nut_m24", "nut_m30", "nut_m36", "clutter"):
            continue
        pts = mask_points(inst["mask"], K, cp, cR, TABLE_Z + 0.01)
        if len(pts) < 8:
            continue
        (w, h) = cv2.minAreaRect(pts.astype(np.float32) * 1000)[1]
        lo, hi = sorted((w, h))
        inst["dims_mm"] = (round(hi, 1), round(lo, 1))
        if hi / max(lo, 1e-6) > 1.45:  # on edge: keep the net's class (its side view is distinctive)
            continue
        if lo < 37.5:
            inst["cls"] = "clutter"
        elif lo < 39.5 and inst["cls"] == "clutter":
            pass
        else:
            c1, c2 = NUT_CUTS.get(SEG_ACTIVE[0], NUT_CUTS["plain"])
            inst["cls"] = "nut_m24" if lo < c1 else ("nut_m30" if lo < c2 else "nut_m36")
    return insts


# Goal pictures are taken with the arm at HOME (contestant pack a4979fc; the real-arm final photographs its goal
# with the arm at its start pose). The older engine used a separate capture pose; it is kept as a fallback.
GOAL_ARM_Q = np.array([-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307])
_OLD_GOAL_ARM_Q = np.array([-0.5729, -1.8367, 1.9775, -1.9350, -1.1251, 1.8863 - 7 * math.pi / 8])


def goal_view_seats(img, lab, robot) -> tuple[set, tuple | None]:
    """Seats filled in the goal wrist view (camera at the engine's fixed capture pose; wrist 3 is turned 0.4 rad
    for stacked goals, so both are tried). Returns ({seat ids, 'bore_x:washer', 'tray'}, fixture pose)."""
    best = None
    for q in (GOAL_ARM_Q, _OLD_GOAL_ARM_Q, _OLD_GOAL_ARM_Q + np.array([0, 0, 0, 0, 0, -0.4])):
        if best is not None and best[1] > 0.9:
            break
        cp, cR = robot.wrist_cam(q)
        fx, iou = fit_fixture_any(img, lab, robot.K_wrist, cp, cR)
        if fx is not None and (best is None or iou > best[1]):
            best = (fx, iou, cp, cR)
    if best is None or best[1] < 0.85:
        return set(), None
    fx, _iou, cp, cR = best
    out = set()
    S = G.seats(fx)
    K = robot.K_wrist
    for sid, st in S.items():
        if sid == "tray":
            loc_ok = np.zeros(lab.shape, bool)
            corners = [G.to_world(fx, (x * MM, y * MM)) for x, y in
                       ((SPEC["tray"]["inner_x"][0], SPEC["tray"]["inner_y"][0]), (SPEC["tray"]["inner_x"][1], SPEC["tray"]["inner_y"][0]),
                        (SPEC["tray"]["inner_x"][1], SPEC["tray"]["inner_y"][1]), (SPEC["tray"]["inner_x"][0], SPEC["tray"]["inner_y"][1]))]
            uv = project(K, cp, cR, np.array([[c[0], c[1], st.floor_z] for c in corners]))
            m = np.zeros(lab.shape, np.uint8)
            cv2.fillConvexPoly(m, cv2.convexHull(uv.astype(np.float32)).astype(np.int32), 1)
            loc_ok = m.astype(bool)
            if loc_ok.sum() and (lab[loc_ok] >= CLASS_OFFSET).sum() > 40:
                out.add("tray")
            continue
        if seat_occupied(lab, K, cp, cR, st, ignore_robot=True):
            out.add(sid)
        elif st.kind == "hole_vertical" and seat_occupied(lab, K, cp, cR, st, frac=0.4, washer=True, ignore_robot=True):
            out.add(sid + ":washer")
    return out, fx


# ---------------------------------------------------------------- observation helpers


def get_image(obs: dict, cam: str, goal: bool = False) -> np.ndarray:
    """RGB uint8 image from an observation: numpy (dev harness) or base64 JPEG (wire)."""
    key_np = "goal_np" if goal else "images_np"
    if key_np in obs and cam in obs[key_np]:
        return obs[key_np][cam]
    cache = obs.setdefault("_decoded", {})
    k = ("goal" if goal else "img", cam)
    if k not in cache:
        import base64
        raw = base64.b64decode((obs["goal"] if goal else obs["images"])[cam])
        arr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        cache[k] = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    return cache[k]


# survey-view median short side per part type (dev/size_calib.py), for ranking parts by size
_SIZE_MED = {"nut_m24": 39.5, "nut_m30": 51.0, "nut_m36": 60.0, "bolt_m16x50": 29.0, "bolt_m24x70": 43.0,
             "bolt_m30x100": 53.5}


def dedupe_seats(goals: list, table: dict, log=print) -> list:
    """Two goals on one hole/pocket crash the twin (and are never right): give the clashing parts distinct seats
    of their shape, matched by measured size (smallest part -> smallest free seat that fits the order)."""
    import itertools
    by_seat = {}
    for n, seat in goals:
        by_seat.setdefault(seat, []).append(n)
    if all(len(v) == 1 or seat not in G.SEAT_PART for seat, v in by_seat.items()):
        return goals
    used = {seat for seat, v in by_seat.items() if len(v) == 1}
    new_seat = {}
    for seat, names in by_seat.items():
        if len(names) == 1 or seat not in G.SEAT_PART:
            continue
        shape = G.KIT[G.SEAT_PART[seat]]["shape"]
        free = sorted([s for s in G.SEAT_PART if s not in used and G.KIT[G.SEAT_PART[s]]["shape"] == shape],
                      key=lambda s: _SIZE_MED.get(G.SEAT_PART[s], 0))

        def size(n):
            d = table[n].extra.get("dims_mm") if n in table else None
            if not d:
                return _SIZE_MED.get(table[n].part_id, 0) if n in table else 0
            return d[0] - 7.0 if d[0] / max(d[1], 1e-6) > 1.45 else d[1]  # on edge: long side (M30 ~58 mm)
        names_s = sorted(names, key=size)
        if len(free) < len(names_s):
            continue
        best = min(itertools.combinations(free, len(names_s)),
                   key=lambda c: sum(abs(size(n) - _SIZE_MED.get(G.SEAT_PART[s_], 0)) for n, s_ in zip(names_s, c)))
        for n, s_ in zip(names_s, best):
            new_seat[n] = s_
            used.add(s_)
            if n in table and table[n].part_id != G.SEAT_PART[s_]:
                table[n].part_id = G.SEAT_PART[s_]
        log(f"[perc] seat clash on {seat}: {[(n, round(size(n), 1)) for n in names_s]} -> {list(best)}")
    return [(n, new_seat.get(n, seat)) for n, seat in goals]


GATE_CYAN, GATE_GREY = 0.5, 0.3  # set from plain vs tinted survey views (dev/gate_calib.py)


def _q_safe(q, margin_deg: float = 8.0) -> bool:
    """J1 within +-90 deg of home and J3 in (-160, -30) deg, with a margin (contest safety ranges)."""
    from .robot import HOME_Q
    m = math.radians(margin_deg)
    return (abs(q[0] - HOME_Q[0]) < math.radians(90) - m
            and math.radians(-160) + m < q[2] < math.radians(-30) - m)


def _path_in_box(robot, q0, q1, margin: float = 0.05, n: int = 16) -> bool:
    """Every joint origin stays inside the safety box (with a margin) along the straight joint-space move."""
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    return all(robot.box_margin(q0 + (q1 - q0) * k / n) > margin for k in range(1, n + 1))


class Perceiver:
    """Survey the scene from the wrist camera, then refine each part from a hover view before grasping."""

    def __init__(self, robot, segmenter, log=print):
        self.robot = robot
        self.seg = segmenter
        self.log = log
        self.debug = {}
        self.goal_spec = None
        self.registry = {}
        self.ordered = False
        self.goal_last = {}
        self.goal_episode = None
        self._inst_centroid = {}

    def look(self, obs):
        q = np.array(obs["proprio"]["joint_pos"])
        img = get_image(obs, "wrist")
        lab = self.seg(img)
        cp, cR = self.robot.wrist_cam(q)
        return img, lab, cp, cR

    def colour_gate(self, obs) -> None:
        """Dual segmenter: once per episode, from the first survey image, use the colour-robust net unless the
        fixture is the nominal cyan and the parts are grey PLA (then the plain net, which is tuned for that)."""
        seg = self.seg
        if hasattr(seg, "robust"):
            SEG_ACTIVE[0] = seg.active
        if not hasattr(seg, "robust") or seg.mode != "auto" or getattr(self, "_gate_ep", None) == obs.get("episode_id"):
            return
        self._gate_ep = obs.get("episode_id")
        img = get_image(obs, "wrist")
        lab = seg.robust(img)
        h = hsv(img)
        fx = lab == 1
        pt = lab >= CLASS_OFFSET
        cyan = float(cyan_mask(img, h)[fx].mean()) if fx.sum() > 200 else 0.0
        grey = float(part_mask(img, h)[pt].mean()) if pt.sum() > 100 else 1.0
        seg.active = "plain" if (cyan > GATE_CYAN and grey > GATE_GREY) else "robust"
        SEG_ACTIVE[0] = seg.active
        self.log(f"[perc] colour gate: fixture cyan {cyan:.2f} parts grey {grey:.2f} -> {seg.active} segmenter")

    def _first_view_enough(self, mentions, parts) -> bool:
        """Speed: skip the second survey when the text names exactly one part per mention (no size / position
        choice, no 'all' / 'both') and the first view already has exactly one table part of each named kind."""
        if not mentions or getattr(self, "_want_survey2", False):
            return False
        kinds = {}
        for n, p in parts.items():
            if p.part_id in G.TARGET_PARTS:
                k = G.KIT[p.part_id]["shape"]
                kinds[k] = kinds.get(k, 0) + 1
        for m in mentions:
            if m["kind"] == "any" or m.get("mod") is not None or m.get("count", 1) > 1 or m.get("exclude") \
                    or m.get("not_mod") or kinds.get(m["kind"], 0) != 1:
                return False
        self.log("[perc] first survey sees every named part: second survey skipped")
        return True

    def initial(self, agent, obs):
        from . import task_parse, views
        stale_seated = os.environ.get("RCP_STALE_SEATED", "0") == "1"
        if stale_seated:
            self.seat_checks = {}
        mentions = task_parse.parse(obs.get("instruction", ""))
        self.last_mentions = mentions  # (read by the fixer's goal invariants only)
        self.log(f"[perc] instruction: {obs.get('instruction')!r} -> {[(m['kind'], m['mod'], m['dest']) for m in mentions]}")
        if not mentions:
            self.log("[perc] instruction parsed to no goals: the goal view decides")
        use_home = False
        if (os.environ.get("RCP_HOMESURVEY", "0") == "1" and obs.get("step", 0) == 0 and not self.robot.real_cam
                and mentions and not getattr(self, "_want_survey2", False)):
            # step 0: the home wrist view already fits the fixture as well as the survey view (IoU 0.99, pose
            # within 1 mm). When it also shows exactly one table part of each named kind, plan from it and skip
            # the trip to the survey pose (about 12 steps); the close looks measure the parts as before.
            try:
                self.colour_gate(obs)
                _img, _lab, _cp, _cR = self.look(obs)
                _K = self.robot.K_wrist
                _fx, _iou = fit_fixture_any(_img, _lab, _K, _cp, _cR)
                if _fx is not None and _iou >= float(os.environ.get("RCP_HOMESURVEY_IOU", "0.975")):
                    from . import plausible as _pl
                    _ins = relabel_nuts(relabel_bolts(part_instances(_lab), _K, _cp, _cR), _K, _cp, _cR)
                    _ins = _pl.filter_instances(_ins, _K, _cp, _cR, _fx, log=lambda *a_, **k_: None, lab=_lab)
                    _parts = {}
                    for _i, inst in enumerate(sorted(_ins, key=lambda d: -d["px"])):
                        st = estimate_part(inst, _K, _cp, _cR, _fx)
                        if st is not None and 0.30 <= st.pos[0] <= 1.02 and -0.62 <= st.pos[1] <= 0.32:
                            _parts[f"{inst['cls']}#{_i}"] = st
                    use_home = self._first_view_enough(mentions, _parts)
                self.log(f"[perc] home view: fixture iou {_iou:.3f}, " + ("enough: no survey trip" if use_home else "survey needed"))
            except Exception as exc:  # noqa: BLE001
                self.log(f"[perc] home view check failed: {exc!r}"[:160])
                use_home = False
        if not use_home:
            yield agent.motion.joint_move(views.survey_q(self.robot), grip=1.0)
            obs = yield from agent.wait_obs()  # images and joints are captured in the same step: no settle (E6)
        self.colour_gate(obs)
        img, lab, cp, cR = self.look(obs)
        K = self.robot.K_wrist
        fixture, iou = fit_fixture_any(img, lab, K, cp, cR)
        if self.robot.real_cam and fixture is not None and (
                math.hypot(fixture[0] - G.NOMINAL[0], fixture[1] - G.NOMINAL[1]) > 0.06):
            # On the real arm the fixture stands at its nominal pose; if the real camera sees it nowhere near
            # there, the real-arm guess was wrong: go back to the simulator's camera. (Position only: on real
            # frames the fit reads -27..+12 mm in x at home, and its yaw is wrong by 29 degrees in 1 of 90.)
            self.log(f"[perc] real camera puts the fixture at {np.round(fixture, 4)}: not the real cell, model camera")
            self.robot.set_real_camera(False)
            img, lab, cp, cR = self.look(obs)
            K = self.robot.K_wrist
            fixture, iou = fit_fixture_any(img, lab, K, cp, cR)
        if self.robot.real_cam:
            # Real arm: the fixture is fixed at its nominal pose (rules; the arm's own release points agree to about
            # 5 mm), while its silhouette fit reads about 20 mm near on real frames. Use the nominal pose.
            self.log(f"[perc] real arm: fixture fit {np.round(fixture, 4) if fixture else None} iou {iou:.3f}; "
                     f"using the nominal pose")
            fixture = G.NOMINAL
        fr = getattr(self, "_fixture_fine", None)
        if (not self.robot.real_cam and os.environ.get("RCP_RETARGET", "0") == "1" and fr is not None and fr[0] == obs.get("episode_id")
                and fixture is not None and math.hypot(fixture[0] - fr[1][0], fixture[1] - fr[1][1]) < 0.006
                and abs(fixture[2] - fr[1][2]) < math.radians(1.5)):
            # the fixture does not move during an episode: a later survey keeps this episode's close-look fit
            # (survey fits are 1-2 mm off; the close look 0.3-0.5 mm; nut seats placed after a re-survey had
            # 1-1.9 mm seat error from the survey fit)
            self.log(f"[perc] survey fixture {np.round(fixture, 4)} -> close-look fixture {np.round(fr[1], 4)}")
            fixture = tuple(fr[1])
        self.fixture = fixture
        self.log(f"[perc] fixture {np.round(fixture, 4) if fixture else None} iou {iou:.3f}")
        if fixture is None:
            fixture = G.NOMINAL
        parts = {}
        self._inst_centroid = {}
        insts = relabel_nuts(relabel_bolts(part_instances(lab), K, cp, cR), K, cp, cR)
        from . import plausible
        insts = plausible.filter_instances(insts, K, cp, cR, fixture, log=self.log, lab=lab)
        # grey PLA only: drop coloured blobs (tape, cables, reflections on the real cell)
        hsv_img = hsv(img)  # (no colour filter in the simulator: parts may be tinted in judged scenes)
        dropped = 0
        for inst in sorted(insts, key=lambda d: -d["px"]):
            st = estimate_part(inst, K, cp, cR, fixture)
            if st is None:
                continue
            if self.robot.real_cam and not real_arm_keep(inst, hsv_img, K, cp, st.pos):
                dropped += 1
                continue
            st.extra["dims_mm"] = inst.get("dims_mm")
            name = inst["cls"]
            i = 1
            while name in parts:
                i += 1
                name = f"{inst['cls']}#{i}"
            st.name = name
            st.conf = inst["px"] * inst["purity"]
            if not (0.30 <= st.pos[0] <= 1.02 and -0.62 <= st.pos[1] <= 0.32):
                continue  # outside the reachable table area: phantom
            parts[name] = st
            self._inst_centroid[name] = inst["centroid"]
        # second survey (mapping pass): the near strip of the table (x 0.30-0.50, incl. the +y side by the robot)
        # is outside the first view; fuse its detections into the map (same place = same part)
        if os.environ.get("RCP_SURVEY2", "1") == "1" and (self.goal_episode != obs.get("episode_id")
                                                           or getattr(self, "_want_survey2", False)) \
                and not (os.environ.get("RCP_S2SKIP", "1") == "1" and self._first_view_enough(mentions, parts)):
            self._want_survey2 = False
            q2 = views.survey_q(self.robot, views.SURVEY2_TCP)
            yield agent.motion.joint_move(q2, grip=1.0)
            obs2 = yield from agent.wait_obs()
            img2, lab2, cp2, cR2 = self.look(obs2)
            insts2 = relabel_nuts(relabel_bolts(part_instances(lab2), K, cp2, cR2), K, cp2, cR2)
            insts2 = plausible.filter_instances(insts2, K, cp2, cR2, fixture, log=self.log, lab=lab2)
            hsv2 = hsv(img2)
            added = []
            for inst in sorted(insts2, key=lambda d: -d["px"]):
                st = estimate_part(inst, K, cp2, cR2, fixture)
                if st is None or not (0.30 <= st.pos[0] <= 1.02 and -0.62 <= st.pos[1] <= 0.32):
                    continue
                if self.robot.real_cam and not real_arm_keep(inst, hsv2, K, cp2, st.pos):
                    dropped += 1
                    continue
                if not (st.pos[0] < 0.50 or st.pos[1] > 0.18):
                    continue  # the first survey covers the rest of the table better
                near = [n_ for n_, p in parts.items()
                        if np.linalg.norm(p.pos[:2] - st.pos[:2]) < (0.08 if p.part_id == st.part_id else 0.04)]
                conf2 = inst["px"] * inst["purity"]
                if near:
                    # the near strip is at the edge of the first view: a clearly bigger blob here replaces it
                    if len(near) == 1 and conf2 > 1.5 * (parts[near[0]].conf or 0) and os.environ.get("RCP_S2REPL", "1") == "1":
                        self.log(f"[perc] second survey replaces {near[0]} ({parts[near[0]].conf:.0f}) by {inst['cls']} ({conf2:.0f})")
                        del parts[near[0]]
                        self._inst_centroid.pop(near[0], None)
                    else:
                        continue
                if min_fixture_dist(fixture, st.pos[None, :2]) <= 0.0:
                    continue  # on the fixture: the first survey judges those
                name = inst["cls"]
                i = 1
                while name in parts:
                    i += 1
                    name = f"{inst['cls']}#{i}"
                st.name = name
                st.conf = inst["px"] * inst["purity"]
                parts[name] = st
                added.append(name)
            if added:
                self.log(f"[perc] second survey adds {added}")
        if dropped:
            self.log(f"[perc] real arm: dropped {dropped} blobs that cannot be printed parts (tape, glare, fingers)")
        if os.environ.get("RCP_SIDECAM", "0") == "1":
            yield from self._side_probe(agent, obs, fixture, parts)
            if os.environ.get("RCP_MV2", "0") == "1" and getattr(self, "side", None) is not None:
                self.side.snapshot(self.robot)  # MV2: the side views of the scene this wrist survey mapped
            if os.environ.get("RCP_GOALSIDE", "0") == "1" and getattr(self, "side", None) is not None:
                self._goalside(obs, fixture, parts)
        self.log(f"[perc] parts {[(n, np.round(p.pos, 3).tolist(), p.extra.get('pose')) for n, p in parts.items()]}")
        # parts on the fixture (seated, or in the tray) are not table parts to pick: their xy estimated at table
        # height lies inside the footprint, or the blob sits on the block top face (seated parts stand above it)
        top_poly = project(K, cp, cR, fixture_points(fixture, np.array(
            [[x, y, _BLOCK[2]] for x, y in ((_BLOCK[0][0], _BLOCK[1][0]), (_BLOCK[0][1], _BLOCK[1][0]),
                                            (_BLOCK[0][1], _BLOCK[1][1]), (_BLOCK[0][0], _BLOCK[1][1]))])))
        top_mask = np.zeros(lab.shape, np.uint8)
        cv2.fillConvexPoly(top_mask, cv2.convexHull(top_poly.astype(np.float32)).astype(np.int32), 1)
        for n, p in parts.items():
            c = self._inst_centroid.get(n)
            on_top = False
            if c is not None and top_mask[int(np.clip(c[1], 0, IMG_H - 1)), int(np.clip(c[0], 0, IMG_W - 1))]:
                top_xy = backproject_plane(K, cp, cR, np.array([c]), TABLE_Z + _BLOCK[2])[0, :2]
                loc = G.to_local(fixture, top_xy)
                on_top = (_BLOCK[0][0] + 0.01 < loc[0] < _BLOCK[0][1] - 0.01 and
                          _BLOCK[1][0] + 0.01 < loc[1] < _BLOCK[1][1] - 0.01)
            if on_top or min_fixture_dist(fixture, p.pos[None, :2]) <= 0.0:
                p.extra["on_fixture"] = True
        if os.environ.get("RCP_MV2", "0") == "1" and getattr(self, "side", None) is not None:
            self._side_sizes(obs, fixture, parts)
        if os.environ.get("RCP_EPMEM", "0") == "1":
            mem = self._epmem(obs.get("episode_id"))
            self._step = int(obs.get("step", 0))
            gh = [n for n in parts if not parts[n].extra.get("on_fixture") and mem.is_ghost(parts[n])]
            live = [n for n in parts if not parts[n].extra.get("on_fixture") and n not in gh
                    and parts[n].part_id in G.TARGET_PARTS]
            for n in gh:
                if not live and mem.revive(parts[n]):
                    # nothing else left to do: a ghost gets one more chance (a real part the close look missed)
                    self.log(f"[mem] {n} matches a ghost but nothing else is left: one more try")
                    continue
                self.log(f"[mem] {n} at {np.round(parts[n].pos[:2], 3).tolist()} matches a ghost: not a table part")
                del parts[n]
            mem.observe(parts, self._step)
        # identity lock: a part detected where a known part was keeps that part's type (parts only move when we
        # move them; type flicker between views must not change which seat a part goes to)
        reg = self.registry if self.goal_episode == obs.get("episode_id") else {}
        for n, p in parts.items():
            for rn, rp in reg.items():
                if np.linalg.norm(rp.pos[:2] - p.pos[:2]) < 0.03 and rp.part_id in G.KIT and p.part_id in G.KIT \
                        and G.KIT[rp.part_id]["shape"] == G.KIT[p.part_id]["shape"] and rp.part_id != p.part_id:
                    self.log(f"[perc] identity lock: {n} keeps type {rp.part_id} (survey said {p.part_id})")
                    p.part_id = rp.part_id
                    break
        self.registry = {n: G.PartState(n, p.part_id, p.pos.copy(), p.rot.copy()) for n, p in parts.items()}
        step = int(obs.get("step", 0))
        if self.goal_spec is None or self.goal_episode != obs.get("episode_id"):
            table = {n: p for n, p in parts.items() if not p.extra.get("on_fixture")}
            goals = task_parse.resolve(mentions, table, fixture, alt=getattr(self, "variant", 0) == 1)
            self.ordered = any(m.get("ordered") for m in mentions)
            goals = task_parse.apply_seat_words(obs.get("instruction", ""), goals, table)
            goals = self.merge_goal_view(obs, goals, table)
            goals = dedupe_seats(goals, table, self.log)
            if os.environ.get("RCP_GOALSIDE", "0") == "1":
                goals = yield from self._gs_swap(agent, goals, table)
            self.goal_spec = [(seat, table[n].part_id) for n, seat in goals]
            if os.environ.get("RCP_F1", "1") == "1":
                # F1: one last place per goal (several tray goals share the seat id 'tray')
                self.goal_last = {k_: table[n].pos.copy() for k_, (n, seat) in enumerate(goals)}
            else:
                self.goal_last = {seat: table[n].pos.copy() for n, seat in goals}
            self.goal_episode = obs.get("episode_id")
        elif self._clear_all(mentions):
            # episode memory: "everything into the tray" re-resolves on every look from the current map (types
            # flicker and tray goals need no identity: every target part still on the table goes to the tray)
            goals = [(n, "tray") for n, p in parts.items() if not p.extra.get("on_fixture")
                     and p.part_id in G.TARGET_PARTS]
            goals.sort(key=lambda g: (G.KIT[parts[g[0]].part_id]["shape"] != "bolt", g[0]))
            self.log(f"[mem] clear-all task: goals re-resolved from the current map")
        else:
            goals = []
            seats = G.seats(fixture)
            used = set()
            f1 = os.environ.get("RCP_F1", "1") == "1"
            for gk, (seat, pid) in enumerate(self.goal_spec):
                lk = gk if f1 else seat
                table = [n for n, p in parts.items() if not p.extra.get("on_fixture") and n not in used
                         and p.part_id in G.KIT and G.KIT[p.part_id]["shape"] == G.KIT[pid]["shape"]
                         and not (os.environ.get("RCP_GOALSIDE", "0") == "1" and p.extra.get("gs") == "stay")]
                exact = [n for n in table if parts[n].part_id == pid]
                last = self.goal_last.get(lk)
                placed_ = (os.environ.get("RCP_MV2", "0") == "1"
                           and (seat, pid) in (getattr(agent, "_placed", None) or set()))
                if last is not None and not placed_:
                    # (MV2: not for a goal a plan already finished: a different part near its old place is not it)
                    near = [n for n in table if np.linalg.norm(parts[n].pos[:2] - last[:2]) < 0.03]
                    if near and not exact:
                        exact = near  # same place as before: same part (class flicker)
                occupied = seat in seats and seat != "tray" and seat_occupied(lab, K, cp, cR, seats[seat])
                if occupied and not exact and os.environ.get("RCP_SEATB", "1") == "1":
                    # (B) a same-kind part flagged on the fixture but at no seat (a bolt leaning on the block, or
                    # dropped on it) is the goal part still to place, not proof the seat is done
                    stray = []
                    for n_, p_ in parts.items():
                        if (n_ in used or not p_.extra.get("on_fixture") or p_.part_id not in G.KIT
                                or G.KIT[p_.part_id]["shape"] != G.KIT[pid]["shape"]):
                            continue
                        c_ = self._inst_centroid.get(n_)
                        at_seat = False
                        if c_ is not None:
                            for s_ in seats.values():
                                if s_.kind == "tray":
                                    continue
                                xy_ = backproject_plane(K, cp, cR, np.array([c_]), s_.top_z + 0.01)[0, :2]
                                if np.linalg.norm(xy_ - s_.xy[:2]) < 0.02:
                                    at_seat = True
                                    break
                        if not at_seat:
                            stray.append(n_)
                    if stray:
                        ref = last[:2] if last is not None else seats[seat].xy[:2]
                        n_ = min(stray, key=lambda m: np.linalg.norm(parts[m].pos[:2] - ref))
                        parts[n_].extra.pop("on_fixture", None)
                        exact = [n_]
                        self.log(f"[perc] {seat} looks occupied but {n_} ({parts[n_].extra.get('pose')}) is on the "
                                 f"fixture off any seat: it is the {pid} still to place")
                if occupied and not exact and table and os.environ.get("RCP_SEATC", "1") == "1":
                    # (C) a same-kind part is still on the table (any pose, any size reading) and no other goal of
                    # that kind is left to claim it: it is this goal's part, the seat reading is not proof
                    others = sum(1 for k2, (s2, p2) in enumerate(self.goal_spec)
                                 if k2 != gk and p2 in G.KIT and G.KIT[p2]["shape"] == G.KIT[pid]["shape"])
                    # only a part that can be this goal's part: same type, or a leaning bolt (its size reads wrong)
                    cand_c = [n_ for n_ in table if parts[n_].part_id == pid or parts[n_].extra.get("pose") == "leaning"]
                    if len(table) > others and cand_c:
                        ref = last[:2] if last is not None else seats[seat].xy[:2] if seat in seats else np.zeros(2)
                        n_ = min(cand_c, key=lambda m: np.linalg.norm(parts[m].pos[:2] - ref))
                        exact = [n_]
                        self.log(f"[perc] {seat} looks occupied but {n_} ({parts[n_].part_id}, "
                                 f"{parts[n_].extra.get('pose')}) is still on the table: not done")
                if occupied and not exact:
                    ok = yield from self.verify_seat(agent, seats[seat], pid=pid)
                    if stale_seated:
                        self.seat_checks[seat, pid] = ok
                    if ok:
                        self.log(f"[perc] {seat} verified occupied (close look) and no {pid} on the table: goal done")
                        continue
                    self.log(f"[perc] {seat} looked occupied but the close look disagrees: not done")
                if occupied:
                    self.log(f"[perc] {seat} looks occupied but a {pid} is still on the table: not done")
                if not exact:
                    # measure unclaimed same-kind parts in the close top-down view (survey sizes of tall or
                    # moved parts are less reliable); never seat a part whose measured size does not match
                    for n in sorted(table, key=lambda m: np.linalg.norm(parts[m].pos[:2] - (last[:2] if last is not None else parts[m].pos[:2]))):
                        if any(n == g[0] for g in goals):
                            continue
                        st = yield from self.refine(agent, parts[n])
                        if st.part_id == pid:
                            parts[n] = st
                            exact = [n]
                            self.log(f"[perc] close look: {n} is {pid}")
                            break
                if not exact and last is not None:
                    # not seen: keep the goal, look where it was last (refine searches around there)
                    n = f"{pid}@last"
                    reg = min(self.registry.values(), key=lambda r: np.linalg.norm(r.pos[:2] - last[:2]),
                              default=None)
                    rot = reg.rot if reg is not None and reg.part_id == pid else np.eye(3)
                    parts[n] = G.PartState(n, pid, last.copy(), rot, conf=0.1, extra={"unseen": True})
                    exact = [n]
                    self.log(f"[perc] {pid} not seen: searching at its last place {np.round(last, 3).tolist()}")
                if not exact:
                    self._want_survey2 = True  # look at the near strip on the next survey
                    continue
                n = exact[0]
                parts[n].part_id = pid
                self.goal_last[lk] = parts[n].pos.copy()
                used.add(n)
                goals.append((n, seat))
        if (os.environ.get("RCP_GOALSIDE", "0") == "1" and not goals and self.goal_spec
                and self.goal_episode == obs.get("episode_id")):
            goals = yield from self._gs_reopen(agent, parts)
        self.log(f"[perc] goals {goals}")
        if any(seat != "tray" for _n, seat in goals) and not getattr(self, "_fixture_refined", None) == obs.get("episode_id"):
            f0 = fixture
            fixture = yield from self.refine_fixture(agent, fixture)
            self._fixture_refined = obs.get("episode_id")
            if fixture is not f0:
                self._fixture_fine = (obs.get("episode_id"), tuple(fixture))
        self.debug.update(survey=(img, lab), fixture=fixture, parts=parts)
        return G.World(fixture, parts, goals)

    def _goalside(self, obs, fixture, parts) -> None:
        """GOALSIDE: current vs goal side views. Logs the residual; marks wrist parts at an 'extra' blob
        (present now, not in the goal: still to move) and keeps the residual for the done checks."""
        try:
            res = self.side.goal_residual(obs, fixture, self.robot, [GOAL_ARM_Q, _OLD_GOAL_ARM_Q,
                                                                     _OLD_GOAL_ARM_Q + np.array([0, 0, 0, 0, 0, -0.4])])
        except Exception as exc:  # noqa: BLE001
            self.log(f"[goalside] failed: {exc!r}")
            res = None
        self.goalres = res
        if res is None:
            self.log("[goalside] side views cannot judge")
            return
        self.log("[goalside] residual " + str([(r["cam"], r["kind"], r["px"], r["xy"].tolist(), r["on_fixture"]) for r in res]))
        ext = [r for r in res if r["kind"] == "extra" and not r["on_fixture"]]
        for n, p in parts.items():
            if p.part_id not in G.KIT or min_fixture_dist(fixture, p.pos[None, :2]) <= 0.0:
                continue
            d = [float(np.linalg.norm(r["xy"] - p.pos[:2])) for r in ext]
            p.extra["gs"] = "move" if d and min(d) < 0.06 else ("stay" if not d or min(d) > 0.10 else None)
        self.log("[goalside] " + str({n: p.extra.get("gs") for n, p in parts.items() if "gs" in p.extra}))

    def _gs_swap(self, agent, goals, table):
        """GOALSIDE: a goal whose chosen part the side views show staying put (no change between now and the goal
        frame there) takes instead an unclaimed part the side views show must move, once a close look confirms
        that part has the goal's shape (bolt / nut / washer)."""
        out = []
        claimed = {n for n, _s in goals}
        for n, seat in goals:
            p = table.get(n)
            if p is None or p.extra.get("gs") != "stay":
                out.append((n, seat))
                continue
            want = G.KIT[G.SEAT_PART[seat]]["shape"] if seat in G.SEAT_PART else G.KIT.get(p.part_id, {}).get("shape")
            cands = sorted([m for m, q in table.items() if q.extra.get("gs") == "move" and m not in claimed],
                           key=lambda m: np.linalg.norm(table[m].pos[:2] - p.pos[:2]))
            took = None
            movers = [m for m, q in table.items() if q.extra.get("gs") == "move"]
            stays = [g for g in goals if table.get(g[0]) is not None and table[g[0]].extra.get("gs") == "stay"]
            # as many movers as goals and only these unclaimed: the movers are the goal parts, whatever the
            # (part-class) reading of the close look
            exact_set = len(movers) == len(goals) and len(cands) == len(stays)
            for m in cands[:2]:
                st = yield from self.refine(agent, table[m])
                if G.KIT.get(st.part_id, {}).get("shape") == want or (exact_set and st.part_id in G.KIT):
                    st.extra["gs"] = "move"
                    table[m] = st
                    took = m
                    break
            if took is None:
                out.append((n, seat))
                continue
            if seat in G.SEAT_PART:
                table[took].part_id = G.SEAT_PART[seat]
            self.log(f"[goalside] {n} stays put in the goal side views: {seat} takes {took} "
                     f"({table[took].part_id}), which the goal frame shows moved")
            claimed.add(took)
            out.append((took, seat))
        return out

    def _gs_reopen(self, agent, parts):
        """GOALSIDE done check: no goal is left, yet the side views show a table part that is not in the goal
        frame. A close look reads it; a goal of its shape is reopened with it (at most twice per episode)."""
        n_ = self.__dict__.setdefault("_gs_reopened", {})
        ep = self.goal_episode
        if n_.get(ep, 0) >= 2:
            return []
        movers = [m for m, q in parts.items() if q.extra.get("gs") == "move" and not q.extra.get("on_fixture")]
        for m in movers:
            st = yield from self.refine(agent, parts[m])
            if st.part_id not in G.KIT or st.extra.get("lost"):
                continue
            shape = G.KIT[st.part_id]["shape"]
            specs = [(seat, pid) for seat, pid in self.goal_spec if G.KIT.get(pid, {}).get("shape") == shape]
            specs.sort(key=lambda sp: sp[1] != st.part_id)
            if not specs:
                continue
            seat, pid = specs[0]
            st.part_id = pid
            parts[m] = st
            pl = getattr(agent, "_placed", None)
            if pl is not None:
                pl.discard((seat, pid))
            n_[ep] = n_.get(ep, 0) + 1
            self.log(f"[goalside] no goal left but {m} (close look: {st.part_id}) is on the table and not in the "
                     f"goal frame: {seat} reopened")
            return [(m, seat)]
        return []

    def _side_sizes(self, obs, fixture, parts) -> None:
        """MV2: metric height and width of each table bolt / nut from the calibrated side views (geometry, no
        class labels). Kept in part.extra['side'] for the pose and size checks."""
        sv = self.side
        if sv.ep != obs.get("episode_id") or not sv.labs:
            return
        try:
            q = np.array(obs["proprio"]["joint_pos"], float)
        except Exception:  # noqa: BLE001
            q = None
        for n, p in parts.items():
            if p.extra.get("on_fixture") or p.part_id not in G.KIT or G.KIT[p.part_id]["shape"] == "washer":
                continue
            if min_fixture_dist(fixture, p.pos[None, :2]) < 0.03:
                continue  # against the block (leaning bolts): the fixture hides the outline
            try:
                r = sv.part_height(p.pos[:2], fixture, self.robot, q)
            except Exception as exc:  # noqa: BLE001
                self.log(f"[mv2] side size failed: {exc!r}")
                return
            p.extra["side"] = r
            if G.KIT[p.part_id]["shape"] == "bolt" and r:
                hs = [v["h"] for v in r.values()]
                ws = [v["w"] for v in r.values()]
                # standing bolts read 60-120 mm tall and narrow (head width); lying ones under 50 mm (sim, both views)
                if max(hs) < float(os.environ.get("RCP_MV2_LYING_H", "0.050")) and max(ws) > 0.035:
                    p.extra["side_pose"] = "lying"
                elif min(hs) > 0.056 and max(ws) < 0.7 * min(hs):
                    p.extra["side_pose"] = "standing"
            self.log(f"[mv2] side size {n} ({p.part_id}, {p.extra.get('pose')}): "
                     + ", ".join(f"{c} h {1000 * v['h']:.0f} (raw {1000 * v['h0']:.0f}) w {1000 * v['w']:.0f} d {1000 * v['depth']:.0f} mm" for c, v in r.items())
                     + f" -> {p.extra.get('side_pose')}")

    def _clear_all(self, mentions) -> bool:
        """RCP_EPMEM: every goal of the episode is a tray goal and the text says all parts ('everything')."""
        if os.environ.get("RCP_EPMEM", "0") != "1" or not self.goal_spec:
            return False
        if any(seat != "tray" for seat, _pid in self.goal_spec):
            return False
        return any(m["kind"] == "any" and m.get("count", 1) > 1 and not m.get("exclude") and not m.get("not_mod")
                   for m in mentions) and all(m["kind"] == "any" for m in mentions)

    def _epmem(self, ep=None):
        from .epmem import EpisodeMemory
        m = getattr(self, "_mem", None)
        if m is None or (ep is not None and m.ep != ep):
            m = self._mem = EpisodeMemory(ep)
        return m

    def _side_probe(self, agent, obs, fixture, parts):
        """RCP_SIDECAM: the tripod cameras see the whole table, the wrist surveys do not (near +y strip, parts by
        the gripper). A part the side views see far from every wrist detection gets one close wrist look; what
        that look finds joins the map. Probe results are kept for the episode (no repeat look at the same place)."""
        from . import sidecam
        if getattr(self, "side", None) is None:
            self.side = sidecam.SideViews(self.seg, log=self.log)
        sv = self.side
        sv.reset_if_new(obs.get("episode_id"))
        known = [p.pos[:2] for p in parts.values()]
        try:
            cands = sv.unexplained(obs, fixture, known)
        except Exception as exc:  # noqa: BLE001
            self.log(f"[side] failed: {exc!r}")
            return
        for d in cands[:2]:
            xy = np.asarray(d["xy"], float)
            prev = [r for pxy, r in sv.probes if np.linalg.norm(pxy - xy) < 0.04]
            if prev:
                continue  # looked there already this episode
            if len(sv.probes) >= 3:
                break  # at most three side-triggered close looks per episode (false blobs on the real cell)
            self.log(f"[side] part seen by {d['seen_by']} at {np.round(xy, 3).tolist()} ({d['cls']}), not in the "
                     f"wrist map: close look")
            probe = G.PartState("probe", "probe", np.array([xy[0], xy[1], TABLE_Z + 0.01]), np.eye(3),
                                extra={"probe": True})
            st = yield from self._refine(agent, probe)
            found = st is not probe and st.part_id in G.KIT and st.part_id != "clutter"
            sv.probes.append((xy, st.part_id if found else None))
            if not found:
                self.log("[side] close look found no part there")
                continue
            if any(np.linalg.norm(p.pos[:2] - st.pos[:2]) < 0.04 for p in parts.values()):
                continue
            same = [n_ for n_, p in parts.items() if G.KIT.get(p.part_id, {}).get("shape") == G.KIT[st.part_id]["shape"]
                    and np.linalg.norm(p.pos[:2] - st.pos[:2]) < 0.15]
            if same:
                # a wrist survey part of that kind nearby (survey poses of tall parts near the base are poor):
                # the close look re-places it; its name and type stay
                n_ = min(same, key=lambda m: np.linalg.norm(parts[m].pos[:2] - st.pos[:2]))
                old = parts[n_]
                old.pos, old.rot = st.pos.copy(), st.rot.copy()
                old.extra.update({k_: v_ for k_, v_ in st.extra.items() if k_ in ("pose", "lean_fit", "on_edge")})
                self.log(f"[side] close look re-places {n_} at {np.round(st.pos, 3).tolist()}")
                continue
            name = st.part_id
            i = 1
            while name in parts:
                i += 1
                name = f"{st.part_id}#{i}"
            st.name = name
            st.conf = 50.0
            st.extra.pop("retyped_from", None)
            parts[name] = st
            self.log(f"[side] adds {name} at {np.round(st.pos, 3).tolist()}")

    def merge_goal_view(self, obs, goals, table):
        """Goal views decide WHERE (filled seats; a hole or pocket fixes the part size), the text decides WHICH
        kind and the order. Never drops a text goal unless the goal view shows another seat of that kind."""
        try:
            gimg = get_image(obs, "wrist", goal=True)
            glab = self.seg(gimg)
            filled, gfx = goal_view_seats(gimg, glab, self.robot)
        except Exception as exc:  # noqa: BLE001
            self.log(f"[perc] goal view failed: {exc!r}")
            filled = set()
        self.log(f"[perc] goal view seats {sorted(filled)}")
        self.goal_view_filled = set(filled)  # (read by the fixer's goal-view rung only)
        out, used, claimed = [], set(task_parse.LAST_EXCLUDED), set()
        kind_of = lambda sid: "hole" if sid.startswith("bore") else "pocket"  # noqa: E731
        has_thru = any(seat.endswith("+washer") for _n, seat in goals)
        for n, seat in goals:
            if seat == "on" and has_thru:  # "lay the washer on the bolt's hole": over that hole, not on a bolt
                ws = [f.split(":")[0] for f in filled if f.endswith(":washer")]
                thru = [sg.split("+")[0] for _m, sg in goals if sg.endswith("+washer")]
                seat = ws[0] if ws else thru[0]
            if seat.endswith("?"):  # a washer over an unspecified hole
                ws = [f.split(":")[0] for f in filled if f.endswith(":washer")]
                seat = ws[0] if ws else seat[:-1]
            if seat in G.SEAT_PART and filled and seat not in filled:
                alts = [f for f in filled if f in G.SEAT_PART and kind_of(f) == kind_of(seat) and f not in claimed
                        and f not in {g[1] for g in goals}]
                if len(alts) == 1 and getattr(self, "variant", 0) == 1:
                    self.log(f"[perc] memory variant 1: text seat {seat} kept over goal view {alts[0]}")
                elif len(alts) == 1:
                    new = alts[0]
                    other = [m for m, p in table.items() if p.part_id == G.SEAT_PART[new] and m != n
                             and m not in used and m not in {g[0] for g in goals}]
                    if other and not task_parse.explicit_seat_size(obs.get("instruction", "")):
                        # the goal view's seat names the part: another detected part has exactly that size
                        self.log(f"[perc] goal view: {new} is filled; switching {n} -> {other[0]} ({G.SEAT_PART[new]})")
                        n = other[0]
                        seat = new
                    elif task_parse.explicit_seat_size(obs.get("instruction", "")):
                        self.log(f"[perc] goal view: {n} goes to {new} (text names that seat by size; part kept)")
                    else:
                        self.log(f"[perc] goal view: {n} goes to {new} (text said {seat}); retyped {G.SEAT_PART[new]}")
                        table[n].part_id = G.SEAT_PART[new]
                    seat = new
            out.append((n, seat))
            used.add(n)
            claimed.add(seat.split("+")[0])
        for sid in sorted(filled):
            if sid in G.SEAT_PART and sid not in claimed:
                pid = G.SEAT_PART[sid]
                cands = [n for n, p in table.items() if p.part_id == pid and n not in used]
                if not cands:
                    # E2: no part of the seat's own size seen: the one unused part of that kind goes there, its own
                    # type kept (a nut in a bigger pocket; survey sizes also flicker)
                    shape = G.KIT[pid]["shape"]
                    cands = [n for n, p in table.items() if p.part_id in G.TARGET_PARTS
                             and G.KIT[p.part_id]["shape"] == shape and n not in used]
                    if len(cands) > 1:
                        cands = [min(cands, key=lambda m: abs(task_parse._size(table[m].part_id) - task_parse._size(pid)))]
                if cands:
                    n = max(cands, key=lambda m: table[m].conf)
                    out.append((n, sid))
                    used.add(n)
                    claimed.add(sid)
                    self.log(f"[perc] goal view adds {n} -> {sid}")
            if sid.endswith(":washer") and sid.split(":")[0] not in claimed:
                cands = [n for n, p in table.items() if p.part_id == "washer_m33" and n not in used]
                if cands:
                    out.append((cands[0], sid.split(":")[0]))
                    used.add(cands[0])
                    self.log(f"[perc] goal view adds washer {cands[0]} -> {sid}")
        if not goals and "tray" in filled and not any(seat.startswith("tray") for _n, seat in out):
            # E2: the goal view shows a part in the tray and the text named none: the one unused target part goes there
            rest = [n for n, p in table.items() if p.part_id in G.TARGET_PARTS and n not in used]
            if len(rest) == 1:
                out.append((rest[0], "tray"))
                used.add(rest[0])
                self.log(f"[perc] goal view adds {rest[0]} -> tray")
        # a bolt through a washer: the washer goes over that bolt's hole
        thru = [seat.split("+")[0] for _n, seat in out if seat.endswith("+washer")]
        if thru:
            out = [(n, thru[0]) if table.get(n) is not None and table[n].part_id == "washer_m33"
                   and seat in G.SEAT_PART else (n, seat) for n, seat in out]
        # washers over holes go first (physically forced); otherwise keep the text order
        out.sort(key=lambda g: 0 if table.get(g[0]) is not None and table[g[0]].part_id.startswith("washer")
                 and g[1] in G.SEAT_PART else 1)
        return out

    def _seat_view(self, agent, seat, height):
        from . import views
        target = agent.motion.target
        for h, yaw in ((height, 0.0), (height, math.pi), (height, math.pi / 2), (height, -math.pi / 2),
                       (0.34, 0.0), (0.45, math.pi), (0.50, 0.0)):
            pos = np.array([*seat.xy, TABLE_Z + h])
            p, R = views.tcp_for_cam(self.robot, pos, _yaw_rot(yaw) @ views.DOWN_CAM_R)
            q, ok = self.robot.ik(p, R, target, iters=300)
            if ok and _q_safe(q) and _path_in_box(self.robot, target, q):
                return q
        return None

    def probe_seat(self, agent, seat, pid):
        """Recover an on-edge nut from an oblique height check and a top-down pose estimate."""
        from . import views
        k = G.KIT[pid]
        target = agent.motion.target
        tilt = math.radians(55)
        c, s = math.cos(tilt), math.sin(tilt)
        xy = np.asarray(seat.xy)
        aim = np.array([*xy, seat.floor_z + k["af"] / 2])
        for yaw in (-math.pi / 2, 0.0, math.pi / 2, math.pi):
            rot = _yaw_rot(yaw) @ np.array([[0, -c, s], [1, 0, 0], [0, s, c]])
            p, R = views.tcp_for_cam(self.robot, aim + 0.36 * rot[:, 2], rot)
            q, ok = self.robot.ik(p, R, target, iters=300)
            if ok and _q_safe(q) and _path_in_box(self.robot, target, q):
                break
        else:
            return None
        yield agent.motion.joint_move(q, vfrac=0.9)
        _, lab, cp, cR = self.look((yield from agent.wait_obs()))
        K = self.robot.K_wrist
        radius = k["af"] / math.sqrt(3) + 0.003
        theta = np.linspace(0, 2 * math.pi, 24, endpoint=False)
        ring = xy + radius * np.column_stack([np.cos(theta), np.sin(theta)])
        floor = seat.floor_z
        flat = project(K, cp, cR, np.column_stack([ring, np.full(len(ring), floor + k["th"] + 0.002)]))
        edge = project(K, cp, cR, np.column_stack([ring, np.full(len(ring), floor + 2 * radius)]))
        base = project(K, cp, cR, np.column_stack([ring, np.full(len(ring), floor)]))

        def nut_blob(labels, bounds):
            lo, hi = bounds.min(0), bounds.max(0)
            for inst in part_instances(labels, min_px=20):
                if G.KIT.get(inst["cls"], {}).get("shape") != "nut":
                    continue
                ys, xs = np.nonzero(inst["mask"])
                inside = (xs >= lo[0]) & (xs <= hi[0]) & (ys >= lo[1]) & (ys <= hi[1])
                if inside.mean() > 0.9:
                    return inst
            return None

        blob = nut_blob(lab, np.concatenate([edge, base]))
        if blob is None or np.percentile(np.nonzero(blob["mask"])[0], 5) >= flat[:, 1].min():
            return None
        q = self._seat_view(agent, seat, 0.40)
        if q is None:
            return None
        yield agent.motion.joint_move(q, vfrac=0.9)
        _, lab, cp, cR = self.look((yield from agent.wait_obs()))
        bounds = project(K, cp, cR, np.concatenate([
            np.column_stack([ring, np.full(len(ring), z)]) for z in (floor, floor + 2 * radius)
        ]))
        blob = nut_blob(lab, bounds)
        if blob is None:
            return None
        st = estimate_part(dict(blob, cls=pid), K, cp - [0, 0, floor - TABLE_Z], cR)
        if st is None or not st.extra.get("on_edge"):
            return None
        st.pos[2] += floor - TABLE_Z
        return st

    def verify_seat(self, agent, seat, height: float = 0.40, pid: str | None = None):
        """Close top-down look at a seat; None means no reachable view with RCP_STALE_SEATED."""
        from . import views
        if os.environ.get("RCP_STALE_SEATED", "0") == "1":
            q = self._seat_view(agent, seat, height)
            if q is None:
                self.log(f"[perc] verify {seat.seat_id}: no reachable close view")
                return None
        else:
            p, R = views.tcp_for_cam(self.robot, np.array([seat.xy[0], seat.xy[1], TABLE_Z + height]))
            q, ok = self.robot.ik(p, R, agent.motion.target, iters=300)
            if not ok:
                return True
        yield agent.motion.joint_move(q, vfrac=0.9)
        obs = yield from agent.wait_obs()  # images and joints are captured in the same step: no settle (E6)
        img, lab, cp, cR = self.look(obs)
        res = seat_occupied(lab, self.robot.K_wrist, cp, cR, seat, frac=0.4)
        if (res and pid is not None and seat.kind == "hole_vertical" and G.KIT.get(pid, {}).get("shape") == "bolt"
                and os.environ.get("RCP_SEATB", "1") == "1"):
            # (B) a seated bolt shows an upright head centred on the bore: the part blob over the bore, seen at the
            # head-top height, must be centred there and no longer than a head (a leaning shank is not)
            k = G.KIT[pid]
            K = self.robot.K_wrist
            uv = project(K, cp, cR, np.array([[seat.xy[0], seat.xy[1], seat.top_z + k["hh"]]]))[0]
            insts = [i_ for i_ in part_instances(lab) if i_["cls"] != "clutter"]
            hit = None
            for i_ in insts:
                ys, xs = np.nonzero(i_["mask"])
                if len(xs) and np.min(np.hypot(xs - uv[0], ys - uv[1])) < 6:
                    hit = i_
                    break
            ok_head = False
            if hit is not None:
                pts = mask_points(hit["mask"], K, cp, cR, seat.top_z + k["hh"])
                c_ = pts.mean(0)
                q_ = pts - c_
                ev, evec = np.linalg.eigh(q_.T @ q_ / len(q_))
                ext = float(np.ptp(q_ @ evec[:, 1]))
                off = float(np.linalg.norm(c_ - seat.xy[:2]))
                ok_head = off < 0.008 and ext < 1.35 * k["af"] / math.cos(math.pi / 6)
                self.log(f"[perc] verify {seat.seat_id}: blob centre off {1000 * off:.1f} mm, length {1000 * ext:.1f} mm "
                         f"-> upright head {ok_head}")
            res = ok_head
        self.debug.setdefault("verify", []).append((img, lab, seat.seat_id, res))
        return res

    def refine_fixture(self, agent, fixture, height: float = float(os.environ.get("RCP_FIX_H", "0.50"))):
        """Camera straight down over the fixture: a closer silhouette fit (median 0.4 / 0.5 mm, 0.2 deg)."""
        from . import views
        if self.robot.real_cam:
            return fixture  # real arm: the fixture stays at its nominal pose (see initial)
        p, R = views.tcp_for_cam(self.robot, np.array([fixture[0], fixture[1], TABLE_Z + height]))
        q, ok = self.robot.ik(p, R, agent.motion.target, iters=300)
        if not ok:
            return fixture
        yield agent.motion.joint_move(q, vfrac=0.9)
        obs = yield from agent.wait_obs()  # images and joints are captured in the same step: no settle (E6)
        img, lab, cp, cR = self.look(obs)
        f2, iou = fit_fixture_any(img, lab, self.robot.K_wrist, cp, cR, init=fixture,
                              yaw_range=math.radians(4))
        if f2 is None or iou < 0.9 or np.hypot(f2[0] - fixture[0], f2[1] - fixture[1]) > 0.01:
            self.log(f"[perc] fixture refine rejected (iou {iou:.3f})")
            return fixture
        self.log(f"[perc] fixture refined {np.round(fixture, 4)} -> {np.round(f2, 4)} iou {iou:.3f}")
        self.fixture = f2
        return f2

    def refine(self, agent, part: G.PartState, height: float = 0.36, force: str | None = None):
        """Speed (RCP_RCACHE=1): a part refined earlier this episode whose survey position has not moved (< 8 mm,
        same type) keeps that close-up estimate instead of a new close look (~25-35 steps each)."""
        use_cache = os.environ.get("RCP_RCACHE", "1") == "1" and force is None
        cache = getattr(self, "_rcache", None)
        if cache is None or cache[0] != self.goal_episode:
            cache = self._rcache = (self.goal_episode, [])
        if use_cache:
            for sp, pid, st0 in cache[1]:
                if pid == part.part_id and np.linalg.norm(sp[:2] - part.pos[:2]) < 0.008:
                    st = G.PartState(part.name, st0.part_id, st0.pos.copy(), st0.rot.copy())
                    st.extra = dict(st0.extra)
                    st.conf = part.conf
                    self.log(f"[perc] refine {part.name}: unchanged since the last close look, kept")
                    return st
        st = yield from self._refine(agent, part, height, force)
        if use_cache and st is not part:
            cache[1].append((part.pos.copy(), part.part_id, st))
        return st

    def _refine(self, agent, part: G.PartState, height: float = 0.36, force: str | None = None):
        """Move the camera straight above the part, re-detect it; returns the updated PartState (or the old)."""
        from . import views
        cam_pos = np.array([part.pos[0], part.pos[1], TABLE_Z + height])
        p, R = views.tcp_for_cam(self.robot, cam_pos)
        q, ok = self.robot.ik(p, R, agent.motion.target, iters=300)
        if ok and part.extra.get("probe") and not (_q_safe(q) and _path_in_box(self.robot, agent.motion.target, q)):
            ok = False  # side-camera probe: never a move near the safety limits
        f2 = os.environ.get("RCP_F2", "1") == "1"
        if not ok and f2:
            # F2: near the base (+y, small x) the straight-down view at this height has no IK solution: turn the
            # camera about the vertical (180 deg first) or look from higher, inside the J1/J3 safety ranges
            for yaw, h in ((math.pi, height), (math.pi / 2, height), (-math.pi / 2, height), (math.pi, 0.45),
                           (0.0, 0.50), (0.0, 0.55)):
                c, s_ = math.cos(yaw), math.sin(yaw)
                Rz = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1.0]])
                p, R = views.tcp_for_cam(self.robot, np.array([part.pos[0], part.pos[1], TABLE_Z + h]),
                                         Rz @ views.DOWN_CAM_R)
                q, ok = self.robot.ik(p, R, agent.motion.target, iters=300)
                if ok and _q_safe(q) and _path_in_box(self.robot, agent.motion.target, q):
                    self.log(f"[perc] refine {part.name}: alternative view yaw {math.degrees(yaw):.0f} h {h:.2f}")
                    break
                ok = False
        if not ok:
            if f2:
                self.log(f"[perc] refine {part.name}: no reachable close view")
            return part
        yield agent.motion.joint_move(q, vfrac=0.9)
        obs = yield from agent.wait_obs()  # images and joints are captured in the same step: no settle (E6)
        img, lab, cp, cR = self.look(obs)
        K = self.robot.K_wrist
        expect = project(K, cp, cR, part.pos[None])[0]
        best, bd = None, 1e9
        for inst in part_instances(lab):
            if inst["cls"] == "clutter" and part.part_id != "clutter":
                continue
            if (part.extra.get("unseen") and os.environ.get("RCP_F1", "1") == "1"
                    and G.KIT.get(inst["cls"], {}).get("shape") != G.KIT.get(part.part_id, {}).get("shape")):
                continue  # F1: a part searched at its last place never takes over another kind's blob
            d = np.linalg.norm(inst["centroid"] - expect)
            if inst["cls"] != part.part_id and not part.extra.get("probe"):
                d += 80
            if d < bd:
                best, bd = inst, d
        if best is None or bd > 150:
            self.log(f"[perc] refine {part.name}: not found (best d {bd:.0f}px)")
            tray_bolt = any(sg == "tray" and str(pid_).startswith("bolt")
                            for sg, pid_ in (x for x in getattr(agent, "_placed", set()) if isinstance(x, tuple)))
            if (os.environ.get("RCP_EPMEM", "0") == "1" and not part.extra.get("unseen")
                    and not part.extra.get("probe") and part.part_id in G.KIT
                    and (part.extra.get("pose") not in ("leaning", "standing") or tray_bolt)):
                # (a leaning or standing bolt the close look misses has its own re-measure path; it is a ghost only
                # once a bolt went into the tray this episode: then it is most likely that bolt, seen in the tray)
                # episode memory: a survey detection the close look cannot find is a ghost (e.g. a part already in
                # the tray, seen at table height): remember it for this episode, never grasp there
                self._epmem().ghost(part.part_id, part.pos, int(getattr(self, "_step", 0)))
                part.extra["lost"] = True
                self.log(f"[mem] {part.name} at {np.round(part.pos[:2], 3).tolist()} remembered as a ghost")
            if f2 and part.extra.get("unseen"):
                if height < 0.5:
                    # one wider look from higher up before giving the part up
                    st = yield from self.refine(agent, part, height=0.55, force=force)
                    return st
                part.extra["lost"] = True
            return part
        # keep the survey's (or goal-implied) part type, except nut sizes, which this top-down view measures
        # better (flat: mean width across the three flat-normal directions = across-flats)
        new_id = part.part_id
        if part.extra.get("probe"):
            new_id = best["cls"]  # side-camera probe: the close wrist view names the part
            if new_id == "clutter" or new_id not in G.KIT:
                return part
            st = estimate_part(dict(best, cls=new_id), K, cp, cR, getattr(self, 'fixture', None))
            return part if st is None else st
        if G.KIT.get(part.part_id, {}).get("shape") == "nut":
            # self-consistent across-flats: measure at each candidate's own top-face height; retype only when the
            # new size fits well (< 2.5 mm) and the current one clearly does not (> 4 mm)
            errs = {}
            for cand in ("nut_m24", "nut_m30", "nut_m36"):
                kc = G.KIT[cand]
                pts = mask_points(best["mask"], K, cp, cR, TABLE_Z + kc["th"])
                if len(pts) < 30:
                    continue
                (w, h) = cv2.minAreaRect(pts.astype(np.float32) * 1000)[1]
                lo, hi = sorted((w, h))
                if hi / max(lo, 1e-6) >= 1.35:
                    break  # on edge: not measurable from above
                yaw = hex_yaw(pts, kc["af"])
                ns = np.array([[math.cos(yaw + k_ * math.pi / 3), math.sin(yaw + k_ * math.pi / 3)] for k_ in range(3)])
                proj = pts @ ns.T
                errs[cand] = float(np.mean(proj.max(0) - proj.min(0))) * 1000 - kc["af"] * 1000
            if errs:
                cand = min(errs, key=lambda c_: abs(errs[c_]))
                cur = errs.get(part.part_id, 99.0)
                self.log(f"[perc] refine nut size errors {({k_: round(v, 1) for k_, v in errs.items()})}")
                if cand != part.part_id and abs(errs[cand]) < 2.5 and abs(cur) > 4.0:
                    new_id = cand
        if G.KIT.get(part.part_id, {}).get("shape") == "bolt":
            # top-down: the widest cross-section is the hex head (M16 24-28, M24 36-42, M30 46-53 mm)
            pts = mask_points(best["mask"], K, cp, cR, TABLE_Z + 0.02)
            if len(pts) > 30:
                q_ = pts - pts.mean(0)
                ev, evec = np.linalg.eigh(q_.T @ q_ / len(q_))
                perp = q_ @ evec[:, 0]
                along = q_ @ evec[:, 1]
                # width profile along the axis: the head is the widest slice
                bins = np.linspace(along.min(), along.max() + 1e-9, 9)
                widths = [np.ptp(perp[(along >= bins[i]) & (along < bins[i + 1])]) for i in range(8)
                          if ((along >= bins[i]) & (along < bins[i + 1])).sum() > 5]
                w = 1000 * max(widths) if widths else 0.0
                cand = "bolt_m16x50" if w < 33.5 else ("bolt_m24x70" if w < 45.7 else "bolt_m30x100")  # measured 46 views
                self.log(f"[perc] refine bolt head width {w:.1f} mm -> {cand}")
                if os.environ.get("RCP_MV2", "0") == "1" and w > 15:
                    # MV2: a lying bolt's length (60 / 85 / 119 mm) separates the sizes far better than its head
                    # width (42 / 53 mm across corners, inflated by perspective off-centre); used when the blob is
                    # clearly a lying bolt and lies fully inside the image
                    L = 1000 * float(np.ptp(along))
                    ys_, xs_ = np.nonzero(best["mask"])
                    inside = xs_.min() > 2 and ys_.min() > 2 and xs_.max() < IMG_W - 3 and ys_.max() < IMG_H - 3
                    if inside and (force == "lying" or L > 2.0 * w):
                        cand_l = "bolt_m16x50" if L < 72 else ("bolt_m24x70" if L < 102 else "bolt_m30x100")
                        if cand_l != cand:
                            self.log(f"[mv2] lying bolt length {L:.0f} mm says {cand_l} (head width said {cand})")
                            cand = cand_l
                if w > 15 and cand != part.part_id:
                    new_id = cand
        best = dict(best, cls=new_id)
        st = estimate_part(best, K, cp, cR, getattr(self, 'fixture', None), force=force)
        if st is None:
            return part
        r2c_refine_only = os.environ.get("RCP_R2C_MODE", "") == "refine"
        if r2c_refine_only and (force is not None or st.part_id == "bolt_m16x50" or st.extra.get("pose") == "leaning"
                                or st.extra.get("lean_fit") is not None):
            pass  # refine-only R2C: forced / lean-fit poses, leaning bolts and M16s keep the heuristic estimate
        elif r2c_refine_only and os.environ.get("RCP_R2C", "0") == "1":
            from . import r2c
            st = r2c.refine_state(st, best["mask"], lab, K, cp, cR, getattr(self, 'fixture', None), force=None,
                                  near_fixture=False, log=self.log, alt_modes=False)
        elif os.environ.get("RCP_R2C", "0") == "1":
            # R2C: render-and-compare fit of the part's own mesh to its silhouette (rcpolicy/r2c.py)
            from . import r2c
            fx_ = getattr(self, 'fixture', None)
            near = fx_ is not None and min_fixture_dist(fx_, mask_points(best["mask"], K, cp, cR, TABLE_Z)) < 0.02
            # a forced pose (lying after two lay-down grasps closed on nothing, standing <-> lying after the same
            # divergence twice) is a guess: the silhouette decides the resting mode
            st = r2c.refine_state(st, best["mask"], lab, K, cp, cR, fx_, force=None,
                                  near_fixture=near, log=self.log)
        st.name = part.name
        if st.part_id != new_id and st.extra.get("lean_fit"):
            self.log(f"[perc] lean fit says {part.name} is {st.part_id}")
            new_id = st.part_id
        if new_id != part.part_id:
            st.extra["retyped_from"] = part.part_id
            for rn, rp in self.registry.items():
                if np.linalg.norm(rp.pos[:2] - part.pos[:2]) < 0.03:
                    rp.part_id = new_id
            if self.goal_spec:
                self.goal_spec = [((G.PART_SEAT[new_id] if pid == part.part_id and seat in G.SEAT_PART else seat),
                                   (new_id if pid == part.part_id else pid)) for seat, pid in self.goal_spec]
        self.log(f"[perc] refine {part.name}: inst {best['cls']} px {best['px']} at {np.round(best['centroid']).tolist()} "
                 f"cam {np.round(cp, 3).tolist()}")
        self.log(f"[perc] refine {part.name}: {np.round(part.pos, 3).tolist()} -> {np.round(st.pos, 3).tolist()} "
                 f"pose {st.extra.get('pose')}" + (f" lean fit (tilt deg, iou) {st.extra['lean_fit']}" if 'lean_fit' in st.extra else ""))
        self.debug.setdefault("refine", []).append((img, lab, st))
        return st
