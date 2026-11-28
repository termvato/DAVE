"""Camera-only perception: fixture pose and parts from wrist views with exactly known camera poses.

The wrist camera pose comes from forward kinematics of the measured joints (the camera is fixed to the
bracket), so every wrist image is a calibrated view. The table top is the plane z = TABLE_Z.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from . import geometry as G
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
                scale: float = 0.5, yaw_range=math.radians(30)) -> tuple[tuple | None, float]:
    """Fit (x, y, yaw) of the fixture to the cyan silhouette. Returns (pose, IoU)."""
    m_full = cyan_mask(img)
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

    return _descend(iou_full, p, [0.002, 0.002, math.radians(0.5)], 0.0002, iters=30)




# ---------------------------------------------------------------- part instances from a class map

PART_CLASSES = ["bolt_m16x50", "bolt_m24x70", "bolt_m30x100", "nut_m24", "nut_m30", "nut_m36", "washer_m33", "clutter"]
CLASS_OFFSET = 3  # class id of PART_CLASSES[0] in the segmenter output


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
    """Yaw (mod 60 deg) of a hexagon's flat normal that best covers the points (xy, metres)."""
    c = pts.mean(0)
    p = pts - c
    best, by = -1.0, 0.0
    r_in = af / 2
    for yaw in np.radians(np.arange(0, 60, 2.0)):
        # inside-hexagon test: max over 3 flat normals of |p.n| <= apothem
        ns = np.array([[math.cos(yaw + k * math.pi / 3), math.sin(yaw + k * math.pi / 3)] for k in range(3)])
        d = np.abs(p @ ns.T).max(1)
        score = -np.mean(np.clip(d - r_in, 0, None))  # points outside the hexagon cost
        score -= 0.2 * np.mean(np.clip(r_in - d, 0, None) < 0.002)  # reward hugging the edge
        if score > best or best == -1.0:
            best, by = score, yaw
    # refine
    for step in (math.radians(1.0), math.radians(0.5)):
        for yaw in (by - step, by + step):
            ns = np.array([[math.cos(yaw + k * math.pi / 3), math.sin(yaw + k * math.pi / 3)] for k in range(3)])
            d = np.abs(p @ ns.T).max(1)
            score = -np.mean(np.clip(d - r_in, 0, None)) - 0.2 * np.mean(np.clip(r_in - d, 0, None) < 0.002)
            if score > best:
                best, by = score, yaw
    return float(by % (math.pi / 3))


def estimate_part(inst: dict, K, cam_pos, cam_R, fixture=None) -> G.PartState | None:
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
    if length < 0.6 * tot and ev[0] / max(ev[1], 1e-12) > 0.35:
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
    if length < 0.85 * tot:
        # leaning: head on the table, shank up toward the fixture; use the lean geometry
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
    x = np.array([head_dir[0], head_dir[1], 0.0])
    y = np.array([-x[1], x[0], 0.0])
    R = np.stack([x, y, np.array([0, 0, 1.0])], 1)
    return G.PartState(cls, cls, np.array([centre_xy[0], centre_xy[1], TABLE_Z + af / 2]), R, extra={"pose": "lying"})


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


class Perceiver:
    """Survey the scene from the wrist camera, then refine each part from a hover view before grasping."""

    def __init__(self, robot, segmenter, log=print):
        self.robot = robot
        self.seg = segmenter
        self.log = log
        self.debug = {}

    def look(self, obs):
        q = np.array(obs["proprio"]["joint_pos"])
        img = get_image(obs, "wrist")
        lab = self.seg(img)
        cp, cR = self.robot.wrist_cam(q)
        return img, lab, cp, cR

    def initial(self, agent, obs):
        from . import task_parse, views
        mentions = task_parse.parse(obs.get("instruction", ""))
        self.log(f"[perc] instruction: {obs.get('instruction')!r} -> {[(m['kind'], m['mod'], m['dest']) for m in mentions]}")
        yield agent.motion.joint_move(views.survey_q(self.robot), grip=1.0)
        obs = yield from agent.settle()
        img, lab, cp, cR = self.look(obs)
        K = self.robot.K_wrist
        fixture, iou = fit_fixture(img, K, cp, cR, valid=(lab != 2).astype(np.uint8))
        self.log(f"[perc] fixture {np.round(fixture, 4) if fixture else None} iou {iou:.3f}")
        if fixture is None:
            fixture = G.NOMINAL
        parts = {}
        for inst in sorted(part_instances(lab), key=lambda d: -d["px"]):
            st = estimate_part(inst, K, cp, cR, fixture)
            if st is None:
                continue
            name = inst["cls"]
            i = 1
            while name in parts:
                i += 1
                name = f"{inst['cls']}#{i}"
            st.name = name
            st.conf = inst["px"] * inst["purity"]
            parts[name] = st
        self.log(f"[perc] parts {[(n, np.round(p.pos, 3).tolist(), p.extra.get('pose')) for n, p in parts.items()]}")
        goals = task_parse.resolve(mentions, parts, fixture)
        self.log(f"[perc] goals {goals}")
        self.debug.update(survey=(img, lab), fixture=fixture, parts=parts)
        return G.World(fixture, parts, goals)

    def refine(self, agent, part: G.PartState, height: float = 0.28):
        """Move the camera straight above the part, re-detect it; returns the updated PartState (or the old)."""
        from . import views
        cam_pos = np.array([part.pos[0], part.pos[1], TABLE_Z + height])
        p, R = views.tcp_for_cam(self.robot, cam_pos)
        q, ok = self.robot.ik(p, R, agent.motion.target, iters=300)
        if not ok:
            return part
        yield agent.motion.joint_move(q, vfrac=0.9)
        obs = yield from agent.settle()
        img, lab, cp, cR = self.look(obs)
        K = self.robot.K_wrist
        expect = project(K, cp, cR, part.pos[None])[0]
        best, bd = None, 1e9
        for inst in part_instances(lab):
            if inst["cls"] == "clutter" and part.part_id != "clutter":
                continue
            d = np.linalg.norm(inst["centroid"] - expect)
            if inst["cls"] != part.part_id:
                d += 80
            if d < bd:
                best, bd = inst, d
        if best is None or bd > 150:
            self.log(f"[perc] refine {part.name}: not found (best d {bd:.0f}px)")
            return part
        st = estimate_part(best, K, cp, cR)
        if st is None:
            return part
        st.name = part.name
        if best["cls"] != part.part_id:
            self.log(f"[perc] refine {part.name}: class now {best['cls']}")
            if best["cls"] in G.KIT:
                st.part_id = best["cls"]
            else:
                st.part_id = part.part_id
        self.log(f"[perc] refine {part.name}: {np.round(part.pos, 3).tolist()} -> {np.round(st.pos, 3).tolist()} "
                 f"pose {st.extra.get('pose')}")
        self.debug.setdefault("refine", []).append((img, lab, st))
        return st
