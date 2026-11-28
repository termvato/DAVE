"""Side cameras (track MV): nominal tripod camera poses, per-episode self-calibration, part localisation.

The two tripod cameras (left, right) are jittered per episode (+-1.5 cm, +-1.5 deg in public ranges, more in some
judged reps) and differ on the real cell. Their poses are never given in the observation, so:
  - start from the nominal pose in cell.json (rc_engine.cell when importable, else a copy of its values);
  - refine each episode by aligning the fixture silhouette (whose pose the wrist camera measures well) in the side view.
"""
from __future__ import annotations

import math
import os

import numpy as np

from .robot import IMG_H, IMG_W, TABLE_Z, side_camera_K, xyaxes_to_rot

# cell.json values (base frame), used only when rc_engine is not importable
_FALLBACK = {
    "left": ([1.0258, 0.3027, 0.0043], [-0.57209, 0.82018, -0.00376, -0.09034, -0.05846, 0.99419], 54.9),
    "right": ([1.1212, -0.1976, 0.3731], [0.43279, 0.90074, -0.03695, -0.59615, 0.3167, 0.73777], 54.9),
}


def nominal_cams() -> dict:
    """name -> (pos (3,), R (3,3) MuJoCo camera axes in the base frame) at the nominal tripod poses."""
    try:
        from rc_engine.cell import CELL
        src = {n: (c["pos"], c["xyaxes"], float(c["fovy"])) for n, c in CELL["cameras"].items() if n != "wrist"}
    except Exception:  # noqa: BLE001
        src = _FALLBACK
    return {n: (np.asarray(p, float), xyaxes_to_rot(ax)) for n, (p, ax, _f) in src.items()}


def fovy(name: str) -> float:
    try:
        from rc_engine.cell import CELL
        return float(CELL["cameras"][name]["fovy"])
    except Exception:  # noqa: BLE001
        return _FALLBACK[name][2]


def K(name: str) -> np.ndarray:
    return side_camera_K(fovy(name))


def rot_small(rv) -> np.ndarray:
    """Rotation matrix from a small rotation vector (Rodrigues)."""
    rv = np.asarray(rv, float)
    th = float(np.linalg.norm(rv))
    if th < 1e-12:
        return np.eye(3)
    k = rv / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * Kx + (1 - math.cos(th)) * Kx @ Kx


def in_image(uv, margin: float = 2.0) -> np.ndarray:
    uv = np.atleast_2d(uv)
    return (uv[:, 0] >= margin) & (uv[:, 0] < IMG_W - margin) & (uv[:, 1] >= margin) & (uv[:, 1] < IMG_H - margin)


# ---------------------------------------------------------------- per-episode self-calibration

def calibrate(lab: np.ndarray, fixture, pos0, R0, Kc, scale: float = 0.5):
    """Refine a side camera's pose so the fixture silhouette (pose measured by the wrist camera) matches the
    segmenter's fixture pixels. Optimises a small rotation (3) and translation (3) about the nominal pose.
    Returns (pos, R, iou_before, iou_after)."""
    import cv2
    from .perception import render_fixture, _descend
    m = (lab == 1).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    sw, sh = int(IMG_W * scale), int(IMG_H * scale)
    mb = cv2.resize(m, (sw, sh), interpolation=cv2.INTER_NEAREST).astype(bool)
    valid = cv2.resize((lab != 2).astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST).astype(bool)
    if mb.sum() < 100:
        return pos0, R0, 0.0, 0.0

    def pose_of(p):
        return pos0 + np.asarray(p[3:]), R0 @ rot_small(p[:3])

    def iou(p) -> float:
        cp, cR = pose_of(p)
        r = render_fixture(fixture, Kc, cp, cR, scale).astype(bool)
        return float((r & mb & valid).sum()) / max(float(((r | mb) & valid).sum()), 1.0)

    p0 = [0.0] * 6
    i0 = iou(p0)
    # coarse: rotation dominates the image shift; search camera-frame rotations about x and y first
    best = (i0, p0)
    d = math.radians(1.0)
    for a in (-2 * d, -d, 0, d, 2 * d):
        for b in (-2 * d, -d, 0, d, 2 * d):
            p = [a, b, 0, 0, 0, 0]
            s = iou(p)
            if s > best[0]:
                best = (s, p)
    p, s = _descend(iou, best[1], [math.radians(0.5)] * 3 + [0.005] * 3, math.radians(0.03), iters=40)
    cp, cR = pose_of(p)
    return cp, cR, i0, s


# ---------------------------------------------------------------- part blobs in a side view

TABLE_XY = ((0.25, 1.08), (-0.68, 0.45))


def blobs(lab: np.ndarray, pos, R, Kc, fixture, z_guess: float = 0.012, min_px: int = 20) -> list[dict]:
    """Part blobs of a side view that land on the table (not the room behind it, not on the fixture or robot).
    Each: centroid pixel, table xy of the centroid ray at TABLE_Z + z_guess, pixel count, majority class,
    touches_robot (blob next to robot pixels: held, or occluded)."""
    import cv2
    from .perception import part_instances, render_fixture
    from .robot import TABLE_Z, backproject_plane
    fx = cv2.dilate(render_fixture(fixture, Kc, pos, R, 1.0), np.ones((7, 7), np.uint8)).astype(bool)
    rob = cv2.dilate((lab == 2).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    out = []
    for inst in part_instances(lab, min_px=min_px):
        m = inst["mask"]
        if (m & fx).sum() > 0.3 * inst["px"]:
            continue
        ys, xs = np.nonzero(m)
        c = inst["centroid"]
        # ray must go down to the table in front of the camera
        uvb = np.array([[c[0], ys.max()]])
        xy = backproject_plane(Kc, pos, R, np.array([c]), TABLE_Z + z_guess)[0]
        d_ = (xy - pos)
        if d_ @ (-R[:, 2]) <= 0:
            continue
        if not (TABLE_XY[0][0] <= xy[0] <= TABLE_XY[0][1] and TABLE_XY[1][0] <= xy[1] <= TABLE_XY[1][1]):
            continue
        xyb = backproject_plane(Kc, pos, R, uvb, TABLE_Z)[0]
        out.append(dict(uv=np.asarray(c, float), xy=xy[:2], xy_bottom=xyb[:2], px=inst["px"], cls=inst["cls"],
                        touches_robot=bool((m & rob).any()), mask=m, bbox=(xs.min(), ys.min(), xs.max(), ys.max())))
    return out


def ray(Kc, pos, R, uv) -> np.ndarray:
    x = (uv[0] - Kc[0, 2]) / Kc[0, 0]
    y = -(uv[1] - Kc[1, 2]) / Kc[1, 1]
    d = R @ np.array([x, y, -1.0])
    return d / np.linalg.norm(d)


def triangulate(p1, d1, p2, d2):
    """Midpoint of the closest points of two rays; returns (point, gap)."""
    w = p1 - p2
    a, b, c = d1 @ d1, d1 @ d2, d2 @ d2
    dd, e = d1 @ w, d2 @ w
    den = a * c - b * b
    if abs(den) < 1e-9:
        return None, 1e9
    s = (b * e - c * dd) / den
    t = (a * e - b * dd) / den
    q1, q2 = p1 + s * d1, p2 + t * d2
    return 0.5 * (q1 + q2), float(np.linalg.norm(q1 - q2))


def fuse(views: dict, match_m: float = 0.06) -> list[dict]:
    """Part detections from both side views: blobs paired by table position, triangulated where both see them.
    views: name -> (blobs, pos, R, K). Returns dicts with xyz (or xy only), seen_by, cls votes."""
    names = [n for n in views if views[n][0] is not None]
    dets = []
    used = set()
    if len(names) == 2:
        a, b = names
        ba, pa, Ra, Ka = views[a]
        bb, pb, Rb, Kb = views[b]
        pairs = sorted(((np.linalg.norm(x["xy"] - y["xy"]), i, j) for i, x in enumerate(ba) for j, y in enumerate(bb)),
                       key=lambda t: t[0])
        for dist, i, j in pairs:
            if dist > match_m or (a, i) in used or (b, j) in used:
                continue
            P, gap = triangulate(pa, ray(Ka, pa, Ra, ba[i]["uv"]), pb, ray(Kb, pb, Rb, bb[j]["uv"]))
            if P is None or gap > 0.03:
                continue
            used.add((a, i))
            used.add((b, j))
            dets.append(dict(xyz=P, xy=P[:2], seen_by=(a, b), cls=(ba[i]["cls"], bb[j]["cls"]),
                             px=(ba[i]["px"], bb[j]["px"]), gap=gap,
                             touches_robot=ba[i]["touches_robot"] or bb[j]["touches_robot"]))
    for n in names:
        for i, x in enumerate(views[n][0]):
            if (n, i) in used:
                continue
            dets.append(dict(xyz=None, xy=x["xy"], seen_by=(n,), cls=(x["cls"],), px=(x["px"],), gap=None,
                             touches_robot=x["touches_robot"]))
    return dets


# ---------------------------------------------------------------- policy hook

_SIDE_NET = []


def side_net():
    """The side-view segmenter (RCP_SIDENET_PATH, set by the policy when /weights has segnet_side.safetensors);
    loaded once. RCP_SIDENET=0 switches it off."""
    if os.environ.get("RCP_SIDENET", "1") != "1":
        return None
    if not _SIDE_NET:
        p = os.environ.get("RCP_SIDENET_PATH", "")
        net = None
        if p and os.path.isfile(p):
            try:
                from .segnet import Segmenter
                net = Segmenter(p)
            except Exception:  # noqa: BLE001
                net = None
        _SIDE_NET.append(net)
    return _SIDE_NET[0]


class SideViews:
    """Per-episode side-camera state: calibrated poses (fixture-aligned once per episode) and probe memory.
    Memory never outlives the episode (reset when the episode id changes)."""

    def __init__(self, seg, log=print):
        self.seg = seg
        self.log = log
        self.ep = None
        self.cal = {}
        self.probes = []  # (xy, result part name or None)
        self.labs, self.ref, self.ref_unk, self._sil_now = {}, None, {}, {}  # MV2: latest side labels per camera; reference scene

    def reset_if_new(self, ep):
        if ep != self.ep:
            self.ep, self.cal, self.probes = ep, {}, []
            self.labs, self.ref, self.ref_unk, self._sil_now = {}, None, {}, {}

    def views(self, obs, fixture, get_image):
        """name -> (blobs, pos, R, K) for the side cameras of this observation (calibrated on first use)."""
        out = {}
        nom = nominal_cams()
        for c in ("left", "right"):
            try:
                img = get_image(obs, c)
            except Exception:  # noqa: BLE001
                continue
            Kc = K(c)
            if c not in self.cal:
                # dual segmenter: each net on this view, the one whose fixture pixels fit the wrist-measured fixture
                # best is kept for this camera for the episode
                p0, R0 = nom[c]
                nets = [("plain", self.seg.plain), ("robust", self.seg.robust)] if hasattr(self.seg, "robust") \
                    else [("seg", self.seg)]
                sn = side_net()
                if sn is not None:  # the side-view net (trained on side-camera renders) competes on the fixture fit
                    nets = [("side", sn)] if os.environ.get("RCP_SIDENET_ONLY", "0") == "1" else nets + [("side", sn)]
                best = None
                for nn, net in nets:
                    lab = net(img)
                    pc, Rc, i0, i1 = calibrate(lab, fixture, p0, R0, Kc)
                    if best is None or i1 > best[4]:
                        best = (nn, net, pc, Rc, i1, i0, lab)
                nn, net, pc, Rc, i1, i0, lab = best
                ok = i1 >= 0.80
                self.log(f"[side] {c} camera calibrated on the fixture ({nn} net): iou {i0:.3f} -> {i1:.3f}"
                         f" shift {1000 * np.linalg.norm(pc - p0):.0f} mm" + ("" if ok else " (rejected: unused)"))
                self.cal[c] = (pc, Rc, net) if ok else None
            else:
                lab = None
            if self.cal.get(c) is None:
                continue
            pc, Rc, net = self.cal[c]
            if lab is None:
                lab = net(img)
            self.labs[c] = lab
            try:
                self.labs_q = np.array(obs["proprio"]["joint_pos"], float)
            except Exception:  # noqa: BLE001
                self.labs_q = None
            out[c] = (blobs(lab, pc, Rc, Kc, fixture), pc, Rc, Kc)
        return out

    # ------------------------------------------------------------ GOALSIDE: current vs goal side images
    def goal_residual(self, obs, fixture, robot, goal_q, min_px: int = None) -> list | None:
        """The goal frame shows this episode's own start scene from the same (fixed) side cameras, with the goal
        parts seated and the arm parked at goal_q. Part pixels present now but not in the goal ('extra': a part
        that still has to move) or in the goal but not now ('missing': a seat or spot still to fill), outside both
        arm silhouettes. Returns [dict(cam, kind, px, uv, xy, on_fixture)] or None when the views cannot judge."""
        import cv2
        from .perception import CLASS_OFFSET, get_image, render_fixture
        from .robot import TABLE_Z, backproject_plane
        if not self.calibrated():
            return None
        min_px = min_px or int(os.environ.get("RCP_GOALSIDE_MINPX", "60"))
        gl = self.__dict__.setdefault("_goal_labs", {})
        if gl.get("_ep") != self.ep:
            gl.clear()
            gl["_ep"] = self.ep
        self.labs = {}
        self.views(obs, fixture, _get_image)
        q = getattr(self, "labs_q", None)
        out = []
        k5 = np.ones((5, 5), np.uint8)
        for c in ("left", "right"):
            l1 = self.labs.get(c)
            if l1 is None:
                return None
            pc, Rc, net = self.cal[c]
            Kc = K(c)
            if c not in gl:
                try:
                    gl[c] = net(get_image(obs, c, goal=True))
                except Exception:  # noqa: BLE001
                    return None
            lg = gl[c]
            rob = ((l1 == 2) | (lg == 2)).astype(np.uint8)
            if q is not None:
                rob |= robot.silhouette(q, Kc, pc, Rc, l1.shape)
            for gq in (goal_q if isinstance(goal_q, (list, tuple)) else [goal_q]):
                rob |= robot.silhouette(gq, Kc, pc, Rc, l1.shape)
            valid = cv2.dilate(rob, np.ones((15, 15), np.uint8)) == 0
            pn, pg = (l1 >= CLASS_OFFSET).astype(np.uint8), (lg >= CLASS_OFFSET).astype(np.uint8)
            fxm = cv2.dilate(render_fixture(fixture, Kc, pc, Rc, 1.0).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
            for kind, a, b in (("extra", pn, pg), ("missing", pg, pn)):
                diff = (a.astype(bool) & ~cv2.dilate(b, k5).astype(bool) & valid).astype(np.uint8)
                diff = cv2.morphologyEx(diff, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
                n, cc, st, cent = cv2.connectedComponentsWithStats(diff, connectivity=8)
                for i in range(1, n):
                    if st[i, cv2.CC_STAT_AREA] < min_px:
                        continue
                    m = cc == i
                    on_fx = float((m & fxm).sum()) / float(m.sum()) > 0.5
                    ys, xs = np.nonzero(m)
                    uvb = np.array([[float(np.median(xs)), float(ys.max())]])  # foot of the blob
                    xyz = backproject_plane(Kc, pc, Rc, uvb, TABLE_Z + 0.005)[0]
                    if (xyz - pc) @ (-Rc[:, 2]) <= 0:
                        continue
                    if not on_fx and not (TABLE_XY[0][0] <= xyz[0] <= TABLE_XY[0][1]
                                          and TABLE_XY[1][0] <= xyz[1] <= TABLE_XY[1][1]):
                        continue
                    out.append(dict(cam=c, kind=kind, px=int(st[i, cv2.CC_STAT_AREA]), uv=cent[i].tolist(),
                                    xy=np.round(xyz[:2], 3), on_fixture=on_fx))
            if os.environ.get("RCP_MV2_DBG"):
                import time as _t
                vis = np.concatenate([pn * 200 + (~valid) * 50, pg * 200 + (~valid) * 50], 0).astype(np.uint8)
                cv2.imwrite(f"{os.environ['RCP_MV2_DBG']}/goal_{c}_{int(_t.time() * 1000)}.png",
                            np.concatenate([cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR), _get_image(obs, c)[..., ::-1],
                                            get_image(obs, c, goal=True)[..., ::-1]], 0))
        return out

    # ------------------------------------------------------------ MV2: side-view change detection
    def calibrated(self) -> bool:
        return all(self.cal.get(c) is not None for c in ("left", "right"))

    def snapshot(self, robot=None) -> None:
        """Keep the current side labels as the reference scene (taken right after a wrist survey); ref_unk marks
        where the arm hid the table in it."""
        self.ref = {c: l.copy() for c, l in self.labs.items() if self.cal.get(c) is not None}
        q = getattr(self, "labs_q", None)
        self.ref_unk = {}
        for c, l in self.ref.items():
            u = (l == 2).astype(np.uint8)
            if robot is not None and q is not None:
                pc, Rc, _n = self.cal[c]
                u |= robot.silhouette(q, K(c), pc, Rc, l.shape)
            self.ref_unk[c] = u

    def changes(self, obs, fixture, ignore: list, robot=None, r: float = 0.05, min_px: int = None) -> list | None:
        """Part pixels that appeared or vanished in either side view since the reference, outside the robot, the
        fixture (seats and tray: placements land there) and discs of radius r around the `ignore` table points
        (where a part was moved from or to on purpose). Returns change blobs [(camera, px, table xy)] or None when
        the side views cannot judge (not calibrated, no reference)."""
        import cv2
        from .perception import CLASS_OFFSET, render_fixture
        from .robot import TABLE_Z, backproject_plane, project
        if not self.ref or not self.calibrated():
            return None
        min_px = min_px or int(os.environ.get("RCP_MV2_MINPX", "40"))
        self.labs = {}
        self._sil_now = {}
        self.views(obs, fixture, _get_image)
        out = []
        for c, l0 in self.ref.items():
            l1 = self.labs.get(c)
            if l1 is None:
                return None
            pc, Rc, _net = self.cal[c]
            Kc = K(c)
            p0, p1 = l0 >= CLASS_OFFSET, l1 >= CLASS_OFFSET
            k15 = np.ones((15, 15), np.uint8)
            now = (l1 == 2).astype(np.uint8)
            if robot is not None and getattr(self, "labs_q", None) is not None:
                now |= robot.silhouette(self.labs_q, Kc, pc, Rc, l0.shape)
            self._sil_now[c] = now
            mask = cv2.dilate(now | self.ref_unk.get(c, np.zeros_like(now)), k15)
            mask |= cv2.dilate(render_fixture(fixture, Kc, pc, Rc, 1.0).astype(np.uint8), np.ones((11, 11), np.uint8))
            ang = np.linspace(0, 2 * math.pi, 16, endpoint=False)
            for xy in ignore:
                pts = np.array([[xy[0] + r * math.cos(a), xy[1] + r * math.sin(a), TABLE_Z + z]
                                for a in ang for z in (0.0, 0.06)])
                uv = project(Kc, pc, Rc, pts)
                if not np.all(np.isfinite(uv)):
                    continue
                cv2.fillConvexPoly(mask, cv2.convexHull(uv.astype(np.float32)).astype(np.int32), 1)
            diff = ((p0 ^ p1) & (mask == 0)).astype(np.uint8)
            diff = cv2.morphologyEx(diff, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            if os.environ.get("RCP_MV2_DBG"):
                import time as _t
                vis = np.concatenate([(p0 * 120 + (l0 == 2) * 60), (p1 * 120 + (l1 == 2) * 60),
                                      diff * 255 + mask * 40], 0).astype(np.uint8)
                img = _get_image(obs, c)
                cv2.imwrite(f"{os.environ['RCP_MV2_DBG']}/{c}_{int(_t.time() * 1000)}.png",
                            np.concatenate([cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR), img[..., ::-1]], 0))
            n, cc, st, cent = cv2.connectedComponentsWithStats(diff, connectivity=8)
            for i in range(1, n):
                if st[i, cv2.CC_STAT_AREA] >= min_px:
                    xyz = backproject_plane(Kc, pc, Rc, np.array([cent[i]]), TABLE_Z + 0.01)[0]
                    xy = xyz[:2]
                    if (xyz - pc) @ (-Rc[:, 2]) <= 0 or not (TABLE_XY[0][0] <= xy[0] <= TABLE_XY[0][1]
                                                            and TABLE_XY[1][0] <= xy[1] <= TABLE_XY[1][1]):
                        continue  # beyond the table (the room behind it): not where parts are
                    out.append((c, int(st[i, cv2.CC_STAT_AREA]), np.round(xy, 3).tolist()))
        return out

    def part_height(self, xy, fixture, robot=None, q=None) -> dict:
        """MV2: height (m above the table) of the part standing at table point xy, per calibrated side view, from
        the current side labels: the part blob whose foot is at xy, its top pixels intersected with the vertical
        plane through xy that faces the camera. Also the blob's horizontal width in that plane. A view whose blob
        touches the image edge, the fixture or the arm gives no reading."""
        import cv2
        from .perception import CLASS_OFFSET, render_fixture
        from .robot import TABLE_Z, project
        out = {}
        for c, lab in self.labs.items():
            if self.cal.get(c) is None:
                continue
            pc, Rc, _n = self.cal[c]
            Kc = K(c)
            foot = np.array([xy[0], xy[1], TABLE_Z + 0.012])
            uv0 = project(Kc, pc, Rc, foot[None])[0]
            if not in_image(uv0, 10)[0]:
                continue
            anyp = (lab >= CLASS_OFFSET).astype(np.uint8)
            n, cc = cv2.connectedComponents(anyp, connectivity=8)
            u0, v0 = int(round(uv0[0])), int(round(uv0[1]))
            r0, c0 = max(0, v0 - 10), max(0, u0 - 10)
            win = cc[r0:v0 + 11, c0:u0 + 11]
            ids = [i for i in np.unique(win) if i > 0]
            if not ids:
                continue
            ys_, xs_ = np.mgrid[r0:r0 + win.shape[0], c0:c0 + win.shape[1]]
            best = min(ids, key=lambda i: np.min(np.hypot(xs_[win == i] - uv0[0], ys_[win == i] - uv0[1])))
            m = cc == best
            ys, xs = np.nonzero(m)
            if xs.min() <= 1 or ys.min() <= 1 or xs.max() >= IMG_W - 2 or ys.max() >= IMG_H - 2:
                continue
            fxm = cv2.dilate(render_fixture(fixture, Kc, pc, Rc, 1.0).astype(np.uint8), np.ones((5, 5), np.uint8))
            if (m & fxm.astype(bool)).sum() > 0.05 * m.sum():
                continue
            if robot is not None and q is not None and (m & robot.silhouette(q, Kc, pc, Rc, lab.shape).astype(bool)).any():
                continue
            # vertical plane through xy, normal = horizontal direction from the camera to xy
            nrm = np.array([xy[0] - pc[0], xy[1] - pc[1], 0.0])
            nrm /= np.linalg.norm(nrm) + 1e-12
            P0 = np.array([xy[0], xy[1], TABLE_Z])
            x = (xs - Kc[0, 2]) / Kc[0, 0]
            y = -(ys - Kc[1, 2]) / Kc[1, 1]
            d = np.stack([x, y, -np.ones_like(x)], 1) @ Rc.T
            t = ((P0 - pc) @ nrm) / (d @ nrm)
            pts = pc + t[:, None] * d
            side = np.cross(np.array([0, 0, 1.0]), nrm)
            w = float(np.percentile(pts @ side, 98) - np.percentile(pts @ side, 2))
            # depth-aware height: the lowest rays meet the table at the part's near edge (s_near < 0 along the
            # view); a part centred on xy reaches as far behind, and its top is where the highest rays cross that
            # far edge (a steep camera otherwise reads the far top edge as height)
            down = d[:, 2] < -1e-6
            if down.sum() < 5:
                continue
            tt = (TABLE_Z - pc[2]) / d[down, 2]
            s_tab = ((pc + tt[:, None] * d[down]) - P0) @ nrm
            s_near = float(np.percentile(s_tab, 3))
            s_far = max(0.0, -s_near)
            t2 = ((P0 - pc) @ nrm + s_far) / (d @ nrm)
            z2 = pc[2] + t2 * d[:, 2]
            h = float(np.percentile(z2, 98) - TABLE_Z)
            h0 = float(np.percentile(pts[:, 2], 98) - TABLE_Z)
            out[c] = dict(h=round(h, 4), h0=round(h0, 4), w=round(w, 4), depth=round(2 * s_far, 4), px=int(m.sum()))
        return out

    def accept(self) -> None:
        """The current side labels become the reference, except where the robot hides the table now."""
        if not self.ref:
            return
        for c, l1 in self.labs.items():
            if c in self.ref and c in self._sil_now:
                hid = self._sil_now[c].astype(bool)
                self.ref[c] = np.where(hid, self.ref[c], l1)
                self.ref_unk[c] = (hid & self.ref_unk[c].astype(bool)).astype(np.uint8)

    def unexplained(self, obs, fixture, known_xy, min_dist: float = 0.07) -> list[dict]:
        """Side detections of parts far from every part the wrist camera found and off the fixture."""
        from .perception import min_fixture_dist
        self.labs = {}
        vw = self.views(obs, fixture, _get_image)
        if not vw:
            return []
        dets = fuse(vw)
        self.last_dets = dets
        if os.environ.get("RCP_SIDEDBG"):
            self.log("[side] dets " + str([(np.round(d["xy"], 3).tolist(), d["seen_by"], d["px"], d["touches_robot"])
                                           for d in dets]))
        out = []
        for d in dets:
            if d["touches_robot"]:
                continue
            blind = d["xy"][0] < 0.50 or d["xy"][1] > 0.15  # where the wrist surveys see poorly (near strip, +y)
            if not blind or d["xy"][1] < -0.45:
                continue  # elsewhere the wrist surveys are reliable; side probes there only cost steps (and the
                # far -y edge is next to the safety box plane)
            if len(d["seen_by"]) == 1 and d["px"][0] < 100:
                continue  # one view only and small: too weak to act on
            if d["xyz"] is not None and d["xyz"][2] > TABLE_Z + 0.035:
                continue  # triangulated above the table: on the fixture or in the tray
            if min_fixture_dist(fixture, np.asarray(d["xy"])[None]) < 0.01:
                continue
            if known_xy and min(np.linalg.norm(np.asarray(k) - d["xy"]) for k in known_xy) < min_dist:
                continue
            out.append(d)
        return out


def _get_image(obs, cam):
    from .perception import get_image
    return get_image(obs, cam)
