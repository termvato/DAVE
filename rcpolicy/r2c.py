"""R2C: render-and-compare part pose fitting on a calibrated wrist view.

The part meshes are the scorer's own (rc_engine fastener kit). For a hypothesised pose the part's silhouette is
drawn at full image resolution from the exact FK camera pose (convex pieces of the mesh, anti-aliased, a nut's or
washer's see-through hole cut out), and compared with the segmenter's mask of that part (soft IoU; robot, fixture
and other parts' pixels are "don't care", they may occlude). A pattern search over the pose parameters of each
resting mode starts from the heuristic estimate.

Modes and parameters (base frame, table z = TABLE_Z):
  bolt lying     x, y, yaw (head direction); rests on a head flat and the shank tip
  bolt standing  x, y, yaw (on its head, tip up)
  bolt leaning   x, y, azimuth (toward the face), tilt (from vertical); a head flat edge on the table
  nut flat       x, y, yaw (mod 60 deg), size class
  nut on edge    x, y, axis azimuth
  washer         x, y
"""
from __future__ import annotations

import functools
import math
from pathlib import Path

import cv2
import numpy as np

from . import geometry as G
from .robot import TABLE_Z, project

UP = np.array([0.0, 0.0, 1.0])


# ---------------------------------------------------------------- mesh models

def _mesh_path(pid: str) -> Path | None:
    try:
        from rc_engine.tasks import tabletop as T
        p = T.KIT[pid]
        return Path(p.mesh_path or T._FASTENERS / f"{pid}.obj")
    except Exception:  # noqa: BLE001
        return None


def _hull3(pts: np.ndarray) -> np.ndarray:
    """Points whose projections can be on a 2-D hull: the 3-D convex hull vertices (cheap superset via cv2 on
    three orthogonal projections plus extremes along many directions)."""
    keep = set()
    dirs = np.random.default_rng(0).normal(size=(400, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    proj = pts @ dirs.T
    keep.update(np.argmax(proj, 0).tolist())
    keep.update(np.argmin(proj, 0).tolist())
    return pts[sorted(keep)]


@functools.lru_cache(maxsize=None)
def model(pid: str) -> dict | None:
    """Convex pieces (body-frame point sets) and see-through hole rings of one kit part."""
    path = _mesh_path(pid)
    if path is None or not path.is_file():
        return None
    v = np.array([list(map(float, l.split()[1:4])) for l in path.read_text().splitlines() if l.startswith("v ")])
    k = G.KIT[pid]
    out = {"pieces": [], "holes": []}
    if k["shape"] == "bolt":
        under = 0.5 * (k["L"] + k["hh"]) - k["hh"]  # body x of the bearing face (head toward +x)
        head = v[v[:, 0] >= under - 1e-4]
        shank = v[v[:, 0] <= under + 1e-4]
        r = np.hypot(shank[:, 1], shank[:, 2])
        shank = shank[r <= 0.5 * k["d"] + 1e-4]
        out["pieces"] = [_hull3(head), _hull3(shank)]
    else:
        out["pieces"] = [_hull3(v)]
        r = np.hypot(v[:, 0], v[:, 1])
        outer = (k["af"] / 2) if k["shape"] == "nut" else k["od"] / 2
        inner = r[r < 0.8 * outer]
        r_in = float(np.percentile(inner, 5)) if len(inner) else 0.5 * k["hole"]
        zt, zb = float(v[:, 2].max()), float(v[:, 2].min())
        a = np.linspace(0, 2 * math.pi, 48, endpoint=False)
        ring = np.stack([r_in * np.cos(a), r_in * np.sin(a)], 1)
        out["holes"] = [(np.c_[ring, np.full(len(a), zt)], np.c_[ring, np.full(len(a), zb)])]
        out["r_in"] = r_in
    return out


# ---------------------------------------------------------------- poses per mode

def _frame(x, z) -> np.ndarray:
    x = x / np.linalg.norm(x)
    z = z - x * (z @ x)
    z /= np.linalg.norm(z)
    return np.stack([x, np.cross(z, x), z], 1)


def pose_of(pid: str, mode: str, p) -> tuple[np.ndarray, np.ndarray]:
    k = G.KIT[pid]
    if k["shape"] == "bolt":
        tot = k["L"] + k["hh"]
        if mode == "lying":
            x_, y_, yaw = p
            s = 0.5 * (k["af"] - k["d"]) / k["L"]
            c = math.sqrt(1 - s * s)
            ax = np.array([c * math.cos(yaw), c * math.sin(yaw), s])  # toward the head, rising
            side = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
            R = _frame(ax, np.cross(ax, side))
            # tip rim on the table (axis at d/2 there) at body x = -tot/2
            zc = TABLE_Z + 0.5 * k["d"] * c + 0.5 * tot * s
            return np.array([x_, y_, zc]), R
        if mode == "standing":
            x_, y_, yaw = p
            R = _frame(-UP, np.array([math.cos(yaw), math.sin(yaw), 0.0]))
            return np.array([x_, y_, TABLE_Z + 0.5 * tot]), R
        if mode == "leaning":
            x_, y_, az, th = p
            n = np.array([math.cos(az), math.sin(az), 0.0])  # horizontal, head -> tip
            c, s = math.cos(th), math.sin(th)
            xb = -c * UP - s * n
            zb = (n + s * xb) / c
            R = _frame(xb, zb)
            return np.array([x_, y_, TABLE_Z + 0.5 * tot * c + 0.5 * k["af"] * s]), R
    if k["shape"] == "nut":
        if mode == "on_edge":
            x_, y_, az = p
            zb = np.array([math.cos(az), math.sin(az), 0.0])
            R = _frame(UP, zb)  # a flat (normal along body x) on the table
            return np.array([x_, y_, TABLE_Z + 0.5 * k["af"]]), R
        x_, y_, yaw = p
        c, s = math.cos(yaw), math.sin(yaw)
        return np.array([x_, y_, TABLE_Z + 0.5 * k["th"]]), np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    x_, y_ = p[:2]
    return np.array([x_, y_, TABLE_Z + 0.5 * k["th"]]), np.eye(3)


def params_of(pid: str, mode: str, pos, R) -> list:
    """Inverse of pose_of (approximate) for a heuristic or truth state."""
    k = G.KIT[pid]
    if k["shape"] == "bolt":
        ax = R[:, 0]
        if mode in ("lying", "standing"):
            if mode == "standing":
                return [pos[0], pos[1], math.atan2(R[1, 2], R[0, 2])]
            return [pos[0], pos[1], math.atan2(ax[1], ax[0])]
        # leaning: body x points down-away from the face
        n = -ax[:2] / max(np.linalg.norm(ax[:2]), 1e-9)
        th = math.acos(min(1.0, abs(ax[2])))
        return [pos[0], pos[1], math.atan2(n[1], n[0]), th]
    if k["shape"] == "nut":
        if mode == "on_edge":
            return [pos[0], pos[1], math.atan2(R[1, 2], R[0, 2])]
        return [pos[0], pos[1], math.atan2(R[1, 0], R[0, 0])]
    return [pos[0], pos[1]]


# ---------------------------------------------------------------- rendering

def render(pid: str, pos, R, K, cp, cR, roi, holes: bool = False) -> np.ndarray:
    """Anti-aliased silhouette (float32, 0..1) inside roi = (x0, y0, w, h) of the full image."""
    m = model(pid)
    x0, y0, w, h = roi
    # MuJoCo pixel i spans [i, i+1) of the projected coordinate; cv2 fills pixel i around integer i
    off = np.array([x0, y0], float) + 0.5
    img = np.zeros((h, w), np.uint8)
    for piece in m["pieces"]:
        uv = project(K, cp, cR, piece @ R.T + pos) - off
        hull = cv2.convexHull(uv.astype(np.float32))
        cv2.fillConvexPoly(img, np.round(hull * 16).astype(np.int32), 255, lineType=cv2.LINE_AA, shift=4)
    out = img.astype(np.float32) / 255.0
    for top, bot in (m["holes"] if holes else ()):
        a = np.zeros((h, w), np.uint8)
        b = np.zeros((h, w), np.uint8)
        for ring, dst in ((top, a), (bot, b)):
            uv = project(K, cp, cR, ring @ R.T + pos) - off
            cv2.fillConvexPoly(dst, np.round(uv * 16).astype(np.int32), 255, lineType=cv2.LINE_AA, shift=4)
        # see-through only along the bore: both mouths overlap; only when the bore faces the camera
        hole = np.minimum(a, b).astype(np.float32) / 255.0
        out = out * (1.0 - hole)
    return out


def _roi(mask: np.ndarray, pad: int = 40):
    ys, xs = np.nonzero(mask)
    H, W = mask.shape
    x0, x1 = max(0, xs.min() - pad), min(W, xs.max() + pad + 1)
    y0, y1 = max(0, ys.min() - pad), min(H, ys.max() + pad + 1)
    return (int(x0), int(y0), int(x1 - x0), int(y1 - y0))


class Fit:
    """Soft-IoU objective for one instance mask."""

    def __init__(self, mask, lab, K, cp, cR, dontcare=None):
        self.roi = _roi(mask)
        x0, y0, w, h = self.roi
        m = mask[y0:y0 + h, x0:x0 + w].astype(np.uint8)
        # the segmenter labels a nut's or washer's dark bore as part: compare outer silhouettes (holes filled)
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(m, cs, -1, 1, thickness=cv2.FILLED)
        self.m = m.astype(np.float32)
        if dontcare is None and lab is not None:
            lab_c = lab[y0:y0 + h, x0:x0 + w]
            # robot and fixture pixels may hide the part; other parts' pixels too
            dontcare = ((lab_c == 1) | (lab_c == 2) | ((lab_c >= 3) & (self.m == 0)))
        self.v = (~dontcare).astype(np.float32) if dontcare is not None else np.ones_like(self.m)
        self.K, self.cp, self.cR = K, cp, cR
        self.n = 0

    def score(self, pid, mode, p) -> float:
        self.n += 1
        pos, R = pose_of(pid, mode, p)
        r = render(pid, pos, R, self.K, self.cp, self.cR, self.roi)
        r_ = r * self.v
        m_ = self.m * self.v
        inter = np.minimum(r_, m_).sum()
        union = np.maximum(r_, m_).sum()
        # a hidden (don't-care) region may not explain away the whole part: penalise silhouette mass there
        return float(inter / max(union, 1e-6)) - 0.2 * float((r * (1 - self.v)).sum() / max(r.sum(), 1e-6))


def descend(f, p, steps, min_steps, iters=60):
    p = list(map(float, p))
    best = f(p)
    steps = list(steps)
    for _ in range(iters):
        improved = False
        for i in range(len(p)):
            if steps[i] < min_steps[i]:
                continue
            for sgn in (1, -1):
                q = list(p)
                q[i] += sgn * steps[i]
                s = f(q)
                if s > best:
                    best, p, improved = s, q, True
                    break
        if not improved:
            steps = [st * 0.5 for st in steps]
            if all(st < ms for st, ms in zip(steps, min_steps)):
                break
    return p, best


MM, DEG = 0.001, math.radians(1.0)
STEPS = {  # (initial steps, final steps) per parameter
    "lying": ([2 * MM, 2 * MM, 4 * DEG], [0.05 * MM, 0.05 * MM, 0.1 * DEG]),
    "standing": ([2 * MM, 2 * MM, 8 * DEG], [0.05 * MM, 0.05 * MM, 0.5 * DEG]),
    "leaning": ([2 * MM, 2 * MM, 4 * DEG, 2 * DEG], [0.05 * MM, 0.05 * MM, 0.1 * DEG, 0.05 * DEG]),
    # a flat nut's yaw stays the heuristic's (hex_yaw, min-width directions: 0.75 deg median vs 1.26 for the
    # silhouette fit on bolt_and_nut 0-7); RCP_R2C_NUTYAW=1 fits it too
    "flat": ([2 * MM, 2 * MM, 4 * DEG if __import__("os").environ.get("RCP_R2C_NUTYAW") == "1" else 0.0],
             [0.05 * MM, 0.05 * MM, 0.1 * DEG]),
    "on_edge": ([2 * MM, 2 * MM, 4 * DEG], [0.05 * MM, 0.05 * MM, 0.1 * DEG]),
    "washer": ([2 * MM, 2 * MM], [0.05 * MM, 0.05 * MM]),
}


def face_of(fixture):
    """Lean face of the fixture block: (a point on it, inward horizontal normal), base frame xy."""
    try:
        from rc_engine.tasks.fixture import FIXTURE_SPEC, FixturePose, lean_face
    except Exception:  # noqa: BLE001
        return None
    point, inward, _span = lean_face(FIXTURE_SPEC, FixturePose(float(fixture[0]), float(fixture[1]),
                                                                float(fixture[2])), 0.0)
    return np.asarray(point, float), np.asarray(inward, float)


def face_gap(pid, pos, R, face) -> float:
    """Distance (m) from a leaning bolt's tip rim to the lean face (0 when it rests on it, as the engine's do)."""
    k = G.KIT[pid]
    n = np.append(face[1], 0.0)
    x = R[:, 0]
    tip = pos - x * 0.5 * (k["L"] + k["hh"])
    perp = n - x * (x @ n)
    perp /= max(np.linalg.norm(perp), 1e-9)
    return float((np.append(face[0], 0.0) - (tip + perp * 0.5 * k["d"])) @ n)


LEAN_GAP = 0.0005
FACE_W = float(__import__("os").environ.get("RCP_R2C_FACEW", "0.02"))  # score per mm^2 of tip-face gap


def fit_part(mask, lab, K, cp, cR, pid: str, mode: str, init_pos, init_R, starts: list | None = None,
             face=None):
    """Best pose for one part in one resting mode. Returns (pos, R, params, score, evals).
    Leaning with a known lean face: the azimuth is the face normal and the tip rests on the face (soft)."""
    if model(pid) is None:
        return None
    F = Fit(mask, lab, K, cp, cR)
    p0 = params_of(pid, mode, init_pos, init_R)
    if mode == "leaning" and face is not None:
        az = math.atan2(face[1][1], face[1][0])
        base = F.score

        def sc(pid_, mode_, q):
            q4 = [q[0], q[1], az, q[2]]
            pos_, R_ = pose_of(pid_, mode_, q4)
            return base(pid_, mode_, q4) - FACE_W * (1000 * face_gap(pid_, pos_, R_, face)) ** 2
        cands = [[c[0], c[1], c[3]] for c in [p0] + (starts or [])]
        best = max(((c, sc(pid, mode, c)) for c in cands), key=lambda t: t[1])
        lo, hi = STEPS[mode]
        p, s = descend(lambda q: sc(pid, mode, q), best[0], [lo[0], lo[1], lo[3]], [hi[0], hi[1], hi[3]])
        p = [p[0], p[1], az, p[2]]
        pos, R = pose_of(pid, mode, p)
        # put down like the engine's lean_pose: 0.5 mm off the table and the face, so the twin's bolt settles onto
        # both instead of being pushed out of a contact overlap
        pos = pos + np.array([-LEAN_GAP * face[1][0], -LEAN_GAP * face[1][1], LEAN_GAP])
        return pos, R, p, s, F.n
    cands = [p0] + (starts or [])
    if mode == "lying":
        cands.append([p0[0], p0[1], p0[2] + math.pi])
    best = None
    for c in cands:
        s0 = F.score(pid, mode, c)
        if best is None or s0 > best[1]:
            best = (c, s0)
    lo, hi = STEPS[mode]
    p, s = descend(lambda q: F.score(pid, mode, q), best[0], lo, hi)
    pos, R = pose_of(pid, mode, p)
    return pos, R, p, s, F.n


def fit_state(st: G.PartState, mask, lab, K, cp, cR, fixture=None) -> tuple[G.PartState, dict]:
    """Refined copy of a heuristic PartState (same part id and mode) plus fit info."""
    k = G.KIT.get(st.part_id)
    if k is None:
        return st, {}
    if k["shape"] == "bolt":
        mode = st.extra.get("pose") or "lying"
    elif k["shape"] == "nut":
        mode = "on_edge" if st.extra.get("on_edge") else "flat"
    else:
        mode = "washer"
    starts = []
    if mode == "leaning":
        p0 = params_of(st.part_id, mode, st.pos, st.rot)
        # the tilt is the unknown: start across the engine's range (tip-over +3..+8 deg, creep beyond)
        for dth in (-4, -2, 2, 4, 6):
            starts.append([p0[0], p0[1], p0[2], p0[3] + math.radians(dth)])
    face = face_of(fixture) if (mode == "leaning" and fixture is not None and FACE_W > 0) else None
    r = fit_part(mask, lab, K, cp, cR, st.part_id, mode, st.pos, st.rot, starts, face=face)
    if r is None:
        return st, {}
    pos, R, p, s, n = r
    out = G.PartState(st.name, st.part_id, pos, R, conf=st.conf, extra=dict(st.extra))
    out.extra["r2c_iou"] = round(s, 4)
    return out, dict(mode=mode, iou=s, evals=n, params=p)


def _mode_of(st: G.PartState) -> str:
    k = G.KIT[st.part_id]
    if k["shape"] == "bolt":
        return st.extra.get("pose") or "lying"
    if k["shape"] == "nut":
        return "on_edge" if st.extra.get("on_edge") else "flat"
    return "washer"


def _seed_state(st: G.PartState, mode: str, fixture) -> G.PartState | None:
    """A starting state of `st`'s part in another bolt resting mode at the same place."""
    pid = st.part_id
    k = G.KIT[pid]
    yaw = math.atan2(st.rot[1, 0], st.rot[0, 0])
    if mode == "leaning":
        face = face_of(fixture) if fixture is not None else None
        if face is None:
            return None
        az = math.atan2(face[1][1], face[1][0])
        try:
            from rc_engine.tasks import tabletop as T
            th = T.tip_over_angle(T.KIT[pid]) + math.radians(5.5)
        except Exception:  # noqa: BLE001
            th = math.radians(32.0)
        # the perceived blob centre is about the bolt's middle: shift the head back from the face
        pos, R = pose_of(pid, mode, [st.pos[0], st.pos[1], az, th])
    else:
        pos, R = pose_of(pid, mode, [st.pos[0], st.pos[1], yaw])
    out = G.PartState(st.name, pid, pos, R, conf=st.conf, extra=dict(st.extra))
    out.extra["pose"] = mode
    return out


def refine_state(st: G.PartState, mask, lab, K, cp, cR, fixture=None, force: str | None = None,
                 near_fixture: bool = False, log=None, alt_modes: bool = True) -> G.PartState:
    """The close look's heuristic state replaced by its render-and-compare fit. For a bolt (no forced pose) the
    other resting modes are fitted too and win only with a clearly better silhouette (+0.03 soft IoU)."""
    if G.KIT.get(st.part_id) is None or model(st.part_id) is None or mask.sum() < 30:
        return st
    hmode = _mode_of(st)
    fits = []
    f0, i0 = fit_state(st, mask, lab, K, cp, cR, fixture)
    if i0:
        fits.append((i0["iou"], hmode, f0))
    if G.KIT[st.part_id]["shape"] == "bolt" and force is None and alt_modes:
        alts = ["lying", "standing"] + (["leaning"] if near_fixture else [])
        for m in alts:
            if m == hmode:
                continue
            s0 = _seed_state(st, m, fixture)
            if s0 is None:
                continue
            f1, i1 = fit_state(s0, mask, lab, K, cp, cR, fixture)
            if i1:
                fits.append((i1["iou"] - 0.03, m, f1))
    if not fits:
        return st
    sc, mode, best = max(fits, key=lambda t: t[0])
    if log is not None:
        log(f"[r2c] {st.name} {st.part_id} heur {hmode} -> {mode} iou {best.extra.get('r2c_iou')} "
            f"{np.round(st.pos, 4).tolist()} -> {np.round(best.pos, 4).tolist()} "
            + " ".join(f"{m}:{s:.3f}" for s, m, _ in fits))
    if best.extra.get("r2c_iou", 0) < 0.80:
        return st
    best.extra["pose"] = mode if G.KIT[st.part_id]["shape"] == "bolt" else best.extra.get("pose")
    if mode != hmode:
        best.extra["r2c_mode_from"] = hmode
    return best
