"""Reject segmenter blobs that cannot be a kit part (real cell: table reflections, hazard tape, robot base, floor).

Generic geometry only, no colours: a blob is kept when, back-projected onto the table plane,
  * its pixels lie on the reachable table (base frame x/y window, outside the robot base footprint, within reach);
  * its metric footprint fits some kit part: length, width, area and fill within loose bounds of the largest and
    smallest parts (a blob may also be a part seen at an angle, standing, or two touching parts);
  * it is big enough in metres (tiny specks are noise).
`RCP_PLAUSIBLE=0` turns the filter off.
"""
from __future__ import annotations

import math
import os

import cv2
import numpy as np

from . import geometry as G

TABLE_Z = -0.187
X_WIN = (0.30, 1.02)
Y_WIN = (-0.62, 0.32)
BASE_R = 0.28      # robot base / shoulder footprint radius (m)
REACH = 1.10

# kit envelope (lying parts, m): longest = M30 bolt (L + head), widest = M33 washer / M36 nut corners
_LMAX = max(k.get("L", 0) + k.get("hh", 0) for k in G.KIT.values() if k["shape"] == "bolt")
_WMAX = max([k.get("od", 0) for k in G.KIT.values()] + [k.get("af", 0) * 1.155 for k in G.KIT.values()
                                                       if k["shape"] == "nut"])
LEN_MAX = 2.0 * _LMAX + 0.02      # two touching bolts end to end, plus blur
WID_MAX = 2.0 * _WMAX + 0.01      # two touching parts side by side
AREA_MAX = 2.2 * _LMAX * _WMAX    # about two of the largest parts
AREA_MIN = 3.5e-4                 # ~19 x 19 mm: below a standing M16 head (~500 mm2), the smallest top view
LEN_MIN = 0.015
SOLID_MIN = float(os.environ.get("RCP_SOLID_MIN", "0.55"))  # pixels / convex hull: parts are compact, glare is ragged
WID_MIN = 0.008                   # thinner than any shank (16 mm): a line / edge glint


def _fixture_frac(fixture, pts) -> float:
    """Share of the blob's table points inside the fixture footprint (+1 cm)."""
    if fixture is None:
        return 0.0
    from .perception import MM, SPEC
    hx, hy = 0.5 * SPEC["footprint"][0] * MM + 0.01, 0.5 * SPEC["footprint"][1] * MM + 0.01
    sub = pts[:: max(1, len(pts) // 200)]
    loc = np.array([G.to_local(fixture, p_) for p_ in sub])
    return float(np.mean((np.abs(loc[:, 0]) <= hx) & (np.abs(loc[:, 1]) <= hy)))


def robot_near(lab: np.ndarray) -> np.ndarray:
    """Pixels next to what the segmenter calls robot / gripper (class 2), dilated a few pixels."""
    return cv2.dilate((lab == 2).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0


def check(inst: dict, K, cam_pos, cam_R, fixture=None, near_robot=None) -> tuple[bool, str]:
    """(keep, reason) for one part instance (dict with 'mask'). On the fixture (glare on the cyan block or the
    tray floor) the bounds are those of ONE part: parts there are seated or in the tray, never merged pairs."""
    if os.environ.get("RCP_PLAUSIBLE", "1") != "1":
        return True, "off"
    from .perception import mask_points
    m = inst["mask"]
    if os.environ.get("RCP_PL_BORDER", "0") == "1" and (m[:2].any() or m[:, :2].any() or m[:, -2:].any()):
        return False, "touches the image border (partial view; the close look measures it)"
    if near_robot is not None:
        edge = m & ~(cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
        share = float(near_robot[edge].mean()) if edge.any() else 0.0
        if share > 0.25:
            return False, f"against the gripper/robot ({share:.2f} of its outline)"
    if m[-2:].any():
        # touches the bottom image edge: in every survey view that is the robot base / gripper side, not table
        return False, "touches the bottom edge (robot side)"
    pts = mask_points(inst["mask"], K, cam_pos, cam_R, TABLE_Z + 0.01)
    if len(pts) < 5 or not np.isfinite(pts).all():
        return False, "no table projection"
    x, y = pts[:, 0], pts[:, 1]
    r = np.hypot(x, y)
    on = (x >= X_WIN[0]) & (x <= X_WIN[1]) & (y >= Y_WIN[0]) & (y <= Y_WIN[1]) & (r >= BASE_R) & (r <= REACH)
    if on.mean() < 0.7:
        return False, f"off the table ({on.mean():.2f} on)"
    # metric footprint (pixels -> m on the table plane; a standing part's top face projects a bit larger: fine)
    hull = cv2.convexHull(pts.astype(np.float32))
    area_hull = float(cv2.contourArea(hull))
    c = pts.mean(0)
    p = pts - c
    ev, evec = np.linalg.eigh(p.T @ p / len(p))
    s = p @ evec[:, 1]
    t = p @ evec[:, 0]
    length = float(np.ptp(s))
    width = float(np.ptp(t))
    # area from pixel count x local footprint of one pixel (hull area / pixels in hull is biased for thin shapes)
    area = area_hull * min(1.0, inst["mask"].sum() / max(1.0, _hull_px(inst["mask"])))
    if _fixture_frac(fixture, pts) > 0.3 and (length > 1.3 * _LMAX or area > 1.3 * _LMAX * _WMAX):
        return False, f"too big for one part on the fixture L{length * 1000:.0f} A{area * 1e6:.0f}"
    if os.environ.get("RCP_PL_SINGLE", "1") == "1" and (width > 1.6 * _WMAX or area > 1.5 * _LMAX * _WMAX):
        return False, f"too big for one part W{width * 1000:.0f} A{area * 1e6:.0f}"
    if length > LEN_MAX:
        return False, f"too long {length * 1000:.0f} mm"
    if width > WID_MAX:
        return False, f"too wide {width * 1000:.0f} mm"
    if area > AREA_MAX:
        return False, f"too big {area * 1e6:.0f} mm2"
    if area < AREA_MIN or length < LEN_MIN or width < WID_MIN:
        return False, f"too small {area * 1e6:.0f} mm2"
    solidity = float(m.sum()) / _hull_px(m)
    if solidity < SOLID_MIN and inst.get("px", 0) >= 40:
        return False, f"ragged (solidity {solidity:.2f})"
    fill = area / max(1e-9, length * max(width, 1e-3))
    if length > 1.3 * _LMAX and fill < 0.25:
        return False, f"long and sparse ({fill:.2f})"
    return True, f"ok L{length * 1000:.0f} W{width * 1000:.0f} A{area * 1e6:.0f} S{solidity:.2f}"


def _hull_px(mask: np.ndarray) -> float:
    ys, xs = np.nonzero(mask)
    if len(xs) < 3:
        return float(len(xs))
    hull = cv2.convexHull(np.stack([xs, ys], 1).astype(np.int32))
    return max(1.0, float(cv2.contourArea(hull)) + 0.5 * cv2.arcLength(hull, True) + 1)


def filter_instances(insts: list, K, cam_pos, cam_R, fixture=None, log=None, lab=None) -> list:
    out = []
    nr = robot_near(lab) if lab is not None else None
    for inst in insts:
        ok, why = check(inst, K, cam_pos, cam_R, fixture, nr)
        if ok:
            out.append(inst)
        elif log is not None and inst.get("px", 0) >= 60:
            log(f"[perc] drop blob {inst['cls']} px {inst['px']}: {why}")
    return out


__all__ = ["check", "filter_instances", "math"]
