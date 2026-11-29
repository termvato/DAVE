"""Flange position of the UR12e from joint angles, without a simulator (the judged container has no engine model).

The chain is read off the engine's MuJoCo model (body offsets and frame rotations from base_link to wrist_3_link,
every joint about its body's z axis); tool0 sits at the wrist_3_link origin, so the sixth joint does not move it.
tracks/beta/test_vary.py checks it against the engine.
"""
from __future__ import annotations

import numpy as np

# (offset in the parent frame, frame rotation as quaternion w x y z) for the six joint bodies
CHAIN = (((0.0, 0.0, 0.1807), (1.0, 0.0, 0.0, 0.0)),
         ((0.0, 0.0, 0.0), (0.707106781, 0.707106781, 0.0, 0.0)),
         ((-0.6127, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)),
         ((-0.57155, 0.0, 0.17415), (1.0, 0.0, 0.0, 0.0)),
         ((0.0, -0.11985, 0.0), (0.707106781, 0.707106781, 0.0, 0.0)),
         ((0.0, 0.11655, 0.0), (0.707106781, -0.707106781, 0.0, 0.0)))


def _rot(quat: tuple[float, float, float, float]) -> np.ndarray:
    w, x, y, z = quat
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


FRAMES = tuple((np.array(pos), _rot(quat)) for pos, quat in CHAIN)


# The engine's safety box (rc_engine/arm_limits.py SAFETY_PLANES): base-frame axis, bound in metres, +1 for a lower
# bound / -1 for an upper bound. A joint origin outside it ends the episode as a protective stop.
PLANES = ((2, -0.20, 1), (1, 0.45, -1), (1, -0.60, 1), (0, -0.50, 1), (0, 0.95, -1))


# The box also limits two joints (arm_limits.JOINT_RANGES): joint 1 within a quarter turn of its home angle,
# joint 3 between -160 and -30 degrees. index -> (low, high) in radians.
JOINT_RANGES = {0: (-2.932028 - np.radians(90.0), -2.932028 + np.radians(90.0)),
                2: (float(np.radians(-160.0)), float(np.radians(-30.0)))}


def origins(q: np.ndarray) -> np.ndarray:
    """The six joint origins in the arm's base frame, metres (rows); the last one is also the flange."""
    p, r, out = np.zeros(3), np.diag([-1.0, -1.0, 1.0]), []  # base_link_inertia: half a turn about the vertical
    for (pos, frame), angle in zip(FRAMES, q, strict=False):
        p = p + r @ pos
        out.append(p)
        c, s = np.cos(angle), np.sin(angle)
        r = r @ frame @ np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return np.array(out)


def flange(q: np.ndarray) -> np.ndarray:
    """Flange (tool0) position in the arm's base frame, metres."""
    return origins(q)[-1]


def box_margin(q: np.ndarray) -> float:
    """Smallest distance (m) of the joint origins inside the safety box; negative when one is outside."""
    pts = origins(q)
    return min(float((sign * (pts[:, axis] - bound)).min()) for axis, bound, sign in PLANES)
