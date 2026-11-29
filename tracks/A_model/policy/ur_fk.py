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


def flange(q: np.ndarray) -> np.ndarray:
    """Flange (tool0) position in the arm's base frame, metres."""
    p, r = np.zeros(3), np.eye(3)
    for (pos, frame), angle in zip(FRAMES, q, strict=False):
        p = p + r @ pos
        c, s = np.cos(angle), np.sin(angle)
        r = r @ frame @ np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return p
