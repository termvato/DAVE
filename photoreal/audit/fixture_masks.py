"""Real cyan-fixture masks (filled) for chosen frames, cached: used by the fixture-pose fits."""
from __future__ import annotations

import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import cv2  # noqa: E402

from common import *  # noqa: E402,F403


def fixture_mask(img: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV_FULL).astype(float)
    h, s, v = hsv[..., 0] * 360 / 255, hsv[..., 1] / 255, hsv[..., 2] / 255
    m = ((h > 170) & (h < 215) & (s > 0.25) & (v > 0.30)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3)))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7)))
    # fill holes (bores, pockets, pale tray floor) inside the outer contour of large blobs
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(m)
    for c in cnts:
        if cv2.contourArea(c) > 400:
            cv2.drawContours(out, [c], -1, 1, -1)
    return out
