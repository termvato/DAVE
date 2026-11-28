"""2F-140 calibration measured in the engine (pads parallel): command/opening o -> pad gap and pad depth.

pad depth = distance of the pad centre beyond the palm site along the approach axis. Pads are 65 mm
long along the approach (half 32.5 mm) and 7.5 mm thick.
"""
from __future__ import annotations

import numpy as np

_O = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0])
_GAP = np.array([-0.0003, -0.0001, 0.0109, 0.0267, 0.0423, 0.0576, 0.0727, 0.1014, 0.1274])
_DEPTH = np.array([0.1055, 0.1055, 0.1054, 0.1046, 0.1032, 0.1012, 0.0985, 0.0914, 0.0821])
PAD_HALF = 0.0325


def opening_for_gap(gap: float) -> float:
    return float(np.interp(gap, _GAP[1:], _O[1:]))


def gap_for_opening(o: float) -> float:
    return float(np.interp(o, _O, _GAP))


def depth_for_gap(gap: float) -> float:
    return float(np.interp(gap, _GAP[1:], _DEPTH[1:]))


def pad_bottom(gap: float) -> float:
    """How far beyond the palm site the pads' lowest edge is when they touch an object of width `gap`."""
    return depth_for_gap(gap) + PAD_HALF
