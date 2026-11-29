from __future__ import annotations
import numpy as np
_c = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0])
_b = np.array([-0.0003, -0.0001, 0.0109, 0.0267, 0.0423, 0.0576, 0.0727, 0.1014, 0.1274])
_a = np.array([0.1055, 0.1055, 0.1054, 0.1046, 0.1032, 0.1012, 0.0985, 0.0914, 0.0821])
PAD_HALF = 0.0325

def opening_for_gap(gap: float) -> float:
    return float(np.interp(gap, _b[1:], _c[1:]))

def _d(o: float) -> float:
    return float(np.interp(o, _c, _b))

def real_to_twin(g: float, cmd: float, k: float=0.1494) -> float:
    if g - cmd > 0.03 or cmd < 0.05:
        return 0.064 + g * k / 0.157
    return g

def either_scale(g: float, cmd: float, pred: float) -> float:
    if cmd < 0.05 and g - cmd <= 0.03 and (pred < 0.12):
        return pred
    alt = real_to_twin(g, cmd)
    return alt if abs(alt - pred) < abs(g - pred) else g

def depth_for_gap(gap: float) -> float:
    return float(np.interp(gap, _b[1:], _a[1:]))

def pad_bottom(gap: float) -> float:
    return depth_for_gap(gap) + PAD_HALF
