from __future__ import annotations
import numpy as np
from .robot import HOME_Q, TABLE_Z, Robot
SURVEY_CAM = (0.66, -0.12, 0.58)
DOWN_CAM_R = np.stack([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]], 1)
_cache: dict = {}

def cam_in_tcp(robot: Robot):
    key = ('ctc', bool(getattr(robot, 'real_cam', False)))
    if key not in _cache:
        pt, Rt = robot.tcp(HOME_Q)
        pc, Rc = robot.wrist_cam(HOME_Q)
        _cache[key] = (Rt.T @ (pc - pt), Rt.T @ Rc)
    return _cache[key]

def tcp_for_cam(robot: Robot, cam_pos, cam_R=DOWN_CAM_R):
    ptc, Rtc = cam_in_tcp(robot)
    Rt = cam_R @ Rtc.T
    return (np.asarray(cam_pos) - Rt @ ptc, Rt)
SURVEY_TCP = (0.75, -0.15, 0.7)
SURVEY2_TCP = (0.55, -0.2, 0.75)

def survey_q(robot: Robot, tcp=SURVEY_TCP) -> np.ndarray:
    from .motion import topdown_R
    key = ('survey', tuple(tcp))
    if key not in _cache:
        q, ok = robot.ik(np.array([tcp[0], tcp[1], TABLE_Z + tcp[2]]), topdown_R(np.pi / 2), HOME_Q, iters=400)
        if not ok:
            raise RuntimeError('survey IK failed')
        _cache[key] = q
    return _cache[key]
