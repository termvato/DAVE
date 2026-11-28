"""Named arm poses for looking: the survey pose (wrist camera straight down over the work area)."""
from __future__ import annotations

import numpy as np

from .robot import HOME_Q, TABLE_Z, Robot

SURVEY_CAM = (0.66, -0.12, 0.58)  # camera x, y, height above the table (base frame)
# Camera axes in the base frame: image right = -y, image up = +x, camera looks down (-z_cam = -z).
DOWN_CAM_R = np.stack([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]], 1)

_cache: dict = {}


def cam_in_tcp(robot: Robot):
    key = ("ctc", bool(getattr(robot, "real_cam", False)))
    if key not in _cache:
        pt, Rt = robot.tcp(HOME_Q)
        pc, Rc = robot.wrist_cam(HOME_Q)
        _cache[key] = (Rt.T @ (pc - pt), Rt.T @ Rc)
    return _cache[key]


def tcp_for_cam(robot: Robot, cam_pos, cam_R=DOWN_CAM_R):
    ptc, Rtc = cam_in_tcp(robot)
    Rt = cam_R @ Rtc.T
    return np.asarray(cam_pos) - Rt @ ptc, Rt


SURVEY_TCP = (0.75, -0.15, 0.70)
SURVEY2_TCP = (0.55, -0.20, 0.75)  # second view: the near strip x 0.30-0.50, y -0.55..0.32 (100 % visible)  # palm x, y, height above the table; fingers along base y (home yaw)


def survey_q(robot: Robot, tcp=SURVEY_TCP) -> np.ndarray:
    """Palm high over the far side of the work area, tool down: the wrist camera looks back over the fixture
    and the spawn area (99% of x 0.42-0.92, y -0.60-0.20 visible, fingers aside)."""
    from .motion import topdown_R
    key = ("survey", tuple(tcp))
    if key not in _cache:
        q, ok = robot.ik(np.array([tcp[0], tcp[1], TABLE_Z + tcp[2]]), topdown_R(np.pi / 2), HOME_Q, iters=400)
        if not ok:
            raise RuntimeError("survey IK failed")
        _cache[key] = q
    return _cache[key]
