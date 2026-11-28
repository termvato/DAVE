"""Motion layer: turns Cartesian / joint goals into 20 Hz joint-delta actions.

Keeps the commanded joint target exactly as the simulator does (api.md "How actions move the arm"):
target starts at HOME_Q, each applied delta (clamped to 0.05 rad) is added. We never exceed the TCP
speed limit, so the sum stays exact.
"""
from __future__ import annotations

import math

import numpy as np

from .robot import HOME_Q, Robot

STEP_SAFE = 0.048


def rot_err(R_target: np.ndarray, R: np.ndarray) -> np.ndarray:
    import mujoco
    Re = R_target @ R.T
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, Re.ravel())
    if q[0] < 0:
        q = -q
    v = q[1:]
    s = np.linalg.norm(v)
    if s < 1e-12:
        return np.zeros(3)
    return v / s * 2 * math.atan2(s, q[0])


def axis_angle_R(axis, ang: float) -> np.ndarray:
    import mujoco
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    q = np.zeros(4)
    mujoco.mju_axisAngle2Quat(q, axis, ang)
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, q)
    return R.reshape(3, 3)


def slerp_R(R0, R1, t: float) -> np.ndarray:
    v = rot_err(R1, R0)
    a = np.linalg.norm(v)
    if a < 1e-9:
        return R1.copy()
    return axis_angle_R(v / a, a * t) @ R0


def topdown_R(yaw: float) -> np.ndarray:
    """Palm frame: approach (z) straight down, fingers open along y = (cos yaw, sin yaw, 0)."""
    y = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    z = np.array([0.0, 0.0, -1.0])
    x = np.cross(y, z)
    return np.column_stack([x, y, z])


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


class IKError(RuntimeError):
    pass


class Motion:
    """Commanded-target tracker + action generators (each returns a list of (delta[6], grip))."""

    def __init__(self, robot: Robot) -> None:
        self.robot = robot
        self.target = HOME_Q.copy()
        self.grip = 1.0

    def reset(self) -> None:
        self.target = HOME_Q.copy()
        self.grip = 1.0

    # -- primitives
    def _act(self, q_des: np.ndarray, grip: float | None) -> tuple[list, float]:
        if grip is not None:
            self.grip = float(np.clip(grip, 0.0, 1.0))
        delta = np.clip(np.asarray(q_des) - self.target, -STEP_SAFE, STEP_SAFE)
        self.target = self.target + delta
        return [float(x) for x in delta], self.grip

    def hold(self, n: int, grip: float | None = None) -> list:
        return [self._act(self.target, grip) for _ in range(n)]

    def pose(self, q=None) -> tuple[np.ndarray, np.ndarray]:
        return self.robot.tcp(self.target if q is None else q)

    def ik(self, p, R, q0=None) -> np.ndarray:
        q0 = self.target if q0 is None else q0
        q, ok = self.robot.ik(p, R, q0)
        if not ok:
            raise IKError(f"IK failed for {np.round(p, 3)}")
        return q

    def plan_line(self, p1, R1, q0=None, res_lin: float = 0.004, res_ang: float = 0.03) -> list:
        q0 = self.target if q0 is None else q0
        p0, R0 = self.robot.tcp(q0)
        p1 = np.asarray(p1, float)
        dist = float(np.linalg.norm(p1 - p0))
        ang = float(np.linalg.norm(rot_err(R1, R0)))
        n = max(1, int(math.ceil(max(dist / res_lin, ang / res_ang))))
        qs, q = [], np.array(q0)
        for i in range(1, n + 1):
            t = i / n
            q, ok = self.robot.ik(p0 + t * (p1 - p0), slerp_R(R0, R1, t), q, iters=50)
            if not ok and i == n:
                q, ok = self.robot.ik(p1, R1, q, iters=300)
                if not ok:
                    raise IKError(f"line IK failed at {np.round(p1, 3)}")
            qs.append(q)
        return qs

    def follow(self, qs: list, vmax: float = 0.5, grip: float | None = None, accel_steps: int = 3) -> list:
        """Retime a dense joint path: per step the farthest waypoint within the joint clamp and vmax (m/s)."""
        out = []
        if not qs:
            return out
        n = len(qs)
        i = -1
        p_prev, _ = self.robot.tcp(self.target)
        k = 0
        for _guard in range(4 * n + 400):
            k += 1
            v = vmax * min(1.0, k / max(1, accel_steps))
            cur = self.target
            j = i
            while j + 1 < n:
                cand = qs[j + 1]
                if np.max(np.abs(cand - cur)) > STEP_SAFE:
                    break
                pc, _ = self.robot.tcp(cand)
                if np.linalg.norm(pc - p_prev) > v * 0.05:
                    break
                j += 1
            tgt = qs[min(j + 1, n - 1)] if j == i else qs[j]
            out.append(self._act(tgt, grip))
            p_prev, _ = self.robot.tcp(self.target)
            i = j
            if i >= n - 1 and np.max(np.abs(qs[-1] - self.target)) <= 1e-6:
                break
        return out

    def line(self, p1, R1, vmax: float = 0.5, grip: float | None = None) -> list:
        return self.follow(self.plan_line(p1, R1), vmax, grip)

    def joint_move(self, q1, grip: float | None = None, vfrac: float = 1.0) -> list:
        q0 = self.target.copy()
        d = np.asarray(q1) - q0
        n = max(1, int(math.ceil(np.max(np.abs(d)) / (STEP_SAFE * vfrac))))
        # keep TCP speed under 1.2 m/s
        out = []
        for k in range(1, n + 1):
            out.append(self._act(q0 + d * k / n, grip))
        return out
