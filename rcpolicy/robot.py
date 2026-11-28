"""Robot kinematics for the policy: the simulator's own UR12e + 2F-140 model (MuJoCo 4.0.1).

Frames: everything here is in the robot BASE frame (UR base_link, z up). The table top is at
z = TABLE_Z (-0.187). The engine's world frame is this frame raised by 0.187 m.
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

from . import embodiment as emb

TABLE_Z = -0.187
HOME_Q = np.array(emb.HOME_Q, dtype=float)
JOINT_STEP = 0.05
ELBOW_LIMIT = 2.792526803190927
CONTROL_DT = 0.05
IMG_W, IMG_H = 640, 360


def quat_to_mat(q) -> np.ndarray:
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, float))
    return m.reshape(3, 3)


def mat_to_quat(m) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(m, float).reshape(9))
    return q


def rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1.0, 0], [-s, 0, c]])


# The REAL wrist camera is not exactly where the simulator's camera model puts it. Its pose in the tool0 frame was
# fitted on the organisers' real recordings from the gripper outlines and scene features (Aymeric,
# photoreal/measured/cameras.json). Measured on 270 real wrist frames against where the arm picked each part:
#   simulator's camera: parts read 24 mm off;  this camera: under 2 mm;  the first correction (sub-08..14): 16 mm.
# (The first correction was fitted to the fixture's cyan silhouette, which itself reads about 20 mm near on real
# frames, so it moved the camera too far. termvato/DAVE dataset_check/WRIST_CAMERA.md.)
# Never applied in the simulator: see Agent._start.
REAL_CAM_POS_TOOL0 = (-0.06888, -0.11256, 0.06864)            # m, camera origin in tool0
REAL_CAM_QUAT_TOOL0 = (-0.18411, -0.96407, 0.18776, 0.03781)  # wxyz, MuJoCo camera axes (x right, y up, looks along -z)
# The real gripper reads about 0.80 when open at the start of an episode (all 90 real episodes, including the 31
# recorded through the policy runner); the simulator reads 0.997. That is how the real arm is recognised.
REAL_GRIPPER_START_MAX = 0.90


class Robot:
    """FK, camera poses and IK on the vendored embodiment (base frame)."""

    def __init__(self, assets_dir: str | None = None) -> None:
        if assets_dir is not None:
            emb.set_assets(assets_dir)
        spec = emb.robot_spec()
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.qadr = np.array([m.jnt_qposadr[m.joint(j).id] for j in emb.ARM_JOINTS])
        self.dofs = np.array([m.jnt_dofadr[m.joint(j).id] for j in emb.ARM_JOINTS])
        self.site = m.site(emb.GRIPPERFRAME).id
        self.cam = m.camera(emb.WRIST_CAMERA).id
        self.elbow = m.body("forearm_link").id
        self.wrist1 = m.body("wrist_1_link").id
        lo = m.jnt_range[[m.joint(j).id for j in emb.ARM_JOINTS]]
        self.q_lo = np.array([-6.28319] * 6)
        self.q_hi = np.array([6.28319] * 6)
        # always-on safety limits (contestant SAFETY.md) with a 3 deg margin: J1 = HOME +- 90 deg, J3 in [-160, -30]
        self.q_lo[0], self.q_hi[0] = HOME_Q[0] - math.radians(87), HOME_Q[0] + math.radians(87)
        self.q_lo[2], self.q_hi[2] = math.radians(-157), math.radians(-33)
        self.flange = m.body("tool0").id
        self.base = m.body("base_link").id
        self.box_bodies = [m.body(b).id for b in ("shoulder_link", "upper_arm_link", "forearm_link", "wrist_1_link",
                                                    "wrist_2_link", "wrist_3_link", "tool0")]
        self._jf = np.zeros((3, m.nv))
        del lo
        self._jp = np.zeros((3, m.nv))
        self._jr = np.zeros((3, m.nv))
        self._je = np.zeros((3, m.nv))
        fy = 0.5 * IMG_H / math.tan(math.radians(emb.WRIST_FOVY) / 2)
        self.K_wrist = np.array([[fy, 0, IMG_W / 2], [0, fy, IMG_H / 2], [0, 0, 1.0]])
        self._K_model = self.K_wrist.copy()
        self._K_real = self._K_model.copy()  # same field of view as the model (61.1 deg)
        self._tool0 = m.body("tool0").id
        self._real_p = np.array(REAL_CAM_POS_TOOL0)
        self._real_R = quat_to_mat(REAL_CAM_QUAT_TOOL0)
        self.real_cam = False

    def set_real_camera(self, on: bool) -> None:
        """Use the real arm's wrist camera (True) or the simulator's model camera (False, the default)."""
        self.real_cam = bool(on)
        self.K_wrist = (self._K_real if self.real_cam else self._K_model).copy()

    # ------------------------------------------------------------------ FK
    def fk(self, q) -> None:
        self.data.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        mujoco.mj_camlight(self.model, self.data)

    def tcp(self, q) -> tuple[np.ndarray, np.ndarray]:
        """gripperframe site (palm) position and rotation in the base frame."""
        self.fk(q)
        return self.data.site_xpos[self.site].copy(), self.data.site_xmat[self.site].reshape(3, 3).copy()

    def wrist_cam(self, q) -> tuple[np.ndarray, np.ndarray]:
        """Wrist camera position and rotation (MuJoCo camera: looks along -z, x right, y up)."""
        self.fk(q)
        pos, R = self.data.cam_xpos[self.cam].copy(), self.data.cam_xmat[self.cam].reshape(3, 3).copy()
        if self.real_cam:
            Rt = self.data.xmat[self._tool0].reshape(3, 3)
            pos, R = self.data.xpos[self._tool0] + Rt @ self._real_p, Rt @ self._real_R
        return pos, R

    def silhouette(self, q, K, cam_pos, cam_R, shape, grow: float = 1.2) -> np.ndarray:
        """MV2: uint8 mask of the arm and gripper in a camera image (each geom's bounding box, grown by `grow`,
        projected and filled). The finger joints are not posed: the grown boxes cover them open or closed."""
        import cv2
        self.fk(q)
        m, d = self.model, self.data
        base = d.xpos[self.base]
        out = np.zeros(shape[:2], np.uint8)
        sgn = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
        for g in range(m.ngeom):
            if m.geom_bodyid[g] == 0:
                continue
            c, h = m.geom_aabb[g, :3], m.geom_aabb[g, 3:] * grow + 0.004
            pts = (c + sgn * h) @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g] - base
            v = (pts - cam_pos) @ cam_R
            if np.any(v[:, 2] > -0.02):
                continue  # behind or at the camera
            uv = project(K, cam_pos, cam_R, pts)
            if not np.all(np.isfinite(uv)) or np.abs(uv).max() > 1e5:
                continue
            cv2.fillConvexPoly(out, cv2.convexHull(uv.astype(np.float32)).astype(np.int32), 1)
        return out

    def body_pos(self, q, body: str) -> np.ndarray:
        self.fk(q)
        return self.data.xpos[self.model.body(body).id].copy()

    def geom_min_z(self, q) -> float:
        """Lowest point (approx) of the arm collision capsules (not the gripper)."""
        self.fk(q)
        m, d = self.model, self.data
        zs = []
        for name in ("upper_arm_collision", "forearm_collision", "wrist_1_collision", "wrist_2_collision",
                     "wrist_3_collision"):
            g = m.geom(name).id
            zs.append(d.geom_xpos[g][2] - m.geom_size[g][0])
        return float(min(zs))

    # ------------------------------------------------------------------ IK
    def ik(self, pos, rot, q0, iters: int = 200, tol_p: float = 2e-4, tol_r: float = 2e-3,
           pos_only: bool = False) -> tuple[np.ndarray, bool]:
        """Damped least squares IK for the palm site. Returns (q, converged)."""
        q = np.array(q0, dtype=float)
        m, d = self.model, self.data
        pos = np.asarray(pos, float)
        rot = np.asarray(rot, float)
        lam = 1e-3
        ok = False
        for _ in range(iters):
            self.fk(q)
            p = d.site_xpos[self.site]
            r = d.site_xmat[self.site].reshape(3, 3)
            ep = pos - p
            er_m = rot @ r.T
            er = np.zeros(3)
            qerr = mat_to_quat(er_m)
            mujoco.mju_quat2Vel(er, qerr, 1.0)
            if np.linalg.norm(ep) < tol_p and (pos_only or np.linalg.norm(er) < tol_r):
                ok = True
                break
            mujoco.mj_jacSite(m, d, self._jp, self._jr, self.site)
            if pos_only:
                J = self._jp[:, self.dofs]
                e = ep
            else:
                J = np.vstack([self._jp[:, self.dofs], self._jr[:, self.dofs]])
                e = np.concatenate([ep, er])
            dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(J.shape[0]), e)
            n = np.linalg.norm(dq)
            if n > 0.3:
                dq *= 0.3 / n
            q = np.clip(q + dq, self.q_lo, self.q_hi)
        return q, ok

    def flange_speed(self, target, dq) -> float:
        """Commanded flange (tool0) speed, m/s, of joint step dq ending at target (the safety stop is 0.6 m/s)."""
        self.fk(target)
        mujoco.mj_jacBody(self.model, self.data, self._jf, None, self.flange)
        return float(np.linalg.norm(self._jf[:, self.dofs] @ np.asarray(dq))) / CONTROL_DT

    def box_margin(self, q) -> float:
        """Smallest distance (m) of any UR joint origin to the safety box planes (negative = outside)."""
        self.fk(q)
        pts = self.data.xpos[self.box_bodies] - self.data.xpos[self.base]
        return float(min((pts[:, 2] + 0.20).min(), (0.45 - pts[:, 1]).min(), (pts[:, 1] + 0.60).min(),
                         (pts[:, 0] + 0.50).min(), (0.95 - pts[:, 0]).min()))

    def speeds(self, target, dq) -> tuple[float, float]:
        """Commanded TCP and elbow speed (m/s) of a joint step dq ending at target (engine's SpeedScaler)."""
        self.fk(target)
        m, d = self.model, self.data
        mujoco.mj_jacSite(m, d, self._jp, None, self.site)
        mujoco.mj_jacBody(m, d, self._je, None, self.elbow)
        tcp = float(np.linalg.norm(self._jp[:, self.dofs] @ dq)) / CONTROL_DT
        elbow = float(np.linalg.norm(self._je[:, self.dofs] @ dq)) / CONTROL_DT
        return tcp, elbow


def project(K, cam_pos, cam_rot, pts) -> np.ndarray:
    """Project base-frame points (N,3) to pixels (N,2) for a MuJoCo camera (looks along -z, y up)."""
    pts = np.atleast_2d(pts)
    pc = (pts - cam_pos) @ cam_rot  # camera-frame coords
    x, y, z = pc[:, 0], pc[:, 1], -pc[:, 2]
    u = K[0, 0] * x / z + K[0, 2]
    v = -K[1, 1] * y / z + K[1, 2]
    return np.stack([u, v], 1)


def backproject_plane(K, cam_pos, cam_rot, uv, z_plane: float) -> np.ndarray:
    """Pixels (N,2) -> base-frame points on the plane z = z_plane."""
    uv = np.atleast_2d(uv).astype(float)
    x = (uv[:, 0] - K[0, 2]) / K[0, 0]
    y = -(uv[:, 1] - K[1, 2]) / K[1, 1]
    d_cam = np.stack([x, y, -np.ones_like(x)], 1)
    d = d_cam @ cam_rot.T
    t = (z_plane - cam_pos[2]) / d[:, 2]
    return cam_pos + t[:, None] * d


def side_camera_K(fovy_deg: float = 54.9) -> np.ndarray:
    fy = 0.5 * IMG_H / math.tan(math.radians(fovy_deg) / 2)
    return np.array([[fy, 0, IMG_W / 2], [0, fy, IMG_H / 2], [0, 0, 1.0]])


def xyaxes_to_rot(xyaxes) -> np.ndarray:
    x = np.asarray(xyaxes[:3], float)
    y = np.asarray(xyaxes[3:], float)
    x /= np.linalg.norm(x)
    y = y - x * (x @ y)
    y /= np.linalg.norm(y)
    z = np.cross(x, y)
    return np.stack([x, y, z], 1)
