"""Shared helpers for the sim-vs-real audit: real dataset access, video decode, MuJoCo scene with
segmentation renders at arbitrary camera poses. Run from photoreal/: `uv run --with opencv-python python audit/<x>.py`.
"""
from __future__ import annotations

import os
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "cgl")
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from export_scene import ARM_JOINTS, GRIPPER_JOINT, PUBLIC_IDS, ROOM, builtin_catalog  # noqa: E402

DATASET = HERE.parent.parent / "capture/rc_dataset"
TMP = HERE.parent.parent / "tmp/audit"
W, H = 640, 360


@lru_cache(None)
def episodes() -> dict[int, dict]:
    rows = pq.read_table(DATASET / "meta/episodes/chunk-000/file-000.parquet").to_pylist()
    return {e["episode_index"]: e for e in rows}


@lru_cache(None)
def _data(fi: int):
    return pq.read_table(DATASET / f"data/chunk-000/file-{fi:03d}.parquet",
                         columns=["observation.state", "action", "observation.velocity", "episode_index",
                                  "frame_index", "timestamp"]).to_pandas()


def states(ep: int) -> np.ndarray:
    """(T, 7): 6 joints (rad) + gripper opening (0 closed, 1 open)."""
    e = episodes()[ep]
    t = _data(e["data/file_index"])
    t = t[t.episode_index == ep].sort_values("frame_index")
    return np.stack(t["observation.state"].to_numpy()).astype(float)


def velocities(ep: int) -> np.ndarray:
    e = episodes()[ep]
    t = _data(e["data/file_index"])
    t = t[t.episode_index == ep].sort_values("frame_index")
    return np.stack(t["observation.velocity"].to_numpy()).astype(float)


def video_path(ep: int, cam: str) -> tuple[Path, float]:
    e = episodes()[ep]
    key = f"videos/observation.images.{cam}"
    return (DATASET / f"{key}/chunk-{e[key + '/chunk_index']:03d}/file-{e[key + '/file_index']:03d}.mp4",
            float(e[key + "/from_timestamp"]))


def frames(ep: int, cam: str, idx: list[int] | None = None) -> np.ndarray:
    """Decoded RGB frames of one episode, (T, H, W, 3) uint8; idx selects frames (all when None)."""
    path, t0 = video_path(ep, cam)
    n = int(episodes()[ep]["length"])
    out = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t0:.4f}", "-i", str(path), "-frames:v", str(n),
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], check=True, capture_output=True).stdout
    arr = np.frombuffer(out, np.uint8).reshape(-1, H, W, 3)
    if len(arr) != n:
        raise ValueError(f"episode {ep} {cam}: decoded {len(arr)} frames, expected {n}")
    return arr if idx is None else arr[idx]


class Sim:
    """The organisers' scene (first public task, real_cell room) for forward kinematics and renders."""

    def __init__(self, width: int = W, height: int = H):
        self.env = builtin_catalog().make(PUBLIC_IDS[0])
        self.env.reset(0, {"room": ROOM})
        self.m, self.d = self.env.model, self.env.data
        m = self.m
        self.qadr = [int(m.jnt_qposadr[m.joint(j).id]) for j in ARM_JOINTS]
        self.gadr = int(m.jnt_qposadr[m.joint(GRIPPER_JOINT).id])
        robot_root = m.body_rootid[m.body("base_link").id]
        self.fixture_body = m.body("fixture").id
        self.robot_geoms = set()
        self.fixture_geoms = set()
        for g in range(m.ngeom):
            b = m.geom_bodyid[g]
            if m.body_rootid[b] == robot_root and b != 0:
                self.robot_geoms.add(g)
            elif b == self.fixture_body or m.body_rootid[b] == self.fixture_body:
                self.fixture_geoms.add(g)
        self.table_geom = m.geom("table").id
        self.pedestal_geoms = {m.geom("pedestal_column").id, m.geom("pedestal_disc").id}
        # Segmentation shows only robot, fixture and table: everything else (rooms, parts, legs) goes to group 5.
        self.orig_group = m.geom_group.copy()
        self.seg_opt = mujoco.MjvOption()
        self.seg_opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
        self.hidden = [g for g in range(m.ngeom)
                       if g not in self.robot_geoms and g not in self.fixture_geoms and g != self.table_geom
                       and g not in self.pedestal_geoms]
        self.renderer = mujoco.Renderer(m, height, width)
        self._grip_lut()
        self.nominal()

    def _grip_lut(self) -> None:
        """Gripper linkage: kinematics alone moves only the driver joint; the other 2F-140 joints follow it
        through equality constraints, so settle them with physics for a range of commands and interpolate."""
        m = self.m
        d = mujoco.MjData(m)
        names = [m.joint(j).name for j in range(m.njnt) if m.joint(j).name.startswith("gripper/")]
        self.grip_adr = [int(m.jnt_qposadr[m.joint(n).id]) for n in names]
        arm_act = [a for a in range(m.nu) if m.actuator(a).name != "gripper/fingers_actuator"]
        ga = m.actuator("gripper/fingers_actuator").id
        lo, hi = m.actuator_ctrlrange[ga]
        rows = []
        for c in np.linspace(lo, hi, 26):
            mujoco.mj_resetData(m, d)
            d.qpos[:] = self.d.qpos
            d.qvel[:] = 0
            d.qpos[self.grip_adr] = 0
            for a in arm_act:
                if m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT:
                    d.ctrl[a] = d.qpos[m.jnt_qposadr[m.actuator_trnid[a, 0]]]
            d.ctrl[ga] = c
            for _ in range(600):
                mujoco.mj_step(m, d)
            rows.append(d.qpos[self.grip_adr].copy())
        rows = np.array(rows)
        order = np.argsort(rows[:, self.grip_adr.index(self.gadr)])
        self.grip_rows = rows[order]
    def nominal(self) -> None:
        """Undo the seed's variation: cell.json camera poses and fixture pose."""
        from rc_engine import cell
        for name, (eye, axes, fovy) in cell.side_cameras().items():
            x, y = np.array(axes[:3]), np.array(axes[3:])
            x /= np.linalg.norm(x)
            y -= x * (x @ y)
            y /= np.linalg.norm(y)
            self.set_camera(name, eye, np.c_[x, y, np.cross(x, y)], fovy)
        nom = cell.FIXTURE_NOMINAL
        self.set_fixture(nom["xy"][0], nom["xy"][1], nom["yaw_deg"])

    def set_state(self, s: np.ndarray) -> None:
        self.d.qpos[self.qadr] = s[:6]
        q = self.env.grip_closed_q + (self.env.grip_open_q - self.env.grip_closed_q) * s[6]
        drv = self.grip_rows[:, self.grip_adr.index(self.gadr)]
        self.d.qpos[self.grip_adr] = [np.interp(q, drv, self.grip_rows[:, k]) for k in range(len(self.grip_adr))]
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_camlight(self.m, self.d)

    def set_fixture(self, x: float, y: float, yaw_deg: float) -> None:
        mid = self.m.body_mocapid[self.fixture_body]
        self.d.mocap_pos[mid][:2] = [x, y]
        a = np.radians(yaw_deg)
        self.d.mocap_quat[mid] = [np.cos(a / 2), 0, 0, np.sin(a / 2)]
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_camlight(self.m, self.d)

    def set_camera(self, name: str, pos, R_world_cam: np.ndarray, fovy: float | None = None) -> None:
        """R_world_cam columns: camera x (right), y (up), z (backward), MuJoCo convention."""
        cid = self.m.camera(name).id
        if self.m.cam_bodyid[cid] != 0:
            raise ValueError("only world cameras")
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, np.ascontiguousarray(R_world_cam).ravel())
        self.m.cam_pos[cid], self.m.cam_quat[cid] = pos, q
        if fovy is not None:
            self.m.cam_fovy[cid] = fovy
        mujoco.mj_camlight(self.m, self.d)

    def camera_pose(self, name: str) -> tuple[np.ndarray, np.ndarray, float]:
        """World position, rotation (columns x right, y up, z back) and fovy, after kinematics."""
        cid = self.m.camera(name).id
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_camlight(self.m, self.d)
        return self.d.cam_xpos[cid].copy(), self.d.cam_xmat[cid].reshape(3, 3).copy(), float(self.m.cam_fovy[cid])

    def segment(self, cam: str) -> np.ndarray:
        """(H, W) labels: 0 other, 1 robot, 2 fixture, 3 table, 4 pedestal."""
        r = self.renderer
        self.m.geom_group[self.hidden] = 5
        r.enable_segmentation_rendering()
        r.update_scene(self.d, camera=cam, scene_option=self.seg_opt)
        seg = r.render()[..., 0]
        r.disable_segmentation_rendering()
        self.m.geom_group[:] = self.orig_group
        lab = np.zeros(seg.shape, np.uint8)
        geom_ids = np.where(seg >= 0, seg, -1)
        lut = np.zeros(self.m.ngeom + 1, np.uint8)
        for g in self.robot_geoms:
            lut[g] = 1
        for g in self.fixture_geoms:
            lut[g] = 2
        lut[self.table_geom] = 3
        for g in self.pedestal_geoms:
            lut[g] = 4
        valid = geom_ids >= 0
        lab[valid] = lut[geom_ids[valid]]
        return lab

    def rgb(self, cam: str) -> np.ndarray:
        self.renderer.update_scene(self.d, camera=cam)
        return self.renderer.render()


def cyan_mask(img: np.ndarray) -> np.ndarray:
    """Same thresholds as fixture_iou.py."""
    import cv2
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV_FULL).astype(float)
    h, s, v = hsv[..., 0] * 360 / 255, hsv[..., 1] / 255, hsv[..., 2] / 255
    return (h > 170) & (h < 210) & (s > 0.35) & (v > 0.35)
