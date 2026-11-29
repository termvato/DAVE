"""Co-simulation hook for the organisers' engine: Isaac Sim (PhysX) owns the physics of every free part.

Imported before the engine starts (cosim_launch.py). MuJoCo keeps the arm, its servo, the gripper drive, the
cameras (or the photoreal viewer in front of them), the readings and the scoring. Every free part in MuJoCo becomes
a puppet: before each MuJoCo substep its pose is set to Isaac's latest pose (velocity zero), so MuJoCo's fingers
still close on it where Isaac has it and the gripper reading is the one the part allows. After the engine's 10
substeps of a control step, the arm and pad poses of each substep go to Isaac, which steps the parts against them
(pads force-capped, see isaac_server.py) and returns the parts' new poses. MuJoCo sees each Isaac result one
control step (50 ms) late.

Env: COSIM_ISAAC_PY (Isaac's python, required), COSIM_PORT (default 8701), COSIM_HZ (PhysX rate, default 1000),
COSIM_LOG (a JSONL file: one line per episode with the Isaac build time and step count).
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from multiprocessing.connection import Client
from pathlib import Path

import mujoco
import numpy as np

from rc_engine.tasks import tabletop as T

HERE = Path(__file__).resolve().parent
PY = os.environ["COSIM_ISAAC_PY"]
PORT = int(os.environ.get("COSIM_PORT", "8701"))
HZ = os.environ.get("COSIM_HZ", "1000")
ROBOT_PREFIX = ("gripper/", "base", "shoulder", "upper", "forearm", "wrist", "flange", "tool")


def scene_of(m: mujoco.MjModel, d: mujoco.MjData) -> dict:
    from scipy.spatial import ConvexHull

    keep = [g for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]]
    hulls = {}
    for g in keep:
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = int(m.geom_dataid[g])
            if mid not in hulls:
                a, n = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
                v = m.mesh_vert[a:a + n].copy()
                hulls[mid] = (v, ConvexHull(v).simplices.astype(np.int32))
    names = [m.body(i).name for i in range(m.nbody)]
    return {
        "g_type": m.geom_type[keep].copy(), "g_size": m.geom_size[keep].copy(), "g_body": m.geom_bodyid[keep].copy(),
        "g_pos": m.geom_pos[keep].copy(), "g_quat": m.geom_quat[keep].copy(),
        "g_friction": m.geom_friction[keep].copy(),
        "g_mesh": np.array([int(m.geom_dataid[g]) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH else -1 for g in keep]),
        "hulls": hulls, "body_mass": m.body_mass.copy(), "body_inertia": m.body_inertia.copy(),
        "body_ipos": m.body_ipos.copy(), "body_iquat": m.body_iquat.copy(), "gravity": m.opt.gravity.copy(),
        "free_bodies": [int(m.jnt_bodyid[j]) for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE],
        "base": names.index("gripper/base"),
        "pads": [names.index("gripper/right_follower"), names.index("gripper/left_follower")],
        "robot": [b for b in range(1, m.nbody) if names[b].startswith(ROBOT_PREFIX)],
        "xpos": d.xpos.copy(), "xquat": d.xquat.copy(),
    }


def pack(x):
    """numpy differs between the two Pythons (2.x here, 1.26 in Isaac): send arrays as raw bytes."""
    if isinstance(x, np.ndarray):
        return ("__nd__", str(x.dtype), x.shape, x.tobytes())
    if isinstance(x, dict):
        return {k: pack(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(pack(v) for v in x)
    if isinstance(x, np.generic):
        return x.item()
    return x


class Link:
    def __init__(self) -> None:
        self.proc = self.conn = None

    def start(self, scene: dict) -> float:
        self.close()
        env = {k: v for k, v in os.environ.items() if k not in ("VK_ICD_FILENAMES", "PYTHONPATH", "CHROME_ARGS")}
        env.update(OMNI_KIT_ALLOW_ROOT="1", PRIVACY_CONSENT="Y")
        if Path("/usr/share/vulkan/icd.d/nvidia_icd.json").exists():
            env["VK_ICD_FILENAMES"] = "/usr/share/vulkan/icd.d/nvidia_icd.json"
        self.proc = subprocess.Popen([PY, str(HERE / "isaac_server.py"), str(PORT), HZ], env=env,
                                     stdout=open(os.environ.get("COSIM_ISAAC_LOG", "/tmp/isaac_server.log"), "a"),
                                     stderr=subprocess.STDOUT)
        t0 = time.time()
        while True:
            try:
                self.conn = Client(("127.0.0.1", PORT), authkey=b"s2s")
                break
            except (ConnectionRefusedError, OSError):
                if self.proc.poll() is not None or time.time() - t0 > 300:
                    raise RuntimeError(f"isaac server did not start (exit {self.proc.poll()})")
                time.sleep(0.5)
        self.conn.send(("build", pack(scene)))
        ok = self.conn.recv()
        return time.time() - t0 if ok[0] == "ok" else -1.0

    def step(self, poses: np.ndarray, push: bool, sub_dt: float) -> np.ndarray:
        self.conn.send(("step", pack(np.ascontiguousarray(poses)), push, sub_dt))
        return np.asarray(self.conn.recv())

    def close(self) -> None:
        if self.conn is not None:
            try:
                self.conn.send(("close",)); self.conn.recv()
            except Exception:  # noqa: BLE001
                pass
            self.conn = None
        if self.proc is not None:
            try:
                self.proc.wait(20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
            self.proc = None


LINK = Link()
_reset, _drive = T.TabletopEnv.reset, T.TabletopEnv._drive


def reset(self, seed, options=None):
    self._cosim = None
    obs = _reset(self, seed, options)
    m, d = self.model, self.data
    scene = scene_of(m, d)
    free = scene["free_bodies"]
    jid = {int(m.jnt_bodyid[j]): j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE}
    t_build = LINK.start(scene)
    self._cosim = {"free": free, "qadr": [int(m.jnt_qposadr[jid[b]]) for b in free],
                   "vadr": [int(m.jnt_dofadr[jid[b]]) for b in free],
                   "pose": np.array([np.r_[d.xpos[b], d.xquat[b]] for b in free]), "steps": 0,
                   "seed": seed}
    if os.environ.get("COSIM_LOG"):
        with open(os.environ["COSIM_LOG"], "a") as f:
            f.write(json.dumps({"seed": seed, "task": self.task_def.task_id, "isaac_build_s": round(t_build, 1)}) + "\n")
    return obs


def _puppet(self, d) -> None:
    c = self._cosim
    for k, (qa, va) in enumerate(zip(c["qadr"], c["vadr"])):
        d.qpos[qa:qa + 3] = c["pose"][k, :3]
        d.qpos[qa + 3:qa + 7] = c["pose"][k, 3:]
        d.qvel[va:va + 6] = 0.0


def drive(self, data, target, q_cmd, qd_des, grip_ctrl):
    if getattr(self, "_cosim", None) is None or data is not self.data:
        return _drive(self, data, target, q_cmd, qd_des, grip_ctrl)
    # the engine's own servo loop (tabletop.TabletopEnv._drive), with the parts held at Isaac's pose
    data.ctrl[self.grip_act] = grip_ctrl
    q_cmd = np.array(q_cmd, dtype=float, copy=True)
    samples = np.zeros(len(T.SAFETY_LIMITS))
    poses = []
    for _ in range(T.SUBSTEPS):
        q_cmd += T._LOOKAHEAD_ALPHA * (target - q_cmd)
        data.ctrl[:T.NUM_JOINTS] = np.clip(q_cmd + (T._ARM_KV / T._ARM_KP) * qd_des,
                                           self.ctrl_range[:T.NUM_JOINTS, 0], self.ctrl_range[:T.NUM_JOINTS, 1])
        _puppet(self, data)
        mujoco.mj_step(self.model, data)
        samples += self._safety.measure(data)
        self._check_box(data)
        poses.append(np.concatenate([data.xpos, data.xquat], axis=1).copy())
    # the drive presses (closing force near its cap): Isaac's pads lead the engine's pads inward
    push = bool(data.actuator_force[self.grip_act] > 3.0)
    self._cosim["pose"] = np.asarray(LINK.step(np.stack(poses), push, float(self.model.opt.timestep)))
    self._cosim["steps"] += 1
    if os.environ.get("COSIM_TRACE") and self._cosim["steps"] % 5 == 0:
        with open(os.environ["COSIM_TRACE"], "a") as f:
            f.write(json.dumps({"seed": self._cosim.get("seed"), "step": self._cosim["steps"],
                                "grip_q": round(float(data.qpos[self.grip_qadr]), 4), "push": push,
                                "parts": {self.model.body(b).name: [round(float(v), 4) for v in self._cosim["pose"][k]]
                                          for k, b in enumerate(self._cosim["free"])
                                          if not self.model.body(b).name.startswith("part_clutter")}}) + "\n")
    _puppet(self, data)
    mujoco.mj_forward(self.model, data)
    means = dict(zip(T.SAFETY_LIMITS, (float(v) for v in samples / T.SUBSTEPS)))
    for key, value in means.items():
        if value > self.safety_peaks[key]:
            self.safety_peaks[key] = value
    if self.enforce_safety_stop and self.protective_stop is None and (over := T.over_limit(means)):
        self.protective_stop = {"limit": over[0], "value": round(over[1], 1), "step": self.step_count + 1}
    return q_cmd


T.TabletopEnv.reset, T.TabletopEnv._drive = reset, drive
