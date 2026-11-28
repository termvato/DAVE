"""Privileged-state scripted expert for the Reality Check public tasks (track B).

Runs in-process against the organisers' MuJoCo engine (rc_engine), reads true part / seat poses, and drives the
arm only through the public action contract: joint deltas clipped to 0.05 rad per 50 ms step plus a gripper target
in [0, 1]. The commanded joint target is tracked exactly (env.target = HOME_Q + sum of applied deltas).

IK: damped least squares on the engine's own model (the `gripperframe` site), with a MuJoCo collision check of the
robot against table and fixture.
"""
from __future__ import annotations

import copy
import math
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

ENGINE = Path(__file__).resolve().parents[2] / "reality-check-contestant-pack" / "reality-check-practice" / "engine"
if str(ENGINE) not in sys.path:
    sys.path.insert(0, str(ENGINE))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from rc_engine.embodiment import HOME_Q  # noqa: E402
from rc_engine.schema import JointDelta  # noqa: E402
from rc_engine.tasks.tabletop import TabletopEnv  # noqa: E402

DT = 0.05
FIXTURE_CLEARANCE = 0.012  # m: planned robot poses keep ~1 cm off the fixture (touching it costs >150 N)
STEP_MAX = 0.05  # rad per control step (API clamp)
STEP_SAFE = 0.049  # stay just under the clamp


def stream_on() -> bool:
    """RC_TRANSIT_STREAM=1: transits are one continuous retimed path (Ctl.stream), default off."""
    return os.environ.get("RC_TRANSIT_STREAM", "0") == "1"


def _ts(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


class EpisodeDone(Exception):
    pass


class ExpertFailure(Exception):
    pass


# ----------------------------------------------------------------------------- rotations

def rot_err(R_target: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Rotation vector taking R to R_target (world frame)."""
    Re = R_target @ R.T
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, Re.ravel())
    if q[0] < 0:
        q = -q
    v = q[1:]
    s = np.linalg.norm(v)
    if s < 1e-12:
        return np.zeros(3)
    ang = 2 * math.atan2(s, q[0])
    return v / s * ang


def rot_angle(R1: np.ndarray, R2: np.ndarray) -> float:
    return float(np.linalg.norm(rot_err(R1, R2)))


def axis_angle_R(axis: np.ndarray, ang: float) -> np.ndarray:
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    q = np.zeros(4)
    mujoco.mju_axisAngle2Quat(q, axis, ang)
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, q)
    return R.reshape(3, 3)


def slerp_R(R0: np.ndarray, R1: np.ndarray, t: float) -> np.ndarray:
    v = rot_err(R1, R0)
    a = np.linalg.norm(v)
    if a < 1e-9:
        return R1.copy()
    return axis_angle_R(v / a, a * t) @ R0


def topdown_R(yaw: float, tilt_axis: np.ndarray | None = None, tilt: float = 0.0) -> np.ndarray:
    """Gripperframe orientation: approach (z) straight down, fingers open along y = (cos yaw, sin yaw, 0).
    Optional extra tilt: rotate the whole frame by `tilt` about world `tilt_axis`."""
    y = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    z = np.array([0.0, 0.0, -1.0])
    x = np.cross(y, z)
    R = np.column_stack([x, y, z])
    if tilt:
        R = axis_angle_R(tilt_axis, tilt) @ R
    return R


def wrap_angle(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


# ----------------------------------------------------------------------------- kinematics

class Kin:
    """FK / IK / collision checks on a private MjData of the engine's model."""

    def __init__(self, env: TabletopEnv):
        self.env = env
        # private model copy with collision margins on the fixture, so checks keep a clearance (cached per env)
        if getattr(env, "_kin_model_src", None) is not env.model:
            mk = copy.copy(env.model)
            fixture = env.model.body("fixture").id
            self.fixture_geom = np.array([env.model.geom_bodyid[g] == fixture for g in range(env.model.ngeom)])
            mk.geom_margin[self.fixture_geom] = FIXTURE_CLEARANCE
            env._kin_model, env._kin_model_src, env._kin_fixture_geom = mk, env.model, self.fixture_geom
        self.fixture_geom = env._kin_fixture_geom
        self.m = env._kin_model
        self.d = mujoco.MjData(self.m)
        self.site = env.tip
        self.lo = env.ctrl_range[:6, 0].copy()
        self.hi = env.ctrl_range[:6, 1].copy()
        m = self.m
        robot_root = m.body_rootid[m.body("base_link").id]
        self.robot_geom = np.array([m.body_rootid[m.geom_bodyid[g]] == robot_root for g in range(m.ngeom)])
        part_bodies = set(env.part_body.values())
        self.part_geom = np.array([m.geom_bodyid[g] in part_bodies for g in range(m.ngeom)])
        self.pad_geoms = {g for g in range(m.ngeom) if m.geom(g).name.endswith("pad1")}
        self.gripper_geom = np.array([(m.body(m.geom_bodyid[g]).name or "").startswith("gripper/")
                                      for g in range(m.ngeom)])
        self.jacp = np.zeros((3, m.nv))
        self.jacr = np.zeros((3, m.nv))
        self.held = None  # (part name, p_local, R_local) while carrying a part (see contacts)
        self.held_ok: set = set()
        self.flange = m.body("tool0").id
        self.held_strict = False  # True on free-space paths: the held part must clear the fixture and table too  # bodies the held part may touch (e.g. the washer a bolt goes through)

    def sync(self) -> None:
        self.d.qpos[:] = self.env.data.qpos
        self.d.mocap_pos[:] = self.env.data.mocap_pos  # the episode's fixture pose
        self.d.mocap_quat[:] = self.env.data.mocap_quat
        self.d.qvel[:] = 0

    def fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.d.qpos[:6] = q
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy()

    def flange_pos(self, q: np.ndarray) -> np.ndarray:
        self.d.qpos[:6] = q
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.xpos[self.flange].copy()

    def ik(self, p: np.ndarray, R: np.ndarray, q0: np.ndarray, iters: int = 60, tol: float = 1e-4,
           w_rot: float = 0.3) -> tuple[np.ndarray, float]:
        q = np.array(q0, float)
        lam = 1e-3
        err_n = 1e9
        for _ in range(iters):
            self.d.qpos[:6] = q
            mujoco.mj_kinematics(self.m, self.d)
            mujoco.mj_comPos(self.m, self.d)
            pc = self.d.site_xpos[self.site]
            Rc = self.d.site_xmat[self.site].reshape(3, 3)
            ep = p - pc
            er = rot_err(R, Rc)
            err_n = float(np.linalg.norm(ep) + w_rot * np.linalg.norm(er))
            if np.linalg.norm(ep) < tol and np.linalg.norm(er) < tol * 10:
                break
            mujoco.mj_jacSite(self.m, self.d, self.jacp, self.jacr, self.site)
            J = np.vstack([self.jacp[:, :6], self.jacr[:, :6]])
            e = np.concatenate([ep, er])
            dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(6), e)
            n = np.max(np.abs(dq))
            if n > 0.3:
                dq *= 0.3 / n
            q = np.clip(q + dq, self.lo, self.hi)
        self.d.qpos[:6] = q
        mujoco.mj_kinematics(self.m, self.d)
        pc = self.d.site_xpos[self.site]
        Rc = self.d.site_xmat[self.site].reshape(3, 3)
        err = float(np.linalg.norm(p - pc) + 0.05 * np.linalg.norm(rot_err(R, Rc)))
        return q, err

    def contacts(self, q: np.ndarray, grip_q: float | None = None, ignore_parts: bool = True,
                 clearance: bool = False) -> list[tuple[str, str, float]]:
        """Robot-vs-world contacts at arm configuration q (parts at their live poses).

        With `self.held` = (part name, p_local, R_local) set, that part moves rigidly with the gripper and counts
        as robot: it is checked against the fixture, the table and the OTHER parts (e.g. a nut already seated),
        while the other parts are checked even when ignore_parts is True."""
        self.sync()
        self.d.qpos[:6] = q
        held_body = None
        if self.held is not None:
            name, p_l, R_l = self.held
            mujoco.mj_kinematics(self.m, self.d)
            pg = self.d.site_xpos[self.site].copy()
            Rg = self.d.site_xmat[self.site].reshape(3, 3).copy()
            adr = int(self.env.part_qpos[name])
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, (Rg @ R_l).ravel())
            self.d.qpos[adr:adr + 3] = pg + Rg @ p_l
            self.d.qpos[adr + 3:adr + 7] = quat
            held_body = self.env.part_body[name]
        mujoco.mj_forward(self.m, self.d)
        out = []
        for c in self.d.contact[:self.d.ncon]:
            g1, g2 = int(c.geom1), int(c.geom2)
            h1 = held_body is not None and self.m.geom_bodyid[g1] == held_body
            h2 = held_body is not None and self.m.geom_bodyid[g2] == held_body
            r1, r2 = self.robot_geom[g1] or h1, self.robot_geom[g2] or h2
            if r1 and r2:  # self-collision (e.g. forearm vs wrist 3 in folded poses), not inside the gripper
                if (h1 or h2):
                    continue  # the held part touches the pads by design
                if not (self.gripper_geom[g1] and self.gripper_geom[g2]) and c.dist < -0.001:
                    out.append((self.m.geom(g1).name, self.m.geom(g2).name, float(c.dist)))
                continue
            if not (r1 or r2):
                continue
            other = g2 if r1 else g1
            if (h1 or h2) and ((not self.part_geom[other] and not self.held_strict)
                               or self.m.geom_bodyid[other] in self.held_ok):
                continue  # held part vs fixture/table (or the washer it goes through) is the task itself
            if ignore_parts and self.part_geom[other] and held_body is None:
                continue
            limit = FIXTURE_CLEARANCE - 0.002 if (clearance and self.fixture_geom[other] and not (h1 or h2)) else -0.001
            if c.dist < limit:
                out.append((self.m.geom(g1).name, self.m.geom(g2).name, float(c.dist)))
        return out


# ----------------------------------------------------------------------------- controller

@dataclass
class StepLog:
    steps: int = 0
    clamped: int = 0
    phases: list = field(default_factory=list)


class Ctl:
    """Drives the env one control step at a time with exact target tracking."""

    def __init__(self, env: TabletopEnv, on_step=None, max_steps: int = 1200):
        self.env = env
        self.kin = Kin(env)
        self.grip = 1.0
        self.on_step = on_step
        self.max_steps = max_steps
        self.log = StepLog()
        self.last = None
        self.done = False
        self.last_goto = None
        self.noise_std = 0.0
        self.noise_active = False  # noise only in free-space moves (fast lines, joint moves)
        self.noise_rng = np.random.default_rng(0)
        self.last_clean = None

    # -- state
    @property
    def q(self) -> np.ndarray:
        return self.env.target.copy()

    def tcp(self) -> tuple[np.ndarray, np.ndarray]:
        d = self.env.data
        return d.site_xpos[self.env.tip].copy(), d.site_xmat[self.env.tip].reshape(3, 3).copy()

    def cmd_pose(self) -> tuple[np.ndarray, np.ndarray]:
        return self.kin.fk(self.q)

    def phase(self, name: str) -> None:
        self.log.phases.append((self.env.step_count, name))

    # -- one step
    def step_to(self, q_des: np.ndarray, grip: float | None = None) -> None:
        if grip is not None:
            self.grip = float(np.clip(grip, 0.0, 1.0))
        delta = np.clip(np.asarray(q_des) - self.env.target, -STEP_SAFE, STEP_SAFE)
        # clean label (what the expert wants), then optional execution noise (data generation only)
        self.last_clean = (self.env.target + delta, self.grip)
        if self.noise_std > 0 and self.noise_active:
            delta = np.clip(delta + self.noise_rng.normal(0.0, self.noise_std, 6), -STEP_MAX, STEP_MAX)
        action = JointDelta([float(x) for x in delta], self.grip)
        if self.on_step is not None:
            self.on_step("pre", action)
        res = self.env.step(action)
        self.last = res
        self.log.steps += 1
        if self.on_step is not None:
            self.on_step("post", res)
        if res.done:
            self.done = True
            raise EpisodeDone()

    def hold(self, n: int, grip: float | None = None) -> None:
        for _ in range(n):
            self.step_to(self.env.target, grip)

    def settle(self, tol: float = 0.002, max_n: int = 30, grip: float | None = None) -> None:
        """Hold the target until the measured joints catch up."""
        for _ in range(max_n):
            if np.max(np.abs(self.env.data.qpos[:6] - self.env.target)) < tol:
                return
            self.step_to(self.env.target, grip)

    def servo(self, q_des: np.ndarray | None = None, tol: float = 0.0015, max_n: int = 30, gain: float = 0.6,
              grip: float | None = None) -> float:
        """Reach q_des with the MEASURED joints: integral correction of the commanded target against
        steady-state servo error (large in some wrist poses under load). Returns the final max error."""
        q_des = self.env.target.copy() if q_des is None else np.asarray(q_des, float).copy()
        cmd = self.env.target.copy()
        err = float("inf")
        for _ in range(max_n):
            e = q_des - self.env.data.qpos[:6]
            err = float(np.max(np.abs(e)))
            if err < tol:
                break
            cmd = cmd + gain * e * (np.abs(self.env.data.qvel[:6]).max() < 0.05)
            cmd = np.clip(cmd, q_des - 0.12, q_des + 0.12)
            self.step_to(cmd, grip)
        self.servo_offset = self.env.target - q_des
        return err

    # -- motions
    def plan_line(self, p1: np.ndarray, R1: np.ndarray, q0: np.ndarray | None = None,
                  res_lin: float = 0.004, res_ang: float = 0.03) -> list[np.ndarray]:
        q0 = self.q if q0 is None else q0
        p0, R0 = self.kin.fk(q0)
        dist = float(np.linalg.norm(p1 - p0))
        ang = rot_angle(R1, R0)
        n = max(1, int(math.ceil(max(dist / res_lin, ang / res_ang))))
        qs, q = [], q0
        for i in range(1, n + 1):
            t = i / n
            p = p0 + t * (p1 - p0)
            R = slerp_R(R0, R1, t)
            q, err = self.kin.ik(p, R, q)
            if err > 0.005:
                raise ExpertFailure(f"IK failed on line at t={t:.2f}: err {err:.4f}")
            qs.append(q)
        return qs

    def follow(self, qs: list[np.ndarray], vmax: float = 0.5, grip: float | None = None,
               final_tol: float = 1e-4, wmax: float = 3.0) -> None:
        """Retime a dense joint path: per step, the farthest waypoint within the joint clamp and vmax."""
        if not qs:
            return
        self.noise_active = vmax >= 0.5
        if self.noise_active and self.noise_std > 0:
            final_tol = max(final_tol, 0.02)
        try:
            self._follow(qs, vmax, grip, final_tol, wmax)
        finally:
            self.noise_active = False

    def _follow(self, qs, vmax, grip, final_tol, wmax) -> None:
        i, n = -1, len(qs)
        p_prev, R_prev = self.kin.fk(self.env.target)
        for _guard in range(4 * n + 200):
            cur = self.env.target
            j = i
            while j + 1 < n:
                cand = qs[j + 1]
                if np.max(np.abs(cand - cur)) > STEP_SAFE:
                    break
                pc, Rc = self.kin.fk(cand)
                if np.linalg.norm(pc - p_prev) > vmax * DT or rot_angle(Rc, R_prev) > wmax * DT:
                    break
                j += 1
            tgt = qs[min(j + 1, n - 1)] if j == i else qs[j]  # j == i: next point too far, the clip moves part way
            self.step_to(tgt, grip)
            p_prev, R_prev = self.kin.fk(self.env.target)
            i = j
            if i >= n - 1 and np.max(np.abs(qs[-1] - self.env.target)) <= final_tol:
                return

    def line(self, p1, R1, vmax=0.5, grip=None, wmax=3.0) -> None:
        qs = self.plan_line(np.asarray(p1, float), R1)
        self.follow(qs, vmax, grip, wmax=wmax)

    def goto(self, p: np.ndarray, R: np.ndarray, grip=None, check_parts: bool = True, n_check: int = 10,
             ignore: tuple = (), step: float = STEP_SAFE) -> bool:
        """Joint-space move (fastest) to an IK solution of (p, R): several IK seeds, the collision-free one
        nearest the current target, path sampled for collisions. Returns False (no motion) if none found."""
        q0 = self.env.target.copy()
        seeds = [q0, np.array(HOME_Q)]
        if self.last_goto is not None:
            seeds.append(self.last_goto)
        best, best_cost = None, 1e9
        for s in seeds:
            q, err = self.kin.ik(np.asarray(p, float), R, s, iters=150)
            if err > 0.002:
                continue
            # wrist 3 has no limit worth using: take the turn nearest the current one
            q[5] = q0[5] + wrap_angle(q[5] - q0[5])
            cost = float(np.max(np.abs(q - q0)))
            if cost < best_cost and not self.collides(q, check_parts, ignore):
                best, best_cost = q, cost
        if best is None:
            return False
        self.kin.held_strict = True
        try:
            for t in np.linspace(0, 1, max(n_check, 16))[1:-1]:  # free-space path: keep a clearance to the fixture
                if self.collides(q0 + t * (best - q0), check_parts, ignore, clearance=True):
                    return False
        finally:
            self.kin.held_strict = False
        self.last_goto = best.copy()
        self.joint_move(best, grip, step)
        return True

    def collides(self, q: np.ndarray, check_parts: bool, ignore: tuple = (), clearance: bool = False) -> bool:
        hits = self.kin.contacts(q, ignore_parts=not check_parts, clearance=clearance)
        hits = [h for h in hits if not any(n in h[0] or n in h[1] for n in ignore)]
        return bool(hits)

    def joint_move(self, q1: np.ndarray, grip=None, step: float = STEP_SAFE) -> None:
        """Straight line in joint space at `step` rad per control step on the fastest joint."""
        q0 = self.env.target.copy()
        d = q1 - q0
        n = max(1, int(math.ceil(np.max(np.abs(d)) / min(step, STEP_SAFE))))
        self.noise_active = True
        try:
            for k in range(1, n + 1):
                self.step_to(q0 + d * k / n, grip)
        finally:
            self.noise_active = False

    def plan_poses(self, poses: list[tuple[np.ndarray, np.ndarray]], q0: np.ndarray | None = None
                   ) -> list[np.ndarray]:
        """Sequential IK along dense Cartesian samples (p, R)."""
        q = self.q if q0 is None else q0
        qs = []
        for p, R in poses:
            q, err = self.kin.ik(p, R, q)
            if err > 0.005:
                raise ExpertFailure(f"IK failed on streamed transit: err {err:.4f}")
            qs.append(q)
        return qs

    def plan_rounded(self, corners: list[tuple[np.ndarray, np.ndarray]], r, res_lin: float = 0.004,
                     res_ang: float = 0.03) -> list[np.ndarray]:
        """Joint path along the polyline through corner poses [(p, R)], corners rounded with radius r; the
        orientation follows the original polyline's arc length (slerp per leg)."""
        pts = [np.asarray(p, float) for p, _R in corners]
        S = np.concatenate([[0.0], np.cumsum([np.linalg.norm(pts[i + 1] - pts[i]) for i in range(len(pts) - 1)])])
        res = res_lin
        for i in range(len(corners) - 1):  # fine enough that no sample turns more than res_ang
            a = rot_angle(corners[i + 1][1], corners[i][1])
            if a > 1e-9:
                res = min(res, (S[i + 1] - S[i]) * res_ang / a)
        res = max(res, 0.0005)
        poses = []
        for p, s in round_polyline(pts, r, res)[1:]:
            i = int(np.clip(np.searchsorted(S, s, side="right") - 1, 0, len(S) - 2))
            t = 0.0 if S[i + 1] - S[i] < 1e-9 else float(np.clip((s - S[i]) / (S[i + 1] - S[i]), 0, 1))
            poses.append((p, slerp_R(corners[i][1], corners[i + 1][1], t)))
        return self.plan_poses(poses)

    def stream(self, qs: list[np.ndarray], grip: float | None = None, step: float | None = None,
               vfl: float | None = None, ramp: float | None = None, lead: float | None = None,
               vcap: list[float] | None = None) -> None:
        """Follow a dense joint path continuously, resampled at continuous cap time: every step moves the joints at
        most `step` rad and the flange at most vfl * DT. One speed profile over the whole path (accelerate over
        `ramp` steps, brake so the speed reaches 0 at the end), stopping only at the end. The command stays on the
        path and never leads the measured flange by more than `lead` m (the servo catches up faster than commanded,
        and the safety stop is on the measured speed). vcap: per sample of qs, a speed limit as a fraction of the cap
        (corners: the servo lag cuts a corner by about lag x speed), braked for ahead of time, still no stop."""
        step = _ts("RC_TS_STEP", 0.045) if step is None else step
        vfl = _ts("RC_TS_VFL", 0.445) if vfl is None else vfl
        ramp = max(_ts("RC_TS_RAMP", 3) if ramp is None else ramp, 1.0)
        lead = _ts("RC_TS_LEAD", 0.04) if lead is None else lead
        path = [self.env.target.copy()] + [np.asarray(q, float) for q in qs]
        fl = [self.kin.flange_pos(q) for q in path]
        cost = [0.0]
        for k in range(1, len(path)):
            c = max(float(np.max(np.abs(path[k] - path[k - 1]))) / step,
                    float(np.linalg.norm(fl[k] - fl[k - 1])) / (vfl * DT))
            cost.append(cost[-1] + c)
        C = np.array(cost)
        T = float(C[-1])
        J = np.array(path)
        dJ = np.diff(J, axis=0)
        nrm = np.linalg.norm(dJ, axis=1)
        knots = [C[k] for k in range(1, len(path) - 1)  # sharp junctions (> 10 deg in joint space): land on them
                 if nrm[k - 1] > 1e-9 and nrm[k] > 1e-9 and dJ[k - 1] @ dJ[k] < math.cos(math.radians(10)) * nrm[k - 1] * nrm[k]]

        def at(s: float) -> np.ndarray:
            k = int(np.clip(np.searchsorted(C, s, side="right") - 1, 0, len(path) - 2))
            seg = C[k + 1] - C[k]
            t = 1.0 if seg < 1e-12 else float(np.clip((s - C[k]) / seg, 0, 1))
            return path[k] + t * (path[k + 1] - path[k])

        a = 1.0 / ramp
        V = np.array([1.0] + ([1.0] * len(qs) if vcap is None else [float(x) for x in vcap]))
        slow = V < 1.0
        s = v = 0.0
        self.noise_active = True
        try:
            for _ in range(int(3 * T / max(float(V.min()), 0.05) + 4 * ramp) + 20):  # budget scales with vcap
                if s >= T - 1e-9 or self.done:
                    break
                v = min(1.0, v + a, math.sqrt(2 * a * max(T - s, 0.0)) + 0.5 * a)  # in cap units per step
                if slow.any():  # brake for the slow samples ahead (and hold their limit while on them)
                    ahead = slow & (C >= s - 1.0)
                    if ahead.any():
                        v = min(v, float(np.min(np.sqrt(V[ahead] ** 2 + 2 * a * np.maximum(C[ahead] - s, 0.0)))))
                    cross = slow & (C > s) & (C <= s + v)  # the step that enters a slow zone obeys its limit
                    if cross.any():
                        v = min(v, float(np.min(V[cross])))
                s1 = min(T, s + v)
                kn = [c for c in knots if s + 1e-9 < c < s1]
                if kn:  # no step cuts a sharp corner of the planned (collision-checked) path
                    s1 = kn[0]
                meas = self.kin.flange_pos(self.env.data.qpos[:6].copy())
                if np.linalg.norm(self.kin.flange_pos(at(s1)) - meas) > lead:
                    lo, hi = s, s1  # largest progress on the path whose flange stays within `lead`
                    for _b in range(12):
                        mid = 0.5 * (lo + hi)
                        if np.linalg.norm(self.kin.flange_pos(at(mid)) - meas) > lead:
                            hi = mid
                        else:
                            lo = mid
                    s1 = lo
                v = s1 - s
                s = s1
                self.step_to(at(s), grip)
            if s < T - 1e-9 and not self.done:
                raise ExpertFailure("streamed transit did not reach its end")
        finally:
            self.noise_active = False


# ----------------------------------------------------------------------------- continuous transits (RC_TRANSIT_STREAM)

def _bezier(a: np.ndarray, c: np.ndarray, b: np.ndarray, n: int) -> list[np.ndarray]:
    return [(1 - t) ** 2 * a + 2 * t * (1 - t) * c + t ** 2 * b for t in np.linspace(0, 1, n + 1)[1:]]


def round_polyline(pts: list[np.ndarray], r, res: float) -> list[tuple[np.ndarray, float]]:
    """Dense samples (point, polyline arc length) along pts with every interior corner replaced by a quadratic
    Bezier from r before to r after it (r capped at 0.4 of either leg). The curve stays inside the corner's
    two legs, within r of the corner; the arc length lets callers interpolate along the original polyline.
    r may be one radius per interior corner (0 = sharp)."""
    pts = [np.asarray(p, float) for p in pts]
    rs = list(r) if np.ndim(r) else [float(r)] * max(len(pts) - 2, 0)
    rs = [0.0] + rs + [0.0]
    keep, rk = [pts[0]], [0.0]
    for p, ri in zip(pts[1:], rs[1:]):
        if np.linalg.norm(p - keep[-1]) > 1e-6:
            keep.append(p)
            rk.append(ri)
    pts, rk = keep, rk[:-1] + [0.0]
    L = [float(np.linalg.norm(pts[i + 1] - pts[i])) for i in range(len(pts) - 1)]
    S = np.concatenate([[0.0], np.cumsum(L)])
    rr = [0.0] + [min(rk[i], 0.4 * L[i - 1], 0.4 * L[i]) for i in range(1, len(pts) - 1)] + [0.0]
    out = [(pts[0], 0.0)]
    for i in range(len(pts) - 1):
        u = (pts[i + 1] - pts[i]) / L[i]
        s0, s1 = rr[i], L[i] - rr[i + 1]
        n = max(1, int(math.ceil((s1 - s0) / res)))
        for t in np.linspace(s0, s1, n + 1)[1:]:
            out.append((pts[i] + u * t, S[i] + t))
        if i + 1 < len(pts) - 1 and rr[i + 1] > 0:
            c, rb = pts[i + 1], rr[i + 1]
            u2 = (pts[i + 2] - c) / L[i + 1]
            n = max(2, int(math.ceil(2 * rb / res)))
            for k, q in enumerate(_bezier(c - u * rb, c, c + u2 * rb, n)):
                out.append((q, S[i + 1] - rb + 2 * rb * (k + 1) / n))
    return out


def round_joint_path(legs: list[list[np.ndarray]], r: float, res: float = 0.01) -> list[np.ndarray]:
    """Joint legs (each a dense list, leg k+1 starting where leg k ends) joined into one path, with each junction
    replaced by a quadratic Bezier in joint space from r rad (joint-space arc) before to r after it."""
    legs = [[np.asarray(q, float) for q in leg] for leg in legs if len(leg)]
    if not legs:
        return []

    def cut(leg, d, from_end):  # point at arc distance d from one end, and the rest of the leg
        seq = leg[::-1] if from_end else leg
        acc = 0.0
        for k in range(1, len(seq)):
            seg = float(np.linalg.norm(seq[k] - seq[k - 1]))
            if acc + seg >= d and seg > 0:
                p = seq[k - 1] + (seq[k] - seq[k - 1]) * (d - acc) / seg
                rest = seq[k:]
                return p, (rest[::-1] if from_end else rest)
            acc += seg
        return seq[-1], []

    def length(leg):
        return float(sum(np.linalg.norm(leg[k] - leg[k - 1]) for k in range(1, len(leg))))

    out: list[np.ndarray] = []
    cur = legs[0]
    for nxt in legs[1:]:
        c = cur[-1]
        rb = min(r, 0.4 * length(cur), 0.4 * length(nxt))
        if rb < 1e-4:
            out += cur
            cur = nxt
            continue
        a, before = cut(cur, rb, True)   # before: cur without its last rb
        b, after = cut(nxt, rb, False)
        n = max(2, int(math.ceil(2 * rb / res)))
        out += before[:-1] if before and np.allclose(before[-1], c) else before
        out += [a] + _bezier(a, c, b, n)
        cur = after
    out += cur
    return out
