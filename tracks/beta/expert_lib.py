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

from rc_engine.arm_limits import JOINT_RANGES, SafetyBox, box_margin  # noqa: E402
from rc_engine.embodiment import HOME_Q  # noqa: E402
from rc_engine.schema import JointDelta  # noqa: E402
from rc_engine.tasks.tabletop import TabletopEnv  # noqa: E402

DT = 0.05
FIXTURE_CLEARANCE = 0.012  # m: planned robot poses keep ~1 cm off the fixture (touching it costs >150 N)
STEP_MAX = 0.05  # rad per control step (API clamp)
STEP_SAFE = 0.049  # stay just under the clamp
# Track beta: the engine's always-on SafetyBox (contestants/SAFETY.md) ends the episode when the flange (tool0)
# goes over 0.6 m/s; the 0.05 rad clamp does not keep it under. Every step is scaled so the commanded flange
# move stays under this (the servo lag adds a little on top, hence the margin).
FLANGE_VMAX = float(os.environ.get("BETA_FLANGE_VMAX", 0.45))  # m/s
# Planning keeps every UR joint origin this far inside the safety box and J1/J3 this far inside their ranges.
BOX_CLEAR = float(os.environ.get("BETA_BOX_CLEAR", 0.02))  # m
# The servo lags its target and then catches up faster than the commanded rate (flange peaks 0.55-0.69 m/s with
# the per-step cap alone), so the target's flange may also lead the MEASURED flange by at most this much.
FLANGE_LEAD = float(os.environ.get("BETA_FLANGE_LEAD", 0.04))  # m (3 / 4 / 5 cm on 5200 eps: 0 / 0 / 2 stops, 79.1 / 80.7 / 81.5 pts)
JOINT_CLEAR = math.radians(2.0)
STEP_BOX_CLEAR = 0.005  # m: a single step closer than this to the box fails the move (retry) instead of a stop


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
        self.tool0 = self.m.body("tool0").id
        self.box = SafetyBox(self.m)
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

    def sync(self) -> None:
        self.d.qpos[:] = self.env.data.qpos
        self.d.mocap_pos[:] = self.env.data.mocap_pos  # the episode's fixture pose
        self.d.mocap_quat[:] = self.env.data.mocap_quat
        self.d.qvel[:] = 0

    def box_hit(self, q: np.ndarray, clear: float | None = None, jclear: float = JOINT_CLEAR) -> bool:
        """True when q puts a UR joint origin within `clear` (default BOX_CLEAR) of the safety box, or J1/J3
        within `jclear` of their limits."""
        for i, (lo, hi) in JOINT_RANGES.values():
            if not lo + jclear <= q[i] <= hi - jclear:
                return True
        self.d.qpos[:6] = q
        mujoco.mj_kinematics(self.m, self.d)
        return box_margin(self.box.points(self.d)) < (BOX_CLEAR if clear is None else clear)

    def flange(self, q: np.ndarray) -> np.ndarray:
        self.d.qpos[:6] = q
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.xpos[self.tool0].copy()

    def fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.d.qpos[:6] = q
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy()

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
        if self.box_hit(q):  # track beta: the SafetyBox counts as an obstacle for every planner
            return [("safety_box", "", -1.0)]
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
            if (h1 or h2) and not self.part_geom[other]:
                continue  # the held part vs fixture/table is the task itself (insertion), not a collision
            if ignore_parts and self.part_geom[other] and held_body is None:
                continue
            limit = FIXTURE_CLEARANCE - 0.002 if (clearance and self.fixture_geom[other]) else -0.001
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
        if np.any(delta):  # flange speed cap (SafetyBox): shrink the whole step, direction unchanged
            dist = float(np.linalg.norm(self.kin.flange(self.env.target + delta) - self.kin.flange(self.env.target)))
            if dist > FLANGE_VMAX * DT:
                delta *= FLANGE_VMAX * DT / dist
                self.log.clamped += 1
            meas = self.kin.flange(self.env.data.qpos[:6].copy())
            lead = float(np.linalg.norm(self.kin.flange(self.env.target + delta) - meas))
            if lead > FLANGE_LEAD:  # shrink the step until the target leads the arm by at most FLANGE_LEAD
                lead0 = float(np.linalg.norm(self.kin.flange(self.env.target) - meas))
                frac = 0.0 if lead0 >= FLANGE_LEAD else (FLANGE_LEAD - lead0) / max(lead - lead0, 1e-9)
                delta *= float(np.clip(frac, 0.0, 1.0))
                self.log.clamped += 1
            nxt, cur = self.env.target + delta, self.env.target
            if self.kin.box_hit(nxt, STEP_BOX_CLEAR, 0.0) and not self.kin.box_hit(cur, STEP_BOX_CLEAR, 0.0):
                raise ExpertFailure("step would leave the safety box")  # a retry, not a protective stop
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
        for t in np.linspace(0, 1, max(n_check, 16))[1:-1]:  # free-space path: keep a clearance to the fixture
            if self.collides(q0 + t * (best - q0), check_parts, ignore, clearance=True):
                return False
        self.last_goto = best.copy()
        self.joint_move(best, grip, step)
        return True

    def collides(self, q: np.ndarray, check_parts: bool, ignore: tuple = (), clearance: bool = False) -> bool:
        if self.kin.box_hit(q):
            return True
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
