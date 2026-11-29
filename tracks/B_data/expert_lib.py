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

from rc_engine.arm_limits import JOINT_RANGES  # noqa: E402
from rc_engine.embodiment import HOME_Q  # noqa: E402
from rc_engine.schema import JointDelta  # noqa: E402
from rc_engine.tasks.tabletop import TabletopEnv  # noqa: E402

DT = 0.05
FIXTURE_CLEARANCE = 0.012  # m: planned robot poses keep ~1 cm off the fixture (touching it costs >150 N)
STEP_MAX = 0.05  # rad per control step (API clamp)
STEP_SAFE = 0.049  # stay just under the clamp

# Continuous transits (RC_STREAM=1, default off): an up-across-down move runs as one joint path with rounded
# corners, resampled at the cap time of every piece (joint step, flange speed), and stops only at its end.
STREAM = os.environ.get("RC_STREAM", "0") == "1"
STREAM_JSTEP = float(os.environ.get("RC_STREAM_JSTEP", "0.045"))  # rad per step, fastest joint
STREAM_VFL = float(os.environ.get("RC_STREAM_VFL", "0.445"))  # m/s at the flange (tool0; stop at 0.6)
STREAM_R = float(os.environ.get("RC_STREAM_R", "0.04"))  # m of gripper path cut off each side of a corner
STREAM_ACC = float(os.environ.get("RC_STREAM_ACC", "0.25"))  # end ramp: speed fraction lost per step
STREAM_VC = float(os.environ.get("RC_STREAM_VC", "0.2"))  # speed fraction through a rounded corner (servo lag)
STREAM_CACC = float(os.environ.get("RC_STREAM_CACC", "0.08"))  # gentler ramp into corners: the servo overshoots
STREAM_LAG = float(os.environ.get("RC_STREAM_LAG", "0.03"))  # m: the measured tool cuts corners this much wider
STREAM_ALPHA = float(os.environ.get("RC_STREAM_ALPHA", "0.4"))  # servo modelled as a first-order lag per step
STREAM_JMARGIN = math.radians(0.5)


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
        self.flange = m.body("tool0").id
        self.jacp = np.zeros((3, m.nv))
        self.jacr = np.zeros((3, m.nv))
        self.held = None  # (part name, p_local, R_local) while carrying a part (see contacts)
        self.held_ok: set = set()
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

    def fk_flange(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(gripperframe position, gripperframe rotation, flange position) at q."""
        self.d.qpos[:6] = q
        mujoco.mj_kinematics(self.m, self.d)
        return (self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy(),
                self.d.xpos[self.flange].copy())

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

    # -- continuous transits (STREAM)
    def stream(self, segs: list, grip=None, clear=None, step: float = STREAM_JSTEP, wmax: float = 3.0,
               final_tol: float = 1e-4, vmax: list | None = None) -> bool:
        """Run joint-space pieces (each a list of waypoints; a one-point piece is a straight joint move) as one
        path from the current target: corners between pieces rounded (blend checked with `clear(q)`, shrunk if
        it fails; a corner that cannot be rounded stays sharp with a settle), resampled at continuous cap time
        and slowed only into the end. `vmax`: optional flange speed cap per piece (None: STREAM_VFL).
        Returns False without moving if the predicted path fails clearance."""
        q0 = self.env.target.copy()
        pts, corners, vl = [q0], [], [STREAM_VFL]
        for k, seg in enumerate(segs):
            v_seg = min(STREAM_VFL, vmax[k] or STREAM_VFL) if vmax else STREAM_VFL
            seg = [np.asarray(q, float) for q in seg]
            if not seg:
                continue
            if corners or len(pts) > 1:
                corners.append(len(pts) - 1)
            for q in seg:
                a = pts[-1]
                n = max(1, int(math.ceil(float(np.max(np.abs(q - a))) / 0.01)))
                pts.extend(a + (q - a) * (i / n) for i in range(1, n + 1))
                vl.extend([v_seg] * n)
        if len(pts) < 2:
            return True
        pts, stops, apex, vl = self._round_corners(pts, corners, clear, vl)
        for _name, (j, (lo, hi)) in JOINT_RANGES.items():  # the box's joint limits stop the arm: keep off them
            for q in pts:
                q[j] = min(max(q[j], lo + STREAM_JMARGIN), hi - STREAM_JMARGIN)
        pieces, lo = [], 0
        qa = self.env.data.qpos[:6].copy() if clear is not None else None
        for hi in stops + [len(pts) - 1]:
            rounded = [(i - lo, tight) for i, tight in apex if lo < i < hi]
            planned = self._plan_piece(pts[lo:hi + 1], min(step, STEP_SAFE), wmax,
                                       rounded, vl[lo:hi + 1], qa, clear=clear)
            if planned is None:
                return False
            targets, qa = planned
            sharp = hi < len(pts) - 1
            if sharp and clear is not None:
                for _ in range(6):
                    if np.max(np.abs(qa - pts[hi])) < 0.03:
                        break
                    qa = qa + STREAM_ALPHA * (pts[hi] - qa)
                    if not clear(qa):
                        return False
            pieces.append((targets, sharp))
            lo = hi
        self.noise_active = True
        try:
            for targets, sharp in pieces:
                for q in targets:
                    self.step_to(q, grip)
                if sharp:
                    self.settle(tol=0.03, max_n=6, grip=grip)
            for _ in range(4):
                if np.max(np.abs(pts[-1] - self.env.target)) <= final_tol:
                    break
                self.step_to(pts[-1], grip)
        finally:
            self.noise_active = False
        return True

    def _round_corners(self, pts, corners, clear, vl):
        pos = [self.kin.fk(q)[0] for q in pts]
        s = np.concatenate([[0.0], np.cumsum([np.linalg.norm(pos[i + 1] - pos[i]) for i in range(len(pts) - 1)])])
        out, stops, last, apex, vout = [], [], 0, [], []
        bounds = [0] + corners + [len(pts) - 1]
        for k, c in enumerate(corners):
            a_lim, b_lim = (bounds[k] + c) // 2 if k else bounds[k], (c + bounds[k + 2]) // 2
            a_lim = max(a_lim, last)
            din, dout = pts[c] - pts[max(a_lim, c - 1)], pts[min(b_lim, c + 1)] - pts[c]
            ni, no = np.linalg.norm(din), np.linalg.norm(dout)
            if ni < 1e-9 or no < 1e-9 or float(din @ dout) / (ni * no) > math.cos(0.15):
                continue  # straight through: no corner
            def span(r):
                a = c
                while a > a_lim and s[c] - s[a] < r:
                    a -= 1
                b = c
                while b < b_lim and s[b] - s[c] < r:
                    b += 1
                return a, b

            def bez(a, b):
                m = max(4, b - a)
                return [(1 - t) ** 2 * pts[a] + 2 * t * (1 - t) * pts[c] + t ** 2 * pts[b]
                        for t in np.linspace(0, 1, m + 1)[1:-1]]

            blend = None
            r = STREAM_R
            while r >= 0.005 and blend is None:
                a, b = span(r)
                if a == c or b == c:
                    break
                cand = bez(a, b)
                # the servo lag widens the cut: check the wider blend the measured tool will follow
                chk = cand + bez(*span(r + STREAM_LAG)) if STREAM_LAG > 0 else cand
                if clear is None or all(clear(q) for q in chk):
                    blend = (a, b, cand)
                    tight = r < STREAM_R
                r *= 0.5
            if blend is None:
                out.extend(pts[last:c])
                vout.extend(vl[last:c])
                stops.append(len(out))
                last = c
                continue
            a, b, cand = blend
            out.extend(pts[last:a + 1])
            vout.extend(vl[last:a + 1])
            apex.append((len(out) + len(cand) // 2, tight))
            out.extend(cand)
            vout.extend([min(vl[a], vl[b])] * len(cand))
            last = b
        out.extend(pts[last:])
        vout.extend(vl[last:])
        return out, stops, apex, vout

    def _plan_piece(self, pts, step, wmax, apex, vl, start, *, clear=None):
        """Resample a dense joint path at cap time: each step advances as far as the joint step, the flange
        speed and the tool turn rate allow, at full speed except a ramp down into the end and through the
        rounded corners (`apex`: point indices, at STREAM_VC)."""
        fk = [self.kin.fk_flange(q) for q in pts]
        cost = [0.0]
        for i in range(len(pts) - 1):
            c = max(float(np.max(np.abs(pts[i + 1] - pts[i]))) / step,
                    float(np.linalg.norm(fk[i + 1][2] - fk[i][2])) / ((min(vl[i], vl[i + 1]) if vl else STREAM_VFL) * DT),
                    rot_angle(fk[i + 1][1], fk[i][1]) / (wmax * DT))
            cost.append(cost[-1] + c)
        tau = np.array(cost)
        T = float(tau[-1])
        if T < 1e-9:
            return [], start
        Q = np.array(pts)
        t_apex = [float(tau[i]) for i, _ in apex]
        slow = {k for k, (_, tight) in enumerate(apex) if tight}

        def plan():
            out, t = [], 0.0
            while t < T - 1e-9:
                v = min(1.0, math.sqrt(2 * STREAM_ACC * max(0.0, T - t)) + 0.15)
                for k in slow:
                    v = min(v, math.sqrt(STREAM_VC ** 2 + 2 * STREAM_CACC * abs(t_apex[k] - t)))
                t = min(T, t + v)
                j = int(np.searchsorted(tau, t))
                j = min(max(j, 1), len(tau) - 1)
                f = (t - tau[j - 1]) / max(1e-12, tau[j] - tau[j - 1])
                out.append((t, Q[j - 1] + f * (Q[j] - Q[j - 1])))
            return out

        while True:
            steps = plan()
            if clear is None:
                return [q for _, q in steps], start
            # the measured arm trails the target and cuts corners: where that lagged path loses the clearance the
            # target keeps, slow through the nearest rounded corner and plan again
            qa = start
            for t, q in steps:
                qa = qa + STREAM_ALPHA * (q - qa)
                if not clear(qa):
                    break
            else:
                return [q for _, q in steps], qa
            if len(slow) == len(apex):
                return None
            k = min((k for k in range(len(apex)) if k not in slow), key=lambda k: abs(t_apex[k] - t))
            slow.add(k)

    def plan_goto(self, p: np.ndarray, R: np.ndarray, check_parts: bool = True, n_check: int = 10,
                  ignore: tuple = (), q0: np.ndarray | None = None):
        """goto's target (an IK solution with a clear straight joint path from q0, default the current target)
        or None."""
        q0 = self.env.target.copy() if q0 is None else np.asarray(q0, float).copy()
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
            return None
        self.kin.held_strict = True
        try:
            for t in np.linspace(0, 1, max(n_check, 16))[1:-1]:  # free-space path: keep a clearance to the fixture
                if self.collides(q0 + t * (best - q0), check_parts, ignore, clearance=True):
                    return None
        finally:
            self.kin.held_strict = False
        return best

    def goto(self, p: np.ndarray, R: np.ndarray, grip=None, check_parts: bool = True, n_check: int = 10,
             ignore: tuple = (), step: float = STEP_SAFE) -> bool:
        """Joint-space move (fastest) to an IK solution of (p, R): several IK seeds, the collision-free one
        nearest the current target, path sampled for collisions. Returns False (no motion) if none found."""
        best = self.plan_goto(p, R, check_parts, n_check, ignore)
        if best is None:
            return False
        self.last_goto = best.copy()
        self.joint_move(best, grip, step)
        return True

    def collides(self, q: np.ndarray, check_parts: bool, ignore: tuple = (), clearance: bool = False) -> bool:
        hits = self.kin.contacts(q, ignore_parts=not check_parts, clearance=clearance)
        hits = [h for h in hits if not any(n in h[0] or n in h[1] for n in ignore)]
        return bool(hits)

    def joint_move(self, q1: np.ndarray, grip=None, step: float = STEP_SAFE) -> None:
        """Straight line in joint space at `step` rad per control step on the fastest joint."""
        if STREAM:  # same straight line, retimed under the flange cap (no clearance test: it cannot refuse)
            self.stream([[q1]], grip, step=min(step, STREAM_JSTEP))
            return
        q0 = self.env.target.copy()
        d = q1 - q0
        n = max(1, int(math.ceil(np.max(np.abs(d)) / min(step, STEP_SAFE))))
        self.noise_active = True
        try:
            for k in range(1, n + 1):
                self.step_to(q0 + d * k / n, grip)
        finally:
            self.noise_active = False
