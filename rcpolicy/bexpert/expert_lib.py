from __future__ import annotations
import copy
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
_b = Path(__file__).resolve().parents[2] / 'reality-check-contestant-pack' / 'reality-check-practice' / 'engine'
if str(_b) not in sys.path:
    sys.path.insert(0, str(_b))
import mujoco
import numpy as np
from rc_engine.embodiment import HOME_Q
from rc_engine.schema import JointDelta
from rc_engine.tasks.tabletop import TabletopEnv
_a = 0.05
_c = 0.012
_d = 0.05
STEP_SAFE = 0.049

class EpisodeDone(Exception):
    pass

class ExpertFailure(Exception):
    pass

def _f(R_target: np.ndarray, R: np.ndarray) -> np.ndarray:
    Re = R_target @ R.T
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, Re.ravel())
    if q[0] < 0:
        q = -q
    v = q[1:]
    s = np.linalg.norm(v)
    if s < 1e-12:
        return np.zeros(3)
    _i = 2 * math.atan2(s, q[0])
    return v / s * _i

def rot_angle(R1: np.ndarray, R2: np.ndarray) -> float:
    return float(np.linalg.norm(_f(R1, R2)))

def axis_angle_R(axis: np.ndarray, ang: float) -> np.ndarray:
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    q = np.zeros(4)
    mujoco.mju_axisAngle2Quat(q, axis, ang)
    _j = np.zeros(9)
    mujoco.mju_quat2Mat(_j, q)
    return _j.reshape(3, 3)

def _g(R0: np.ndarray, R1: np.ndarray, t: float) -> np.ndarray:
    v = _f(R1, R0)
    a = np.linalg.norm(v)
    if a < 1e-09:
        return R1.copy()
    return axis_angle_R(v / a, a * t) @ R0

def topdown_R(yaw: float, tilt_axis: np.ndarray | None=None, tilt: float=0.0) -> np.ndarray:
    y = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    z = np.array([0.0, 0.0, -1.0])
    x = np.cross(y, z)
    _k = np.column_stack([x, y, z])
    if tilt:
        _k = axis_angle_R(tilt_axis, tilt) @ _k
    return _k

def _h(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi

def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi

class Kin:

    def __init__(self, env: TabletopEnv):
        self.env = env
        if getattr(env, '_kin_model_src', None) is not env.model:
            _l = copy.copy(env.model)
            fixture = env.model.body('fixture').id
            self.fixture_geom = np.array([env.model.geom_bodyid[g] == fixture for g in range(env.model.ngeom)])
            _l.geom_margin[self.fixture_geom] = _c
            env._kin_model, env._kin_model_src, env._kin_fixture_geom = (_l, env.model, self.fixture_geom)
        self.fixture_geom = env._kin_fixture_geom
        self.m = env._kin_model
        self.d = mujoco.MjData(self.m)
        self.site = env.tip
        self.lo = env.ctrl_range[:6, 0].copy()
        self.hi = env.ctrl_range[:6, 1].copy()
        m = self.m
        robot_root = m.body_rootid[m.body('base_link').id]
        self.robot_geom = np.array([m.body_rootid[m.geom_bodyid[g]] == robot_root for g in range(m.ngeom)])
        part_bodies = set(env.part_body.values())
        self.part_geom = np.array([m.geom_bodyid[g] in part_bodies for g in range(m.ngeom)])
        self.pad_geoms = {g for g in range(m.ngeom) if m.geom(g).name.endswith('pad1')}
        self.gripper_geom = np.array([(m.body(m.geom_bodyid[g]).name or '').startswith('gripper/') for g in range(m.ngeom)])
        self.jacp = np.zeros((3, m.nv))
        self.jacr = np.zeros((3, m.nv))
        self.held = None
        self.held_ok: set = set()
        self.held_strict = False

    def sync(self) -> None:
        self.d.qpos[:] = self.env.data.qpos
        self.d.mocap_pos[:] = self.env.data.mocap_pos
        self.d.mocap_quat[:] = self.env.data.mocap_quat
        self.d.qvel[:] = 0

    def fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.d.qpos[:6] = q
        mujoco.mj_kinematics(self.m, self.d)
        return (self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy())

    def ik(self, p: np.ndarray, R: np.ndarray, q0: np.ndarray, iters: int=60, tol: float=0.0001, w_rot: float=0.3) -> tuple[np.ndarray, float]:
        q = np.array(q0, float)
        _p = 0.001
        _o = 1000000000.0
        for _ in range(iters):
            self.d.qpos[:6] = q
            mujoco.mj_kinematics(self.m, self.d)
            mujoco.mj_comPos(self.m, self.d)
            _q = self.d.site_xpos[self.site]
            _n = self.d.site_xmat[self.site].reshape(3, 3)
            ep = p - _q
            er = _f(R, _n)
            _o = float(np.linalg.norm(ep) + w_rot * np.linalg.norm(er))
            if np.linalg.norm(ep) < tol and np.linalg.norm(er) < tol * 10:
                break
            mujoco.mj_jacSite(self.m, self.d, self.jacp, self.jacr, self.site)
            _m = np.vstack([self.jacp[:, :6], self.jacr[:, :6]])
            e = np.concatenate([ep, er])
            dq = _m.T @ np.linalg.solve(_m @ _m.T + _p * np.eye(6), e)
            n = np.max(np.abs(dq))
            if n > 0.3:
                dq *= 0.3 / n
            q = np.clip(q + dq, self.lo, self.hi)
        self.d.qpos[:6] = q
        mujoco.mj_kinematics(self.m, self.d)
        _q = self.d.site_xpos[self.site]
        _n = self.d.site_xmat[self.site].reshape(3, 3)
        err = float(np.linalg.norm(p - _q) + 0.05 * np.linalg.norm(_f(R, _n)))
        return (q, err)

    def contacts(self, q: np.ndarray, grip_q: float | None=None, ignore_parts: bool=True, clearance: bool=False) -> list[tuple[str, str, float]]:
        self.sync()
        self.d.qpos[:6] = q
        _w = None
        if self.held is not None:
            name, _x, _r = self.held
            mujoco.mj_kinematics(self.m, self.d)
            _y = self.d.site_xpos[self.site].copy()
            _s = self.d.site_xmat[self.site].reshape(3, 3).copy()
            _t = int(self.env.part_qpos[name])
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, (_s @ _r).ravel())
            self.d.qpos[_t:_t + 3] = _y + _s @ _x
            self.d.qpos[_t + 3:_t + 7] = quat
            _w = self.env.part_body[name]
        mujoco.mj_forward(self.m, self.d)
        out = []
        for c in self.d.contact[:self.d.ncon]:
            _u, _v = (int(c.geom1), int(c.geom2))
            h1 = _w is not None and self.m.geom_bodyid[_u] == _w
            h2 = _w is not None and self.m.geom_bodyid[_v] == _w
            _z, _0 = (self.robot_geom[_u] or h1, self.robot_geom[_v] or h2)
            if _z and _0:
                if h1 or h2:
                    continue
                if not (self.gripper_geom[_u] and self.gripper_geom[_v]) and c.dist < -0.001:
                    out.append((self.m.geom(_u).name, self.m.geom(_v).name, float(c.dist)))
                continue
            if not (_z or _0):
                continue
            other = _v if _z else _u
            if (h1 or h2) and (not self.part_geom[other] and (not self.held_strict) or self.m.geom_bodyid[other] in self.held_ok):
                continue
            if ignore_parts and self.part_geom[other] and (_w is None):
                continue
            limit = _c - 0.002 if clearance and self.fixture_geom[other] and (not (h1 or h2)) else -0.001
            if c.dist < limit:
                out.append((self.m.geom(_u).name, self.m.geom(_v).name, float(c.dist)))
        return out

@dataclass
class _e:
    steps: int = 0
    clamped: int = 0
    phases: list = field(default_factory=list)

class Ctl:

    def __init__(self, env: TabletopEnv, on_step=None, max_steps: int=1200):
        self.env = env
        self.kin = Kin(env)
        self.grip = 1.0
        self.on_step = on_step
        self.max_steps = max_steps
        self.log = _e()
        self.last = None
        self.done = False
        self.last_goto = None
        self.noise_std = 0.0
        self.noise_active = False
        self.noise_rng = np.random.default_rng(0)
        self.last_clean = None

    @property
    def q(self) -> np.ndarray:
        return self.env.target.copy()

    def tcp(self) -> tuple[np.ndarray, np.ndarray]:
        d = self.env.data
        return (d.site_xpos[self.env.tip].copy(), d.site_xmat[self.env.tip].reshape(3, 3).copy())

    def cmd_pose(self) -> tuple[np.ndarray, np.ndarray]:
        return self.kin.fk(self.q)

    def phase(self, name: str) -> None:
        self.log.phases.append((self.env.step_count, name))

    def step_to(self, q_des: np.ndarray, grip: float | None=None) -> None:
        if grip is not None:
            self.grip = float(np.clip(grip, 0.0, 1.0))
        delta = np.clip(np.asarray(q_des) - self.env.target, -STEP_SAFE, STEP_SAFE)
        self.last_clean = (self.env.target + delta, self.grip)
        if self.noise_std > 0 and self.noise_active:
            delta = np.clip(delta + self.noise_rng.normal(0.0, self.noise_std, 6), -_d, _d)
        action = JointDelta([float(x) for x in delta], self.grip)
        if self.on_step is not None:
            self.on_step('pre', action)
        _1 = self.env.step(action)
        self.last = _1
        self.log.steps += 1
        if self.on_step is not None:
            self.on_step('post', _1)
        if _1.done:
            self.done = True
            raise EpisodeDone()

    def hold(self, n: int, grip: float | None=None) -> None:
        for _ in range(n):
            self.step_to(self.env.target, grip)

    def settle(self, tol: float=0.002, max_n: int=30, grip: float | None=None) -> None:
        for _ in range(max_n):
            if np.max(np.abs(self.env.data.qpos[:6] - self.env.target)) < tol:
                return
            self.step_to(self.env.target, grip)

    def servo(self, q_des: np.ndarray | None=None, tol: float=0.0015, max_n: int=30, gain: float=0.6, grip: float | None=None) -> float:
        q_des = self.env.target.copy() if q_des is None else np.asarray(q_des, float).copy()
        _2 = self.env.target.copy()
        err = float('inf')
        for _ in range(max_n):
            e = q_des - self.env.data.qpos[:6]
            err = float(np.max(np.abs(e)))
            if err < tol:
                break
            _2 = _2 + gain * e * (np.abs(self.env.data.qvel[:6]).max() < 0.05)
            _2 = np.clip(_2, q_des - 0.12, q_des + 0.12)
            self.step_to(_2, grip)
        self.servo_offset = self.env.target - q_des
        return err

    def plan_line(self, p1: np.ndarray, R1: np.ndarray, q0: np.ndarray | None=None, res_lin: float=0.004, res_ang: float=0.03) -> list[np.ndarray]:
        q0 = self.q if q0 is None else q0
        _7, _4 = self.kin.fk(q0)
        _6 = float(np.linalg.norm(p1 - _7))
        _5 = rot_angle(R1, _4)
        n = max(1, int(math.ceil(max(_6 / res_lin, _5 / res_ang))))
        _8, q = ([], q0)
        for i in range(1, n + 1):
            t = i / n
            p = _7 + t * (p1 - _7)
            _3 = _g(_4, R1, t)
            q, err = self.kin.ik(p, _3, q)
            if err > 0.005:
                raise ExpertFailure(f'IK failed on line at t={t:.2f}: err {err:.4f}')
            _8.append(q)
        return _8

    def follow(self, qs: list[np.ndarray], vmax: float=0.5, grip: float | None=None, final_tol: float=0.0001, wmax: float=3.0) -> None:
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
        i, n = (-1, len(qs))
        _db, _9 = self.kin.fk(self.env.target)
        for _bb in range(4 * n + 200):
            cur = self.env.target
            j = i
            while j + 1 < n:
                _cb = qs[j + 1]
                if np.max(np.abs(_cb - cur)) > STEP_SAFE:
                    break
                _eb, _ab = self.kin.fk(_cb)
                if np.linalg.norm(_eb - _db) > vmax * _a or rot_angle(_ab, _9) > wmax * _a:
                    break
                j += 1
            _fb = qs[min(j + 1, n - 1)] if j == i else qs[j]
            self.step_to(_fb, grip)
            _db, _9 = self.kin.fk(self.env.target)
            i = j
            if i >= n - 1 and np.max(np.abs(qs[-1] - self.env.target)) <= final_tol:
                return

    def line(self, p1, R1, vmax=0.5, grip=None, wmax=3.0) -> None:
        _gb = self.plan_line(np.asarray(p1, float), R1)
        self.follow(_gb, vmax, grip, wmax=wmax)

    def goto(self, p: np.ndarray, R: np.ndarray, grip=None, check_parts: bool=True, n_check: int=10, ignore: tuple=(), step: float=STEP_SAFE) -> bool:
        q0 = self.env.target.copy()
        seeds = [q0, np.array(HOME_Q)]
        if self.last_goto is not None:
            seeds.append(self.last_goto)
        best, _hb = (None, 1000000000.0)
        for s in seeds:
            q, err = self.kin.ik(np.asarray(p, float), R, s, iters=150)
            if err > 0.002:
                continue
            q[5] = q0[5] + _h(q[5] - q0[5])
            _ib = float(np.max(np.abs(q - q0)))
            if _ib < _hb and (not self.collides(q, check_parts, ignore)):
                best, _hb = (q, _ib)
        if best is None:
            return False
        self.kin.held_strict = True
        try:
            for t in np.linspace(0, 1, max(n_check, 16))[1:-1]:
                if self.collides(q0 + t * (best - q0), check_parts, ignore, clearance=True):
                    return False
        finally:
            self.kin.held_strict = False
        self.last_goto = best.copy()
        self.joint_move(best, grip, step)
        return True

    def collides(self, q: np.ndarray, check_parts: bool, ignore: tuple=(), clearance: bool=False) -> bool:
        hits = self.kin.contacts(q, ignore_parts=not check_parts, clearance=clearance)
        hits = [h for h in hits if not any((n in h[0] or n in h[1] for n in ignore))]
        return bool(hits)

    def joint_move(self, q1: np.ndarray, grip=None, step: float=STEP_SAFE) -> None:
        q0 = self.env.target.copy()
        d = q1 - q0
        n = max(1, int(math.ceil(np.max(np.abs(d)) / min(step, STEP_SAFE))))
        self.noise_active = True
        try:
            for k in range(1, n + 1):
                self.step_to(q0 + d * k / n, grip)
        finally:
            self.noise_active = False
