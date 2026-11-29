from __future__ import annotations
import os
import numpy as np


def _f(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def install(ex, el) -> None:
    if getattr(ex, '_trayfast', False):
        return
    ex._trayfast = True
    P = ex.P
    orig = dict(do_goal=ex.do_goal, grasp=ex.grasp, lift=ex.lift, transit_to=ex.transit_to, release=ex.release)
    state = {'on': False, 'stand': False}

    def do_goal(ctl, sc, goal):
        seat = sc.seat(goal.seat) if goal.seat else None
        tray = os.environ.get('RCP_TRAYFAST', '0') == '1' and seat is not None and seat.kind == 'tray'
        state['on'] = tray and (not goal.pose)
        state['stand'] = tray and goal.pose == 'standing' and os.environ.get('RCP_TRAYFAST_STAND', '0') == '1'
        try:
            return orig['do_goal'](ctl, sc, goal)
        finally:
            state['on'] = state['stand'] = False

    def grasp(ctl, sc, name, p_grasp, R_grasp, width, pre_open=0.025):
        if not (state['on'] or state['stand']):
            return orig['grasp'](ctl, sc, name, p_grasp, R_grasp, width, pre_open)
        g_open = min(1.0, ex.g_for_gap(width + min(pre_open, _f('TF_PREMARGIN', pre_open))))
        up = -R_grasp[:, 2]
        ctl.phase(f'approach {name}')
        high = p_grasp + up * _f('TF_PRE', 0.06)
        if not ctl.goto(high, R_grasp, grip=g_open):
            return orig['grasp'](ctl, sc, name, p_grasp, R_grasp, width, pre_open)
        ctl.phase(f'descend {name}')
        slow = _f('TF_SLOWZ', 0.015)
        early = _f('TF_CLOSE_EARLY', 0) == 1
        ctl.line(p_grasp + up * slow, R_grasp, vmax=_f('TF_VDOWN', 0.5), grip=g_open)
        ctl.line(p_grasp, R_grasp, vmax=_f('TF_VTOUCH', 0.15), grip=0.0 if early else g_open)
        ctl.settle(tol=0.003, max_n=int(_f('TF_SETTLE', 6)), grip=0.0 if early else None)
        ctl.phase(f'close {name}')
        prev, still = ex.gripper_meas(ctl), 0
        for i in range(int(_f('TF_CLOSEMAX', 10))):
            ctl.hold(1, grip=0.0)
            g = ex.gripper_meas(ctl)
            still = still + 1 if abs(g - prev) < 0.004 else 0
            prev = g
            if still >= int(_f('TF_STILL', 2)) and i >= int(_f('TF_CLOSEMIN', 2)):
                break
        if prev < 0.08:
            raise el.ExpertFailure(f'empty grasp on {name} (gripper {prev:.3f})')

    def lift(ctl, dz, v=None):
        if not state['on']:
            return orig['lift'](ctl, dz, v)
        orig['lift'](ctl, _f('TF_LIFT', 0.02), P.v_free)

    def transit_to(ctl, p_goal, R_goal, z_travel, grip=None):
        if not state['on']:
            return orig['transit_to'](ctl, p_goal, R_goal, z_travel, grip)
        p, R = ctl.cmd_pose()
        goal = np.asarray(p_goal, float).copy()
        z_top = max(z_travel, goal[2])
        goal[2] = min(z_top, goal[2] + _f('TF_DROP', 1.0))
        if p[2] < z_top - 0.001:
            ctl.line(np.array([p[0], p[1], z_top]), R, vmax=P.v_free, grip=grip)
        ctl.line(np.array([goal[0], goal[1], z_top]), R_goal, vmax=P.v_free, grip=grip)
        if goal[2] < z_top - 0.001:
            ctl.line(goal, R_goal, vmax=_f('TF_VDESC', 0.5), grip=grip)

    def release(ctl, width_open=0.6):
        if not state['on']:
            return orig['release'](ctl, width_open)
        w = _f('TF_OPENW', width_open)
        if w < 0:
            w = min(1.0, ex.gripper_meas(ctl) - w)
        ctl.hold(int(_f('TF_OPEN', 4)), grip=w)

    import mujoco
    Ctl = el.Ctl
    orig_jm, orig_follow = Ctl.joint_move, Ctl._follow

    def flange_speed(kin, q, dq):
        sd = kin._sd
        sd.qpos[:6] = q
        mujoco.mj_kinematics(kin.m, sd)
        mujoco.mj_comPos(kin.m, sd)
        mujoco.mj_jacBody(kin.m, sd, kin._jf, None, kin._flange)
        return float(np.linalg.norm(kin._jf[:, kin._dofs] @ dq)) / 0.05

    def fast_ok(ctl):
        if state['on'] and _f('TF_FULLRATE', 1) == 1:
            return True
        return os.environ.get('RCP_FULLRATE', '0') == '1' and (not ctl.env._contact_parts())

    def joint_move(self, q1, grip=None, step=el.STEP_SAFE):
        if step < el.STEP_SAFE or not fast_ok(self):
            return orig_jm(self, q1, grip, step)
        cap = _f('TF_VCAP', 0.45)
        q1 = np.asarray(q1, float)
        for _ in range(400):
            cur = self.env.target.copy()
            d = q1 - cur
            m = float(np.max(np.abs(d)))
            if m < 1e-9:
                return
            dq = d * min(1.0, el.STEP_SAFE / m)
            for _i in range(3):
                v = flange_speed(self.kin, cur + dq, dq)
                if v <= cap:
                    break
                dq = dq * (0.98 * cap / v)
            self.step_to(cur + dq, grip)

    def _follow(self, qs, vmax, grip, final_tol, wmax):
        if vmax < 0.5 or not fast_ok(self):
            return orig_follow(self, qs, vmax, grip, final_tol, wmax)
        cap = _f('TF_VCAP', 0.45)
        i, n = (-1, len(qs))
        R_prev = self.kin.fk(self.env.target)[1]
        for _guard in range(4 * n + 200):
            cur = self.env.target
            j = i
            while j + 1 < n:
                cand = qs[j + 1]
                dq = cand - cur
                if np.max(np.abs(dq)) > el.STEP_SAFE or flange_speed(self.kin, cand, dq) > cap:
                    break
                if el.rot_angle(self.kin.fk(cand)[1], R_prev) > wmax * 0.05:
                    break
                j += 1
            tgt = qs[min(j + 1, n - 1)] if j == i else qs[j]
            self.step_to(tgt, grip)
            R_prev = self.kin.fk(self.env.target)[1]
            i = j
            if i >= n - 1 and np.max(np.abs(qs[-1] - self.env.target)) <= final_tol:
                return

    Ctl.joint_move, Ctl._follow = joint_move, _follow
    for k, v in dict(do_goal=do_goal, grasp=grasp, lift=lift, transit_to=transit_to, release=release).items():
        setattr(ex, k, v)
