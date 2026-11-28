"""E3: part-centric final approach for the Track C twin agent.

After the grasp and lift, before the transit to a fixture seat (bolt -> hole, nut -> pocket), the agent stops the
open-loop plan, estimates the held part's pose in the hand (oracle from the engine, or the wrist camera), rebuilds
the twin WITH the part held at that pose and re-plans the place with Track B's expert. B's insert_bolt / place_nut
read the in-hand pose from the twin, so the new plan puts the PART on the seat axis, not the gripper.

Mode (env E3_MODE): off (= Track C), oracle (true in-hand pose: upper bound), cam (wrist-camera estimate).
"""
from __future__ import annotations

import copy
import math
import os
import time

import mujoco
import numpy as np

from rcpolicy import geometry as G
from rcpolicy.agent import OBS, Agent
from rcpolicy.motion import IKError
from rcpolicy.robot import TABLE_Z
from rcpolicy.twin import BASE_Z, Checkpoint, generic_expert, safe_name

FIXTURE_SEATS = ("bore_m16", "bore_m24", "bore_m30", "hex_m24", "hex_m30", "hex_m36")


class E3Agent(Agent):
    mode = os.environ.get("E3_MODE", "oracle")
    truth = None  # oracle: callable -> sim.truth(env)
    estimator = None  # cam: callable(agent, obs, name, part_state) -> (pos, rot) base frame, or None
    stats: list

    def _start(self, obs):
        super()._start(obs)
        self.stats = []
        self._replanned = set()

    # --------------------------------------------------------------- held re-plan
    def _held_env(self, world, name, pos, rot, pr, step, snap):
        """The twin as it was at the stop point (its own simulated grasp), with the held part moved to the
        estimated in-hand pose (relative to the TCP), settled with the fingers still closing."""
        env = snap["env"]
        d, m = env.data, env.model
        for k in ("qpos", "qvel", "act", "ctrl", "mocap_pos", "mocap_quat"):
            getattr(d, k)[:] = snap[k]
        d.time = snap["time"]
        env.target, env.q_cmd = snap["target"].copy(), snap["q_cmd"].copy()
        env.step_count, env.hold = int(step), snap["hold"]
        env._first_met = list(snap["first_met"])
        mujoco.mj_forward(m, d)
        sn = snap["names"][name]
        self._snap_names = snap["names"]
        # in-hand pose (gripperframe) of the real part
        q = np.asarray(pr["joint_pos"], float)
        pt, Rt = self.robot.tcp(q)
        p_l = Rt.T @ (np.asarray(pos, float) - pt)
        R_l = Rt.T @ np.asarray(rot, float)
        pg, Rg = d.site_xpos[env.tip].copy(), d.site_xmat[env.tip].reshape(3, 3).copy()
        p0, R0 = env.part_pose(sn)
        twin_l = Rg.T @ (p0 - pg)
        new_p, new_R = pg + Rg @ p_l, Rg @ R_l
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, new_R.reshape(9))
        env._set_part(d, sn, new_p, quat)
        qa = d.qpos[:6].copy()
        for _ in range(60):
            d.qpos[:6] = qa
            d.qvel[:6] = 0
            mujoco.mj_step(m, d)
        d.qpos[:6] = qa
        d.qvel[:6] = 0
        mujoco.mj_forward(m, d)
        env._refresh_scene_kinematics()
        p1, _R1 = env.part_pose(sn)
        self._last_dl = dict(twin_vs_real_mm=np.round((twin_l - p_l) * 1000, 1).tolist(),
                             settle_mm=round(float(np.linalg.norm(p1 - new_p)) * 1000, 1))
        return env, sn

    def _held_plan(self, env, sn, seat):
        tw = self.twin
        el, ex = tw.el, tw.ex
        actions, pred = [], []

        def on_step(kind, x):
            if kind == "pre":
                actions.append((list(x.values), float(x.gripper)))
            else:
                pred.append((x.obs.joint_pos.copy(), float(x.obs.gripper), env.target.copy()))

        ctl = el.Ctl(env, on_step=on_step, max_steps=1200)
        ctl.grip = 0.0
        rest = generic_expert(ex, el, checkpoints=True)
        sc = ex.Scene(env)
        if not ex.holding(ctl, sn):
            return None
        ok, err = True, None
        snaps = {}
        orig, phase = snap_phase(el, snaps, self._snap_names)
        el.Ctl.phase = phase
        try:
            if seat.startswith("bore"):
                ex.insert_bolt(ctl, sc, sn, seat)
            else:
                ex.place_nut(ctl, sc, sn, seat)
            rest(ctl)
        except el.EpisodeDone:
            pass
        except Checkpoint as exc:
            ctl.hold(4, grip=1.0)
            return dict(actions=actions, pred=pred, ok=True, err=None, success=False, checkpoint=str(exc),
                        phases=ctl.log.phases)
        except Exception as exc:  # noqa: BLE001
            ok, err = False, repr(exc)
        finally:
            el.Ctl.phase = orig
        success = bool(ctl.last is not None and ctl.last.success)
        g = next((g for g in env.task.goals if g.part == sn), None)
        seated = bool(g is not None and env._goal_ok(g))
        return dict(actions=actions, pred=pred, ok=ok, err=err, success=success, seated=seated,
                    phases=ctl.log.phases, snaps=snaps)

    def _estimate(self, obs, name):
        if self.mode == "oracle" and self.truth is not None:
            t = self.truth()
            # truth names are engine names; the perceiver's names may differ: match by nearest same-type part
            st = self.world.parts[name]
            best, bd = None, 1e9
            for n, v in t["parts"].items():
                if v["part_id"] != st.part_id:
                    continue
                dd = float(np.linalg.norm(np.asarray(v["pos"]) - st.pos))
                if dd < bd:
                    best, bd = v, dd
            if best is None:
                return None
            return np.asarray(best["pos"]), np.asarray(best["rot"])
        if self.mode == "cam" and self.estimator is not None:
            r = yield from self.estimator(self, obs, name, self.world.parts[name])
            return r
        return None

    def _stop_points(self, plan, step0, world):
        """{plan index: (perceived part name, seat)} at the start of each transit to a fixture seat."""
        if self.mode == "off":
            return {}
        inv = {safe_name(n): n for n in world.parts}
        seat_of = dict(world.goals)
        out = {}
        for s, ph in plan.get("phases", []):
            if not ph.startswith("transit "):
                continue
            sn = ph[len("transit "):]
            n = inv.get(sn)
            if n is None or n in self._replanned or seat_of.get(n) not in FIXTURE_SEATS:
                continue
            idx = s - step0
            if 0 < idx < len(plan["actions"]):
                out[idx] = (n, seat_of[n])
        return out

    # --------------------------------------------------------------- twin script with stops
    def twin_script(self, obs):
        world = yield from self._init_world(obs)
        self.world = world
        tried = set()
        pressed = False
        for attempt in range(8):
            if not world.goals:
                if pressed:
                    return
                yield from self.press_seats(world)
                pressed = True
                world = yield from self._init_world((yield OBS))
                self.world = world
                continue
            for gi, (pname, seat) in enumerate(list(world.goals)):
                if pname in world.parts and hasattr(self.perceiver, "refine"):
                    st = yield from self.perceiver.refine(self, world.parts[pname])
                    world.parts[pname] = st
                    if st.extra.get("retyped_from") and seat in G.SEAT_PART:
                        world.goals[gi] = (pname, G.PART_SEAT[st.part_id])
            if any(seat == "on" for _n, seat in world.goals):
                bolts = [n for n, p in world.parts.items() if p.part_id.startswith("bolt") and not p.extra.get("on_fixture")]
                if bolts:
                    b = max(bolts, key=lambda n: G.KIT[world.parts[n].part_id]["L"])
                    st = yield from self.perceiver.refine(self, world.parts[b], force="standing")
                    st = yield from self.perceiver.refine(self, st, force="standing")
                    k = G.KIT[st.part_id]
                    tot = k["L"] + k["hh"]
                    st.rot = np.array([[0, 0, 1.0], [0, 1.0, 0], [-1.0, 0, 0]])
                    st.pos = np.array([st.pos[0], st.pos[1], TABLE_Z + 0.5 * tot])
                    st.extra["pose"] = "standing"
                    world.parts[b] = st
            obs = yield OBS
            step0 = obs.get("step", 0)
            plan = self._twin_plan(world, obs["proprio"], step0, tried)
            if plan is None:
                return
            diverged = yield from self._execute(plan, step0, world)
            p, R = self.motion.pose()
            yield self.motion.hold(4, grip=1.0)
            try:
                yield self.motion.line(p + np.array([0, 0, 0.10]), R, vmax=0.6, grip=1.0)
            except IKError:
                pass
            world = yield from self._init_world((yield OBS))
            self.world = world

    def _execute(self, plan, step0, world):
        while True:
            acts, pred = plan["actions"], plan["pred"]
            stops = self._stop_points(plan, step0, world)
            checks = set()
            for k in range(1, len(acts)):
                if acts[k][1] < 0.05 and acts[k - 1][1] >= 0.05:
                    checks.add(min(len(acts), k + 8))
            i = 0
            replan = None
            while i < len(acts):
                n = min(16, len(acts) - i)
                nxt = [c for c in list(checks) + list(stops) if i < c <= i + n]
                if nxt:
                    n = min(nxt) - i
                chunk = acts[i:i + n]
                for d, g in chunk:
                    self.motion._act(self.motion.target + np.asarray(d), g)
                self.motion.target = pred[i + n - 1][2].copy()
                yield chunk
                i += n
                obs = yield OBS
                q = np.array(obs["proprio"]["joint_pos"])
                g = obs["proprio"]["gripper"]
                qp, gp, _t = pred[i - 1]
                tol_g = 0.06 if i in checks else 0.1
                if abs(g - gp) > tol_g or np.max(np.abs(q - qp)) > 0.08:
                    self.log(f"[e3] diverged at plan step {i}")
                    return True
                if i in stops:
                    name, seat = stops[i]
                    self._replanned.add(name)
                    t0 = time.time()
                    est = yield from self._estimate(obs, name)
                    if est is None:
                        continue
                    obs = yield OBS
                    snap = plan.get("snaps", {}).get(i + step0)
                    if snap is None:
                        continue
                    env, sn = self._held_env(world, name, est[0], est[1], obs["proprio"], obs.get("step", 0), snap)
                    new = self._held_plan(env, sn, seat)
                    rec = dict(name=name, seat=seat, t=round(time.time() - t0, 2),
                               ok=None if new is None else new["ok"], err=None if new is None else new.get("err"), seated=None if new is None else new.get("seated"),
                               old_left=len(acts) - i, dl=getattr(self, '_last_dl', None), new=None if new is None else len(new["actions"]))
                    self.stats.append(rec)
                    self.log(f"[e3] held re-plan {rec}")
                    if new is not None and new["actions"] and (new.get("seated") or new["success"]):
                        replan = new
                        step0 = obs.get("step", 0)
                        break
            if replan is None:
                return False
            plan = replan


def snap_phase(el, snaps, names):
    orig = el.Ctl.phase

    def phase(ctl, name):
        orig(ctl, name)
        if name.startswith("transit "):
            d = ctl.env.data
            snaps[ctl.env.step_count] = dict(
                env=ctl.env, names=names, qpos=d.qpos.copy(), qvel=d.qvel.copy(), act=d.act.copy(),
                ctrl=d.ctrl.copy(), mocap_pos=d.mocap_pos.copy(), mocap_quat=d.mocap_quat.copy(), time=d.time,
                target=ctl.env.target.copy(), q_cmd=ctl.env.q_cmd.copy(), step_count=ctl.env.step_count,
                hold=ctl.env.hold, first_met=list(ctl.env._first_met))
    return orig, phase


class E3Twin:
    """Wraps a Track C Twin: plan() also snapshots the twin state at each phase start (for the held re-plan)."""

    def __init__(self, twin):
        self.t = twin
        self.el, self.ex, self.log = twin.el, twin.ex, twin.log

    def build(self, *a, **k):
        env, names = self.t.build(*a, **k)
        self._names = {n: sn for n, sn in names.items()} if names else {}
        return env, names

    def plan(self, env, expert_fn):
        el = self.el
        snaps = {}
        names = dict(self._names)
        orig, phase = snap_phase(el, snaps, names)
        el.Ctl.phase = phase
        try:
            plan = self.t.plan(env, expert_fn)
        finally:
            el.Ctl.phase = orig
        plan["snaps"] = snaps
        return plan
