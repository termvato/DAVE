"""Code-as-policy agent: a generator script of skills over an estimated world state.

The script yields lists of actions ((delta6, grip) tuples) or OBS to ask for a fresh observation.
`Agent.act(obs)` advances the script and returns up to 16 actions.
"""
from __future__ import annotations

import math
import traceback

import numpy as np

from . import geometry as G
from . import gripper as GR
from .motion import IKError, Motion, topdown_R, wrap
from .robot import HOME_Q, TABLE_Z, Robot

OBS = "__obs__"
MAX_CHUNK = 16


class Agent:
    def __init__(self, robot: Robot, perceiver, log=print) -> None:
        self.robot = robot
        self.motion = Motion(robot)
        self.perceiver = perceiver
        self.log = log
        self.gen = None
        self.buf: list = []
        self.waiting = False
        self.finished = False
        self.episode = None
        self.obs = None

    # ------------------------------------------------------------------ driver
    def act(self, obs: dict) -> list:
        ep = obs.get("episode_id")
        if self.gen is None or obs.get("step", 0) == 0 and ep != self.episode or ep != self.episode:
            self._start(obs)
        self.obs = obs
        if self.waiting:
            self.waiting = False
            self._advance(obs)
        while len(self.buf) < MAX_CHUNK and not self.waiting and not self.finished:
            self._advance(None)
        if not self.buf:
            # script asked for an observation before producing anything: give it this one
            if self.waiting:
                self.waiting = False
                self._advance(obs)
                while len(self.buf) < MAX_CHUNK and not self.waiting and not self.finished:
                    self._advance(None)
        if not self.buf:
            self.buf = self.motion.hold(1)
        out, self.buf = self.buf[:MAX_CHUNK], self.buf[MAX_CHUNK:]
        return out

    def _start(self, obs: dict) -> None:
        self.episode = obs.get("episode_id")
        self.motion.reset()
        self.buf, self.waiting, self.finished = [], False, False
        self.gen = self._safe_script(obs)
        self._primed = False

    def _advance(self, value) -> None:
        try:
            if not self._primed:
                self._primed = True
                item = next(self.gen)
            else:
                item = self.gen.send(value)
        except StopIteration:
            self.finished = True
            return
        if isinstance(item, str) and item == OBS:
            self.waiting = True
        elif item:
            self.buf.extend(item)

    def _safe_script(self, obs):
        try:
            yield from self.script(obs)
        except Exception as exc:  # noqa: BLE001 - never crash the policy server
            self.log(f"[agent] script error: {exc!r}\n{traceback.format_exc()}")
        while True:
            yield self.motion.hold(MAX_CHUNK)

    # ------------------------------------------------------------------ helpers
    def wait_obs(self):
        obs = yield OBS
        return obs

    def settle(self, max_steps: int = 20, tol: float = 0.003):
        """Hold until the measured joints are within tol of the commanded target."""
        for _ in range(max_steps // 2):
            obs = yield OBS
            q = np.array(obs["proprio"]["joint_pos"])
            if np.max(np.abs(q - self.motion.target)) < tol:
                return obs
            yield self.motion.hold(2)
        obs = yield OBS
        return obs

    def grip_yaw(self, desired: float) -> float:
        """Finger-axis yaw equivalent (mod pi) closest to the current finger yaw."""
        _p, R = self.motion.pose()
        cur = math.atan2(R[1, 1], R[0, 1])
        best = desired
        for k in (-2, -1, 0, 1, 2):
            c = desired + k * math.pi
            if abs(wrap(c - cur)) < abs(wrap(best - cur)) or k == 0 and False:
                best = c
        # keep the angle continuous with the current one
        return cur + wrap(best - cur)

    def _init_world(self, obs):
        w = self.perceiver.initial(self, obs)
        if hasattr(w, "__next__"):
            w = yield from w
        return w

    # ------------------------------------------------------------------ twin mode
    twin = None  # set to a twin.Twin to plan with Track B's expert inside a perceived-scene twin

    def twin_script(self, obs):
        from .twin import generic_expert
        world = yield from self._init_world(obs)
        self.world = world
        for pname, _seat in world.goals:
            if pname in world.parts and hasattr(self.perceiver, "refine"):
                world.parts[pname] = yield from self.perceiver.refine(self, world.parts[pname])
        for attempt in range(4):
            obs = yield OBS
            pr = obs["proprio"]
            env, names = self.twin.build(world, pr["joint_pos"], pr["gripper"], self.motion.target, obs.get("step", 0))
            if env is None:
                self.log("[agent] twin: no supported goals")
                return
            plan = self.twin.plan(env, generic_expert(self.twin.ex, self.twin.el))
            self.log(f"[agent] twin plan {len(plan['actions'])} steps, twin success {plan['success']}, err {plan['err']}")
            acts, pred = plan["actions"], plan["pred"]
            i = 0
            diverged = False
            while i < len(acts):
                n = min(16, len(acts) - i)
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
                if abs(g - gp) > 0.1 or np.max(np.abs(q - qp)) > 0.08:
                    self.log(f"[agent] diverged at plan step {i}: grip {g:.2f} vs {gp:.2f}, dq {np.max(np.abs(q - qp)):.3f}")
                    diverged = True
                    break
            if not diverged:
                self.log("[agent] plan finished but episode continues: re-survey")
            # recover: open, lift, re-perceive
            p, R = self.motion.pose()
            yield self.motion.hold(4, grip=1.0)
            try:
                yield self.motion.line(p + np.array([0, 0, 0.10]), R, vmax=0.6, grip=1.0)
            except IKError:
                pass
            world = yield from self._init_world((yield OBS))
            self.world = world

    # ------------------------------------------------------------------ script
    def script(self, obs):
        if self.twin is not None:
            yield from self.twin_script(obs)
            return
        world = self.perceiver.initial(self, obs)
        if hasattr(world, "__next__"):
            world = yield from world
        self.world = world
        self.log(f"[agent] goals {world.goals}")
        for pname, seat_id in world.goals:
            part = world.parts[pname]
            if hasattr(self.perceiver, "refine"):
                part = yield from self.perceiver.refine(self, part)
                world.parts[pname] = part
            if seat_id not in G.seats(world.fixture):
                self.log(f"[agent] goal seat {seat_id} not supported yet")
                continue
            seat = G.seats(world.fixture)[seat_id]
            ok = yield from self.pick(part)
            if not ok:
                continue
            yield from self.place(part, seat)
        yield from self.retreat()

    def retreat(self):
        p, R = self.motion.pose()
        yield self.motion.line(p + np.array([0, 0, 0.08]), R, vmax=0.6, grip=1.0)

    # ------------------------------------------------------------------ pick
    def pick(self, part: G.PartState):
        k = G.KIT[part.part_id]
        if part.shape == "bolt":
            axis = part.rot[:, 0]
            if axis[2] < -0.95:  # standing on its head: grasp the shank near the top
                return (yield from self.pick_standing_bolt(part))
            if axis[2] < -0.3:  # leaning on its head against the block: grasp the shank below the tip
                return (yield from self.pick_leaning_bolt(part))
            s = 0.15 * (k["L"] + k["hh"])
            p = part.pos + axis * s
            width = k["d"]
            ax = np.array([axis[0], axis[1]])
            ax /= np.linalg.norm(ax) + 1e-9
            yaw = math.atan2(-ax[0], ax[1])  # finger axis perpendicular to bolt axis
            contact_z = TABLE_Z
        elif part.shape == "nut":
            yaw = math.atan2(part.rot[1, 0], part.rot[0, 0])  # flat normal along body x
            width = k["af"]
            p = part.pos.copy()
            contact_z = TABLE_Z
        else:
            yaw = 0.0
            width = k["od"]
            p = part.pos.copy()
            contact_z = TABLE_Z
        yaw = self.grip_yaw(yaw)
        R = topdown_R(yaw)
        o_pre = min(1.0, GR.opening_for_gap(width + 0.035))
        site_z = contact_z + GR.pad_bottom(width) + 0.003
        above = np.array([p[0], p[1], site_z + 0.12])
        try:
            yield self.motion.line(above, R, vmax=0.8, grip=o_pre)
            yield self.motion.line(np.array([p[0], p[1], site_z]), R, vmax=0.3, grip=o_pre)
        except IKError as exc:
            self.log(f"[agent] pick IK: {exc}")
            return False
        yield from self.settle()
        yield self.motion.hold(8, grip=0.0)
        obs = yield OBS
        g = obs["proprio"]["gripper"]
        self.log(f"[agent] grasp {part.name}: gripper {g:.3f} (expect gap {width*1000:.0f} mm)")
        yield self.motion.line(np.array([p[0], p[1], site_z + 0.15]), R, vmax=0.5, grip=0.0)
        self.held = dict(part=part, width=width, grasp_p=p, site_z=site_z, yaw=yaw)
        return True

    def pick_standing_bolt(self, part):
        k = G.KIT[part.part_id]
        tot = k["L"] + k["hh"]
        top = part.pos[2] + 0.5 * tot
        width = k["d"]
        yaw = self.grip_yaw(math.pi / 2)
        R = topdown_R(yaw)
        site_z = top - 0.025 + GR.depth_for_gap(width)
        p = part.pos
        o_pre = GR.opening_for_gap(width + 0.04)
        yield self.motion.line(np.array([p[0], p[1], site_z + 0.10]), R, vmax=0.8, grip=o_pre)
        yield self.motion.line(np.array([p[0], p[1], site_z]), R, vmax=0.3, grip=o_pre)
        yield from self.settle()
        yield self.motion.hold(8, grip=0.0)
        yield self.motion.line(np.array([p[0], p[1], site_z + 0.15]), R, vmax=0.5, grip=0.0)
        self.held = dict(part=part, width=width, grasp_p=p, site_z=site_z, yaw=yaw, standing=True)
        return True

    def pick_leaning_bolt(self, part):
        k = G.KIT[part.part_id]
        tot = k["L"] + k["hh"]
        a = part.rot[:, 0]
        down = min(0.045, 0.4 * tot)
        g = part.pos + a * (-0.5 * tot + down)
        width = k["d"]
        ax = np.array([a[0], a[1]])
        ax /= np.linalg.norm(ax) + 1e-9
        yaw = self.grip_yaw(math.atan2(-ax[0], ax[1]))
        R = topdown_R(yaw)
        site_z = g[2] + GR.depth_for_gap(width)
        o_pre = GR.opening_for_gap(width + 0.04)
        yield self.motion.line(np.array([g[0], g[1], site_z + 0.10]), R, vmax=0.8, grip=o_pre)
        yield self.motion.line(np.array([g[0], g[1], site_z]), R, vmax=0.3, grip=o_pre)
        yield from self.settle()
        yield self.motion.hold(8, grip=0.0)
        yield self.motion.line(np.array([g[0], g[1], site_z + 0.15]), R, vmax=0.5, grip=0.0)
        self.held = dict(part=part, width=width, grasp_p=g, site_z=site_z, yaw=yaw, standing=True)
        return True

    # ------------------------------------------------------------------ place
    def place(self, part: G.PartState, seat: G.Seat):
        if seat.kind == "tray":
            yield from self.place_tray(part, seat)
        else:
            self.log(f"[agent] place in {seat.kind} not implemented yet")
            yield from self.place_tray(part, G.seats(self.world.fixture)["tray"])

    def place_tray(self, part, seat):
        # bolts lie along the tray's long side (fixture y). The finger axis is perpendicular to the bolt axis.
        h = self.held
        if part.shape == "bolt" and not h.get("standing"):
            yaw = self.grip_yaw(seat.yaw)  # fixture x across the bolt
        else:
            yaw = h["yaw"]
        R = topdown_R(yaw)
        c = seat.xy
        z_drop = seat.top_z + 0.03 + (h["site_z"] - TABLE_Z)
        yield self.motion.line(np.array([c[0], c[1], z_drop + 0.05]), R, vmax=0.8, grip=0.0)
        yield self.motion.line(np.array([c[0], c[1], z_drop]), R, vmax=0.4, grip=0.0)
        yield from self.settle()
        yield self.motion.hold(6, grip=1.0)
        yield self.motion.line(np.array([c[0], c[1], z_drop + 0.10]), R, vmax=0.6, grip=1.0)
