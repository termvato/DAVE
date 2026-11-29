"""Code-as-policy agent: a generator script of skills over an estimated world state.

The script yields lists of actions ((delta6, grip) tuples) or OBS to ask for a fresh observation.
`Agent.act(obs)` advances the script and returns up to 16 actions.
"""
from __future__ import annotations

import math
import os
import traceback

import numpy as np

from . import geometry as G
from . import gripper as GR
from .motion import IKError, Motion, topdown_R, wrap
from .robot import HOME_Q, TABLE_Z, Robot

OBS = "__obs__"
MAX_CHUNK = 16


def _pid(name: str) -> str:
    """Part type of a world part name ('nut_m24#2' / 'washer_m33@last' -> 'nut_m24' / 'washer_m33')."""
    import re
    return re.split(r"[@#]", name)[0]


def _done_before(plan: dict, s0: int, i_div: int) -> list:
    """Goals of `plan` whose release phase ended before plan step i_div (and that were not retried after it)."""
    from .twin import safe_name
    ph = list(plan.get("phases") or [])
    out = []
    for n_, sg in plan.get("goals") or []:
        sn = safe_name(n_)
        rel = [k for k, (_ps, nm) in enumerate(ph) if nm == f"release {sn}"]
        if not rel:
            continue
        k = rel[-1]
        if k + 1 >= len(ph) or ph[k + 1][0] - s0 > i_div:
            continue  # the release had not finished
        if any(nm.startswith(f"retry {sn}") and ps - s0 <= i_div for ps, nm in ph[k + 1:]):
            continue
        out.append((n_, sg))
    return out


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
        from . import memory as _mem  # E5: cross-repetition memory (RCP_MEMORY=1)
        self.memory = _mem.TaskMemory(log=log) if _mem.enabled() else None
        self.variant = 0
        from . import fixer as _fx  # adaptive fixer: stall detector + escalation ladder + per-task memory
        self.fixer = _fx.Fixer(log=log) if _fx.enabled() else None

    # ------------------------------------------------------------------ driver
    FLANGE_CAP = float(os.environ.get("RCP_FCAP", "0.52"))  # m/s; the always-on protective stop is 0.6 m/s at the flange

    def act(self, obs: dict) -> list:
        import time as _t
        t_in = _t.time()
        out = []
        try:
            ep = obs.get("episode_id")
            if self._pending and self._pending_ep == ep:
                out, self._pending = self._pending[:MAX_CHUNK], self._pending[MAX_CHUNK:]
                return out
            self._pending = []
            raw = self._act(obs)
            out = self._speed_limit(raw)
            self._pending_ep = ep
            out, self._pending = out[:MAX_CHUNK], out[MAX_CHUNK:]
            return out
        finally:
            dt = _t.time() - t_in
            self.act_time += dt
            if self.memory is not None:
                self.memory.note_act(int(obs.get("step", 0)), len(out), dt)
            if self.fixer is not None:
                self.fixer.note_act(int(obs.get("step", 0)), len(out))

    _pending: list = []
    _pending_ep = None
    _real_target = None
    _real_target_ep = None
    _target_at_chunk_start = HOME_Q

    def _speed_limit(self, acts: list) -> list:
        """Split any step whose commanded flange speed would exceed FLANGE_CAP into equal sub-steps (same final
        joint target, more control steps). Tracks the real commanded target independently of the script."""
        if self._real_target is None or self._real_target_ep != self.episode:
            self._real_target = self._target_at_chunk_start.copy()
            self._real_target_ep = self.episode
        out = []
        t = self._real_target
        for d, g in acts:
            d = np.clip(np.asarray(d, float), -0.05, 0.05)
            v = self.robot.flange_speed(t + d, d)
            n = max(1, int(math.ceil(v / self.FLANGE_CAP)))
            for _ in range(n):
                out.append(([float(x) for x in d / n], g))
            t = t + d
        self._real_target = t
        return out

    def budget_left(self) -> float:
        """Seconds of the 90 s /act budget we allow ourselves (target <= 50 s of compute, transport aside)."""
        return float(os.environ.get("RCP_ACT_BUDGET", "50")) - self.act_time

    def _act(self, obs: dict) -> list:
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

    act_time = 0.0

    # Per-task feature switches, applied at each episode start; every other task keeps the flags it had at load time.
    # RCP_TASKFLAGS="3:RCP_SIDECAM=1+RCP_EPMEM=1;4:..." overrides the default.
    REAL_FLAGS_DEFAULT = "RCP_SIDECAM=0+RCP_MV2=0+RCP_GOALSIDE=0+RCP_R2C=0+RCP_RETARGET=0"
    TASK_FLAGS_DEFAULT = "3:RCP_MEMORY=1+RCP_FIXER_PRE=1"  # sub-22: hidden 3 lose-shift after a failed rep

    def _apply_task_flags(self, task_id) -> None:
        for k, v in getattr(self, "_flag_undo", {}).items():  # undo the previous task's switches
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self._flag_undo = {}
        spec = os.environ.get("RCP_TASKFLAGS", self.TASK_FLAGS_DEFAULT)
        for entry in filter(None, spec.split(";")):
            tid, _, flags = entry.partition(":")
            if tid.strip() != str(task_id):
                continue
            for kv in filter(None, flags.split("+")):
                k, _, v = kv.partition("=")
                self._flag_undo.setdefault(k, os.environ.get(k))
                os.environ[k] = v
            self.log(f"[agent] task {task_id}: switches {flags}")

    def _start(self, obs: dict) -> None:
        self._apply_task_flags(obs.get("task_id", ""))
        self.episode = obs.get("episode_id")
        self.act_time = 0.0
        self._real_target = None
        self._target_at_chunk_start = HOME_Q.copy()
        # Real arm or simulator (PR #2)? Decided only from the first observation of an episode: the real gripper
        # reads about 0.80 when open, the simulator 0.997. Anything else keeps the simulator's camera.
        from .robot import REAL_GRIPPER_START_MAX
        try:
            g0 = float(obs["proprio"]["gripper"])
        except Exception:  # noqa: BLE001
            g0 = 1.0
        real = obs.get("step", 0) == 0 and 0.5 < g0 < REAL_GRIPPER_START_MAX
        self.robot.set_real_camera(real)
        self._real_off = set()
        if real:
            self.log(f"[agent] real arm (gripper reads {g0:.2f} at step 0): using the real wrist camera")
            # sim-tuned features off on the real arm: on the organisers' real episodes the side cameras added
            # phantom parts in 5 of 6 (tracks/D_eval/real_replay.py); render-and-compare is matched to sim renders
            for kv in filter(None, os.environ.get("RCP_REALFLAGS", self.REAL_FLAGS_DEFAULT).split("+")):
                k, _, v = kv.partition("=")
                self._flag_undo.setdefault(k, os.environ.get(k))
                os.environ[k] = v
            self._real_off = {kv.partition("=")[0] for kv in os.environ.get("RCP_REALFLAGS", self.REAL_FLAGS_DEFAULT).split("+") if kv}
            self.log(f"[agent] real arm switches {os.environ.get('RCP_REALFLAGS', self.REAL_FLAGS_DEFAULT)}")
        from . import memory as _mem
        if self.memory is None and _mem.enabled():  # switched on per task: create it on first use
            self.memory = _mem.TaskMemory(log=self.log)
        if self.memory is not None and not _mem.enabled():
            self.variant = 0
        elif self.memory is not None:
            self.variant = self.memory.start(obs.get("task_id", ""), self.episode)
        if self.perceiver is not None:
            self.perceiver.variant = self.variant
        if self.fixer is not None:
            self.fixer.start(self, obs.get("task_id", ""), self.episode)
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
        for restart in range(3):
            try:
                yield from self.script(obs)
                break
            except Exception as exc:  # noqa: BLE001 - never crash the policy server: restart from a fresh survey
                self.log(f"[agent] script error (restart {restart}): {exc!r}\n{traceback.format_exc()}")
                try:
                    p, R = self.motion.pose()
                    yield self.motion.hold(4, grip=1.0)
                    yield self.motion.line(p + np.array([0, 0, 0.08]), R, vmax=0.5, grip=1.0)
                except Exception:  # noqa: BLE001
                    pass
                obs = yield OBS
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
        if self.fixer is not None:
            self.fixer.pre_survey()
        w = self.perceiver.initial(self, obs)
        if hasattr(w, "__next__"):
            w = yield from w
        if self.fixer is not None and w is not None:
            self.fixer.progress(len(w.goals), int((self.obs or {}).get("step", 0)))
        return w

    # ------------------------------------------------------------------ twin mode
    twin = None  # set to a twin.Twin to plan with Track B's expert inside a perceived-scene twin

    def _reloc_count(self, seat) -> int:
        return getattr(self, "_reloc", {}).get((getattr(self.perceiver, "goal_episode", None), seat), 0)

    def _relocate_plan(self, world, pr, step):
        """No plan reaches the first goal: change the part's pose (lay down / topple / move to a free central
        spot) in the twin; at most twice per part per episode."""
        import copy
        from .twin import relocate_expert
        if not world.goals or self.budget_left() < 25.0:
            return None
        pname, seat = world.goals[0]
        part = world.parts.get(pname)
        if part is None or part.extra.get("unseen"):
            return None  # a part not seen again: nothing to move
        key = (getattr(self.perceiver, "goal_episode", None), seat)
        cnt = getattr(self, "_reloc", {})
        self._reloc = cnt
        if cnt.get(key, 0) >= 2:
            return None
        cnt[key] = cnt.get(key, 0) + 1
        w = copy.copy(world)
        w.goals = [(pname, seat)]
        import time as _t
        from .twin import generic_expert
        t0 = _t.time()
        cap = max(3.0, min(10.0, self.budget_left() - 20.0))
        first, chosen = None, None
        for rank in range(4):
            if _t.time() - t0 > cap:
                break
            env, names = self.twin.build(w, pr["joint_pos"], pr["gripper"], self.motion.target, step)
            if env is None or pname not in names:
                return None
            state = {}
            # validate: relocation followed by the goal itself must succeed in the twin
            full = self.twin.plan(env, relocate_expert(self.twin.ex, self.twin.el, names[pname], state, rank=rank,
                                                       then=generic_expert(self.twin.ex, self.twin.el,
                                                                           checkpoints=False)))
            self.twin.ex._c_checkpoints = True
            self.log(f"[agent] relocate {pname} (option {rank}): {state.get('done')}, then goal success "
                     f"{full['success']}, err {str(full['err'])[:80]}")
            if not state.get("done"):
                if "already" in str(full["err"]) or "no relocation spot" in str(full["err"]):
                    break
                continue
            if first is None:
                first = rank
                first_kind = str(state.get("done"))
            if full["success"]:
                chosen = rank
                break
            if state.get("done") in ("laid down", "toppled"):
                break  # pose changes have no spot to vary
        if first is None or (chosen is None and first_kind.startswith("moved")):
            return None  # a move the twin cannot show to help is a waste of episode time
        if chosen is not None and first_kind.startswith("moved") and os.environ.get("RCP_RELOC_FULL", "1") == "1":
            # moved flat to a free spot, then the goal, in one go: no extra survey between (episode time);
            # the grasp checks along the plan still catch a part that did not land where the twin put it
            full["goals"] = [(pname, seat)]
            self.log(f"[agent] relocate {pname} and do its goal in one plan ({len(full['actions'])} steps)")
            return full
        env, names = self.twin.build(w, pr["joint_pos"], pr["gripper"], self.motion.target, step)
        if env is None or pname not in names:
            return None
        state = {}
        plan = self.twin.plan(env, relocate_expert(self.twin.ex, self.twin.el, names[pname], state,
                                                   rank=first if chosen is None else chosen))
        self.twin.ex._c_checkpoints = True
        self.log(f"[agent] relocate {pname}: {state.get('done')}, {len(plan['actions'])} steps, err {plan['err']}")
        if not state.get("done") or plan["err"] or not plan["actions"]:
            return None
        plan["checkpoint"] = state["done"]
        return plan

    def _inhand_offset(self, obs, c):
        """Held part: real wrist view vs the twin's view at the same plan step. Returns the part's offset in the
        tool frame (m, 3-vector) when it is between 0.7 mm and 15 mm, else None."""
        from .perception import CLASS_OFFSET, backproject_plane, part_instances, project
        try:
            img, lab, cp, cR = self.perceiver.look(obs)
            q = np.array(obs["proprio"]["joint_pos"])
            labt = self.perceiver.seg(c["img"])
            cpt, cRt = self.robot.wrist_cam(c["q"])
            K = self.robot.K_wrist
            uv0 = project(K, cpt, cRt, np.asarray(c["pos"], float)[None])[0]

            def blob(lb):
                ins = [b for b in part_instances(lb) if b["px"] >= 40]
                if not ins:
                    return None
                b = min(ins, key=lambda b_: np.linalg.norm(b_["centroid"] - uv0))
                return b if np.linalg.norm(b["centroid"] - uv0) < 60 else None
            bt, br = blob(labt), blob(lab)
            if bt is None or br is None or not (0.6 < br["px"] / max(1, bt["px"]) < 1.6):
                self.log(f"[agent] in-hand look: no match (twin {bt is not None}, real {br is not None})")
                return None
            z = float(c["pos"][2])
            pt = backproject_plane(K, cpt, cRt, np.asarray(bt["centroid"], float)[None], z)[0]
            pr = backproject_plane(K, cp, cR, np.asarray(br["centroid"], float)[None], z)[0]
            # compare in the tool frame (the arm may lag the plan a little)
            pt_tool = self.robot.tcp(c["q"])
            pr_tool = self.robot.tcp(q)
            dt = pt_tool[1].T @ (pt - pt_tool[0])
            dr = pr_tool[1].T @ (pr - pr_tool[0])
            d = dr - dt
            d[2] = 0.0 if abs(pt_tool[1][2, 2]) > 0.9 else d[2]
            nd = float(np.linalg.norm(d))
            te = getattr(self, "_truth_env", None)
            if te is not None:  # dev only: the true in-hand offset of the same part kind
                base_z = 0.187
                cands = [n for n in te.part_body if te._parts[n].part.part_id == c["part"].split("_last")[0].split("_2")[0]
                         or c["part"].startswith(te._parts[n].part.part_id.replace("@", "_"))]
                if cands:
                    tp = min((te.part_pose(n)[0] - np.array([0, 0, base_z]) for n in cands),
                             key=lambda v: np.linalg.norm(v - pr))
                    tt = pr_tool[1].T @ (tp - pr_tool[0]) - pt_tool[1].T @ (np.asarray(c["pos"]) - pt_tool[0])
                    self.log(f"[agent] in-hand TRUE offset {np.round(tt * 1000, 1).tolist()} mm")
            self.log(f"[agent] in-hand look {c['part']}: offset {np.round(d * 1000, 1).tolist()} mm")
            if 0.0007 < nd < 0.015:
                return d
        except Exception as exc:  # noqa: BLE001
            self.log(f"[agent] in-hand look failed: {exc!r}"[:200])
        return None

    def _shift_rest(self, acts, pred, i, d_tool, phases, step0, part):
        """Move the tool by -d (tool frame) from plan step i until that part's release ends."""
        end = len(acts)
        ph = list(phases or [])
        seen_rel = False
        for ps, name in ph:
            k = ps - int(step0)
            if k <= i:
                continue
            if name.startswith("release") and name.endswith(part):
                seen_rel = True
                continue
            if seen_rel:
                end = k
                break
        tq = [np.asarray(pred[j][2], float) for j in range(len(pred))]
        prev_new = tq[i - 1].copy()
        new_t = []
        qs = prev_new.copy()
        for j in range(i, end):
            p, R = self.robot.tcp(tq[j])
            qn, ok = self.robot.ik(p - R @ d_tool, R, qs, iters=60)
            if not ok:
                self.log("[agent] in-hand shift: IK failed, plan kept")
                return acts, pred
            new_t.append(qn)
            qs = qn
        # blend back to the original targets over 10 steps after the release
        out_a, out_p = list(acts), list(pred)
        last = prev_new
        for k_, j in enumerate(range(i, end)):
            qn = new_t[k_]
            out_a[j] = (list(qn - last), acts[j][1])
            dq = qn - tq[j]
            out_p[j] = (np.asarray(pred[j][0], float) + dq, pred[j][1], qn)
            last = qn
        for k_, j in enumerate(range(end, min(len(acts), end + 10))):
            w = 1.0 - (k_ + 1) / 10.0
            qn = tq[j] + w * (new_t[-1] - tq[end - 1]) if new_t else tq[j]
            out_a[j] = (list(qn - last), acts[j][1])
            out_p[j] = (np.asarray(pred[j][0], float) + (qn - tq[j]), pred[j][1], qn)
            last = qn
        if end + 10 < len(acts):
            j = end + 10
            out_a[j] = (list(tq[j] - last), acts[j][1])
        self.log(f"[agent] in-hand shift applied to plan steps {i}-{end}")
        return out_a, out_p

    def _twin_place_errs(self, world, pr, step, actions, ordered):
        """Replay `actions` in the nominal twin: per goal part in a hole or pocket, its final xy minus its seat's
        (twin) xy, plus success. No ground truth: the twin is built from the perceived world."""
        from .twin import replay, safe_name
        env, names = self.twin.build(world, pr["joint_pos"], pr["gripper"], self.motion.target, step, ordered=ordered)
        if env is None:
            return None, False
        ok = replay(env, actions)
        errs = {}
        for pn, seat in world.goals:
            sid = seat.split("+")[0]
            sn = names.get(pn)
            if sn is None or sid not in env.seats or env.seats[sid].kind == "tray":
                continue
            fxy = env.part_pose(sn)[0][:2]
            errs[sn] = np.asarray(fxy, float) - np.asarray(env.seats[sid].xy, float)
            te = getattr(self, "_truth_env", None)
            if os.environ.get("RCP_RETARGET_ORACLE") == "1" and te is not None and sid in te.seats:
                # dev oracle (offline only): also remove the perceived seat's error against the true seat
                errs[sn] = errs[sn] + np.asarray(env.seats[sid].xy, float) - np.asarray(te.seats[sid].xy, float)
        return errs, ok

    def _shift_base(self, acts, pred, a, end, d):
        """Plan steps a..end-1 with the tool moved by -d (base frame xy), blended back over 10 steps after."""
        tq = [np.asarray(pred[j][2], float) for j in range(len(pred))]
        out_a, out_p = list(acts), list(pred)
        last = tq[a - 1].copy() if a > 0 else tq[0] - np.asarray(acts[0][0], float)
        qs = last.copy()
        new_t = []
        for j in range(a, end):
            # ramp the shift in over the first 10 steps (in the air, during the transit)
            w = min(1.0, (j - a + 1) / 10.0)
            p, R = self.robot.tcp(tq[j])
            qn, ok = self.robot.ik(p - w * np.array([d[0], d[1], 0.0]), R, qs, iters=60)
            if not ok:
                return None
            new_t.append(qn)
            qs = qn
        for k_, j in enumerate(range(a, end)):
            qn = new_t[k_]
            out_a[j] = (list(qn - last), acts[j][1])
            out_p[j] = (np.asarray(pred[j][0], float) + (qn - tq[j]), pred[j][1], qn)
            last = qn
        for k_, j in enumerate(range(end, min(len(acts), end + 10))):
            w = 1.0 - (k_ + 1) / 10.0
            qn = tq[j] + w * (new_t[-1] - tq[end - 1])
            out_a[j] = (list(qn - last), acts[j][1])
            out_p[j] = (np.asarray(pred[j][0], float) + (qn - tq[j]), pred[j][1], qn)
            last = qn
        if end + 10 < len(acts):
            j = end + 10
            out_a[j] = (list(tq[j] - last), acts[j][1])
        return out_a, out_p

    def _retarget(self, plan, world, pr, step0):
        RETARGET_MIN = float(os.environ.get("RCP_RETARGET_MIN", "0.0003"))
        """RCP_RETARGET: the twin's own placement residual (where the replayed plan leaves each seated part vs its
        seat) is removed by shifting that part's transit + release by minus the residual. Kept only when a
        re-replay of the shifted plan succeeds and shrinks the largest residual (a bad shift never runs)."""
        import time as _t
        if not plan.get("success") or plan.get("checkpoint") or self.budget_left() < 15.0:
            return plan
        t0 = _t.time()
        ordered = bool(getattr(self.perceiver, "ordered", False))
        acts, pred = list(plan["actions"]), list(plan["pred"])
        errs, ok = self._twin_place_errs(world, pr, step0, acts, ordered)
        if not errs or not ok:
            return plan
        ph = list(plan.get("phases") or [])
        s0 = int(step0)
        new_a, new_p, shifted = acts, pred, []
        for sn, e in errs.items():
            n = float(np.linalg.norm(e))
            if not (RETARGET_MIN < n < 0.003):
                continue
            # the last transit of that part up to the end of its release
            a = end = None
            for k_, (ps, name) in enumerate(ph):
                if name == f"transit {sn}":
                    a = ps - s0
                if name == f"release {sn}" and a is not None:
                    end = (ph[k_ + 1][0] - s0) if k_ + 1 < len(ph) else len(acts)
            if a is None or end is None or not (0 < a < end <= len(acts)):
                continue
            r = self._shift_base(new_a, new_p, a, end, e)
            if r is None:
                continue
            new_a, new_p = r
            shifted.append((sn, np.round(e * 1000, 2).tolist()))
        if not shifted:
            return plan
        errs2, ok2 = self._twin_place_errs(world, pr, step0, new_a, ordered)
        m1 = max(float(np.linalg.norm(e)) for e in errs.values())
        m2 = max((float(np.linalg.norm(e)) for e in (errs2 or {}).values()), default=9.9)
        keep = bool(ok2 and errs2 and m2 < 0.8 * m1)
        self.log(f"[agent] retarget {shifted}: twin residual max {m1 * 1000:.2f} -> {m2 * 1000:.2f} mm, "
                 f"{'kept' if keep else 'dropped'} ({_t.time() - t0:.1f}s)")
        if not keep:
            return plan
        out = dict(plan)
        out["actions"], out["pred"] = new_a, new_p
        return out

    def seatdbg(self, te):
        """Dev: decompose the last plan's seat errors against the true env (seat, twin placement, real vs twin)."""
        from .twin import safe_name
        if not getattr(self, "_last_plan", None):
            return
        plan, pids = self._last_plan
        if not plan.get("final"):
            return
        for gp_, sg_ in plan.get("goals") or []:
            sid = sg_.split("+")[0]
            if sid not in te.seats or sid == "tray":
                continue
            tn = safe_name(gp_)
            pid = pids.get(gp_)
            if tn not in plan["final"] or pid is None:
                continue
            reals = [te.part_pose(n)[0] - np.array([0, 0, 0.187]) for n in te.part_body
                     if te._parts[n].part.part_id == pid]
            if not reals:
                continue
            tf = plan["final"][tn]
            rf = min(reals, key=lambda v: np.linalg.norm(v[:2] - tf[:2]))
            if pid.startswith("bolt"):
                bn = min((n for n in te.part_body if te._parts[n].part.part_id == pid),
                         key=lambda n: np.linalg.norm(te.part_pose(n)[0][:2] - np.array([0, 0, 0.187])[:2] - tf[:2]))
                pts = te.bolt_points(bn)
                c0 = np.array(te.seats[sid].xy, float)
                tilt = math.degrees(te._tilt(bn))
                print(f"BOLTDBG {pid} {sid}: tilt {tilt:.2f} deg, tip off {np.linalg.norm(pts['tip'][:2] - c0) * 1000:.2f} mm, "
                      f"head off {np.linalg.norm(pts['under_head'][:2] - c0) * 1000:.2f} mm, under_head z "
                      f"{(pts['under_head'][2] - te.seats[sid].top_z) * 1000:.2f} mm above top", flush=True)
            ps = plan["final"]["_seats"][sid]
            ts = np.array(te.seats[sid].xy, float)
            print(f"SEATDBG {pid} {sid}: seat_err {np.round((ps - ts) * 1000, 1).tolist()} "
                  f"twin_place {np.round((tf[:2] - ps) * 1000, 1).tolist()} "
                  f"real_vs_twin {np.round((rf[:2] - tf[:2]) * 1000, 1).tolist()} "
                  f"total {np.round((rf[:2] - ts) * 1000, 1).tolist()} mm", flush=True)

    FORCE_SOFT = 135.0  # N: twin peak above this -> try the gentle expert (protective stop at 150 N)

    def _twin_plan(self, world, pr, step, tried):
        plan = self._twin_plan_g(world, pr, step, tried)
        if plan is not None and plan.get("success") and os.environ.get("RCP_PLACEFIX", "0") == "1":
            plan = self._placefix(plan, world, pr, step)
        return plan

    def _placefix(self, plan, world, pr, step):
        """The expert seats parts up to ~1.5 mm off the seat centre even in its own twin (M30 bolts, washers):
        measure that offset in the twin's final state, aim the same plan's seats the opposite way, keep the
        re-plan if it still succeeds and lands closer to the real seat centres."""
        import copy
        import dataclasses
        from .twin import generic_expert, safe_name
        fin = plan.get("final") or {}
        seats = fin.get("_seats") or {}
        offs = {}
        for gp_, sg_ in plan.get("goals") or []:
            sid = sg_.split("+")[0]
            tn = safe_name(gp_)
            if sid in seats and sid != "tray" and tn in fin:
                offs[sid] = (tn, np.asarray(fin[tn][:2], float) - seats[sid])
        bad = {k: v for k, v in offs.items() if 0.0005 < np.linalg.norm(v[1]) < 0.006}
        if not bad or self.budget_left() < 15.0:
            return plan
        ordered = bool(getattr(self.perceiver, "ordered", False))
        w = copy.copy(world)
        w.goals = plan["goals"]
        env, _n = self.twin.build(w, pr["joint_pos"], pr["gripper"], self.motion.target, step, ordered=ordered)
        if env is None:
            return plan
        true_xy = {k: np.array(env.seats[k].xy, float) for k in bad}
        for k, (_tn, o) in bad.items():
            env.seats[k] = dataclasses.replace(env.seats[k], xy=tuple(float(v) for v in true_xy[k] - o))
        alt = self.twin.plan(env, generic_expert(self.twin.ex, self.twin.el, ordered=ordered))
        self.twin.ex._c_checkpoints = True
        if not (alt["success"] or alt.get("checkpoint")) or alt["err"]:
            # success there is judged on the shifted seat: judge it on the real one instead
            pass
        fa = alt.get("final") or {}
        before = sum(np.linalg.norm(o) for _tn, o in bad.values())
        after = 0.0
        for k, (tn, _o) in bad.items():
            if tn not in fa:
                return plan
            after += float(np.linalg.norm(np.asarray(fa[tn][:2], float) - true_xy[k]))
        self.log(f"[agent] place fix: seat offsets {before * 1000:.1f} -> {after * 1000:.1f} mm (sum), "
                 f"alt success {alt['success']}, err {alt['err']}")
        if alt["err"] or not alt["actions"] or after >= 0.7 * before or (not alt["success"] and not alt.get("checkpoint")):
            return plan
        alt["goals"] = plan["goals"]
        alt["final"] = dict(fa, _seats=dict(fa.get("_seats", {}), **true_xy))
        return alt

    def _twin_plan_g(self, world, pr, step, tried):
        plan = self._twin_plan_raw(world, pr, step, tried)
        if (plan is None or plan.get("force", 0.0) <= self.FORCE_SOFT or not plan.get("goals")
                or os.environ.get("RCP_GENTLE", "1") != "1" or self.budget_left() < 15.0):
            return plan
        import copy
        from .twin import generic_expert, gentle
        ordered = bool(getattr(self.perceiver, "ordered", False))
        w = copy.copy(world)
        w.goals = plan["goals"]
        env, _n = self.twin.build(w, pr["joint_pos"], pr["gripper"], self.motion.target, step, ordered=ordered)
        if env is None:
            return plan
        with gentle(self.twin.ex):
            alt = self.twin.plan(env, generic_expert(self.twin.ex, self.twin.el, ordered=ordered))
        self.twin.ex._c_checkpoints = True
        self.log(f"[agent] twin force {plan['force']:.0f} N: gentle plan force {alt.get('force', 0):.0f} N, "
                 f"success {alt['success']}, checkpoint {alt.get('checkpoint')}")
        ok_kind = (alt["success"] and (plan["success"] or plan.get("checkpoint"))) or \
                  (alt.get("checkpoint") and plan.get("checkpoint"))
        if ok_kind and alt.get("force", 1e9) < plan["force"] and not alt["err"]:
            alt["goals"] = plan["goals"]
            return alt
        return plan

    def _twin_plan_raw(self, world, pr, step, tried):
        """Full plan if the twin says it succeeds; else (unordered) the shortest single-goal plan that succeeds,
        (ordered) only the first goal. A plan the twin predicts to fail runs at most once per goal set."""
        import copy
        import time as _t
        from .twin import generic_expert
        ordered = bool(getattr(self.perceiver, "ordered", False))
        expert = generic_expert(self.twin.ex, self.twin.el, ordered=ordered)
        goals_all = list(world.goals)
        if ordered:
            options = [goals_all] + ([goals_all[:1]] if len(goals_all) > 1 else [])
            if (len(goals_all) > 1 and tuple(goals_all[:1]) in tried | {tuple(goals_all)}
                    and self._reloc_count(goals_all[0][1]) >= 2):
                # (a later goal placed first breaks the order: only once relocating the first part is used up)
                # the first goal already failed once for real: do the others rather than nothing
                options += [[g] for g in goals_all[1:]]
        else:
            options = [goals_all] + ([[g] for g in goals_all] if len(goals_all) > 1 else [])
        fallback, best = None, None
        t0 = _t.time()
        cap = max(2.0, min(12.0, self.budget_left() - 10.0))
        for goals in options:
            if _t.time() - t0 > cap:  # wall-clock guard on planning (the /act budget is 90 s per repetition)
                self.log("[agent] planning time guard hit")
                break
            w = copy.copy(world)
            w.goals = goals
            env, _names = self.twin.build(w, pr["joint_pos"], pr["gripper"], self.motion.target, step,
                                          ordered=ordered)
            if env is None:
                continue
            t1 = _t.time()
            plan = self.twin.plan(env, expert)
            plan["goals"] = goals
            plan["ctx"] = (w, dict(joint_pos=list(pr["joint_pos"]), gripper=float(pr["gripper"])),
                           self.motion.target.copy(), int(step), ordered)
            self.log(f"[agent] twin plan {goals}: {len(plan['actions'])} steps, success {plan['success']}, "
                     f"err {plan['err']}, {(_t.time() - t1):.1f}s, force {plan.get('force', 0):.0f} N")
            if (not plan["success"] and not plan.get("checkpoint")) or os.environ.get("RCP_FORCEDBG") == "1":
                self.log(f"[agent] twin phases {str(plan.get('phases'))[-300:]}")
            if plan.get("checkpoint"):
                self.log(f"[agent] twin checkpoint: {plan['checkpoint']}")
                return plan
            if plan["success"]:
                if goals == options[0]:
                    rb = self._robust(plan, w, pr, step, ordered, expert)
                    rb.setdefault("goals", goals)
                    return rb
                if ordered:
                    return plan  # options are in task order: the earliest goal that works goes first
                if best is None:  # instruction order (a hidden 'ordered' task may not say 'then')
                    best = plan
            elif tuple(goals) not in tried and fallback is None and plan["actions"]:
                fallback = (tuple(goals), plan)
        if best is None and _t.time() - t0 < cap and os.environ.get("RCP_HOMEFIRST", "1") == "1":
            # the expert's moves can depend on where the arm starts (after a close look it hangs over a part,
            # often by a box edge): the full goal set again, starting with a joint move back to HOME
            w = copy.copy(world)
            w.goals = options[0]
            env, _names = self.twin.build(w, pr["joint_pos"], pr["gripper"], self.motion.target, step,
                                          ordered=ordered)
            if env is not None:
                el = self.twin.el

                def home_first(ctl, _x=expert, _el=el):
                    import numpy as _np
                    ctl.joint_move(_np.array(_el.HOME_Q, float), grip=1.0)
                    _x(ctl)
                plan = self.twin.plan(env, home_first)
                plan["goals"] = options[0]
                self.log(f"[agent] twin plan from HOME {options[0]}: {len(plan['actions'])} steps, "
                         f"success {plan['success']}, err {plan['err']}")
                if plan.get("checkpoint") or plan["success"]:
                    return plan
        if best is not None:
            if (best.get("goals") and best["goals"][0] != goals_all[0] and os.environ.get("RCP_RELOC", "1") == "1"
                    and self._reloc_count(goals_all[0][1]) < 2):
                # the first goal has no plan from where its part is: move that part before doing later goals
                rp = self._relocate_plan(world, pr, step)
                if rp is not None:
                    return rp
            return best
        # never run a plan the twin predicts to fail: try plans from twins with perception-sized pose noise and
        # keep one that also succeeds when replayed in the nominal twin
        from .twin import perturb_world, replay
        rng = np.random.default_rng(int(step) + 11)
        for _ in range(4):
            if _t.time() - t0 > cap + 3.0 or self.budget_left() < 15.0:
                break
            wp = perturb_world(world, rng)
            wp.goals = options[0]
            env, _ = self.twin.build(wp, pr["joint_pos"], pr["gripper"], self.motion.target, step, ordered=ordered)
            if env is None:
                continue
            alt = self.twin.plan(env, expert)
            if not alt["success"]:
                continue
            w = copy.copy(world)
            w.goals = options[0]
            envn, _ = self.twin.build(w, pr["joint_pos"], pr["gripper"], self.motion.target, step, ordered=ordered)
            if envn is not None and replay(envn, alt["actions"]):
                alt["goals"] = options[0]
                self.log("[agent] plan from a perturbed twin also holds in the nominal twin")
                return alt
        del fallback
        return None

    def _run_live(self, world, goals, obs):
        """Execute the chosen goals with the expert running live on a fresh twin (contact phases closed loop)."""
        import copy
        from .twin import LiveRun, generic_expert
        ordered = bool(getattr(self.perceiver, "ordered", False))
        w = copy.copy(world)
        w.goals = goals
        pr = obs["proprio"]
        env, _ = self.twin.build(w, pr["joint_pos"], pr["gripper"], self.motion.target, obs.get("step", 0),
                                 ordered=ordered)
        if env is None:
            return None
        run = LiveRun(self.twin, env, generic_expert(self.twin.ex, self.twin.el, ordered=ordered))
        buf, n_live = [], 0
        try:
            while True:
                kind, *rest = run.next_item()
                if kind == "act":
                    d, g = rest[0]
                    # the engine's own update: clamp to 0.05 rad and add (the expert stays under the speed limit)
                    self.motion.target = self.motion.target + np.clip(np.asarray(d, float), -0.05, 0.05)
                    self.motion.grip = float(g)
                    buf.append((d, g))
                    if len(buf) >= 16:
                        yield buf
                        buf = []
                elif kind == "sync":
                    n_live += 1
                    if buf:
                        yield buf
                        buf = []
                    obs = yield OBS
                    run.give_obs(obs)
                else:
                    res = rest[0]
                    if buf:
                        yield buf
                    self.log(f"[agent] live run done: twin success {res['success']} checkpoint {res['checkpoint']} "
                             f"err {res['err']} diverged {res.get('diverged')} (syncs {n_live})")
                    if res.get("checkpoint"):
                        res["success"] = True  # a planned stop to look again is not a failure
                    return res
        finally:
            run.stop()

    def _robust(self, plan, world, pr, step, ordered, expert, k: int = 3):
        """Parallel-twin check: replay the plan in k twins with perception-sized pose noise; if it fails in some,
        plan in those twins too and keep the plan that succeeds in the most twins (nominal + perturbed)."""
        import time as _t
        from .twin import perturb_world, replay
        if self.budget_left() < 25.0:
            return plan
        t0 = _t.time()
        rng = np.random.default_rng(int(step) + 7)
        worlds = [perturb_world(world, rng) for _ in range(k)]

        def score(p):
            n = 0
            for w in worlds:
                env, _ = self.twin.build(w, pr["joint_pos"], pr["gripper"], self.motion.target, step, ordered=ordered)
                if env is not None and replay(env, p["actions"]):
                    n += 1
            return n

        base = score(plan)
        best, best_n = plan, base
        if base < k:
            for w in worlds:
                if _t.time() - t0 > 8.0:
                    break
                env, _ = self.twin.build(w, pr["joint_pos"], pr["gripper"], self.motion.target, step, ordered=ordered)
                if env is None:
                    continue
                alt = self.twin.plan(env, expert)
                if not alt["success"] or alt.get("checkpoint"):
                    continue
                n = score(alt)
                # the alternative must also hold in the nominal twin
                envn, _ = self.twin.build(world, pr["joint_pos"], pr["gripper"], self.motion.target, step, ordered=ordered)
                if envn is not None and replay(envn, alt["actions"]) and n > best_n:
                    best, best_n = alt, n
        self.log(f"[agent] robustness: plan holds in {base}/{k} perturbed twins; chosen {best_n}/{k} "
                 f"({_t.time() - t0:.1f}s)")
        if os.environ.get("RCP_SPEEDSEARCH", "1") == "1" and best_n == k and best.get("success") \
                and not best.get("checkpoint") and self.budget_left() > 25.0:
            best = self._speed_search(best, world, pr, step, ordered, expert, score, k)
        if os.environ.get("RCP_RETIME", "0") == "1" and best_n == k and best.get("success") \
                and not best.get("checkpoint") and self.budget_left() > 20.0:
            try:
                best = self._retime(best, world, pr, step, ordered, score, k)
            except Exception as exc:  # noqa: BLE001
                self.log(f"[agent] retime failed: {exc!r}"[:200])
        return best

    # per level: (speed x, share of idle steps kept) for empty-gripper moves, carries, contact phases; H = steps kept
    # untouched after every gripper command
    RETIME_LEVELS = [
        dict(empty=(99.0, 0.0), carry=(1.5, 0.5), contact=(1.0, 1.0), H=8),
        dict(empty=(99.0, 0.0), carry=(1.25, 1.0), contact=(1.0, 1.0), H=8),
        dict(empty=(99.0, 0.0), carry=(1.0, 1.0), contact=(1.0, 1.0), H=10),
    ]
    RETIME_EMPTY = ("approach", "retreat", "home", "recentre approach")
    RETIME_CARRY = ("transit",)

    def _retime_actions(self, plan, step0, level):
        """Time-warp a plan's joint path: empty-gripper moves at the joint-step / flange-speed limits, carries and
        contact phases by the level's factors, waits trimmed (never within H steps after a gripper command). The
        path and the gripper commands are kept."""
        acts = plan["actions"]
        N = len(acts)
        A = np.array([a_[0] for a_ in acts], float)
        G = np.array([a_[1] for a_ in acts], float)
        start = np.asarray(self.motion.target, float)
        T = start + np.cumsum(A, axis=0)
        cls = np.full(N, 2)  # 0 empty move, 1 carry, 2 contact
        ph = list(plan.get("phases") or [])
        for k_, (ps, name) in enumerate(ph):
            a_ = max(0, ps - int(step0))
            b_ = max(0, (ph[k_ + 1][0] - int(step0)) if k_ + 1 < len(ph) else N)
            if str(name).startswith(self.RETIME_EMPTY):
                cls[a_:b_] = 0
            elif str(name).startswith(self.RETIME_CARRY):
                cls[a_:b_] = 1
        par = [level["empty"], level["carry"], level["contact"]]
        m = np.array([par[c][0] for c in cls])
        keep = np.array([par[c][1] for c in cls])
        H = level["H"]
        dq = np.abs(A).max(axis=1)
        v = np.array([self.robot.flange_speed(T[i], A[i]) for i in range(N)])
        tmin = np.maximum(dq / 0.047, v / 0.50)
        moving = dq > 1e-5
        prot = np.zeros(N, bool)
        for i in np.nonzero(np.abs(np.diff(G, prepend=G[0])) > 1e-3)[0]:
            prot[max(0, i - 1):i + H] = True
        d = np.where(moving, np.minimum(1.0, np.maximum(tmin, 1.0 / m)), keep)
        d[prot] = 1.0
        tau = np.concatenate([[0.0], np.cumsum(d)])
        total = float(tau[-1])
        n = max(1, int(math.ceil(total - 1e-9)))
        ticks = np.linspace(0.0, total, n + 1)[1:]
        Tf = np.vstack([start, T])
        newT = np.column_stack([np.interp(ticks, tau, Tf[:, j]) for j in range(6)])
        idx = np.clip(np.searchsorted(tau, ticks - 1e-9, side="left") - 1, 0, N - 1)
        newA = np.diff(np.vstack([start, newT]), axis=0)
        out = [([float(x) for x in newA[i]], float(G[idx[i]])) for i in range(n)]
        vmax = max(self.robot.flange_speed(newT[i], newA[i]) for i in range(n))
        remap = lambda i: int(step0) + int(min(n, math.floor(tau[min(max(i, 0), N)] / max(total, 1e-9) * n)))  # noqa: E731
        phases = [(remap(ps - int(step0)), name) for ps, name in ph]
        return out, phases, float(vmax), float(np.abs(newA).max())

    def _retime(self, plan, world, pr, step, ordered, score, k):
        """Plan retiming, checked in the twins: the fastest time-warp of the plan that still succeeds in the nominal
        twin with the same final part poses and no higher force, and in every perturbed twin."""
        import time as _t
        from .twin import replay_rec
        t0 = _t.time()
        n0 = len(plan["actions"])
        tol = float(os.environ.get("RCP_RETIME_TOL", "0.0008"))
        for lv, level in enumerate(self.RETIME_LEVELS):
            if _t.time() - t0 > 12.0 or self.budget_left() < 20.0:
                break
            acts, phases, vmax, jmax = self._retime_actions(plan, step, level)
            if len(acts) > n0 - max(4, int(0.04 * n0)) or vmax >= 0.53 or jmax > 0.0491:
                continue
            env, _ = self.twin.build(world, pr["joint_pos"], pr["gripper"], self.motion.target, step, ordered=ordered)
            if env is None:
                continue
            r = replay_rec(env, acts)
            if not r["success"] or r["force"] > max(plan.get("force", 0), 135.0):
                continue
            f0, f1 = plan.get("final") or {}, r["final"]
            dev = max([float(np.linalg.norm(np.asarray(f1[n_]) - np.asarray(f0[n_]))) for n_, _s in (plan.get("goals") or [])
                       if n_ in f0 and n_ in f1] or [0.0])
            if dev > tol and not all(sg == "tray" for _n, sg in (plan.get("goals") or [])):
                continue  # (a tray drop has no precision: only success counts there)
            alt = dict(plan)
            alt.update(actions=r["actions"], pred=r["pred"], phases=phases, final=dict(r["final"], _seats=f0.get("_seats", {})),
                       force=r["force"], inhand=[], fcap=min(0.55, max(plan.get("fcap", type(self).FLANGE_CAP), vmax + 0.02)))
            if score(alt) < k:
                continue
            # precision under perception-sized noise: in one perturbed twin the retimed plan must leave the goal
            # parts where the original plan leaves them
            from .twin import perturb_world
            wp = perturb_world(world, np.random.default_rng(int(step) + 11))
            fin = []
            for acts_ in (plan["actions"], alt["actions"]):
                envp, _ = self.twin.build(wp, pr["joint_pos"], pr["gripper"], self.motion.target, step, ordered=ordered)
                fin.append(replay_rec(envp, acts_)["final"] if envp is not None else {})
            devp = max([float(np.linalg.norm(np.asarray(fin[1][n_]) - np.asarray(fin[0][n_])))
                        for n_, _s in (plan.get("goals") or []) if n_ in fin[0] and n_ in fin[1]] or [0.0])
            if devp > tol and not all(sg == "tray" for _n, sg in (plan.get("goals") or [])):
                continue
            self.log(f"[agent] retime level {lv}: {n0} -> {len(alt['actions'])} steps (peak flange {vmax:.2f} m/s, "
                     f"final shift {1000 * dev:.2f} mm, force {r['force']:.0f} N, holds {k}/{k}, {_t.time() - t0:.1f}s)")
            return alt
        self.log(f"[agent] retime: no faster plan held ({_t.time() - t0:.1f}s)")
        return plan

    # faster profiles for B's expert in the twin, most aggressive first; contact / descent / seating knobs untouched
    SPEED_PROFILES = [
        (0.55, dict(corner_tol=0.06, servo_max_high=6, v_near=0.32, approach_h=0.045, lift_h=0.06)),
        (0.55, dict(corner_tol=0.05, servo_max_high=8)),
        (0.52, dict()),
    ]

    # lever (a): shorter waits in close / open / servo-settle phases (contact speeds unchanged), gated like the rest
    IDLE_PROFILES = [
        (0.52, dict(close_steps=5, open_steps=3, servo_max_high=6, servo_max_pre=20, servo_max_ins=15,
                    corner_tol=0.05)),
        (0.52, dict(close_steps=6, open_steps=3, servo_max_high=8, servo_max_pre=30, servo_max_ins=20)),
    ]

    def _speed_search(self, plan, world, pr, step, ordered, expert, score, k):
        """Lever 5: re-plan with faster transit/approach profiles; keep the first that succeeds in the nominal twin
        AND in all k perturbed twins, is shorter, keeps the predicted flange speed < 0.55 m/s and the twin's
        peak force no higher than the base plan (or 135 N)."""
        import time as _t
        from . import twin as T
        t0 = _t.time()
        P = self.twin.ex.P
        cap0 = T.FLANGE_CAP
        profiles = list(self.SPEED_PROFILES)
        if os.environ.get("RCP_IDLETRIM", "0") == "1":
            profiles = self.IDLE_PROFILES + profiles
        for cap, knobs in profiles:
            if _t.time() - t0 > 8.0 or self.budget_left() < 25.0:
                break
            old = {k_: getattr(P, k_) for k_ in knobs}
            try:
                T.FLANGE_CAP = cap
                for k_, v_ in knobs.items():
                    setattr(P, k_, type(old[k_])(v_))
                env, _ = self.twin.build(world, pr["joint_pos"], pr["gripper"], self.motion.target, step,
                                         ordered=ordered)
                if env is None:
                    continue
                alt = self.twin.plan(env, expert)
            finally:
                T.FLANGE_CAP = cap0
                for k_, v_ in old.items():
                    setattr(P, k_, v_)
            if not alt["success"] or alt.get("checkpoint") or len(alt["actions"]) >= len(plan["actions"]) - 3:
                continue
            if alt.get("force", 0) > max(plan.get("force", 0), 135.0):
                continue
            prev = np.asarray(self.motion.target, float)
            vmax = 0.0
            for _q, _g, tgt in alt["pred"]:
                vmax = max(vmax, self.robot.flange_speed(tgt, np.asarray(tgt) - prev))
                prev = np.asarray(tgt, float)
            if vmax >= 0.53:  # 0.6 m/s stop; margin for tracking overshoot
                continue
            n = score(alt)
            if n < k:
                continue
            alt["fcap"] = min(0.55, max(cap, vmax + 0.02))
            alt["goals"] = plan.get("goals")
            self.log(f"[agent] speed search: {len(plan['actions'])} -> {len(alt['actions'])} steps (cap {cap}, "
                     f"peak flange {vmax:.2f} m/s, holds {n}/{k}, {_t.time() - t0:.1f}s)")
            return alt
        return plan

    def _f3_retype(self, plan, i, g):
        """F3: a nut grasp closed wider or narrower than the twin predicted: the nut is another size. Engine
        readings after a nut grasp (C2 eval logs): M24 0.29, M30 0.36 (flats) / 0.41 (corners), M36 0.42 / 0.50;
        the twin's own replay does not reproduce the corner readings, so the rule is by order: wider -> the next
        size up (0.47 or more -> M36), narrower (but not empty) -> the next size down. The real size goes to the
        perceiver's identity registry, so the next goal assignment uses it."""
        from .twin import safe_name
        w0 = plan["ctx"][0]
        s0 = plan["ctx"][3]
        ph = list(plan.get("phases") or [])
        close = [nm[len("close "):] for ps, nm in ph if nm.startswith("close ") and ps - s0 < i]
        if not close:
            return
        hits = [n for n in w0.parts if safe_name(n) == close[-1]]
        if not hits or w0.parts[hits[0]].part_id not in ("nut_m24", "nut_m30", "nut_m36"):
            return
        name = hits[0]
        sizes = ["nut_m24", "nut_m30", "nut_m36"]
        cur = w0.parts[name].part_id
        k = sizes.index(cur)
        gp = plan["pred"][i - 1][1]
        if g > gp:
            best = "nut_m36" if g >= 0.47 else sizes[min(2, k + 1)]
        else:
            best = sizes[max(0, k - 1)]
        if best == cur:
            return
        pos = w0.parts[name].pos
        perc = self.perceiver
        reg = getattr(perc, "registry", {}) or {}
        for rp in reg.values():
            if np.linalg.norm(rp.pos[:2] - pos[:2]) < 0.03:
                rp.part_id = best
        others = [rp for rp in reg.values() if rp.part_id == cur and np.linalg.norm(rp.pos[:2] - pos[:2]) >= 0.03]
        spec = getattr(perc, "goal_spec", None)
        seat = next((sg for n_, sg in plan.get("goals") or [] if n_ == name), None)
        if spec and not others:
            # no other part of the assumed size: this part's goal follows its real size
            for k_, (st_, pid) in enumerate(spec):
                if pid == cur and (seat is None or st_ == seat):
                    spec[k_] = ((G.PART_SEAT[best] if st_ in G.SEAT_PART else st_), best)
                    break
        self.log(f"[agent] {name} is {best}, not {cur} (grip {g:.2f} vs {gp:.2f}): retyped"
                 + ("" if others else ", its goal follows"))

    def press_seats(self, world):
        """Closed fingers straight down onto each seated part (bolt head, nut face), slowly, then back up."""
        spec = getattr(self.perceiver, "goal_spec", None) or []
        seats = G.seats(world.fixture)
        for seat_id, pid in spec:
            if seat_id not in seats or seat_id == "tray":
                continue
            st = seats[seat_id]
            k = G.KIT[pid]
            if k["shape"] == "bolt":
                top = st.top_z - G.head_sink(pid, st) + k["hh"]
            elif k["shape"] == "nut":
                top = st.floor_z + k["th"]
            else:
                top = st.top_z + k["th"]
            reach = GR.depth_for_gap(0.0) + GR.PAD_HALF
            _p, R = self.motion.pose()
            yaw = math.atan2(R[1, 1], R[0, 1])
            Rd = topdown_R(yaw)
            try:
                yield self.motion.line(np.array([st.xy[0], st.xy[1], top + reach + 0.05]), Rd, vmax=0.8, grip=0.0)
                yield self.motion.line(np.array([st.xy[0], st.xy[1], top + reach + 0.004]), Rd, vmax=0.1, grip=0.0)
                yield self.motion.line(np.array([st.xy[0], st.xy[1], top + reach - 0.001]), Rd, vmax=0.02, grip=0.0)
                yield self.motion.hold(4, grip=0.0)
                yield self.motion.line(np.array([st.xy[0], st.xy[1], top + reach + 0.06]), Rd, vmax=0.4, grip=0.0)
            except IKError:
                continue
        yield self.motion.hold(2, grip=1.0)

    def _grasp_miss(self, plan, s0: int, i: int, world) -> None:
        """RCP_EPMEM: the gripper closed on nothing. The part of the last 'close' phase before step i gets a miss;
        two misses at the same place in this episode make that place a ghost (no third grasp there)."""
        from .twin import safe_name
        ph = [(ps, nm) for ps, nm in (plan.get("phases") or []) if ps - s0 <= i and nm.startswith("close ")]
        if not ph:
            return
        sn = ph[-1][1][len("close "):]
        name = next((n_ for n_ in world.parts if safe_name(n_) == sn), None)
        if name is None:
            return
        p_ = world.parts[name]
        if p_.extra.get("pose") in ("leaning", "standing"):
            return  # those have their own re-measure path (lean fit, standing <-> lying)
        mem = self.perceiver._epmem()
        mem.misses = getattr(mem, "misses", [])
        k = sum(1 for xy in mem.misses if np.linalg.norm(xy - p_.pos[:2]) < 0.03)
        mem.misses.append(np.asarray(p_.pos[:2], float).copy())
        self.log(f"[mem] grasp on {name} at {np.round(p_.pos[:2], 3).tolist()} closed on nothing (miss {k + 1})")
        if k + 1 >= 2:
            mem.ghost(p_.part_id, p_.pos, 0)
            self.log(f"[mem] {name} place is a ghost for the rest of the episode")

    def _reopen_pockets(self, world, pockets):
        recovered = set()
        seats = G.seats(world.fixture)
        for seat, pid in sorted(pockets):
            if seat not in seats or seats[seat].kind != "hex_pocket" or G.KIT.get(pid, {}).get("shape") != "nut":
                continue
            if any(s == seat and not n.endswith("@last") for n, s in world.goals):
                continue
            self.log(f"[agent] stale seated {seat}: checking for an on-edge {pid}")
            part = yield from self.perceiver.probe_seat(self, seats[seat], pid)
            if part is None:
                continue
            ghosts = [n for n, s in world.goals if s == seat and n.endswith("@last")]
            for n in ghosts:
                world.goals.remove((n, seat))
                world.parts.pop(n, None)
            nearby = [n for n, p in world.parts.items() if p.extra.get("on_fixture") and p.part_id == pid
                      and np.linalg.norm(p.pos[:2] - part.pos[:2]) < 0.025]
            name = min(nearby, key=lambda n: np.linalg.norm(world.parts[n].pos[:2] - part.pos[:2]),
                       default=f"{pid}@{seat}")
            part.name = name
            world.parts[name] = part
            world.goals.append((name, seat))
            self._placed.discard((seat, pid))
            self._placed.discard(seat)
            recovered.add((name, seat))
            self.log(f"[agent] {seat}: on-edge {pid} back to the planner")
        if recovered and self.perceiver.ordered:
            order = {s: i for i, (s, _) in enumerate(self.perceiver.goal_spec)}
            world.goals.sort(key=lambda g: order.get(g[1], len(order)))
        return recovered

    def twin_script(self, obs):
        world = yield from self._init_world(obs)
        self.world = world
        tried = set()
        pressed = False
        fails: dict = {}  # seat -> failed attempts (divergence or not placed afterwards)
        fx = self.fixer
        stale_enabled = (os.environ.get("RCP_STALE_SEATED", "0") == "1"
                         and hasattr(self.perceiver, "probe_seat"))
        if stale_enabled:
            stale_n = max(2, int(os.environ.get("RCP_STALE_N", "2")))
        ran_plan, previous, same_looks = False, None, 0
        for attempt in range(14 if fx is None or fx.dry else 40):
            if self.budget_left() < 5.0:
                self.log(f"[agent] /act compute budget used ({self.act_time:.0f} s): holding")
                return
            if fx is not None and attempt > 0 and fx.check(int((self.obs or {}).get("step", 0))) and not fx.dry:
                # stall: a rung was added; give every goal a fresh chance and look again with it
                fails.clear()
                tried.clear()
                pressed = False
                for k_ in [k_ for k_ in self.__dict__.get("_divsig", {}) if k_[0] == getattr(self, "_placed_ep", None)]:
                    del self._divsig[k_]
                world = yield from self._init_world((yield OBS))
                self.world = world
            # escalation: a goal that failed twice goes last; three times: skipped this round
            if world.goals and fails:
                world.goals = sorted(world.goals, key=lambda g: fails.get(g[1], 0) >= 2)
                keep = [g for g in world.goals if fails.get(g[1], 0) < 3]
                if keep:
                    world.goals = keep
            # a part not seen again whose seat a twin-verified plan already filled (ran to its end without
            # divergence): it is in its seat (a washer over a hole reads as no table part), not lost
            ep = obs.get("episode_id") if isinstance(obs, dict) else None
            if getattr(self, "_placed_ep", None) != ep:
                self._placed_ep, self._placed = ep, set()
            if os.environ.get("RCP_F1", "1") == "1":
                # F1: keyed by (seat, part type): one filled tray place must not count for every tray goal
                done_ = [g for g in world.goals if g[0].endswith("@last") and g[1] != "on"
                         and (g[1], _pid(g[0])) in self._placed]
            else:
                done_ = [g for g in world.goals if g[0].endswith("@last") and g[1] in self._placed and g[1] != "on"]
            recovered = set()
            if stale_enabled:
                checks = self.perceiver.seat_checks
                pockets = {key for key, value in checks.items() if value is not False}
                pockets.update((s, _pid(n)) for n, s in done_)
                done_ = [g for g in done_ if checks.get((g[1], _pid(g[0])), True) is True]
                if ran_plan:
                    poses = {n: np.r_[p.pos, p.rot[:, 2] * 0.02] for n, p in world.parts.items()
                             if not n.endswith("@last") and (p.extra.get("on_fixture") or n in dict(world.goals))}
                    state = (frozenset(world.goals), frozenset(pockets))
                    unchanged = (previous is not None and previous[0] == state and poses.keys() == previous[1].keys()
                                 and all(np.linalg.norm(p - previous[1][n]) < 0.008 for n, p in poses.items()))
                    same_looks = same_looks + 1 if unchanged else 1
                    previous = state, poses
                    if same_looks == stale_n:
                        recovered = yield from self._reopen_pockets(world, pockets)
                        if recovered:
                            done_ = [g for g in done_ if g in world.goals]
                            for _, seat in recovered:
                                fails.pop(seat, None)
                            tried.clear()
            for n_, s_ in done_:
                world.goals.remove((n_, s_))
                world.parts.pop(n_, None)
                self.log(f"[agent] {n_} unseen but {s_} was filled by a completed plan: goal done")
            if not world.goals:
                if fx is not None:
                    fx.idle()
                if pressed:
                    # never idle: look again every ~8 s while the episode runs (a part may have been missed)
                    self.log("[agent] no goals left: re-check after a pause")
                    for k_ in list(fails):
                        fails[k_] = max(0, fails[k_] - 1)
                    yield self.motion.hold(16 * (10 if fx is None or fx.dry else 2), grip=1.0)
                    world = yield from self._init_world((yield OBS))
                    self.world = world
                    continue
                # (pressing seated parts down was removed: an unguarded push is a force risk on the real arm)
                self.log("[agent] seats look full but the episode runs on: look again")
                pressed = True
                world = yield from self._init_world((yield OBS))
                self.world = world
                continue
            lost_ = []
            for gi, (pname, seat) in enumerate(list(world.goals)):
                if (pname, seat) not in recovered and pname in world.parts and hasattr(self.perceiver, "refine"):
                    lay_div = getattr(self, "_lay_div", {}).get((getattr(self, "_placed_ep", None), seat), 0)
                    kw_h = {"height": float(os.environ["RCP_REFINE_H"])} if os.environ.get("RCP_REFINE_H") else {}
                    leanfit = (os.environ.get("RCP_LEANFIT", "1") == "1" and lay_div >= 1
                               and world.parts[pname].extra.get("pose") == "leaning")
                    force_ = "lean_fit" if leanfit else ("lying" if lay_div >= 2 else None)
                    wp_ = world.parts[pname]
                    if (force_ is None and os.environ.get("RCP_MV2", "0") == "1" and wp_.extra.get("side_pose") == "lying"
                            and wp_.extra.get("pose") == "standing"
                            and not getattr(self, "_posealt", {}).get((getattr(self, "_placed_ep", None), seat))):
                        # MV2: the wrist survey reads a standing bolt, both side views see it under 50 mm tall
                        force_ = "lying"
                        self.log(f"[mv2] {pname}: side views say lying, wrist said standing: close look as lying")
                    st = yield from self.perceiver.refine(self, wp_, force=force_, **kw_h)
                    nb = os.environ.get("RCP_NUTBIAS", "")
                    if nb and st.part_id.startswith("nut") and not st.extra.get("on_edge"):
                        # measured close-look bias of nut centres vs truth (sim): +1.0 mm x, +0.8 mm y
                        bx, by = (float(v) for v in nb.split(":"))
                        st.pos = np.asarray(st.pos, float) - np.array([bx, by, 0.0]) * 1e-3
                    if (getattr(self, "_posealt", {}).get((getattr(self, "_placed_ep", None), seat))
                            and st.part_id.startswith("bolt")):
                        # the grasp twice closed narrower than planned: the bolt is probably in the other pose
                        alt = "lying" if st.extra.get("pose") == "standing" else "standing"
                        if os.environ.get("RCP_LEANFIT", "1") == "1" and st.extra.get("pose") == "leaning":
                            alt = "lean_fit"  # a leaning bolt keeps leaning (further over): measure its tilt
                        st = yield from self.perceiver.refine(self, st, force=alt)
                        self.log(f"[agent] {pname} re-measured as {alt}")
                    world.parts[pname] = st
                    if st.extra.get("lost") and os.environ.get("RCP_F2", "1") == "1":
                        lost_.append((pname, seat))
                    gvf = getattr(self.perceiver, "goal_view_filled", set())
                    if (fx is not None and st.extra.get("retyped_from") and seat in G.SEAT_PART and seat in gvf
                            and G.PART_SEAT.get(st.part_id) not in gvf):
                        if fx.has("gvtrust"):
                            # fixer rung: the goal view shows this seat filled and not the re-measured size's seat:
                            # keep the goal view's seat and its size
                            st.part_id = G.SEAT_PART[seat]
                            st.extra.pop("retyped_from", None)
                            self.log(f"[fix] {pname}: goal view seat {seat} kept over the re-measured size")
                        else:
                            fx.gv_conflict()
                    if st.extra.get("retyped_from") and seat in G.SEAT_PART:
                        world.goals[gi] = (pname, G.PART_SEAT[st.part_id])
                        self.log(f"[agent] goal re-targeted: {pname} is {st.part_id} -> {G.PART_SEAT[st.part_id]}")
            for g_ in lost_:
                # F2: not on the table where it was last seen, even from a close look: do not grasp at a stale pose
                # while other goals remain; alone, it is set aside twice, then the stale pose is tried again
                la = self.__dict__.setdefault("_lost_n", {})
                key_ = (self._placed_ep, g_)
                if g_ in world.goals and (len(world.goals) > 1 or la.get(key_, 0) < 2):
                    if len(world.goals) == 1:
                        la[key_] = la.get(key_, 0) + 1
                    world.goals.remove(g_)
                    self.log(f"[agent] {g_[0]} not found near its last place: goal set aside this round")
            if lost_ and not world.goals:
                if fx is not None:
                    fx.idle()
                yield self.motion.hold(16 * 4, grip=1.0)
                world = yield from self._init_world((yield OBS))
                self.world = world
                continue
            # a washer goes 'on' a bolt standing on its head: refine that bolt (top-down view fixes its xy)
            if any(seat == "on" for _n, seat in world.goals):
                bolts = [n for n, p in world.parts.items() if p.part_id.startswith("bolt") and not p.extra.get("on_fixture")]
                if bolts:
                    b = max(bolts, key=lambda n: G.KIT[world.parts[n].part_id]["L"])
                    st = yield from self.perceiver.refine(self, world.parts[b], force="standing")
                    st = yield from self.perceiver.refine(self, st, force="standing")  # re-centred view
                    k = G.KIT[st.part_id]
                    tot = k["L"] + k["hh"]
                    st.rot = np.array([[0, 0, 1.0], [0, 1.0, 0], [-1.0, 0, 0]])
                    st.pos = np.array([st.pos[0], st.pos[1], TABLE_Z + 0.5 * tot])
                    st.extra["pose"] = "standing"
                    world.parts[b] = st
            obs = yield OBS
            step0 = obs.get("step", 0)
            if os.environ.get("RCP_FORCEDBG") == "1":
                self.log("[agent] yaws " + str([(n_, np.round(p_.pos[:2], 4).tolist(),
                                                round(math.degrees(math.atan2(p_.rot[1][0], p_.rot[0][0])), 1))
                                               for n_, p_ in world.parts.items()]))
            from . import c2plan
            c2plan.OBSTACLES = [np.asarray(p_.pos[:2], float) for n_, p_ in world.parts.items()
                                if p_.part_id not in G.TARGET_PARTS]  # clutter the twin does not model
            plan = self._twin_plan(world, obs["proprio"], step0, tried)
            if plan is None and os.environ.get("RCP_RELOC", "1") == "1":
                plan = self._relocate_plan(world, obs["proprio"], obs.get("step", 0))
            if plan is None:
                if fx is not None:
                    fx.plan_fail()
                self.log("[agent] no twin plan succeeds: escalate (skip that goal for now) and look again")
                for _n, sg in world.goals[:1]:
                    fails[sg] = fails.get(sg, 0) + 3
                tried.clear()
                world = yield from self._init_world((yield OBS))
                self.world = world
                continue
            if os.environ.get("RCP_LIVE", "0") == "1" and plan.get("goals") is not None:
                res = yield from self._run_live(world, plan["goals"], obs)
                ran_plan = True
                if res is None or res.get("diverged") or not res.get("success"):
                    for _n, sg in plan["goals"][:1]:
                        fails[sg] = fails.get(sg, 0) + 1
                p, R = self.motion.pose()
                yield self.motion.hold(4, grip=1.0)
                try:
                    yield self.motion.line(p + np.array([0, 0, 0.10]), R, vmax=0.6, grip=1.0)
                except IKError:
                    pass
                world = yield from self._init_world((yield OBS))
                self.world = world
                continue
            if os.environ.get("RCP_RETARGET", "0") == "1" and self.twin is not None:
                try:
                    plan = self._retarget(plan, world, obs["proprio"], step0)
                except Exception as exc:  # noqa: BLE001
                    self.log(f"[agent] retarget failed: {exc!r}"[:200])
            acts, pred = plan["actions"], plan["pred"]
            ran_plan = bool(acts) or ran_plan
            self.FLANGE_CAP = plan.get("fcap", type(self).FLANGE_CAP)
            self._last_plan = (plan, {n_: p_.part_id for n_, p_ in world.parts.items()})
            # contact windows: descents, seating, releases and the end of each transit (where a held part goes
            # down into the tray or a seat): short chunks and a tight tracking check, so an unexpected contact
            # (the real part sits a few mm off in the hand) stops the plan before the push builds to 150 N
            guard = np.zeros(len(acts), bool)
            if os.environ.get("RCP_GUARD", "1") == "1":
                ph = list(plan.get("phases") or [])
                s0 = int(step0)
                for k_, (ps, name) in enumerate(ph):
                    pe = ph[k_ + 1][0] if k_ + 1 < len(ph) else s0 + len(acts)
                    a_, b_ = ps - s0, pe - s0
                    if name.startswith(("descend", "seat", "release", "insert", "place", "laydown", "topple")):
                        guard[max(0, a_):max(0, b_)] = True
                    elif name.startswith("transit"):
                        guard[max(0, b_ - 20):max(0, b_)] = True
            # check points: 8 steps after every gripper close command (grasp check from proprio)
            checks = set()
            for k in range(1, len(acts)):
                if acts[k][1] < 0.05 and acts[k - 1][1] >= 0.05:
                    checks.add(min(len(acts), k + 8))
            ih = {c["i"]: c for c in (plan.get("inhand") or []) if 0 < c["i"] < len(acts)}
            if ih:
                acts, pred = list(acts), list(pred)
            i = 0
            diverged = False
            while i < len(acts):
                if i in ih:
                    c_ = ih.pop(i)
                    obs = yield OBS
                    fx_env = os.environ.get("RCP_INHAND_FIXED", "")  # e.g. "nut:1.0:0.0" (tool-frame mm)
                    if fx_env:
                        kind, fxx, fxy = fx_env.split(":")
                        fix = (np.array([float(fxx), float(fxy), 0.0]) * 1e-3
                               if c_["part"].startswith(kind) else None)
                    else:
                        fix = self._inhand_offset(obs, c_)
                        if os.environ.get("RCP_INHAND_MEASURE") == "1":
                            fix = None  # dev: log the in-hand offsets only
                    if fix is not None:
                        acts, pred = self._shift_rest(acts, pred, i, fix, plan.get("phases"), step0, c_["part"])
                n = min(16, len(acts) - i)
                if guard[i:i + n].any():
                    n = min(n, 4)
                nih = [c for c in ih if i < c < i + n]
                if nih:
                    n = min(nih) - i
                nxt = [c for c in checks if i < c <= i + n]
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
                tol_q = 0.025 if guard[i - 1] else 0.08
                if abs(g - gp) > tol_g or np.max(np.abs(q - qp)) > tol_q:
                    self.log(f"[agent] diverged at plan step {i}: grip {g:.2f} vs {gp:.2f}, dq {np.max(np.abs(q - qp)):.3f}")
                    diverged = True
                    if fx is not None:
                        fx.divergence(next((sg for _n, sg in (plan.get("goals") or [])[:1]), None),
                                      air=bool(i in checks and g < gp - 0.08))
                    if hasattr(self.perceiver, "_rcache"):
                        self.perceiver._rcache = None  # close-up estimates may be stale after a surprise
                    if (os.environ.get("RCP_F3", "1") == "1" and i in checks and g >= 0.12
                            and abs(g - gp) > tol_g and plan.get("ctx")):
                        try:
                            self._f3_retype(plan, i, g)
                        except Exception as exc:  # noqa: BLE001
                            self.log(f"[agent] grip size check failed: {exc!r}")
                    if (os.environ.get("RCP_EPMEM", "0") == "1" and i in checks and g < gp - 0.08
                            and hasattr(self.perceiver, "_epmem")):
                        self._grasp_miss(plan, int(step0), i, world)
                    # the same plan diverging again and again (e.g. a grasp on a part that is not there) must not
                    # use the episode up: count it like a failed attempt (twice: goes last; three times: skipped)
                    sig = (tuple(plan.get("goals") or ()), i, plan.get("checkpoint"))
                    ds = self.__dict__.setdefault("_divsig", {})
                    ds[(self._placed_ep, sig)] = ds.get((self._placed_ep, sig), 0) + 1
                    for _n, sg in (plan.get("goals") or [])[:1]:
                        fails[sg] = fails.get(sg, 0) + 1
                        if ds[(self._placed_ep, sig)] >= 2:
                            fails[sg] += 3  # the same plan diverged at the same step twice: never run it a third time
                            pa = self.__dict__.setdefault("_posealt", {})
                            pa[(self._placed_ep, sg)] = not pa.get((self._placed_ep, sg), False)
                            self.log(f"[agent] same divergence twice ({sg} at step {i}): skip that goal this round "
                                     f"and measure the bolt with the other pose (standing <-> lying)")
                        lean_miss = (os.environ.get("RCP_LEANSIZE", "0") == "1" and g < 0.12 and gp > g + 0.08
                                     and any(_pid(n2).startswith("bolt") and world.parts.get(n2) is not None
                                             and world.parts[n2].extra.get("pose") == "leaning"
                                             for n2, _s2 in plan.get("goals") or ()))
                        if os.environ.get("RCP_DBGLEAN"):
                            self.log(f"[dbg] lean_miss {lean_miss} goals {plan.get('goals')} poses "
                                     f"{[(n2, world.parts[n2].extra.get('pose') if n2 in world.parts else None) for n2, _ in plan.get('goals') or ()]}")
                        if plan.get("checkpoint") == "bolt laid down" or lean_miss:
                            # closed on nothing grasping a 'standing' bolt: after twice, re-measure it as lying
                            ld = self.__dict__.setdefault("_lay_div", {})
                            keys_ = {sg}
                            if os.environ.get("RCP_LEANFIT", "1") == "1":
                                # the laid-down part is the plan's bolt, not necessarily its first goal
                                keys_ |= {sg2 for n2, sg2 in plan.get("goals") or () if _pid(n2).startswith("bolt")}
                            for k2 in keys_:
                                ld[(self._placed_ep, k2)] = ld.get((self._placed_ep, k2), 0) + 1
                    break
            if fx is not None and not diverged and (plan.get("success") or plan.get("checkpoint")):
                fx.placed(int(obs.get("step", 0)))  # a plan ran through as the twin predicted: work is being done
            if os.environ.get("RCP_F1", "1") == "1":
                if (not diverged and plan.get("success") and plan.get("goals") and os.environ.get("RCP_PLACEDG", "1") == "1"
                        and {tuple(g_) for g_ in plan["goals"]} >= {tuple(g_) for g_ in world.goals}):
                    # the plan covered every remaining goal and predicted success, yet the episode runs on: at least
                    # one of them is not in its seat; none of them may later count as placed without being seen
                    self.log("[agent] plan covered all goals but the episode continues: no goal counted as placed")
                    if fx is not None:
                        fx.idle()
                elif not diverged and plan.get("success") and plan.get("goals"):
                    self._placed.update((sg, _pid(n_)) for n_, sg in plan["goals"])
                elif diverged and plan.get("goals"):
                    # goals the plan finished before it diverged (release phase over, no retry of that part after)
                    for n_, sg in _done_before(plan, int(step0), i):
                        self._placed.add((sg, _pid(n_)))
                        self.log(f"[agent] {n_} -> {sg} finished before the divergence: counted as placed")
            elif not diverged and plan.get("success") and plan.get("goals"):
                self._placed.update(sg for _n, sg in plan["goals"])
            self.FLANGE_CAP = type(self).FLANGE_CAP
            if not diverged and not plan.get("checkpoint"):
                self.log("[agent] plan finished but episode continues: re-survey")
            # recover: open, lift, re-perceive
            if diverged and os.environ.get("RCP_RESYNC", "1") == "1":
                # the arm is not where the plan put it (blocked, or a part in the way): bring the commanded target
                # back to the measured joints first, so the lift does not start with a snap toward the old target
                # (that snap gave flange-speed protective stops)
                yield self.motion.joint_move(np.array(obs["proprio"]["joint_pos"]), grip=None)
            p, R = self.motion.pose()
            yield self.motion.hold(4, grip=1.0)
            try:
                yield self.motion.line(p + np.array([0, 0, 0.10]), R, vmax=0.3 if diverged else 0.6, grip=1.0)
            except IKError:
                pass
            obs = yield OBS
            if os.environ.get("RCP_MV2", "0") == "1" and not diverged and plan.get("checkpoint") and plan.get("goals"):
                # goals the plan finished before its checkpoint (release over, no retry after) count as placed
                for n_, sg in _done_before(plan, int(step0), len(acts)):
                    self._placed.add((sg, _pid(n_)))
            if (os.environ.get("RCP_MV2", "0") == "1" and not diverged and plan.get("checkpoint")
                    and self.perceiver is not None):
                w2 = self._mv2_update(world, plan, int(step0), obs)
                if w2 is not None:
                    world = self.world = w2
                    continue
            world = yield from self._init_world(obs)
            self.world = world

    def _mv2_update(self, world, plan, step0: int, obs):
        """MV2: after a twin checkpoint (nut toppled / bolt laid down, plan ran without divergence) skip the wrist
        re-survey when the side views show the scene unchanged apart from what the plan moved on purpose. Parts
        the plan finished go out of the map (counted placed), the disturbed part takes the twin's predicted pose
        (the close look before the next grasp measures it), everything else stays. Returns the new world or None
        (then the wrist re-survey runs as before)."""
        import copy
        from .twin import safe_name
        pc = self.perceiver
        sv = getattr(pc, "side", None)
        fin = plan.get("final_ck") or {}
        if sv is None or sv.ep != obs.get("episode_id") or not fin or not world.goals:
            return None
        done = _done_before(plan, step0, len(plan["actions"]))
        done_n = {n for n, _s in done}
        moved, ignore = {}, []
        for n, _sg in plan.get("goals") or []:
            if n not in world.parts:
                continue
            f = fin.get(safe_name(n))
            if f is None:
                return None
            old = np.asarray(world.parts[n].pos, float)
            if n in done_n or np.linalg.norm(f[0][:2] - old[:2]) > 0.004 or not np.allclose(f[1], world.parts[n].rot, atol=0.2):
                moved[n] = f
                ignore += [old[:2], np.asarray(f[0][:2])]
        if not moved:
            return None
        try:
            ch = sv.changes(obs, world.fixture, ignore, robot=self.robot)
        except Exception as exc:  # noqa: BLE001
            self.log(f"[mv2] side change check failed: {exc!r}")
            return None
        if ch is None:
            self.log("[mv2] side views cannot judge the scene: wrist re-survey")
            return None
        if ch:
            self.log(f"[mv2] side views see unexpected changes {ch}: wrist re-survey")
            return None
        w = copy.copy(world)
        w.parts = {n: copy.deepcopy(p) for n, p in world.parts.items()}
        w.goals = list(world.goals)
        for n, sg in done:
            if (n, sg) in w.goals:
                w.goals.remove((n, sg))
            w.parts.pop(n, None)
            self._placed.add((sg, _pid(n)))
        for n, (pos, rot) in moved.items():
            if n in done_n or n not in w.parts:
                continue
            p = w.parts[n]
            old = p.pos.copy()
            p.pos, p.rot = np.asarray(pos, float).copy(), np.asarray(rot, float).copy()
            for k in ("on_edge", "lean_fit"):
                p.extra.pop(k, None)
            if p.part_id.startswith("bolt"):
                p.extra["pose"] = "lying" if abs(p.rot[2, 0]) < 0.5 else p.extra.get("pose")
            # a close look must measure it again: drop cached close-ups near where it was
            cache = getattr(pc, "_rcache", None)
            if cache is not None:
                cache[1][:] = [e for e in cache[1] if np.linalg.norm(e[0][:2] - old[:2]) > 0.03]
            for k_, v_ in list(getattr(pc, "goal_last", {}).items()):
                if np.linalg.norm(np.asarray(v_)[:2] - old[:2]) < 0.01:
                    pc.goal_last[k_] = p.pos.copy()
            for rn, rp in getattr(pc, "registry", {}).items():
                if np.linalg.norm(rp.pos[:2] - old[:2]) < 0.01:
                    rp.pos = p.pos.copy()
        sv.accept()
        self.log(f"[mv2] side views: scene as planned after '{plan.get('checkpoint')}': no wrist re-survey; "
                 f"placed {sorted(done_n)}, moved {[(n, np.round(m[0], 3).tolist()) for n, m in moved.items() if n not in done_n]}")
        return w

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
            self.log(f"[agent] place in {seat.kind} needs the twin: skipped (never seat blind)")
            yield self.motion.hold(2, grip=1.0)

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
