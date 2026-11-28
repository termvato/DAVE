"""Digital twin: the organisers' engine (rc_engine, same MuJoCo) instantiated from the PERCEIVED scene.

Track B's privileged expert runs unmodified inside the twin; the joint-delta actions it sends to the twin are
what the policy sends to the real (judged) simulator. Divergence between the twin's predicted proprio and the
real proprio triggers a re-perception and re-plan.
"""
from __future__ import annotations

import math
import os
import re
import sys

import mujoco
import numpy as np

BASE_Z = 0.187
_DUMMY_SPAWNS = [(0.45, -0.36), (0.97, -0.36), (0.95, 0.38), (0.45, 0.38), (0.97, 0.0)]


def _import_engine(engine_dir: str | None):
    if engine_dir and engine_dir not in sys.path:
        sys.path.insert(0, engine_dir)
    import rc_engine  # noqa: F401


def _import_expert(expert_dir: str | None):
    if expert_dir and expert_dir not in sys.path:
        sys.path.insert(0, expert_dir)
    import expert_lib  # noqa: F401
    import experts  # noqa: F401
    return sys.modules["expert_lib"], sys.modules["experts"]


def safe_name(n: str) -> str:
    s = re.sub(r"[^a-z0-9_]", "_", n.lower())
    if not s[0].isalpha():
        s = "p" + s
    return s


class Twin:
    def __init__(self, engine_dir: str | None = None, expert_dir: str | None = None, log=print):
        _import_engine(engine_dir)
        self.el, self.ex = _import_expert(expert_dir)
        install_safety(self.el)
        for kv in os.environ.get("RCP_BP", "").replace(";", ",").split(","):  # speed knobs of B's expert, e.g. v_near=0.3
            if "=" in kv:
                k_, v_ = kv.split("=", 1)
                setattr(self.ex.P, k_, type(getattr(self.ex.P, k_))(float(v_)))
        if os.environ.get("RCP_C2LAY", "1") == "1":
            from . import c2plan
            c2plan.install(self.ex, self.el)
        if os.environ.get("RCP_CENTRE", "1") == "1":
            from . import c2plan
            c2plan.install_centre(self.ex, self.el)
        if os.environ.get("RCP_PRESS", "1") == "1":
            from . import c2plan
            c2plan.install_press(self.ex, self.el)
        if os.environ.get("RCP_EDGE_SHIFT", "1") == "1":
            from . import c2plan
            c2plan.install_edge_shift(self.ex, self.el)
        if os.environ.get("RCP_TRAY_SLOW", "1") == "1":
            from . import c2plan
            c2plan.install_tray_slow(self.ex)
        self.log = log
        self._cache = {}

    def build(self, world, q, gripper: float, target, step: int, ordered: bool = False):
        """A TabletopEnv whose state is the perceived world, arm at the real joints, commanded target tracked."""
        from rc_engine.tasks.tabletop import TableTask, TabletopEnv
        from rc_engine.tasks.fixture import FIXTURE_SPEC, FixturePose, seats_for

        names = {}
        parts = []
        target_names = {g[0] for g in world.goals}
        from .geometry import TARGET_PARTS
        cand = [n for n, p in world.parts.items() if p.part_id in TARGET_PARTS]
        # goal parts first, then other target-class parts (obstacles / decoys)
        cand.sort(key=lambda n: (n not in target_names, -world.parts[n].conf))
        for i, n in enumerate(cand[:4]):
            sn = safe_name(n)
            names[n] = sn
            xy = _DUMMY_SPAWNS[i]
            parts.append({"id": sn, "part": world.parts[n].part_id,
                          "spawn": {"xy": list(xy), "jitter": [0.0, 0.0], "yaw_jitter_deg": 0}})
        goals = []
        on_base = {}
        seated_washer = {}
        for g in world.goals:
            pn, seat = g[0], g[1]
            if pn not in names:
                continue
            if seat in ("tray", "bore_m16", "bore_m24", "bore_m30", "hex_m24", "hex_m30", "hex_m36"):
                goals.append({"part": names[pn], "seat": seat})
            elif seat == "tray:standing":
                goals.append({"part": names[pn], "seat": "tray", "pose": "standing"})
            elif seat.endswith("+washer"):
                bore = seat.split("+")[0]
                # the washer this bolt goes through: one with its own goal still open, else (its goal is done)
                # the washer is already over the hole
                w = next((names[n] for n, s_ in world.goals if n in names and s_ == bore
                          and world.parts[n].part_id == "washer_m33"), None)
                if w is None and len(parts) < 4:
                    # the washer is already over the hole (not perceived as a table part): a twin washer there
                    w = "c2_washer_seated"
                    parts.append({"id": w, "part": "washer_m33",
                                  "spawn": {"xy": list(_DUMMY_SPAWNS[len(parts)]), "jitter": [0.0, 0.0],
                                            "yaw_jitter_deg": 0}})
                    seated_washer[w] = bore
                if w:
                    if not any(g_.get("part") == w for g_ in goals):
                        # the engine wants the washer's own goal over the hole (met at once if it is there)
                        goals.append({"part": w, "seat": bore})
                    goals.append({"part": names[pn], "seat": bore, "on": w})
            elif seat == "on":
                b = next((names[n] for n, p in world.parts.items() if n in names and p.part_id.startswith("bolt")
                          and p.extra.get("pose") == "standing"), None)
                if b:
                    goals.append({"part": names[pn], "on": b})
                    on_base[b] = True
        for p_ in parts:
            if p_["id"] in on_base:
                p_["spawn"]["pose"] = "standing"
        # one goal per part (the engine rejects duplicates); a washer's own goal goes before its bolt's
        seen, uniq = set(), []
        for g_ in goals:
            if g_["part"] not in seen:
                seen.add(g_["part"])
                uniq.append(g_)
        goals = uniq
        if not goals:
            return None, names
        key = (tuple((p["id"], p["part"], p["spawn"].get("pose", "")) for p in parts),
               tuple((g["part"], g.get("seat", ""), g.get("on", ""), g.get("pose", "")) for g in goals), bool(ordered))
        env = self._cache.get(key)
        if env is None:
            try:
                task = TableTask.from_json({"task_id": "twin", "kind": "tabletop", "visibility": "public",
                                            "instruction": "twin", "parts": parts, "goals": goals,
                                            "ordered": bool(ordered and len(goals) > 1)}, default_visibility="public")
            except ValueError as exc:  # never let a twin we cannot express end the episode's script
                self.log(f"[agent] twin build rejected: {exc}")
                return None, names
            env = TabletopEnv(task)
            env.render = False
            env.profile = "nominal" if "nominal" in _profiles() else env.profile
            self._cache[key] = env
        env.render = False
        env.enforce_safety_stop = False  # the twin plans; the protective stop belongs to the real run
        env.reset(0)
        fx, fy, fyaw = world.fixture
        # RCP_RETARGET keeps the close-look fixture fit for every plan of the episode: its seat bias is
        # +0.04 / -0.10 mm (84 seats, 14 episodes) against +1.08 / -0.33 mm for the survey fit, so no shift then
        sb = os.environ.get("RCP_SEATBIAS", "" if os.environ.get("RCP_RETARGET", "0") == "1" else "-0.6:0.3")
        if sb and not any(world.parts[g[0]].part_id.startswith("washer") for g in world.goals if g[0] in world.parts):
            # bolts / nuts only: on washer goals the shift measured worse
            bx, by = (float(v) * 1e-3 for v in sb.split(":"))
            fx, fy = fx + bx, fy + by
        fp = FixturePose(float(fx), float(fy), float(fyaw))
        env.fixture_pose = fp
        env.seats = seats_for(env.task.fixture_spec or FIXTURE_SPEC, fp)
        if env.episode is not None:
            env.episode.fixture = fp
            env.episode.clutter_pose.clear()
        env.active_clutter = ()
        env._clutter_decoys = ()
        d, m = env.data, env.model
        mujoco.mj_resetData(m, d)
        d.mocap_pos[env.fixture_mocap] = [fp.x, fp.y, 0.0]
        d.mocap_quat[env.fixture_mocap] = fp.quat()
        for n, sn in names.items():
            p = world.parts[n]
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, np.asarray(p.rot, float).reshape(9))
            env._set_part(d, sn, np.asarray(p.pos, float) + np.array([0, 0, BASE_Z]), quat)
        for sn, bore in seated_washer.items():
            st = env.seats[bore]
            th = env._parts[sn].part.thickness
            env._set_part(d, sn, np.array([st.xy[0], st.xy[1], st.top_z + 0.5 * th + 0.0005]), np.array([1.0, 0, 0, 0]))
        q = np.asarray(q, float)
        d.qpos[:6] = q
        gq = env.grip_closed_q + gripper * (env.grip_open_q - env.grip_closed_q)
        d.qpos[env.grip_qadr] = gq
        d.ctrl[:6] = q
        d.ctrl[env.grip_act] = env.grip_closed_ctrl + gripper * (env.grip_open_ctrl - env.grip_closed_ctrl)
        mujoco.mj_forward(m, d)
        for _ in range(30):  # let perceived parts settle onto the table
            mujoco.mj_step(m, d)
            d.qpos[:6] = q
            d.qvel[:6] = 0
        env._refresh_scene_kinematics()
        env.target = np.asarray(target, float).copy()
        env.q_cmd = q.copy()
        env.step_count = int(step)
        env.hold = 0
        env._first_met = [-1] * len(env.task.goals)
        env._start_xy = {tp.name: env.part_pose(tp.name)[0][:2] for tp in env.task.parts}
        slots = env._tray_slots()
        env._start_dist = [env._goal_distance(g, *slots.get(g.part, (0, 1))) for g in env.task.goals]
        return env, names

    def plan(self, env, expert_fn) -> dict:
        """Run `expert_fn(ctl)` in the twin; returns actions and the predicted proprio after each."""
        el = self.el
        actions, pred = [], []

        def on_step(kind, x):
            if kind == "pre":
                actions.append((list(x.values), float(x.gripper)))
            else:
                o = x.obs
                pred.append((o.joint_pos.copy(), float(o.gripper), env.target.copy()))

        ctl = el.Ctl(env, on_step=on_step, max_steps=1200)
        inhand = []
        if os.environ.get("RCP_INHAND", "0") == "1":
            # in-hand check points: at the start of each transit (part just grasped and lifted) keep the twin's
            # wrist view and the held part's pose, so the real view can be compared there
            orig_phase = ctl.phase

            def phase(name, _o=orig_phase):
                if name.startswith("transit ") and len(actions) > 0:
                    pn = name.split(" ", 1)[1]
                    try:
                        img = env._grab(env.data, "wrist", (640, 360))
                        pos = env.part_pose(pn)[0] - np.array([0, 0, BASE_Z])
                        inhand.append(dict(i=len(actions), part=pn, img=img, pos=pos,
                                           q=np.asarray(env.data.qpos[:6], float).copy()))
                    except Exception:  # noqa: BLE001
                        pass
                return _o(name)
            ctl.phase = phase
        ok, err = True, None
        try:
            expert_fn(ctl)
        except el.EpisodeDone:
            pass
        except Checkpoint as exc:
            ctl.hold(4, grip=1.0)
            fin_c = {}
            if os.environ.get("RCP_MV2", "0") == "1":
                # MV2: the twin's part poses at the checkpoint (where the disturbed part is predicted to lie)
                try:
                    fin_c = {n: (env.part_pose(n)[0] - np.array([0, 0, BASE_Z]), np.asarray(env.part_pose(n)[1]))
                             for n in env.part_body if not n.startswith("clutter")}
                except Exception:  # noqa: BLE001
                    fin_c = {}
            return dict(actions=actions, pred=pred, ok=True, err=None, success=False, checkpoint=str(exc),
                        force=float(getattr(env, "safety_peaks", {}).get("tcp_force_n", 0.0)),
                        phases=ctl.log.phases, final_ck=fin_c)
        except Exception as exc:  # noqa: BLE001 - ExpertFailure or IK trouble: keep what was planned
            ok, err = False, repr(exc)
        success = bool(ctl.last is not None and ctl.last.success)
        stop = (getattr(ctl.last, "limits", None) or {}).get("protective_stop") if ctl.last is not None else None
        if stop and err is None:
            err = f"protective_stop {stop}"
        final = {}
        if True:  # final part poses and the twin's seats (place correction, dev logs)
            try:
                final = {n: env.part_pose(n)[0] - np.array([0, 0, BASE_Z]) for n in env.part_body
                         if not n.startswith("clutter")}
                final["_seats"] = {k: np.array(v.xy, float) for k, v in env.seats.items()}
            except Exception:  # noqa: BLE001
                final = {}
        return dict(actions=actions, pred=pred, ok=ok, err=err, success=success, phases=ctl.log.phases, inhand=inhand,
                    final=final,
                    force=float(getattr(env, "safety_peaks", {}).get("tcp_force_n", 0.0)))


def _profiles():
    try:
        from rc_engine.tasks import variation
        return set(variation.PROFILES) if hasattr(variation, "PROFILES") else set()
    except Exception:  # noqa: BLE001
        return set()


class Checkpoint(Exception):
    """The expert disturbed a part (toppled a nut, laid a bolt down): stop here and re-perceive."""


def generic_expert(ex, el, checkpoints: bool = True, ordered: bool = False):
    """Track B's goal-driven expert (expert_generic) when available, with a checkpoint (stop and re-perceive)
    right after a part is disturbed on purpose (nut toppled, leaning bolt laid down)."""
    if hasattr(ex, "expert_generic"):
        if checkpoints and not getattr(ex, "_c_wrapped", False):
            for fname, why in (("topple_nut", "nut toppled"), ("lay_down_leaning_bolt", "bolt laid down")):
                orig = getattr(ex, fname)

                def wrapped(*a, _orig=orig, _why=why, **k):
                    _orig(*a, **k)
                    if getattr(ex, "_c_checkpoints", True):
                        raise Checkpoint(_why)
                setattr(ex, fname, wrapped)
            ex._c_wrapped = True

        def run_b(ctl):
            ex._c_checkpoints = checkpoints
            ex.expert_generic(ctl, ordered=ordered)
            ctl.hold(12)
        return run_b
    return _generic_expert_c(ex, el, checkpoints, ordered)


def _generic_expert_c(ex, el, checkpoints: bool = True, ordered: bool = False):
    """Fallback: our own dispatch over Track B's primitives (tray, holes, pockets, washers)."""

    def run(ctl):
        env = ctl.env
        sc = ex.Scene(env)
        goal_of = {g.part: g for g in env.task.goals}
        # washers over holes first (a bolt goes through them), then bolts, then the rest
        if ordered:
            order = list(env.task.goals)
        else:
            order = sorted(env.task.goals, key=lambda g: (0 if sc.part(g.part).shape == "washer" and g.seat else
                                                          1 if g.seat.startswith("bore") else 2))
        for g in order:
            name = g.part
            part = sc.part(name)
            for attempt in range(2):
                if env._goal_ok(goal_of[name]):
                    break
                try:
                    if not g.seat and g.on:
                        washer_on_bolt(ctl, sc, ex, name, g.on)
                    elif part.shape == "washer" and g.seat.startswith("bore"):
                        washer_over_hole(ctl, sc, ex, name, g.seat)
                    elif g.seat == "tray":
                        if part.shape == "bolt":
                            ex.pick_bolt(ctl, sc, name)
                        elif part.shape == "nut":
                            if ex.is_on_edge(sc, name):
                                ex.topple_nut(ctl, sc, name)
                                if checkpoints:
                                    raise Checkpoint("nut toppled")
                            ex.pick_nut(ctl, sc, name)
                        else:
                            ex.pick_washer(ctl, sc, name)
                        ex.tray_place(ctl, sc, name)
                        ex.retreat(ctl)
                    elif g.seat.startswith("bore"):
                        _p, R = sc.pose(name)
                        if abs(R[2, 0]) > math.sin(math.radians(45)):
                            ex.lay_down_leaning_bolt(ctl, sc, name)
                            if checkpoints:
                                raise Checkpoint("bolt laid down")
                        ex.pick_bolt_tilted(ctl, sc, name)
                        ex.insert_bolt(ctl, sc, name, g.seat)
                    elif g.seat.startswith("hex"):
                        if ex.is_on_edge(sc, name):
                            ex.topple_nut(ctl, sc, name)
                            if checkpoints:
                                raise Checkpoint("nut toppled")
                        ex.pick_nut(ctl, sc, name)
                        ex.place_nut(ctl, sc, name, g.seat)
                    break
                except el.ExpertFailure:
                    ctl.hold(2, grip=1.0)
                    ex.safe_retreat(ctl)
        ctl.hold(12)
    return run


def _place_held(ctl, sc, ex, name, xy, z_centre, z_clear):
    """Carry the held part so its centre ends at (xy, z_centre), keeping the tool orientation; release."""
    p_l, R_l = ex.in_hand(ctl, sc, name)
    _p, R_now = ctl.cmd_pose()
    # keep the gripper top-down at its current yaw
    pg = np.array([xy[0], xy[1], z_centre]) - R_now @ p_l
    ex.transit_to(ctl, pg, R_now, max(pg[2] + 0.05, z_clear))
    ctl.settle(tol=0.002, max_n=8)
    ex.release(ctl, 0.75)
    ex.retreat(ctl, 0.05)


def washer_over_hole(ctl, sc, ex, name, seat_id):
    seat = sc.seat(seat_id)
    part = sc.part(name)
    ex.pick_washer(ctl, sc, name)
    z = seat.top_z + 0.5 * part.thickness + 0.002
    _place_held(ctl, sc, ex, name, seat.xy, z, ex.BLOCK_TOP + 0.06)


def washer_on_bolt(ctl, sc, ex, name, bolt):
    part = sc.part(name)
    pts = None
    pos, R = sc.pose(bolt)
    bp = sc.part(bolt)
    under = pos + R[:, 0] * bp.under_head_x  # bearing face (up when the bolt stands on its head)
    tip = pos + R[:, 0] * bp.tip_x
    ex.pick_washer(ctl, sc, name)
    z = under[2] + 0.5 * part.thickness + 0.003
    # lower straight down over the shank from above its tip
    p_l, R_l = ex.in_hand(ctl, sc, name)
    _p, R_now = ctl.cmd_pose()
    above = np.array([tip[0], tip[1], tip[2] + 0.5 * part.thickness + 0.02]) - R_now @ p_l
    ex.transit_to(ctl, above, R_now, max(above[2], ex.BLOCK_TOP + 0.06))
    ctl.settle(tol=0.002, max_n=8)
    pg = np.array([tip[0], tip[1], z]) - R_now @ p_l
    ctl.line(pg, R_now, vmax=0.1)
    ctl.settle(tol=0.002, max_n=6)
    ex.release(ctl, 0.75)
    ex.retreat(ctl, 0.06)
    del pts


def replay(env, actions) -> bool:
    """Apply a recorded action list open loop in a (perturbed) twin; True if the twin task succeeds."""
    from rc_engine.schema import JointDelta
    for d, g in actions:
        res = env.step(JointDelta(list(d), float(g)))
        if res.done:
            return bool(res.success)
    for _ in range(12):
        res = env.step(JointDelta([0.0] * 6, float(actions[-1][1]) if actions else 1.0))
        if res.done:
            return bool(res.success)
    return False


def replay_rec(env, actions) -> dict:
    """Replay an action list open loop in a twin and record it like Twin.plan does: the actions actually applied
    (cut at the step the task ended), the predicted proprio after each, success, peak force and final part poses."""
    from rc_engine.schema import JointDelta
    acts, pred = [], []
    res = None
    seq = [(list(d), float(g)) for d, g in actions]
    hold = [([0.0] * 6, seq[-1][1] if seq else 1.0)] * 12
    for d, g in seq + hold:
        res = env.step(JointDelta(list(d), float(g)))
        acts.append((list(d), float(g)))
        pred.append((res.obs.joint_pos.copy(), float(res.obs.gripper), env.target.copy()))
        if res.done:
            break
    final = {}
    try:
        final = {n: env.part_pose(n)[0] - np.array([0, 0, BASE_Z]) for n in env.part_body if not n.startswith("clutter")}
    except Exception:  # noqa: BLE001
        final = {}
    stop = (getattr(res, "limits", None) or {}).get("protective_stop") if res is not None else None
    return dict(actions=acts, pred=pred, success=bool(res is not None and res.done and res.success and not stop),
                final=final, force=float(getattr(env, "safety_peaks", {}).get("tcp_force_n", 0.0)))


def perturb_world(world, rng, sig_xy=0.001, sig_yaw=0.035, sig_fx=0.0007, sig_fyaw=0.004):
    """A copy of the world with pose noise of about the perception error."""
    import copy
    from .robot import rot_z
    w = copy.deepcopy(world)
    fx, fy, fyaw = w.fixture
    w.fixture = (fx + rng.normal(0, sig_fx), fy + rng.normal(0, sig_fx), fyaw + rng.normal(0, sig_fyaw))
    for p in w.parts.values():
        p.pos = p.pos + np.array([rng.normal(0, sig_xy), rng.normal(0, sig_xy), 0.0])
        p.rot = rot_z(rng.normal(0, sig_yaw)) @ p.rot
    return w


class LiveRun:
    """Run the expert in a worker thread on the twin, interleaved with the real episode.

    Outside contact phases the expert runs ahead on the twin (actions are buffered, chunks of up to 16). In the
    phases where B's guarded skills read tracking lag (insert / seat ... until release), every twin step waits for
    the REAL observation, and the twin's measured arm joints are overwritten with the real ones, so the expert's
    stop/spiral logic reacts to the real contact. Items from `next_item()`: ("act", (delta, grip)),
    ("sync",) = needs the real observation after all actions so far, ("done", result).
    """

    LIVE_PHASES = ("insert", "seat")

    def __init__(self, twin: "Twin", env, expert_fn):
        import queue
        import threading
        self.twin, self.env = twin, env
        self.out = queue.Queue()
        self.inp = queue.Queue()
        self.live = False
        self.steps = 0
        self.diverged = None
        el = twin.el
        orig_step = env.step
        run = self

        def step(action):
            run.out.put(("act", (list(action.values), float(action.gripper))))
            res = orig_step(action)
            run.steps += 1
            if run.live or run.steps % 16 == 0:
                run.out.put(("sync",))
                obs = run.inp.get()
                if obs is None:
                    raise el.EpisodeDone()
                g_real = float(obs["proprio"]["gripper"])
                g_twin = float(res.obs.gripper)
                q = np.asarray(obs["proprio"]["joint_pos"], float)
                if abs(g_real - g_twin) > 0.1 or (not run.live and np.max(np.abs(q - res.obs.joint_pos)) > 0.08):
                    run.diverged = f"grip {g_real:.2f} vs twin {g_twin:.2f}, dq {np.max(np.abs(q - res.obs.joint_pos)):.3f}"
                    raise el.EpisodeDone()
                if run.live:
                    env.data.qpos[:6] = q
                    env.data.qvel[:6] = np.asarray(obs["proprio"]["joint_vel"], float)
                    mujoco.mj_forward(env.model, env.data)
            return res

        env.step = step
        ctl = el.Ctl(env, max_steps=1200)
        orig_phase = ctl.phase

        def phase(name):
            orig_phase(name)
            low = name.lower()
            run.live = any(low.startswith(p) for p in run.LIVE_PHASES)

        ctl.phase = phase
        self.ctl = ctl

        def worker():
            result = dict(success=False, err=None, checkpoint=None)
            try:
                try:
                    expert_fn(ctl)
                finally:
                    env.__dict__.pop("step", None)  # unwrap: the twin env is cached and reused by later plans
            except el.EpisodeDone:
                pass
            except Checkpoint as exc:
                result["checkpoint"] = str(exc)
            except Exception as exc:  # noqa: BLE001
                result["err"] = repr(exc)
            result["success"] = bool(ctl.last is not None and ctl.last.success)
            result["diverged"] = self.diverged
            self.out.put(("done", result))

        self.thread = threading.Thread(target=worker, daemon=True)
        self.thread.start()

    def next_item(self, timeout: float = 30.0):
        import queue
        try:
            return self.out.get(timeout=timeout)
        except queue.Empty:
            return ("done", dict(success=False, err="timeout", checkpoint=None))

    def give_obs(self, obs) -> None:
        self.inp.put(obs)

    def stop(self) -> None:
        self.inp.put(None)
        self.thread.join(timeout=10.0)
        self.env.__dict__.pop("step", None)


FLANGE_CAP = float(os.environ.get("RCP_FCAP", "0.52"))  # m/s (always-on protective stop at 0.6 m/s)
_J1 = (-2.932028 - math.radians(87), -2.932028 + math.radians(87))
_J3 = (math.radians(-157), math.radians(-33))
_BOX = dict(bottom=-0.18, left=0.43, right=-0.58, back=-0.48, front=0.93)  # 2 cm inside the safety box
_BOX_LINE = dict(bottom=-0.195, left=0.445, right=-0.595, back=-0.495, front=0.945)  # lines: 5 mm inside


def install_safety(el) -> None:
    """Make Track B's controller respect the always-on safety limits (contestant SAFETY.md): every step's commanded
    flange speed under FLANGE_CAP (split into sub-steps, same final target), IK kept inside J1/J3 ranges, and
    joint origins outside the box treated as collisions by the planners."""
    if getattr(el, "_c_safety", False):
        return
    Ctl, Kin = el.Ctl, el.Kin
    orig_step_to = Ctl.step_to
    orig_kin_init = Kin.__init__
    orig_contacts = Kin.contacts

    def kin_init(self, env, *a, **k):
        orig_kin_init(self, env, *a, **k)
        self.lo = self.lo.copy()
        self.hi = self.hi.copy()
        self.lo[0], self.hi[0] = max(self.lo[0], _J1[0]), min(self.hi[0], _J1[1])
        self.lo[2], self.hi[2] = max(self.lo[2], _J3[0]), min(self.hi[2], _J3[1])
        m = self.m
        self._flange = m.body("tool0").id
        self._base = m.body("base_link").id
        self._boxb = [m.body(b).id for b in ("shoulder_link", "upper_arm_link", "forearm_link", "wrist_1_link",
                                              "wrist_2_link", "wrist_3_link", "tool0")]
        self._dofs = [int(m.jnt_dofadr[m.joint(j).id]) for j in ("shoulder_pan_joint", "shoulder_lift_joint",
                                                                   "elbow_joint", "wrist_1_joint", "wrist_2_joint",
                                                                   "wrist_3_joint")]
        self._jf = np.zeros((3, m.nv))
        self._sd = mujoco.MjData(m)

    def contacts(self, q, *a, **k):
        out = orig_contacts(self, q, *a, **k)
        d = self.d  # orig_contacts ran mj_forward at q on this data
        pts = d.xpos[self._boxb] - d.xpos[self._base]
        if ((pts[:, 2] < _BOX["bottom"]).any() or (pts[:, 1] > _BOX["left"]).any() or (pts[:, 1] < _BOX["right"]).any()
                or (pts[:, 0] < _BOX["back"]).any() or (pts[:, 0] > _BOX["front"]).any()
                or not (_J1[0] <= q[0] <= _J1[1]) or not (_J3[0] <= q[2] <= _J3[1])):
            out = list(out) + [("safety_box", "joint_origin", -0.01)]
        return out

    def flange_speed(kin, target, dq):
        sd = kin._sd
        sd.qpos[:6] = target
        mujoco.mj_kinematics(kin.m, sd)
        mujoco.mj_comPos(kin.m, sd)
        mujoco.mj_jacBody(kin.m, sd, kin._jf, None, kin._flange)
        return float(np.linalg.norm(kin._jf[:, kin._dofs] @ dq)) / 0.05

    def step_to(self, q_des, grip=None):
        t0 = self.env.target.copy()
        if os.environ.get("RCP_BOXDBG") == "1":
            sd = self.kin._sd
            sd.qpos[:6] = np.asarray(q_des, float)
            mujoco.mj_kinematics(self.kin.m, sd)
            pts = sd.xpos[self.kin._boxb] - sd.xpos[self.kin._base]
            bad = [(i, np.round(p_, 3).tolist()) for i, p_ in enumerate(pts) if p_[1] < -0.59 or p_[1] > 0.44
                   or p_[0] > 0.94 or p_[2] < -0.19]
            if bad:
                print("[boxdbg]", self.log.phases[-1] if self.log.phases else None, bad, np.round(q_des, 3).tolist())
        delta = np.clip(np.asarray(q_des, float) - t0, -0.049, 0.049)
        v = flange_speed(self.kin, t0 + delta, delta)
        n = int(math.ceil(v / FLANGE_CAP))
        if n <= 1:
            return orig_step_to(self, q_des, grip)
        for k in range(1, n + 1):
            orig_step_to(self, t0 + delta * k / n, grip)

    orig_plan_line = Ctl.plan_line

    def out_of_box(kin, qs) -> bool:
        sd = kin._sd
        for q in qs[::2] + qs[-1:]:
            sd.qpos[:6] = q
            mujoco.mj_kinematics(kin.m, sd)
            pts = sd.xpos[kin._boxb] - sd.xpos[kin._base]
            B = _BOX_LINE
            if ((pts[:, 2] < B["bottom"]).any() or (pts[:, 1] > B["left"]).any()
                    or (pts[:, 1] < B["right"]).any() or (pts[:, 0] < B["back"]).any()
                    or (pts[:, 0] > B["front"]).any() or not (_J1[0] <= q[0] <= _J1[1])
                    or not (_J3[0] <= q[2] <= _J3[1])):
                return True
        return False

    def plan_line(self, p1, R1, q0=None, **kw):
        """A straight line that sweeps a joint origin out of the box (typically: a held bolt turned upright while
        the arm crosses from the right edge, wrist 2 swinging out): split the rotation from the translation."""
        qs = orig_plan_line(self, p1, R1, q0, **kw)
        if os.environ.get("RCP_LINEFIX", "0") != "1" or not out_of_box(self.kin, qs):
            return qs
        q0_ = self.q if q0 is None else q0
        p0, R0 = self.kin.fk(q0_)
        p1 = np.asarray(p1, float)
        mid = 0.5 * (p0 + p1)
        for way in ((p1, R0), (p0, R1), (mid, R0)):
            try:
                a = orig_plan_line(self, way[0], way[1], q0_, **kw)
                if way[0] is mid:
                    b = orig_plan_line(self, mid, R1, a[-1], **kw)
                    a = a + b
                rest = orig_plan_line(self, p1, R1, a[-1], **kw)
            except el.ExpertFailure:
                continue
            if not out_of_box(self.kin, a + rest):
                return a + rest
        # free-space joint interpolation to an IK solution of the end pose (start and end inside the box)
        try:
            q1, err = self.kin.ik(p1, R1, q0_, iters=200)
            if err < 0.002:
                q1[5] = q0_[5] + ((q1[5] - q0_[5] + math.pi) % (2 * math.pi) - math.pi)
                n = int(max(8, math.ceil(np.max(np.abs(q1 - q0_)) / 0.01)))
                js = [q0_ + (q1 - q0_) * (i / n) for i in range(1, n + 1)]
                if not out_of_box(self.kin, js) and not any(self.collides(q, False, ("safety_box",)) for q in js[::4]):
                    if os.environ.get("RCP_BOXDBG") == "1":
                        print("[boxdbg] line -> joint move", np.round(p0, 3).tolist(), np.round(p1, 3).tolist())
                    return js
        except Exception:  # noqa: BLE001
            pass
        if os.environ.get("RCP_BOXDBG") == "1":
            def wy(q):
                sd = self.kin._sd
                sd.qpos[:6] = q
                mujoco.mj_kinematics(self.kin.m, sd)
                return np.round((sd.xpos[self.kin._boxb] - sd.xpos[self.kin._base])[:, 1].min(), 3)
            try:
                q1d, e1d = self.kin.ik(p1, R1, q0_, iters=200)
            except Exception:  # noqa: BLE001
                q1d, e1d = q0_, -1
            print("[boxdbg] line fix failed", np.round(p0, 3).tolist(), np.round(p1, 3).tolist(), "start ymin", wy(q0_),
                  "end ymin", wy(q1d), "basemat", np.round(self.kin._sd.xmat[self.kin._base], 2).tolist(), "pts", np.round(self.kin._sd.xpos[self.kin._boxb] - self.kin._sd.xpos[self.kin._base], 3).tolist(), "ik err", round(float(e1d), 4), "q0", np.round(q0_, 2).tolist(), "q1", np.round(q1d, 2).tolist())
        return qs

    Kin.__init__ = kin_init
    Kin.contacts = contacts
    Ctl.step_to = step_to
    Ctl.plan_line = plan_line
    el._c_safety = True


RELOC_SPOTS = [(0.70, -0.25), (0.64, -0.30), (0.76, -0.32), (0.70, -0.36), (0.62, -0.22), (0.78, -0.22),
               (0.60, -0.18), (0.68, -0.18), (0.56, -0.26), (0.84, -0.24)]


def relocate_expert(ex, el, name: str, state: dict, rank: int = 0, then=None):
    """Pose change when no plan reaches a goal: a leaning/standing bolt is laid down, a nut on edge toppled;
    otherwise the part is picked and set down flat on a free central table spot (away from the box edges and
    the fixture), so the goal plan can start from an easy pose next time."""
    import types

    def run(ctl):
        env = ctl.env
        sc = ex.Scene(env)
        part = sc.part(name)
        pos, R = sc.pose(name)
        if part.shape == "bolt" and abs(R[2, 0]) > 0.5:
            ex._c_checkpoints = False
            ex.lay_down_leaning_bolt(ctl, sc, name)
            state["done"] = "laid down"
            ctl.hold(8, grip=1.0)
            if then is not None:
                then(ctl)
            return
        if part.shape == "nut" and ex.is_on_edge(sc, name):
            ex._c_checkpoints = False
            ex.topple_nut(ctl, sc, name)
            state["done"] = "toppled"
            ctl.hold(8, grip=1.0)
            if then is not None:
                then(ctl)
            return
        others = [sc.pose(n)[0][:2] for n in env.part_body
                  if n != name and (not n.startswith("clutter") or n in env.active_clutter)]
        from . import c2plan
        others += [np.asarray(o, float) for o in c2plan.OBSTACLES]
        fx = np.array([env.fixture_pose.x, env.fixture_pose.y])

        def free(xy):
            xy = np.asarray(xy)
            d = min([np.linalg.norm(xy - o) for o in others] + [1.0])
            return min(d, np.linalg.norm(xy - fx) - 0.12) - 0.3 * np.linalg.norm(xy - pos[:2])
        spots = sorted([s_ for s_ in RELOC_SPOTS if np.linalg.norm(np.asarray(s_) - pos[:2]) >= 0.06], key=free,
                       reverse=True)
        if rank >= len(spots):
            raise el.ExpertFailure("no relocation spot left")
        spot = spots[rank]
        if part.shape == "bolt":
            ex.pick_bolt(ctl, sc, name)
        elif part.shape == "nut":
            ex.pick_nut(ctl, sc, name)
        else:
            ex.pick_washer(ctl, sc, name)
        tray = sc.seat("tray")
        fake = types.SimpleNamespace(**{k: getattr(tray, k) for k in dir(tray) if not k.startswith("__")})
        fake.xy = np.array(spot, float)
        fake.floor_z = 0.0
        orig_seat = sc.seat
        sc.seat = lambda s, _o=orig_seat: fake if s == "tray" else _o(s)
        try:
            ex.tray_place(ctl, sc, name)
        finally:
            sc.seat = orig_seat
        ex.retreat(ctl)
        p_new = sc.pose(name)[0]
        if np.linalg.norm(p_new[:2] - np.asarray(spot)) > 0.06:
            raise el.ExpertFailure("relocation missed the spot")
        state["done"] = f"moved to {spot}"
        ctl.hold(8, grip=1.0)
        if then is not None:
            then(ctl)
    return run


class gentle:
    """Context: Track B's expert at about half speed near contacts (pushes, descents, placing), for plans whose
    twin run shows a TCP force near the 150 N protective stop."""
    ENV = {"SK_TOPV": "0.04"}
    P_KEYS = ("v_near", "v_place", "v_contact", "topple_v")

    def __init__(self, ex, factor: float = 0.5):
        self.ex, self.f = ex, factor

    def __enter__(self):
        self.old_env = {k: os.environ.get(k) for k in self.ENV}
        os.environ.update(self.ENV)
        P = self.ex.P
        self.old_p = {k: getattr(P, k) for k in self.P_KEYS if hasattr(P, k)}
        for k, v in self.old_p.items():
            setattr(P, k, v * self.f)
        return self

    def __exit__(self, *a):
        for k, v in self.old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        for k, v in self.old_p.items():
            setattr(self.ex.P, k, v)
        return False
