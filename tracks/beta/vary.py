"""How a simulated scene varies: ONE description (vary.json) and ONE implementation, for data generation
(recorder.py, referee.py) and for evaluation (tracks/D_eval/dave_eval.py --noise, tracks/D_eval/frame_tap.py).

vary.json holds every axis (its 1x value, slider range, where it acts, and where the value comes from), the named
presets ("judged": nothing, "realistic": sensor / arm / physics noise at measured or estimated real amounts, "data":
track beta's training mix) and the wider engine profile (lighting, tints, cameras, fixture pose).

Where an axis acts:
  wire    on what crosses the policy API (class Wire, used by the evaluator's pass-through): commanded target
          jitter, joint / gripper reading noise, pixel noise, brightness, JPEG quality, reading delay, the real
          gripper's reading of a held part
  engine  inside the organisers' engine (configure(), then any TabletopEnv, or this file as a drop-in for
          `python -m rc_engine`): arm start offset, part mass and friction, pad friction, wrist camera pose, wider
          part start positions, clustered / heavy / piled clutter, fixture colour, mishap starts
  expert  in the recorder only (execution noise on the expert's targets)
Every draw is a function of the episode seed alone, so two runs of the same seeds pair up. The engine's files are
never edited: TabletopEnv methods are wrapped. With no engine axis set nothing is wrapped, and with the wrappers
in place but nothing set an episode plays exactly as in the plain engine (test_vary.py).

What each reset drew (the axes' values AND the engine's own scene draw: room, fixture pose, camera shifts, part
positions) is in DRAWN, and appended as one JSON line to $DAVE_VARIATION_LOG when that is set.

  DAVE_VARIATION='{"mass": 0.15, "clutter": 1}' DAVE_VARIATION_LOG=/tmp/v.jsonl python vary.py --port 8090 --task-packs DIR
"""
from __future__ import annotations

import base64
import io
import json
import math
import os
from pathlib import Path
from typing import Any, Callable

import numpy as np

HERE = Path(__file__).resolve().parent
_DOC = json.loads((HERE / "vary.json").read_text())
AXES: dict[str, dict] = _DOC["axes"]
PRESETS: dict[str, dict] = _DOC["presets"]
WIDE: dict = _DOC["wide_profile"]
WIRE = {k for k, v in AXES.items() if v["where"] == "wire"}
ENGINE = {k for k, v in AXES.items() if v["where"] == "engine"}
PARTS_MANIFEST = HERE.parents[1] / "data" / "beta_parts" / "manifest.json"  # the 38 sizes the kit lacks + looks
CAMS = ("wrist", "left", "right")
MAX_DELTA = 0.05  # the engine's joint step clamp, rad
SPAWN_MAX = 0.06  # the engine's own limit on spawn.jitter (tabletop._parse_part)
SALT = 0x44415645
PADS = ("gripper/left_pad1", "gripper/right_pad1")
# Model arrays changed by the mass and friction axes, directly or through mj_setConst.
FIELDS = ("body_mass", "body_inertia", "body_subtreemass", "body_invweight0", "dof_invweight0", "dof_M0",
          "actuator_acc0", "geom_friction")
KIT_CLUTTER = ("nut_m12", "nut_m16", "nut_m20", "washer_m12", "washer_m16", "washer_m20")
# The simulator's gripper: reading (0..1) -> gap between the pads (m). Copied from the policy's own table,
# rcpolicy/gripper.py (_O, _GAP, gap_for_opening) of the public build sub-25. Used by the real_grip wire axis.
GRIP_O = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0)
GRIP_GAP = (-0.0003, -0.0001, 0.0109, 0.0267, 0.0423, 0.0576, 0.0727, 0.1014, 0.1274)
GRIP_HELD, GRIP_STILL = 0.03, 0.005  # real_grip: fingers this far short of the command, and this still, hold a part
GRIP_DEAD = 2  # real_grip_rate: steps from a closing command to the first movement of the real fingers
GRIP_SHUT = 0.064  # real_grip_held: the simulator's held reading is GRIP_SHUT + width / real_grip_held
# Axes that draw random numbers, in the order that gives each its own stream. An axis marked "draws": false in
# vary.json is left out, so adding one never moves the streams of the others.
DRAWING = sorted(k for k, v in AXES.items() if v.get("draws", True))

CFG: dict[str, float] = {}   # the engine axes in force (configure)
DRAWN: dict[str, Any] = {}   # what the last reset drew
_LOG: str | None = None
_patched = False
_home: tuple[float, ...] | None = None  # the shifted home of the reset in progress


def _rng(seed: int, key: str) -> np.random.Generator:
    return np.random.default_rng([int(seed), SALT, DRAWING.index(key)])


def gap_for_opening(o: float) -> float:
    """Pad gap (m) of the simulator's gripper at reading `o` (rcpolicy/gripper.py)."""
    return float(np.interp(o, GRIP_O, GRIP_GAP))


# ------------------------------------------------------------------------------------------------- wire
class Wire:
    """Noise on what crosses the policy API. action() edits a /step request's action, observation() a reply's."""

    def __init__(self, cfg: dict[str, float], seed: int) -> None:
        if set(cfg) - WIRE:
            raise ValueError(f"not wire axes: {sorted(set(cfg) - WIRE)}")
        if (cfg.get("real_grip_rate") or cfg.get("real_grip_held")) and not cfg.get("real_grip"):
            raise ValueError("real_grip_rate and real_grip_held need real_grip")
        self.cfg = cfg
        self.rng = np.random.default_rng([seed, 0xDA7E])
        self.reset()

    def reset(self) -> None:
        """A /reset starts a new scene: the target jitter restarts from zero, the delay line empties."""
        self.prev = np.zeros(6)
        self.gains = {c: 1.0 + self.cfg.get("gain", 0.0) * self.rng.standard_normal() for c in CAMS}
        self.line: list[tuple[dict, dict]] = []
        self.pics: list[dict] = []           # image_delay: the pictures of the last steps
        self.grip_cmd: float | None = None   # real_grip: the last commanded gripper value
        self.grip_seen: float | None = None  # real_grip: the engine's reading in the previous observation
        self.grip_cmds: list[float] = []     # real_grip_rate: the gripper command of every step of the last chunk
        self.grip_rep: float | None = None   # real_grip_rate: the reading reported last
        self.grip_last: float | None = None  # real_grip_rate: the previous step's command
        self.grip_age = GRIP_DEAD            # real_grip_rate: steps since the command last went down

    def action(self, action: dict) -> None:
        """Jitter n_k on the commanded target: sent as delta + n_k - n_(k-1), so it does not accumulate.
        real_grip: remember the last commanded gripper value (of a chunk: its last action)."""
        if self.cfg.get("real_grip"):
            try:
                acts = action["actions"] if action["type"] == "action_chunk" else [action]
                self.grip_cmds = [min(1.0, max(0.0, float(a["gripper"]))) for a in acts]  # clamped as the engine does
                self.grip_cmd = self.grip_cmds[-1]
            except (KeyError, IndexError, TypeError, ValueError):
                pass  # a malformed action is the engine's to refuse: the last command stands
        if "track_rad" not in self.cfg:
            return
        for a in (action["actions"] if action["type"] == "action_chunk" else [action]):
            n = self.cfg["track_rad"] * self.rng.standard_normal(6)
            a["values"] = np.clip(np.asarray(a["values"]) + n - self.prev, -MAX_DELTA, MAX_DELTA).tolist()
            self.prev = n

    def _picture(self, b64: str, cam: str) -> str:
        from PIL import Image

        a = np.asarray(Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB"), dtype=np.float32)
        a = a * self.gains[cam] + self.cfg.get("pixel", 0.0) * self.rng.standard_normal(a.shape, dtype=np.float32)
        buf = io.BytesIO()
        Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(buf, "JPEG", quality=int(self.cfg.get("jpeg", 90)))
        return base64.b64encode(buf.getvalue()).decode()

    def _real_grip(self, obs: dict) -> None:
        """The real gripper's number for a held part (issue #50). The simulator's fingers stopped by a part read
        opening_for_gap(width) (0.321 on a 30 mm shank); the real sensor reads width / 149.4 mm (0.203). Fingers
        are taken as stopped by a part when the reading is more than GRIP_HELD above the last command and moved by
        less than GRIP_STILL since the previous observation (one observation per /step, so per chunk: the first
        reading after the fingers stop is still the simulator's). Free fingers read the same in both. No random
        draw; the reading is replaced before the delay line and the additive gripper noise.
        real_grip_rate: the REPORTED reading also closes as slowly as the real gripper: toward the real number
        (here for any fingers short of the command, still or not) by at most the rate per step, from GRIP_DEAD
        steps after the command went down. A rising reading passes at once (the real gripper opens faster than
        the simulator's). The simulated fingers themselves are not slowed.
        real_grip_held: the width of the held part is taken from the simulator's reading under load (measured:
        0.064 + width / 157 mm) instead of the free-finger table, which is about 10 mm short on parts of 30 mm and
        more."""
        rate = self.cfg.get("real_grip_rate")
        pr = obs["proprio"] = dict(obs["proprio"])
        g = float(pr["gripper"])
        short = self.grip_cmd is not None and g - self.grip_cmd > GRIP_HELD
        still = self.grip_seen is not None and abs(g - self.grip_seen) < GRIP_STILL
        self.grip_seen = g
        # the width between the stopped fingers: from the free-finger table, or (real_grip_held) from the reading the
        # simulator's gripper gives under load, GRIP_SHUT + width / real_grip_held
        held = self.cfg.get("real_grip_held")
        width = (g - GRIP_SHUT) * held if held else gap_for_opening(g)
        real = float(np.clip(width / self.cfg["real_grip"], 0.0, 1.0)) if short and (still or rate) else g
        if rate:
            moving = 0
            for c in self.grip_cmds:  # one per step played since the previous observation
                self.grip_age = 0 if self.grip_last is not None and c < self.grip_last - 1e-9 else self.grip_age + 1
                self.grip_last = c
                moving += self.grip_age >= GRIP_DEAD
            self.grip_cmds = []
            if self.grip_rep is None or real >= self.grip_rep:
                self.grip_rep = real
            else:
                self.grip_rep = max(real, self.grip_rep - rate * moving)
            real = self.grip_rep
        pr["gripper"] = real

    def observation(self, obs: dict) -> None:
        cfg = self.cfg
        if cfg.get("real_grip"):
            self._real_grip(obs)
        if cfg.get("image_delay"):  # the pictures are this many steps older than the joint readings
            self.pics = (self.pics + [obs["images"]])[-(int(cfg["image_delay"]) + 1):]
            obs["images"] = dict(self.pics[0])
        if cfg.get("delay"):  # the policy reads the cameras and joints of `delay` steps ago
            self.line = (self.line + [(obs["images"], obs["proprio"])])[-(int(cfg["delay"]) + 1):]
            obs["images"], obs["proprio"] = dict(self.line[0][0]), dict(self.line[0][1])
        if {"pixel", "gain", "jpeg"} & set(cfg):
            obs["images"] = {c: self._picture(obs["images"][c], c) for c in CAMS}
        pr = obs["proprio"] = dict(obs["proprio"])
        if "joint_rad" in cfg:
            pr["joint_pos"] = (np.asarray(pr["joint_pos"]) + cfg["joint_rad"] * self.rng.standard_normal(6)).tolist()
        if "gripper" in cfg:
            pr["gripper"] = float(np.clip(pr["gripper"] + cfg["gripper"] * self.rng.standard_normal(), 0.0, 1.0))


# ------------------------------------------------------------------------------------------------- engine
def configure(cfg: dict[str, float], log: str | None = None) -> None:
    """Put the engine axes of `cfg` in force for every episode from now on (axes at 0 are dropped)."""
    global CFG, _LOG
    cfg = {k: float(v) for k, v in cfg.items() if float(v) != 0}
    if set(cfg) - ENGINE:
        raise ValueError(f"not engine axes: {sorted(set(cfg) - ENGINE)}; known: {sorted(ENGINE)}")
    if any(v < 0 for v in cfg.values()):
        raise ValueError("variation values must be >= 0")
    if cfg.get("spawn_m", 0.0) > SPAWN_MAX:
        raise ValueError(f"spawn_m is at most {SPAWN_MAX} m: the engine refuses a wider start-position spread")
    orphans = {"clutter_heavy", "clutter_pile", "clutter_sizes", "clutter_looks"} & set(cfg)
    if orphans and "clutter" not in cfg:
        raise ValueError(f"{sorted(orphans)} need clutter = 1")
    if "clutter_sizes" in cfg and not PARTS_MANIFEST.exists():
        raise FileNotFoundError(f"clutter_sizes needs {PARTS_MANIFEST} (tracks/beta/convert_simready.py)")
    CFG, _LOG = cfg, log
    if cfg or log:
        _patch()
    if "spawn_m" in cfg:
        _patch_spawns(cfg["spawn_m"])


def install_wide() -> Any:
    """Our wider profile as the engine's "eval" profile, in-process: env.reset(seed, options={"profile": "eval"})."""
    from rc_engine.tasks import variation

    variation._EVAL = variation.Profile.from_json(WIDE)  # noqa: SLF001
    return variation._EVAL  # noqa: SLF001


def _physics(env: Any, seed: int) -> None:
    """Restore the scene's nominal masses and frictions, then apply this seed's factors."""
    import mujoco

    m = env.model
    kept = env.__dict__.get("_vary_nominal")  # lives with the scene: variants swap the env's attributes
    if kept is None or kept[0] is not m:
        kept = env._vary_nominal = (m, {f: getattr(m, f).copy() for f in FIELDS}, mujoco.MjData(m))
    _m, nominal, scratch = kept
    for f, value in nominal.items():
        getattr(m, f)[:] = value
    parts = sorted(env.part_body)
    for key in ("mass", "friction"):
        if key in CFG:
            factors = np.exp(CFG[key] * _rng(seed, key).standard_normal(len(parts)))
            DRAWN[key] = dict(zip(parts, factors.round(4).tolist()))
            for name, f in zip(parts, factors):
                body = env.part_body[name]
                if key == "mass":
                    m.body_mass[body] *= f
                    m.body_inertia[body] *= f
                else:
                    m.geom_friction[(m.geom_bodyid == body) & (m.geom_contype != 0)] *= f
    if "mass" in CFG:
        mujoco.mj_setConst(m, scratch)
    if "pad_friction" in CFG:
        DRAWN["pad_friction"] = float(np.exp(CFG["pad_friction"] * _rng(seed, "pad_friction").standard_normal()))
        for pad in PADS:
            m.geom_friction[m.geom(pad).id] *= DRAWN["pad_friction"]


def _wrist_camera(env: Any, seed: int) -> None:
    """On top of the engine's own camera poses (it rewrites them from its base at every episode)."""
    import mujoco

    m = env.model
    cam = m.camera("wrist").id
    if "wrist_cam_m" in CFG:
        d = CFG["wrist_cam_m"] * _rng(seed, "wrist_cam_m").standard_normal(3)
        m.cam_pos[cam] += d
        DRAWN["wrist_cam_m"] = d.round(5).tolist()
    if "wrist_cam_deg" in CFG:
        d = CFG["wrist_cam_deg"] * _rng(seed, "wrist_cam_deg").standard_normal(3)
        quat = m.cam_quat[cam].copy()
        mujoco.mju_quatIntegrate(quat, np.radians(d), 1.0)
        m.cam_quat[cam] = quat
        DRAWN["wrist_cam_deg"] = d.round(4).tolist()


def _scene(env: Any, ep: Any) -> None:
    """The engine's own draw for this episode, and the fixture colour axis."""
    DRAWN.update(profile=ep.profile, room=ep.room, fixture=[round(float(v), 4) for v in (ep.fixture.x, ep.fixture.y, ep.fixture.yaw)],
                 camera_shift_m={k: round(float(np.linalg.norm(v[0])), 4) for k, v in ep.camera_offset.items()},
                 ambient=round(float(ep.ambient_scale), 3))
    if "jig_colour" in CFG:
        import colorsys

        rng = _rng(ep.seed, "jig_colour")
        if rng.random() < CFG["jig_colour"]:  # any hue, not too grey, not too dark or washed out
            rgb = colorsys.hsv_to_rgb(float(rng.random()), float(rng.uniform(0.35, 0.9)), float(rng.uniform(0.45, 0.95)))
            env.model.mat_rgba[env.model.material("mat_fixture_body").id, :3] = rgb
            DRAWN["jig_rgb"] = [round(c, 3) for c in rgb]


def _patch() -> None:
    """Wrap the TabletopEnv methods that set up an episode. They read CFG at every episode."""
    global _patched
    if _patched:
        return
    _patched = True
    from rc_engine import episode as E
    from rc_engine.tasks import tabletop as T

    env_cls = T.TabletopEnv
    reset, apply_episode, apply_cameras = env_cls.reset, env_cls._apply_episode, env_cls._apply_cameras
    home, initial_state, manager_reset = env_cls._home, env_cls._initial_state, E.EpisodeManager.reset

    def at_home(q: tuple[float, ...] | None, fn: Callable, *args: Any) -> Any:
        if q is None:
            return fn(*args)
        nominal, T.HOME_Q = T.HOME_Q, q
        try:
            return fn(*args)
        finally:
            T.HOME_Q = nominal

    def vary_reset(self: Any, seed: int, options: dict | None = None) -> Any:
        DRAWN.clear()
        DRAWN["seed"] = int(seed)

        def scene() -> Any:
            global _home
            if "home_deg" in CFG:  # measured joints, servo command and the tracked target all start offset
                offset = CFG["home_deg"] * _rng(seed, "home_deg").standard_normal(len(T.HOME_Q))
                _home = tuple(np.asarray(T.HOME_Q) + np.radians(offset))
                DRAWN["home_deg"] = offset.round(4).tolist()
            try:
                return reset(self, seed, options)
            finally:
                _home = None

        obs = scene()
        if _start_state(self, seed, scene):
            obs = self._obs()
        DRAWN["parts"] = {tp.name: [round(float(v), 4) for v in self.part_pose(tp.name)[0][:2]] for tp in self.task.parts}
        if _LOG:
            with open(_LOG, "a") as f:
                f.write(json.dumps(DRAWN) + "\n")
        return obs

    def vary_apply_episode(self: Any, ep: Any) -> None:
        apply_episode(self, ep)
        _physics(self, ep.seed)
        _scene(self, ep)

    def vary_apply_cameras(self: Any, ep: Any) -> None:
        apply_cameras(self, ep)
        _wrist_camera(self, ep.seed)

    def vary_home(self: Any) -> None:
        at_home(_home, home, self)

    def vary_initial_state(self: Any, data: Any, ep: Any, layout: dict) -> None:
        at_home(_home if data is self.data else None, initial_state, self, data, ep, layout)  # goal data: nominal

    def vary_manager_reset(self: Any, body: dict) -> dict:
        """The engine server keeps one env per task; clutter bodies are built with the env, so each episode with
        the clutter axis gets a new one."""
        tid, seed = body.get("task_id"), body.get("seed")
        if "clutter" in CFG and tid in self.envs and isinstance(seed, int) and not isinstance(seed, bool):
            old = self.envs[tid]
            self.envs[tid] = make_env(old.task_def, seed)
            old.close()
        return manager_reset(self, body)

    from rc_engine.tasks import variation as V

    draw_fixture = V.draw_fixture

    def vary_draw_fixture(ep: Any, *args: Any, **kwargs: Any) -> None:
        """The engine's own fixture draw, then the fixed shift of the real cell (issue 118). Applied here, before
        the layout, so that a part that starts leaning on the fixture leans on the moved one."""
        draw_fixture(ep, *args, **kwargs)
        back = CFG.get("fixture_back_m", 0.0)
        side = CFG.get("fixture_side_m", 0.0) - CFG.get("fixture_left_m", 0.0)
        if back or side:
            fx = ep.fixture
            ep.fixture = type(fx)(fx.x - back, fx.y - side, fx.yaw)

    V.draw_fixture = vary_draw_fixture
    env_cls.reset, env_cls._apply_episode, env_cls._apply_cameras = vary_reset, vary_apply_episode, vary_apply_cameras
    env_cls._home, env_cls._initial_state, E.EpisodeManager.reset = vary_home, vary_initial_state, vary_manager_reset


# ------------------------------------------------------------------------------------------------- part positions
def widen_spawns(entry: dict, target: float, make: Callable[[dict], Any]) -> dict:
    """The task (or variant) definition with every part's spawn.jitter raised toward `target`: one part and one
    axis at a time, each by the largest of a few fractions of the way that `make` (the engine's own task
    validation) still accepts. A coordinate the layout rules leave no room for stays as it was."""
    parts = [{**p, "spawn": {**p["spawn"], "jitter": list(p["spawn"].get("jitter", [0.01, 0.01]))}}
             for p in entry["parts"]]
    for part in parts:
        for axis in (0, 1):
            start = part["spawn"]["jitter"][axis]
            for share in (1.0, 0.75, 0.5, 0.25):
                part["spawn"]["jitter"][axis] = start + share * max(0.0, target - start)
                try:
                    make({**entry, "parts": parts})
                except ValueError:  # the engine's layout rules refuse this spread here: try a smaller one
                    part["spawn"]["jitter"][axis] = start
                    continue
                break
    return {**entry, "parts": parts}


def _patch_spawns(target: float) -> None:
    """Every task the engine parses from now on gets the wider spread (a wider scene, not a per-seed draw: the
    seed's own draw is kept and stretched); the built-in public tasks are parsed again."""
    from rc_engine.tasks import tabletop as T

    plain = T.TableTask.from_json.__func__

    def from_json(cls: type, entry: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(entry, dict) and isinstance(entry.get("parts"), list):
            entry = widen_spawns(entry, target, lambda e: plain(cls, e, *args, **kwargs))
        return plain(cls, entry, *args, **kwargs)

    T.TableTask.from_json = classmethod(from_json)
    T.PUBLIC_TASKS = T._public_tasks()
    T.TASKS.clear()
    T.TASKS.update({task.task_id: task for task in T.PUBLIC_TASKS})


# ------------------------------------------------------------------------------------------------- clutter
def clutter_plan(seed: int) -> dict:
    """{"heavy", "parts", "looks", "pile"}: 0-4 parts (5-12 when heavy); with clutter_sizes any of the 51 sizes
    (bolts about 1 in 5, 40 % still from the kit's small nuts and washers), else the kit's small parts; a share
    clutter_looks of them in one of the dataset's four looks, the rest grey PLA; with 4+ parts maybe a pile of
    3-5 of them (clutter parts stacked at the START of the episode; nothing to do with the task's goal)."""
    rng = np.random.default_rng([seed, 0xC1])
    kit = _kit()
    bolts = sorted(p for p in kit if kit[p].shape == "bolt")
    others = sorted(p for p in kit if kit[p].shape != "bolt")
    heavy = bool(rng.random() < CFG.get("clutter_heavy", 0.0))
    n = int(rng.integers(5, 13)) if heavy else int(rng.integers(0, 5))
    parts = []
    for _ in range(n):
        if rng.random() < 0.40 or "clutter_sizes" not in CFG:
            parts.append(str(rng.choice(KIT_CLUTTER)))
        elif rng.random() < 0.20:
            parts.append(str(rng.choice(bolts)))
        else:
            parts.append(str(rng.choice(others)))
    looks = ["pla"] * n
    if "clutter_looks" in CFG:
        mats = sorted(_looks())
        looks = ["pla" if rng.random() < 1.0 - CFG["clutter_looks"] else str(rng.choice(mats)) for _ in parts]
    pile: list[int] = []
    if n >= 4 and rng.random() < CFG.get("clutter_pile", 0.0):
        pile = sorted(int(i) for i in rng.choice(n, size=int(rng.integers(3, min(n, 5) + 1)), replace=False))
    return {"heavy": heavy, "parts": parts, "looks": looks, "pile": pile}


def _looks() -> dict:
    """The four material looks of the organisers' parts dataset, as the engine's own kit manifest keeps them."""
    from rc_engine.tasks import tabletop as T

    return json.loads((Path(T.__file__).parents[1] / "assets" / "fasteners" / "manifest.json").read_text())["materials"]


def _kit() -> dict:
    from rc_engine.tasks import tabletop as T

    if "clutter_sizes" not in CFG:
        return dict(T.KIT)
    return {**T.KIT, **T._load_kit(PARTS_MANIFEST.resolve())}  # noqa: SLF001


def make_env(task: Any, seed: int, **kw: Any) -> Any:
    """The env for this episode: with the clutter axis a NEW env built for the seed's clutter plan (the engine
    compiles clutter bodies with the env), else a plain TabletopEnv. `task`: a task id or a TableTask."""
    from rc_engine.tasks import tabletop as T

    if "clutter" not in CFG:
        return T.TabletopEnv(task, **kw)
    return _clutter_env()(task, clutter_plan(seed), **kw)


_CLUTTER_ENV: type | None = None


def _clutter_env() -> type:
    global _CLUTTER_ENV
    if _CLUTTER_ENV is not None:
        return _CLUTTER_ENV
    import mujoco
    from rc_engine.tasks import tabletop as T

    class ClutterEnv(T.TabletopEnv):
        """TabletopEnv with a clutter plan: its own pool, placed in one or two loose clusters near the task parts
        (never on a goal part's grasp zone: the expert has no clear-the-pile skill), piles settled by physics
        before the episode starts (the goal views see the same pile), metal looks (visual only: mass stays PLA)."""

        plan: dict = {"heavy": False, "parts": [], "looks": [], "pile": []}

        def __init__(self, task: Any, plan: dict, **kw: Any) -> None:
            type(self).plan = plan  # _eval_clutter is a staticmethod called from __init__
            self.plan = plan
            super().__init__(task, **kw)

        @staticmethod
        def _eval_clutter(task: Any) -> tuple:
            kit, out = _kit(), []
            for i, pid in enumerate(ClutterEnv.plan["parts"]):
                k = len(task.clutter) + i
                parked = (T._SHELF[0][0] + 0.05 + 0.12 * (k % 6), T._SHELF[1][0] + 0.12 + 0.25 * (k // 6))  # noqa: SLF001
                out.append(T.TaskPart(f"clutter{k}", kit[pid], T.Spawn(parked, (0.0, 0.0), 0.0, 0.0)))
            return tuple(out)

        def _pool(self) -> tuple:
            return self.clutter_pool[len(self.task.clutter):]  # ours only; the task's own pool stays parked

        def _draw_clutter(self, ep: Any, profile: Any, layout: dict, shapes: dict) -> None:
            pool = self._pool()
            if not pool:
                return
            rng = np.random.default_rng([ep.seed, 0xC2])
            anchors, loose, pile_shapes, zones = list(shapes.values()), [], [], []
            for name in dict.fromkeys(n for g in self.task.goals for n in (g.part, g.on) if n):
                start, part = layout[name], self._parts[name].part
                zones.append(T.grasp_zone(part, start.xy, start.yaw) if start.pose == "lying"
                             else T.clear_around(start.shape(part)))
            (x0, x1), (y0, y1) = T.CLUTTER_REGION
            sigma = 0.05 if self.plan["heavy"] else 0.035
            n_clusters = 2 if (len(pool) > 6 and rng.random() < 0.5) else 1
            centres = [self._cluster_centre(rng, anchors) for _ in range(n_clusters)]
            for i, tp in enumerate(pool):
                in_pile = i in self.plan["pile"]
                for attempt in range(150):
                    yaw = float(rng.uniform(-math.pi, math.pi))
                    spread = 0.012 if in_pile else sigma * (1.0 + attempt / 50)
                    xy = np.clip((centres[0] if in_pile else centres[i % n_clusters]) + rng.normal(0.0, spread, 2),
                                 [x0, y0], [x1, y1])
                    s = T.shape_of(tp.part, xy, yaw)
                    if (not self._free(s, ep.fixture) or any(T.gap(s, z) < 0.0 for z in zones)
                            or any(T.gap(s, o) < 0.005 for o in anchors)  # off the task parts
                            or any(T.gap(s, o) < 0.002 for o in (loose if in_pile else loose + pile_shapes))):
                        continue
                    (pile_shapes if in_pile else loose).append(s)
                    ep.clutter_pose[tp.name] = (xy, yaw)
                    break

        def _cluster_centre(self, rng: np.random.Generator, anchors: list) -> np.ndarray:
            (x0, x1), (y0, y1) = T.CLUTTER_REGION
            middle = np.array([0.5 * (x0 + x1), 0.5 * (y0 + y1)])
            for _ in range(200):
                a = anchors[int(rng.integers(0, len(anchors)))] if anchors else None
                base = 0.5 * (a.caps[0][0] + a.caps[0][1]) if a is not None else middle
                ang, r = float(rng.uniform(-math.pi, math.pi)), float(rng.uniform(0.07, 0.16))
                c = base + r * np.array([math.cos(ang), math.sin(ang)])
                if x0 + 0.03 < c[0] < x1 - 0.03 and y0 + 0.03 < c[1] < y1 - 0.03:
                    return c
            return middle

        def _initial_state(self, data: Any, ep: Any, layout: dict) -> None:
            super()._initial_state(data, ep, layout)
            pool = self._pool()
            members = [pool[i].name for i in self.plan["pile"] if pool[i].name in ep.clutter_pose]
            if len(members) < 2:
                return
            rng = np.random.default_rng([ep.seed, 0xC3])
            z = 0.0
            for name in members:  # stack, then let physics settle
                part = self._parts[name].part
                xy, yaw = ep.clutter_pose[name]
                h = 2 * part.lying_radius
                tilt = float(rng.uniform(-0.25, 0.25))
                q = T._quat_mul(T._yaw_quat(yaw), np.array([math.cos(tilt / 2), math.sin(tilt / 2), 0.0, 0.0]))  # noqa: SLF001
                self._set_part(data, name, np.array([xy[0], xy[1], z + 0.5 * h + 0.004]), q)
                z += h + 0.002
            mujoco.mj_forward(self.model, data)
            for k in range(3000):  # until the pile is still (up to 6 s of sim time)
                mujoco.mj_step(self.model, data)
                if k >= 200 and k % 50 == 0 and float(np.abs(data.qvel).max()) < 0.01:
                    break

        def _apply_episode(self, ep: Any) -> None:
            super()._apply_episode(ep)
            DRAWN["clutter"] = {**self.plan, "placed": len(ep.clutter_pose)}
            mats = _looks()
            for tp, look in zip(self._pool(), self.plan["looks"]):
                if look != "pla":
                    mid = self.model.material(f"mat_{tp.name}").id
                    self.model.mat_rgba[mid] = mats[look]["rgba"]
                    self.model.mat_specular[mid] = mats[look]["specular"]
                    self.model.mat_shininess[mid] = mats[look]["shininess"]

    _CLUTTER_ENV = ClutterEnv
    return ClutterEnv


# ------------------------------------------------------------------------------------------------- start states
def _start_state(env: Any, seed: int, plain_reset: Callable[[], Any]) -> bool:
    """Maybe start the episode from somewhere else than home with the parts as spawned: the scripted expert
    (expert_lib, experts, skills) acts before step 0, then the episode's bookkeeping restarts, so those steps are
    not part of the episode. DRAWN["start"]: home | arm_jitter | arm_moved | dropped | drop_attempt | knocked |
    failed (the mishap went wrong: the scene is the plain one again). True when the scene was touched."""
    p_arm, p_rec = CFG.get("start_arm", 0.0), CFG.get("start_recovery", 0.0)
    rng = _rng(seed, "start_recovery")
    u = rng.random()
    DRAWN["start"] = "home"
    if u >= p_arm + p_rec:
        return False
    import expert_lib
    import skills

    skills.install()
    from rc_engine.tasks import tabletop as T

    render, env.render = env.render, False
    ctl = expert_lib.Ctl(env)
    kinds = (_arm_jitter,) if u < p_arm else (_drop, _knock) if "start_home" in CFG else (_arm_moved, _drop, _knock)
    try:
        DRAWN["start"] = kinds[int(rng.integers(len(kinds)))](ctl, rng)
        if "start_home" in CFG and DRAWN["start"] != "failed":
            home = np.asarray(T.HOME_Q, dtype=float)
            for _ in range(30):  # the expert's flange speed cap shortens steps, so one move may stop short
                if np.abs(env.target - home).max() < 1e-6:
                    break
                ctl.joint_move(home, grip=1.0)
            ctl.settle(max_n=40, grip=1.0)
    except (expert_lib.EpisodeDone, expert_lib.ExpertFailure):
        DRAWN["start"] = "failed"
    env.render = render
    if DRAWN["start"] == "failed" or env.protective_stop is not None:
        DRAWN["start"] = "failed"
        plain_reset()
        return True
    # restart the episode's bookkeeping (the tail of TabletopEnv.reset)
    env.step_count, env.hold, env.hold_quality, env.hold_quality_limit = 0, 0, 1.0, None
    env.safety_peaks, env.protective_stop, env.last_eval = dict.fromkeys(T.SAFETY_LIMITS, 0.0), None, None
    env._first_met = [-1] * len(env.task.goals)
    env._start_xy = {tp.name: env.part_pose(tp.name)[0][:2] for tp in env.task.parts}
    slots = env._tray_slots()
    env._start_dist = [env._goal_distance(g, *slots.get(g.part, (0, 1))) for g in env.task.goals]
    return True


def _arm_jitter(ctl: Any, rng: np.random.Generator) -> str:
    """A random collision-free joint configuration near home."""
    q0 = ctl.env.target.copy()
    for _ in range(8):
        q = q0 + rng.uniform(-1, 1, 6) * np.array([0.35, 0.25, 0.30, 0.35, 0.35, 0.6])
        q[2] = np.clip(q[2], -2.7, 2.7)
        if ctl.kin.fk(q)[0][2] >= 0.25 and not ctl.collides(q, True):
            ctl.joint_move(q)
            ctl.settle(tol=0.01, max_n=10)
            return "arm_jitter"
    return "failed"


def _arm_moved(ctl: Any, rng: np.random.Generator) -> str:
    """The arm at a random pose over the table with a random gripper opening."""
    from expert_lib import axis_angle_R, topdown_R

    for _ in range(6):
        p = np.array([rng.uniform(0.35, 0.78), rng.uniform(-0.40, 0.20), rng.uniform(0.15, 0.45)])
        R = axis_angle_R(np.array([rng.normal(), rng.normal(), 0.0]), rng.uniform(0, math.radians(20))) \
            @ topdown_R(rng.uniform(-math.pi, math.pi))
        if ctl.goto(p, R, grip=float(rng.uniform(0.2, 1.0))):
            ctl.hold(int(rng.integers(0, 4)))
            return "arm_moved"
    return "failed"


def _drop(ctl: Any, rng: np.random.Generator) -> str:
    """The first goal part picked and dropped part way to the tray."""
    import experts

    sc = experts.Scene(ctl.env)
    name = ctl.env.task.goals[0].part
    try:
        {"bolt": experts.pick_bolt, "washer": experts.pick_washer}.get(sc.part(name).shape, experts.pick_nut)(ctl, sc, name)
    except experts.ExpertFailure:
        ctl.hold(3, grip=1.0)
        return "drop_attempt"
    p, R = ctl.cmd_pose()
    tray, f = sc.seat("tray").xy, rng.uniform(0.0, 0.7)
    q = np.array([p[0] + f * (tray[0] - p[0]), p[1] + f * (tray[1] - p[1]), max(rng.uniform(0.12, 0.28), p[2])])
    ctl.line(q, R, vmax=0.8)
    ctl.hold(int(rng.integers(3, 8)), grip=1.0)
    ctl.hold(10)
    return "dropped"


def _knock(ctl: Any, rng: np.random.Generator) -> str:
    """The first goal part knocked to a new pose nearby, sometimes on its side."""
    import mujoco

    env = ctl.env
    name = env.task.goals[0].part
    xy = env.part_pose(name)[0][:2] + rng.uniform(-0.04, 0.04, 2)
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    if rng.random() < 0.5:  # mostly near-flat
        yaw = rng.uniform(-math.pi, math.pi)
        q = np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
    env._set_part(env.data, name, np.array([xy[0], xy[1], 0.07]), q)
    mujoco.mj_forward(env.model, env.data)
    ctl.hold(25)
    p2 = env.part_pose(name)[0]
    return "failed" if env.fixture_pose.distance(p2[:2]) < 0.005 or p2[2] < -0.01 else "knocked"


if __name__ == "__main__":
    configure(json.loads(os.environ.get("DAVE_VARIATION") or "{}"), os.environ.get("DAVE_VARIATION_LOG"))
    print(f"[vary] engine axes {CFG}, log {_LOG}", flush=True)
    from rc_engine.__main__ import main

    main()
