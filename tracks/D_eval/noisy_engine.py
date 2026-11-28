"""The organisers' engine with per-episode physical noise, for robustness columns of the evaluator (Track D).

Drop-in for `python -m rc_engine` (same arguments, PYTHONPATH must hold the engine as usual):
  DAVE_ENGINE_NOISE='{"level": 1.0, "home_deg": 1.0, "mass": 0.2, "friction": 0.2, "pad_friction": 0.2,
                      "wrist_cam_m": 0.003, "wrist_cam_deg": 1.0}' python noisy_engine.py --port 8090 --task-packs DIR
Each key is a standard deviation at level 1; `level` (default 1) multiplies all of them; a missing key leaves that
parameter alone. Unset variable, level 0 or no key: the engine is not patched at all (bit-for-bit the plain engine).
The engine's files are never edited: TabletopEnv methods are wrapped at import time. Every draw is a function of the
episode seed alone (same seed = same perturbation, in every process), so runs with and without noise pair up.

  home_deg       Gaussian offset (degrees) on each of the 6 arm joints at the episode start. The engine's own home
                 routine runs with the shifted pose, so measured joints, servo command AND the tracked target that
                 actions accumulate on all start there. The policy sees it only in proprio.joint_pos (a policy that
                 rebuilds the target as HOME_Q + its own deltas is off by the offset: that is the point). The
                 fixture's keep-clear check and the goal pictures still use the nominal home.
  mass           log-normal factor per part (task parts and clutter) on body mass and inertia; MuJoCo's derived
                 constants are recomputed (mj_setConst).
  friction       log-normal factor per part on the friction of its collision geoms (sliding, torsional, rolling).
  pad_friction   one log-normal factor on both gripper pads (they have contact priority over the parts).
  wrist_cam_m    Gaussian offset (metres, per axis) of the wrist camera in its mount frame.
  wrist_cam_deg  Gaussian rotation (degrees, per axis) of the wrist camera. Both also move the wrist goal view,
                 as a mis-mounted real camera would.
NOT supported: `scale` (part size, hole clearance). The engine compiles each scene's model once, the scorer's seat
tolerances come from the unscaled kit, and a per-episode rebuild is not something the engine does: requesting it
raises. Nominal model values are restored before every draw, so nothing accumulates across episodes.
One episode resets at a time per engine process (the home pose is swapped in the engine module during a reset).
"""
from __future__ import annotations

import json
import os
from typing import Any, Callable

import mujoco
import numpy as np

KEYS = ("home_deg", "mass", "friction", "pad_friction", "wrist_cam_m", "wrist_cam_deg")
SALT = 0x44415645
PADS = ("gripper/left_pad1", "gripper/right_pad1")
# Model arrays changed by the mass and friction noise, directly or through mj_setConst.
FIELDS = ("body_mass", "body_inertia", "body_subtreemass", "body_invweight0", "dof_invweight0", "dof_M0",
          "actuator_acc0", "geom_friction")
NOISE: dict[str, float] = {}  # parameter -> standard deviation, level already applied
_home: tuple[float, ...] | None = None  # the shifted home of the reset in progress


def read_noise() -> dict[str, float]:
    raw = os.environ.get("DAVE_ENGINE_NOISE")
    if not raw:
        return {}
    cfg = json.loads(raw)
    level = float(cfg.pop("level", 1.0))
    if "scale" in cfg:
        raise ValueError("scale (part size, hole clearance) is not supported: the engine compiles its models once")
    if set(cfg) - set(KEYS):
        raise ValueError(f"unknown noise keys {sorted(set(cfg) - set(KEYS))}; known: {KEYS}")
    if level < 0 or any(float(v) < 0 for v in cfg.values()):
        raise ValueError("noise level and standard deviations must be >= 0")
    return {k: float(v) * level for k, v in cfg.items() if float(v) * level > 0}


def _rng(seed: int, key: str) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(seed), SALT, KEYS.index(key)])))


def _physics(env: Any, seed: int) -> None:
    """Restore the scene's nominal masses and frictions, then apply this seed's factors."""
    m = env.model
    kept = env.__dict__.get("_noise_nominal")  # lives with the scene: variants swap the env's attributes
    if kept is None or kept[0] is not m:
        kept = env._noise_nominal = (m, {f: getattr(m, f).copy() for f in FIELDS}, mujoco.MjData(m))
    _m, nominal, scratch = kept
    for f, value in nominal.items():
        getattr(m, f)[:] = value
    parts = sorted(env.part_body)
    if "mass" in NOISE:
        for name, z in zip(parts, _rng(seed, "mass").standard_normal(len(parts))):
            body = env.part_body[name]
            m.body_mass[body] *= np.exp(NOISE["mass"] * z)
            m.body_inertia[body] *= np.exp(NOISE["mass"] * z)
        mujoco.mj_setConst(m, scratch)
    if "friction" in NOISE:
        for name, z in zip(parts, _rng(seed, "friction").standard_normal(len(parts))):
            hits = (m.geom_bodyid == env.part_body[name]) & (m.geom_contype != 0)
            m.geom_friction[hits] *= np.exp(NOISE["friction"] * z)
    if "pad_friction" in NOISE:
        factor = np.exp(NOISE["pad_friction"] * _rng(seed, "pad_friction").standard_normal())
        for pad in PADS:
            m.geom_friction[m.geom(pad).id] *= factor


def _wrist_camera(env: Any, seed: int) -> None:
    """On top of the engine's own camera poses (it rewrites them from its base at every episode)."""
    m = env.model
    cam = m.camera("wrist").id
    if "wrist_cam_m" in NOISE:
        m.cam_pos[cam] += NOISE["wrist_cam_m"] * _rng(seed, "wrist_cam_m").standard_normal(3)
    if "wrist_cam_deg" in NOISE:
        quat = m.cam_quat[cam].copy()
        mujoco.mju_quatIntegrate(quat, np.radians(NOISE["wrist_cam_deg"]) * _rng(seed, "wrist_cam_deg").standard_normal(3), 1.0)
        m.cam_quat[cam] = quat


def patch() -> None:
    """Wrap the TabletopEnv methods that set up an episode. Reads the module's NOISE at every episode."""
    from rc_engine.tasks import tabletop as T

    env_cls = T.TabletopEnv
    reset, apply_episode, apply_cameras = env_cls.reset, env_cls._apply_episode, env_cls._apply_cameras
    home, initial_state = env_cls._home, env_cls._initial_state

    def at_home(q: tuple[float, ...] | None, fn: Callable, *args: Any) -> Any:
        if q is None:
            return fn(*args)
        nominal, T.HOME_Q = T.HOME_Q, q
        try:
            return fn(*args)
        finally:
            T.HOME_Q = nominal

    def noisy_reset(self: Any, seed: int, options: dict | None = None) -> Any:
        global _home
        if "home_deg" in NOISE:
            offset = np.radians(NOISE["home_deg"]) * _rng(seed, "home_deg").standard_normal(len(T.HOME_Q))
            _home = tuple(np.asarray(T.HOME_Q) + offset)
        try:
            return reset(self, seed, options)
        finally:
            _home = None

    def noisy_apply_episode(self: Any, ep: Any) -> None:
        apply_episode(self, ep)
        _physics(self, ep.seed)

    def noisy_apply_cameras(self: Any, ep: Any) -> None:
        apply_cameras(self, ep)
        _wrist_camera(self, ep.seed)

    def noisy_home(self: Any) -> None:
        at_home(_home, home, self)

    def noisy_initial_state(self: Any, data: mujoco.MjData, ep: Any, layout: dict) -> None:
        at_home(_home if data is self.data else None, initial_state, self, data, ep, layout)  # goal data: nominal

    env_cls.reset, env_cls._apply_episode, env_cls._apply_cameras = noisy_reset, noisy_apply_episode, noisy_apply_cameras
    env_cls._home, env_cls._initial_state = noisy_home, noisy_initial_state


def install() -> None:
    global NOISE
    NOISE = read_noise()
    if NOISE:
        print(f"[noisy_engine] per-episode noise {NOISE}", flush=True)
        patch()


if __name__ == "__main__":
    install()
    from rc_engine.__main__ import main

    main()
