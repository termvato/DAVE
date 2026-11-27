#!/usr/bin/env python3
"""Policy server for the Reality Check `/act` contract v0, schema version 2.

Contract source: github.com/whistlerobotics/ai-engine-hackathon-2026 (API.md, crates/policy-contract,
crates/policy-runner). Standard library HTTP server (no extra installs), numpy, and OpenCV or Pillow
for JPEG decoding. Torch and LeRobot are imported only by `LeRobotPolicy`.

How it works
- A policy predicts a chunk of ABSOLUTE joint targets (H x 6, radians, contract joint order) plus a
  gripper opening per step (H, 0 closed .. 1 open) from one observation: `predict_chunk(obs)`.
- Inference runs in a background thread. `/act` never waits for the model: it answers from the
  newest finished chunk (receding horizon: a new chunk is started every `execute_n` steps, from the
  observation of that step), and holds (zero delta) if no chunk covers the step yet.
- The server keeps its own copy of the runner's joint command (`q_cmd`, starting at the measured
  joints on the first call of an episode) and turns each absolute target into a delta against it,
  clipped to +-0.05 rad, with the new command kept within `track_cap` (default 0.2) of the measured
  joints, so the runner's 0.25 rad tracking check cannot trip.
- Replies are cached per (episode_id, step): a retried step gets byte-identical actions.
- Any internal error returns a valid hold action (HTTP 200); a non-200 reply ends the runner's
  episode at once, a hold costs one step.

Run:  env -u PYTHONPATH .venv/bin/python act_server.py --policy dummy --port 8000
      env -u PYTHONPATH .venv/bin/python act_server.py --policy lerobot --checkpoint /weights \
          --camera-map observation.images.wrist=top --device cuda
"""

from __future__ import annotations

import argparse
import base64
import binascii
import json
import logging
import math
import os
import sys
import threading
import time
import traceback
from collections import deque
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np

CONTRACT = "v0"
SCHEMA_VERSION = 2
STEP_S = 0.05
MAX_DELTA = 0.05
MAX_CHUNK = 16
MAX_TRACKING_ERROR = 0.25
FINGER_CLOSED = 0.695  # finger_joint rad at closed (policy-contract/src/gripper.rs)
NJ = 6

log = logging.getLogger("act_server")

# --------------------------------------------------------------------------------------------
# Input adapter: where each observation field lives in the request. Each entry is a list of
# dotted paths, first match wins. A whole key containing dots (e.g. "observation.state") also
# matches. Override with --adapter '<json>' or --adapter file.json (merged over these defaults).
# --------------------------------------------------------------------------------------------
DEFAULT_ADAPTER: dict[str, Any] = {
    "episode_id": ["episode_id", "episode", "_episode_id"],
    "step": ["step", "t", "frame_index"],
    "task_id": ["task_id", "task_name"],
    "joint_pos": ["proprio.joint_pos", "joint_pos", "state.joint_pos", "observation.state", "state"],
    "joint_vel": ["proprio.joint_vel", "joint_vel", "state.joint_vel"],
    "gripper": ["proprio.gripper", "gripper", "state.gripper"],
    "ee_pos": ["proprio.ee_pos", "ee_pos"],
    "ee_quat": ["proprio.ee_quat", "ee_quat"],
    "instruction": ["instruction", "language_instruction", "prompt", "task", "text", "goal.instruction"],
    # camera name used inside the server -> candidate request paths
    "images": {
        "top": ["images.top"],
        "wrist": ["images.wrist", "images.wrist_camera", "images.hand"],
        "left": ["images.left", "images.left_camera"],
        "right": ["images.right", "images.right_camera"],
        "goal": ["goal_image", "images.goal", "goal.image", "images.goal_image"],
    },
}

_MISSING = object()


def get_path(d: Any, path: str) -> Any:
    """`a.b.c` lookup that also accepts keys that contain dots."""
    if not isinstance(d, dict):
        return _MISSING
    if path in d:
        return d[path]
    parts = path.split(".")
    for i in range(1, len(parts)):
        head, rest = ".".join(parts[:i]), ".".join(parts[i:])
        if head in d:
            found = get_path(d[head], rest)
            if found is not _MISSING:
                return found
    return _MISSING


def first(d: Any, paths: list[str]) -> Any:
    for p in paths:
        v = get_path(d, p)
        if v is not _MISSING and v is not None:
            return v
    return _MISSING


def load_adapter(spec: str | None) -> dict[str, Any]:
    adapter = json.loads(json.dumps(DEFAULT_ADAPTER))
    if not spec:
        return adapter
    user = json.loads(Path(spec).read_text()) if Path(spec).is_file() else json.loads(spec)
    for k, v in user.items():
        if k == "images" and isinstance(v, dict):
            adapter["images"].update({name: ([p] if isinstance(p, str) else p) for name, p in v.items()})
        else:
            adapter[k] = [v] if isinstance(v, str) else v
    return adapter


# --------------------------------------------------------------------------------------------
# Image decoding (lazy: only the inference thread decodes, `/act` never does)
# --------------------------------------------------------------------------------------------
try:
    import cv2  # type: ignore

    cv2.setNumThreads(1)
except Exception:  # pragma: no cover
    cv2 = None


def decode_image(value: Any) -> np.ndarray | None:
    """base64 JPEG/PNG (optionally a data URI), or a nested list / array -> HxWx3 uint8 RGB."""
    if value is None:
        return None
    if isinstance(value, str):
        if value.startswith("data:"):
            value = value.split(",", 1)[1]
        try:
            raw = base64.b64decode(value, validate=False)
        except (binascii.Error, ValueError):
            return None
        if cv2 is not None:
            arr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if arr is None:
                return None
            return cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
        import io

        from PIL import Image

        return np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))
    arr = np.asarray(value)
    if arr.ndim == 3 and arr.shape[0] in (1, 3) and arr.shape[-1] not in (1, 3):
        arr = np.transpose(arr, (1, 2, 0))
    if arr.dtype != np.uint8:
        arr = np.clip(arr * (255.0 if arr.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    return arr


def _vec(v: Any, n: int | None, default: float = 0.0) -> np.ndarray | None:
    if v is _MISSING or v is None:
        return None
    if isinstance(v, (int, float)):
        return np.array([float(v)])
    a = np.asarray(v, dtype=np.float64).reshape(-1)
    if n is not None and a.size < n:
        a = np.concatenate([a, np.full(n - a.size, default)])
    return a


class Observation:
    """One request, parsed. Images decode on first access."""

    def __init__(self, raw: dict, adapter: dict, q_cmd: np.ndarray | None = None,
                 q_start: np.ndarray | None = None):
        self.raw = raw
        self.recv_time = time.perf_counter()
        ep = first(raw, adapter["episode_id"])
        self.episode_id: str | None = None if ep is _MISSING else str(ep)
        st = first(raw, adapter["step"])
        self.step: int | None = None
        if st is not _MISSING:
            try:
                self.step = int(st)
            except (TypeError, ValueError):
                self.step = None
        tid = first(raw, adapter["task_id"])
        self.task_id: str = "" if tid is _MISSING else str(tid)
        jp = _vec(first(raw, adapter["joint_pos"]), NJ)
        self.joint_pos: np.ndarray | None = None if jp is None else jp[:NJ]
        self.state_extra: np.ndarray | None = None if jp is None or jp.size <= NJ else jp[NJ:]
        jv = _vec(first(raw, adapter["joint_vel"]), NJ)
        self.joint_vel = np.zeros(NJ) if jv is None else jv[:NJ]
        g = first(raw, adapter["gripper"])
        try:
            self.gripper = float(np.asarray(g, dtype=np.float64).reshape(-1)[0]) if g is not _MISSING else math.nan
        except Exception:
            self.gripper = math.nan
        ep_ = _vec(first(raw, adapter["ee_pos"]), 3)
        self.ee_pos = np.zeros(3) if ep_ is None else ep_[:3]
        eq = _vec(first(raw, adapter["ee_quat"]), 4)
        self.ee_quat = np.array([1.0, 0, 0, 0]) if eq is None else eq[:4]
        ins = first(raw, adapter["instruction"])
        self.instruction: str | None = None if ins is _MISSING or not isinstance(ins, str) else ins
        self._image_src: dict[str, Any] = {}
        for name, paths in adapter["images"].items():
            v = first(raw, paths)
            if v is not _MISSING:
                self._image_src[name] = v
        # unmapped images.* keys are kept under their own names
        imgs = raw.get("images")
        if isinstance(imgs, dict):
            for k, v in imgs.items():
                if k not in self._image_src and not any(f"images.{k}" in p for p in sum(adapter["images"].values(), [])):
                    self._image_src[k] = v
        self._images: dict[str, np.ndarray | None] = {}
        self.q_cmd = None if q_cmd is None else q_cmd.copy()
        self.q_start = None if q_start is None else q_start.copy()

    @property
    def image_names(self) -> list[str]:
        return list(self._image_src)

    def image(self, name: str) -> np.ndarray | None:
        if name not in self._images:
            self._images[name] = decode_image(self._image_src.get(name))
        return self._images[name]


# --------------------------------------------------------------------------------------------
# Policies
# --------------------------------------------------------------------------------------------
@dataclass
class Chunk:
    targets: np.ndarray  # (H, 6) absolute joint targets, rad; row k is the command for step obs.step + k
    gripper: np.ndarray  # (H,) commanded opening 0 closed .. 1 open; NaN = keep last


class Policy:
    name = "base"
    horizon = 50

    def load(self) -> None:
        pass

    def reset(self) -> None:
        """Called (from the inference thread) before the first chunk of each new episode."""

    def predict_chunk(self, obs: Observation) -> Chunk:
        raise NotImplementedError


class DummyPolicy(Policy):
    """`sine`: wrists swing +-amplitude about the episode's start pose (period 5 s), gripper toggles
    every period (like the organisers' test-policy.py). `hold`: stay at start. `reach`: constant
    target start + offset (exercises the delta clip and the tracking cap)."""

    name = "dummy"

    def __init__(self, mode: str = "sine", amplitude: float = 0.1, joints: tuple[int, ...] = (3, 4, 5),
                 period_steps: int = 100, horizon: int = 50, offset: list[float] | None = None):
        self.mode, self.amplitude, self.joints = mode, amplitude, tuple(joints)
        self.period, self.horizon = period_steps, horizon
        self.offset = np.asarray(offset if offset is not None else [0.6, 0, 0, 0, 0, 0], dtype=np.float64)

    def predict_chunk(self, obs: Observation) -> Chunk:
        q0 = obs.q_start if obs.q_start is not None else obs.joint_pos
        t = obs.step + np.arange(self.horizon)
        targets = np.repeat(q0[None, :], self.horizon, axis=0)
        grip = np.ones(self.horizon)
        if self.mode == "sine":
            s = self.amplitude * np.sin(2 * np.pi * t / self.period)
            for j in self.joints:
                targets[:, j] += s
            grip = np.where((t // self.period) % 2 == 0, 1.0, 0.0)
        elif self.mode == "reach":
            targets += self.offset[None, :]
        return Chunk(targets, grip)


class ReplayPolicy(Policy):
    """Replays a recorded joint trajectory as absolute targets, indexed by step (20 Hz).

    Sources: the organisers' recording JSON (`steps[].proprio.joint_pos`, `gripper_command`), a
    .npy/.npz/.json array (N x 6 or N x 7 with gripper opening in column 6), or `lerobot:<repo_id>:<episode>`
    (observation.state[:, :6], gripper from `--replay-gripper-col`). `relative=True` (default) shifts
    the trajectory so it starts at the arm's pose at step 0; past the end it holds the last pose."""

    name = "replay"

    def __init__(self, source: str, relative: bool = True, fps: float | None = None, horizon: int = 50,
                 use: str = "state", gripper_col: int | None = None, gripper_in: str = "opening"):
        self.relative, self.horizon = relative, horizon
        q, g, src_fps = self._load(source, use, gripper_col)
        if g is not None:
            g = gripper_to_opening(g, gripper_in)
        fps = fps or src_fps or 20.0
        if abs(fps - 20.0) > 1e-6:  # resample to 20 Hz by time
            n_out = int(math.floor((len(q) - 1) * 20.0 / fps)) + 1
            ts = np.arange(n_out) / 20.0
            src_t = np.arange(len(q)) / fps
            q = np.stack([np.interp(ts, src_t, q[:, j]) for j in range(NJ)], axis=1)
            if g is not None:
                g = np.interp(ts, src_t, g)
        self.q = q
        self.g = g if g is not None else np.ones(len(q))
        self.offset = np.zeros(NJ)
        self.episode_seen: str | None = None
        log.info("replay: %d steps (%.1f s at 20 Hz) from %s", len(q), len(q) / 20.0, source)

    @staticmethod
    def _load(source: str, use: str, gripper_col: int | None):
        if source.startswith("lerobot:"):
            _, repo, ep = source.split(":")
            from lerobot.datasets.lerobot_dataset import LeRobotDataset  # lazy

            ds = LeRobotDataset(repo, episodes=[int(ep)], download_videos=False)
            key = "observation.state" if use == "state" else "action"
            arr = np.stack([np.asarray(ds.hf_dataset[i][key]) for i in range(len(ds.hf_dataset))])
            g = arr[:, gripper_col] if gripper_col is not None else None
            return arr[:, :NJ].astype(np.float64), g, float(ds.fps)
        p = Path(source)
        if p.suffix == ".npy":
            arr = np.load(p)
        elif p.suffix == ".npz":
            z = np.load(p)
            arr = z[z.files[0]]
        else:
            d = json.loads(p.read_text())
            if isinstance(d, dict) and "steps" in d:  # organisers' recording format
                q = np.array([s["proprio"]["joint_pos"] for s in d["steps"]], dtype=np.float64)
                g = np.array([s.get("gripper_command", 1.0) for s in d["steps"]], dtype=np.float64)
                return q, g, 1.0 / float(d.get("step_s", 0.05))
            if isinstance(d, dict):
                q = np.asarray(d["joint_pos"], dtype=np.float64)
                g = np.asarray(d["gripper"], dtype=np.float64) if "gripper" in d else None
                return q, g, d.get("fps")
            arr = np.asarray(d, dtype=np.float64)
        arr = np.asarray(arr, dtype=np.float64)
        col = gripper_col if gripper_col is not None else (6 if arr.shape[1] > 6 else None)
        return arr[:, :NJ], (arr[:, col] if col is not None else None), None

    def reset(self) -> None:
        self.episode_seen = None

    def predict_chunk(self, obs: Observation) -> Chunk:
        if self.episode_seen != obs.episode_id:
            self.episode_seen = obs.episode_id
            start = obs.q_start if obs.q_start is not None else obs.joint_pos
            self.offset = (start - self.q[0]) if self.relative else np.zeros(NJ)
        idx = np.clip(obs.step + np.arange(self.horizon), 0, len(self.q) - 1)
        return Chunk(self.q[idx] + self.offset[None, :], self.g[idx].copy())


class SlowPolicy(Policy):
    """Wraps a policy and makes each chunk take `delay_ms` longer: sleeping (GIL released, like
    GPU work) or busy-looping in Python (holds the GIL, the worst case for the HTTP thread)."""

    def __init__(self, inner: Policy, delay_ms: float = 300.0, busy: bool = False, jitter_ms: float = 0.0):
        self.inner, self.delay, self.busy, self.jitter = inner, delay_ms / 1000, busy, jitter_ms / 1000
        self.name = f"slow({inner.name},{delay_ms:.0f}ms,{'busy' if busy else 'sleep'})"
        self.horizon = inner.horizon
        self._rng = np.random.default_rng(0)

    def load(self) -> None:
        self.inner.load()

    def reset(self) -> None:
        self.inner.reset()

    def predict_chunk(self, obs: Observation) -> Chunk:
        t_end = time.perf_counter() + self.delay + (self._rng.uniform(0, self.jitter) if self.jitter else 0)
        out = self.inner.predict_chunk(obs)
        if self.busy:
            x = 0
            while time.perf_counter() < t_end:
                for i in range(2000):
                    x += i * i
        else:
            time.sleep(max(0.0, t_end - time.perf_counter()))
        return out


def gripper_to_opening(g: np.ndarray, kind: str) -> np.ndarray:
    """Model gripper output -> contract opening (0 closed .. 1 open)."""
    g = np.asarray(g, dtype=np.float64)
    if kind == "opening":
        return g
    if kind == "closedness":
        return 1.0 - g
    if kind == "finger_rad":  # 2F-140 finger_joint: 0 open .. 0.695 closed
        return 1.0 - g / FINGER_CLOSED
    raise ValueError(f"unknown gripper kind {kind}")


class LeRobotPolicy(Policy):
    """A LeRobot checkpoint folder (or cached hub id), loaded offline, with its own pre/post
    processors. Works for any LeRobot policy type that implements `predict_action_chunk`
    (SmolVLA, pi0, pi0.5, ACT, diffusion ...).

    camera_map: policy image key -> server camera name ("top", "wrist", "left", "right", "goal").
        Unmapped policy image keys get `missing_camera` ("zeros" or the name of a camera to copy).
    state_keys: observation fields concatenated into observation.state, from joint_pos, joint_vel,
        gripper, ee_pos, ee_quat, q_cmd, state_extra. Default: from the checkpoint's state dim
        (6 -> joint_pos, 7 -> joint_pos+gripper, 8 -> joint_pos+gripper+pad).
    action_mode: "absolute" (joint targets), "delta" (each row relative to the observed joints),
        "step_delta" (row k is the change from row k-1; cumulative from the current command).
    gripper_index / gripper_in: where the gripper is in the action and its units
        ("opening", "closedness", "finger_rad"); None index keeps the gripper open.
    """

    name = "lerobot"

    def __init__(self, checkpoint: str, device: str = "cuda", camera_map: dict[str, str] | None = None,
                 missing_camera: str = "zeros", state_keys: list[str] | None = None,
                 action_mode: str = "absolute", gripper_index: int | None = 6, gripper_in: str = "opening",
                 instruction: str | None = None, num_steps: int | None = None, image_size: tuple[int, int] | None = None):
        self.checkpoint, self.device = checkpoint, device
        self.camera_map = dict(camera_map or {})
        self.missing_camera, self.state_keys = missing_camera, state_keys
        self.action_mode, self.gripper_index, self.gripper_in = action_mode, gripper_index, gripper_in
        self.instruction, self.num_steps, self.image_size = instruction, num_steps, image_size
        self.policy = self.pre = self.post = self.cfg = None
        self.image_keys: list[str] = []
        self.state_dim = 0

    def load(self) -> None:
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors

        self.torch = torch
        cfg = PreTrainedConfig.from_pretrained(self.checkpoint)
        cfg.device = self.device
        if self.num_steps is not None:
            for attr in ("num_steps", "num_inference_steps"):
                if hasattr(cfg, attr):
                    setattr(cfg, attr, self.num_steps)
        cls = get_policy_class(cfg.type)
        policy = cls.from_pretrained(self.checkpoint, config=cfg)
        policy.to(self.device).eval()
        pre, post = make_pre_post_processors(
            cfg, pretrained_path=self.checkpoint,
            preprocessor_overrides={"device_processor": {"device": self.device}},
            postprocessor_overrides={"device_processor": {"device": "cpu"}},
        )
        self.cfg, self.policy, self.pre, self.post = cfg, policy, pre, post
        self.image_keys = [k for k, f in cfg.input_features.items() if getattr(f.type, "name", str(f.type)) == "VISUAL"]
        st = cfg.input_features.get("observation.state")
        self.state_dim = int(st.shape[0]) if st is not None else 0
        if self.state_keys is None:
            self.state_keys = {6: ["joint_pos"], 7: ["joint_pos", "gripper"]}.get(self.state_dim, ["joint_pos", "gripper"])
        if not self.camera_map and self.image_keys:
            self.camera_map = {self.image_keys[0]: "top"}
        self.horizon = int(getattr(cfg, "chunk_size", None) or getattr(cfg, "n_action_steps", 1))
        log.info("lerobot %s from %s on %s: images %s <- %s, state %d <- %s, horizon %d",
                 cfg.type, self.checkpoint, self.device, self.image_keys, self.camera_map,
                 self.state_dim, self.state_keys, self.horizon)

    def reset(self) -> None:
        if self.policy is not None:
            self.policy.reset()

    def _state(self, obs: Observation) -> np.ndarray:
        parts = []
        for k in self.state_keys or []:
            if k == "gripper":
                parts.append([0.0 if math.isnan(obs.gripper) else obs.gripper])
            elif k == "q_cmd":
                parts.append(obs.q_cmd if obs.q_cmd is not None else obs.joint_pos)
            elif k == "state_extra":
                parts.append(obs.state_extra if obs.state_extra is not None else [])
            else:
                parts.append(getattr(obs, k))
        s = np.concatenate([np.asarray(p, dtype=np.float32).reshape(-1) for p in parts]) if parts else np.zeros(0, np.float32)
        if self.state_dim and s.size != self.state_dim:  # pad / crop to the checkpoint's state dim
            s = np.concatenate([s, np.zeros(max(0, self.state_dim - s.size), np.float32)])[: self.state_dim]
        return s

    def _image(self, obs: Observation, key: str, shape_hw: tuple[int, int]) -> np.ndarray:
        name = self.camera_map.get(key)
        img = obs.image(name) if name else None
        if img is None and self.missing_camera != "zeros":
            img = obs.image(self.missing_camera)
        if img is None:
            img = np.zeros((*shape_hw, 3), np.uint8)
        if self.image_size is not None and img.shape[:2] != self.image_size and cv2 is not None:
            img = cv2.resize(img, (self.image_size[1], self.image_size[0]), interpolation=cv2.INTER_AREA)
        return img

    def predict_chunk(self, obs: Observation) -> Chunk:
        torch = self.torch
        batch: dict[str, Any] = {}
        ref = obs.image("top")
        hw = ref.shape[:2] if ref is not None else (480, 640)
        for key in self.image_keys:
            img = self._image(obs, key, hw)
            batch[key] = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float().div_(255.0).unsqueeze(0)
        if self.state_dim:
            batch["observation.state"] = torch.from_numpy(self._state(obs)).unsqueeze(0)
        batch["task"] = obs.instruction or self.instruction or obs.task_id or ""
        batch["robot_type"] = ""
        with torch.inference_mode():
            prepared = self.pre(batch)
            actions = self.policy.predict_action_chunk(prepared)
            actions = self.post(actions)
        a = actions[0].float().cpu().numpy().astype(np.float64)  # (T, D)
        joints = a[:, :NJ]
        if self.action_mode == "delta":
            joints = obs.joint_pos[None, :] + joints
        elif self.action_mode == "step_delta":
            base = obs.q_cmd if obs.q_cmd is not None else obs.joint_pos
            joints = base[None, :] + np.cumsum(joints, axis=0)
        if self.gripper_index is not None and a.shape[1] > self.gripper_index:
            grip = gripper_to_opening(a[:, self.gripper_index], self.gripper_in)
        else:
            grip = np.full(len(a), math.nan)
        return Chunk(joints, grip)


# --------------------------------------------------------------------------------------------
# Server core
# --------------------------------------------------------------------------------------------
@dataclass
class ServerConfig:
    reply_chunk: int = 1  # actions per reply: 1 -> "joint_delta", >1 -> "action_chunk" (<= 16)
    execute_n: int = 10  # start a new chunk every N steps (receding horizon)
    wait_ms: float = 25.0  # if no chunk covers the step, wait this long for one before holding
    max_delta: float = MAX_DELTA
    track_cap: float = 0.2  # keep |command - measured| <= this (runner fails at 0.25)
    cap_lag_steps: int = -1  # -1 strict (cap every action vs. the measured joints at this call)
    blend_steps: int = 0  # cross-fade old -> new chunk over this many steps
    gripper_hysteresis: bool = False
    grip_close_below: float = 0.4  # open -> closed when predicted opening < this
    grip_open_above: float = 0.6  # closed -> open when predicted opening > this
    grip_closed_level: float = 0.0
    grip_open_level: float = 1.0
    debug_fields: bool = False  # add an "_rc" object to replies (allowed: names starting with _)
    decimals: int = 6


@dataclass
class ActiveChunk:
    s0: int
    targets: np.ndarray
    gripper: np.ndarray
    infer_ms: float
    first_used: int | None = None

    def covers(self, step: int) -> bool:
        return self.s0 <= step < self.s0 + len(self.targets)


@dataclass
class EpisodeState:
    episode_id: str
    gen: int
    q_start: np.ndarray
    q_cmd: np.ndarray
    next_step: int
    gripper_out: float
    grip_closed: bool
    cache: dict[int, tuple[bytes, dict[str, str]]] = field(default_factory=dict)
    chunk: ActiveChunk | None = None
    prev_chunk: ActiveChunk | None = None
    inflight: int | None = None
    inflight_t0: float = 0.0
    last_trigger: int | None = None
    started: float = field(default_factory=time.perf_counter)
    counts: dict[str, int] = field(default_factory=lambda: {"calls": 0, "cached": 0, "hold_steps": 0,
                                                            "planned_steps": 0, "chunks": 0, "resync": 0,
                                                            "errors": 0, "capped": 0, "clipped": 0})


class ActServer:
    def __init__(self, policy: Policy, cfg: ServerConfig, adapter: dict):
        self.policy, self.cfg, self.adapter = policy, cfg, adapter
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.ready = False
        self.ep: EpisodeState | None = None
        self.gen = 0
        self.lat_ema_ms: float | None = None
        self.handle_ms: deque = deque(maxlen=20000)
        self.infer_ms: deque = deque(maxlen=2000)
        self._pending: tuple[Observation, int] | None = None
        self._wake = threading.Event()
        self._worker_gen = -1
        threading.Thread(target=self._worker, name="inference", daemon=True).start()

    # ---------------- inference thread ----------------
    def _submit(self, obs: Observation, ep: EpisodeState) -> None:  # call with lock held
        ep.inflight = obs.step
        ep.inflight_t0 = time.perf_counter()
        ep.last_trigger = obs.step
        self._pending = (obs, ep.gen)
        self._wake.set()

    def _worker(self) -> None:
        while True:
            self._wake.wait()
            with self.lock:
                job, self._pending = self._pending, None
                self._wake.clear()
            if job is None:
                continue
            obs, gen = job
            chunk, err = None, None
            t0 = time.perf_counter()
            try:
                if gen != self._worker_gen:
                    self.policy.reset()
                    self._worker_gen = gen
                chunk = self.policy.predict_chunk(obs)
                chunk = self._check_chunk(chunk)
            except Exception as e:  # keep serving: the planner holds until a chunk arrives
                err = e
                log.error("policy failed at step %s: %s\n%s", obs.step, e, traceback.format_exc())
            dt = (time.perf_counter() - t0) * 1000
            with self.lock:
                self.infer_ms.append(dt)
                self.lat_ema_ms = dt if self.lat_ema_ms is None else 0.8 * self.lat_ema_ms + 0.2 * dt
                ep = self.ep
                if ep is not None and ep.gen == gen:
                    ep.inflight = None
                    if chunk is not None:
                        ep.prev_chunk = ep.chunk
                        ep.chunk = ActiveChunk(obs.step, chunk.targets, chunk.gripper, dt)
                        ep.counts["chunks"] += 1
                    elif err is not None:
                        ep.counts["errors"] += 1
                self.cond.notify_all()

    @staticmethod
    def _check_chunk(chunk: Chunk) -> Chunk:
        t = np.asarray(chunk.targets, dtype=np.float64)
        if t.ndim != 2 or t.shape[1] < NJ or t.shape[0] < 1:
            raise ValueError(f"targets shape {t.shape}, want (H, 6)")
        t = t[:, :NJ].copy()
        g = np.asarray(chunk.gripper, dtype=np.float64).reshape(-1)
        if g.size != t.shape[0]:
            g = np.resize(g, t.shape[0]) if g.size else np.full(t.shape[0], math.nan)
        bad = ~np.isfinite(t).all(axis=1)
        t[bad] = np.nan  # rows with NaN become holds
        return Chunk(t, g)

    # ---------------- planning ----------------
    def _new_episode(self, obs: Observation) -> EpisodeState:
        old = self.ep
        if old is not None:
            log.info("episode %s ended: %s", old.episode_id, old.counts)
        self.gen += 1
        g = obs.gripper if not math.isnan(obs.gripper) else 1.0
        ep = EpisodeState(episode_id=obs.episode_id or "default", gen=self.gen, q_start=obs.joint_pos.copy(),
                          q_cmd=obs.joint_pos.copy(), next_step=obs.step or 0, gripper_out=float(np.clip(g, 0, 1)),
                          grip_closed=g < 0.5)
        if (obs.step or 0) != 0:
            log.warning("episode %s first seen at step %s: command synced to measured joints", ep.episode_id, obs.step)
        self.ep = ep
        log.info("episode %s started at %s", ep.episode_id, np.round(ep.q_start, 4).tolist())
        return ep

    def _plan(self, ep: EpisodeState, t: int) -> tuple[np.ndarray | None, float]:
        c = ep.chunk
        if c is None or not c.covers(t):
            return None, math.nan
        if c.first_used is None:
            c.first_used = t
        k = t - c.s0
        tgt, g = c.targets[k], c.gripper[k]
        B = self.cfg.blend_steps
        p = ep.prev_chunk
        if B > 0 and p is not None and p.covers(t) and t - c.first_used < B and np.isfinite(p.targets[t - p.s0]).all():
            w = (t - c.first_used + 1) / (B + 1)
            tgt = w * tgt + (1 - w) * p.targets[t - p.s0]
        if not np.isfinite(tgt).all():
            return None, g
        return tgt, g

    def _gripper(self, ep: EpisodeState, g: float) -> float:
        if g is None or not math.isfinite(g):
            return ep.gripper_out
        g = float(np.clip(g, 0.0, 1.0))
        cfg = self.cfg
        if not cfg.gripper_hysteresis:
            return g
        if ep.grip_closed and g > cfg.grip_open_above:
            ep.grip_closed = False
        elif not ep.grip_closed and g < cfg.grip_close_below:
            ep.grip_closed = True
        return cfg.grip_closed_level if ep.grip_closed else cfg.grip_open_level

    def handle_act(self, req: dict) -> tuple[int, dict | None, dict[str, str], bytes | None]:
        t_in = time.perf_counter()
        obs = Observation(req, self.adapter)
        if obs.episode_id is None or obs.step is None:
            # cannot echo; 400 is the only honest answer (the runner always sends both)
            return 400, {"error": "episode_id and step are required"}, {}, None
        headers = {"X-RC-Episode-Id": obs.episode_id, "X-RC-Step": str(obs.step)}
        with self.lock:
            try:
                return self._handle_locked(obs, headers, t_in)
            except Exception as e:
                log.error("act failed at step %s: %s\n%s", obs.step, e, traceback.format_exc())
                ep = self.ep
                g = ep.gripper_out if ep is not None else 1.0
                if ep is not None and ep.episode_id == obs.episode_id:
                    ep.counts["errors"] += 1
                    ep.next_step = obs.step + 1
                body = {"episode_id": obs.episode_id, "step": obs.step,
                        "action": {"type": "joint_delta", "values": [0.0] * NJ, "gripper": g}}
                return 200, body, headers, None

    def _handle_locked(self, obs: Observation, headers: dict[str, str], t_in: float):
        cfg = self.cfg
        ep = self.ep
        if ep is None or ep.episode_id != obs.episode_id:
            if obs.joint_pos is None:
                raise ValueError("no joint_pos in the first request of an episode")
            ep = self._new_episode(obs)
        ep.counts["calls"] += 1
        cached = ep.cache.get(obs.step)
        if cached is not None:
            ep.counts["cached"] += 1
            self.handle_ms.append((time.perf_counter() - t_in) * 1000)
            return 200, None, cached[1], cached[0]
        measured = obs.joint_pos if obs.joint_pos is not None else ep.q_cmd
        if obs.step != ep.next_step:
            log.warning("episode %s: step %d, expected %d: command synced to measured joints",
                        ep.episode_id, obs.step, ep.next_step)
            ep.q_cmd = measured.copy()
            ep.counts["resync"] += 1
        obs.q_cmd, obs.q_start = ep.q_cmd.copy(), ep.q_start.copy()

        # receding horizon: start a new chunk every execute_n steps, or early when the current one
        # would run out before the next can arrive
        lead = 1 + math.ceil((self.lat_ema_ms or 0.0) / 1000 / STEP_S)
        c = ep.chunk
        if ep.inflight is None and (
            ep.last_trigger is None
            or obs.step - ep.last_trigger >= cfg.execute_n
            or c is None
            or c.s0 + len(c.targets) - obs.step <= lead
        ):
            self._submit(obs, ep)

        # wait for the in-flight chunk only if it is expected within wait_ms and will cover this step
        expected_ms = None if self.lat_ema_ms is None else self.lat_ema_ms - (time.perf_counter() - ep.inflight_t0) * 1000
        if (not (ep.chunk is not None and ep.chunk.covers(obs.step)) and ep.inflight is not None and cfg.wait_ms > 0
                and (expected_ms is None or expected_ms <= cfg.wait_ms)):
            deadline = t_in + cfg.wait_ms / 1000
            while ep.inflight is not None and not (ep.chunk is not None and ep.chunk.covers(obs.step)):
                left = deadline - time.perf_counter()
                if left <= 0:
                    break
                self.cond.wait(left)
            if self.ep is not ep:  # superseded while waiting
                raise RuntimeError("episode changed while waiting")
            cached = ep.cache.get(obs.step)
            if cached is not None:
                return 200, None, cached[1], cached[0]

        # how many actions to send
        n = 1
        if cfg.reply_chunk > 1 and ep.chunk is not None and ep.chunk.covers(obs.step):
            avail = ep.chunk.s0 + len(ep.chunk.targets) - obs.step
            n = max(1, min(cfg.reply_chunk, MAX_CHUNK, avail))

        q = ep.q_cmd.copy()
        q_before = q.copy()
        hist: list[np.ndarray] = []
        actions = []
        src = []
        for i in range(n):
            t = obs.step + i
            tgt, g = self._plan(ep, t)
            if tgt is None:
                tgt = q  # hold the command
                src.append("hold")
                ep.counts["hold_steps"] += 1
            else:
                src.append("plan")
                ep.counts["planned_steps"] += 1
            raw = np.clip(tgt - q, -cfg.max_delta, cfg.max_delta)
            if not np.allclose(raw, tgt - q):
                ep.counts["clipped"] += 1
            q_new = q + raw
            if cfg.cap_lag_steps < 0 or i - 1 - cfg.cap_lag_steps < 0:
                ref = measured
            else:
                ref = measured + (hist[i - 1 - cfg.cap_lag_steps] - q_before)
            q_capped = np.clip(q_new, ref - cfg.track_cap, ref + cfg.track_cap)
            if not np.array_equal(q_capped, q_new):
                ep.counts["capped"] += 1
            d = np.clip(q_capped - q, -cfg.max_delta, cfg.max_delta)
            d = np.round(d, cfg.decimals)
            d = np.clip(d, -cfg.max_delta, cfg.max_delta)
            d[~np.isfinite(d)] = 0.0
            q = q + d
            hist.append(q.copy())
            grip = self._gripper(ep, g)
            ep.gripper_out = grip
            actions.append({"type": "joint_delta", "values": [float(x) for x in d], "gripper": round(grip, cfg.decimals)})

        if n == 1:
            action: dict[str, Any] = actions[0]
        else:
            action = {"type": "action_chunk", "chunk_len": n, "actions": actions}
        body: dict[str, Any] = {"episode_id": obs.episode_id, "step": obs.step, "action": action}
        if cfg.debug_fields:
            body["_rc"] = {"src": src, "chunk_s0": ep.chunk.s0 if ep.chunk else None,
                           "infer_ms": round(ep.chunk.infer_ms, 1) if ep.chunk else None,
                           "inflight": ep.inflight, "handle_ms": round((time.perf_counter() - t_in) * 1000, 2)}
        data = json.dumps(body, separators=(",", ":"), allow_nan=False).encode()
        ep.q_cmd = q
        ep.next_step = obs.step + n
        ep.cache[obs.step] = (data, headers)
        self.handle_ms.append((time.perf_counter() - t_in) * 1000)
        return 200, None, headers, data

    def stats(self) -> dict:
        with self.lock:
            h = np.array(self.handle_ms) if self.handle_ms else np.zeros(1)
            i = np.array(self.infer_ms) if self.infer_ms else np.zeros(1)
            ep = self.ep
            return {
                "ready": self.ready, "policy": self.policy.name, "config": self.cfg.__dict__,
                "handle_ms": {"n": len(self.handle_ms), "p50": float(np.percentile(h, 50)), "p99": float(np.percentile(h, 99)), "max": float(h.max())},
                "infer_ms": {"n": len(self.infer_ms), "p50": float(np.percentile(i, 50)), "max": float(i.max()), "ema": self.lat_ema_ms},
                "episode": None if ep is None else {"id": ep.episode_id, "next_step": ep.next_step, "counts": ep.counts},
            }


# --------------------------------------------------------------------------------------------
# HTTP
# --------------------------------------------------------------------------------------------
class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"  # keep-alive, as the runner's ureq agent pools connections
    disable_nagle_algorithm = True  # headers and body are separate writes; Nagle would add ~40 ms
    server_version = "rc-act/1"
    app: ActServer

    def log_message(self, format: str, *args: Any) -> None:
        pass

    def _send(self, status: int, data: bytes, headers: dict[str, str] | None = None) -> None:
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):  # client timed out and left
            self.close_connection = True

    def _json(self, status: int, body: dict, headers: dict[str, str] | None = None) -> None:
        self._send(status, json.dumps(body, separators=(",", ":")).encode(), headers)

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path == "/healthz":
            self._json(200, {})
        elif path == "/readyz":
            self._json(200, {"ready": self.app.ready, "contract": CONTRACT, "schema_version": SCHEMA_VERSION})
        elif path == "/stats":
            self._json(200, self.app.stats())
        else:
            self._json(404, {})

    def _read_body(self) -> bytes:
        if "chunked" in (self.headers.get("Transfer-Encoding") or "").lower():
            out = bytearray()
            while True:
                size = int(self.rfile.readline().split(b";")[0].strip() or b"0", 16)
                if size == 0:
                    while self.rfile.readline() not in (b"\r\n", b"\n", b""):
                        pass
                    return bytes(out)
                out += self.rfile.read(size)
                self.rfile.readline()
        return self.rfile.read(int(self.headers.get("Content-Length") or 0))

    def do_POST(self) -> None:
        body = self._read_body()
        if self.path.split("?", 1)[0] != "/act":
            self._json(404, {})
            return
        try:
            req = json.loads(body)
            if not isinstance(req, dict):
                raise ValueError("not an object")
        except Exception as e:
            self._json(400, {"error": f"bad JSON: {e}"})
            return
        status, obj, headers, data = self.app.handle_act(req)
        if data is None:
            data = json.dumps(obj, separators=(",", ":")).encode()
        self._send(status, data, headers)


def make_policy(args: argparse.Namespace) -> Policy:
    if args.policy == "dummy":
        pol: Policy = DummyPolicy(mode=args.dummy_mode, amplitude=args.amplitude, horizon=args.horizon,
                                  offset=[float(x) for x in args.reach_offset.split(",")])
    elif args.policy == "replay":
        if not args.replay:
            raise SystemExit("--replay FILE is required for --policy replay")
        pol = ReplayPolicy(args.replay, relative=not args.replay_absolute, horizon=args.horizon, fps=args.replay_fps,
                           use=args.replay_use, gripper_col=args.replay_gripper_col, gripper_in=args.gripper_in)
    elif args.policy == "lerobot":
        if not args.checkpoint:
            raise SystemExit("--checkpoint is required for --policy lerobot")
        cam = dict(kv.split("=", 1) for kv in args.camera_map.split(",") if kv) if args.camera_map else None
        pol = LeRobotPolicy(args.checkpoint, device=args.device, camera_map=cam, missing_camera=args.missing_camera,
                            state_keys=args.state_keys.split(",") if args.state_keys else None,
                            action_mode=args.action_mode,
                            gripper_index=None if args.gripper_index < 0 else args.gripper_index,
                            gripper_in=args.gripper_in, instruction=args.instruction, num_steps=args.num_steps)
    else:
        raise SystemExit(f"unknown policy {args.policy}")
    if args.slow_ms > 0:
        pol = SlowPolicy(pol, args.slow_ms, busy=args.slow_busy, jitter_ms=args.slow_jitter_ms)
    return pol


def warmup(app: ActServer, n: int) -> None:
    """Runs the policy on a black frame at the contract's example pose, to load kernels and
    measure latency before /readyz says ready."""
    if n <= 0:
        return
    import cv2 as _cv2  # noqa: F401  (only to fail loudly here if missing)

    jpeg = base64.b64encode(_cv2.imencode(".jpg", np.zeros((480, 640, 3), np.uint8))[1].tobytes()).decode()
    req = {"episode_id": "_warmup", "step": 0, "task_id": "warmup", "schema_version": 2, "images": {"top": jpeg},
           "proprio": {"joint_pos": [-0.2055, -0.60, 1.15, -3.60, 1.5708, 0.0], "joint_vel": [0.0] * 6,
                       "gripper": 1.0, "ee_pos": [0.8951, -0.0087, 0.2514], "ee_quat": [-0.0289, -0.6302, 0.7751, 0.0355]}}
    for i in range(n):
        obs = Observation(req, app.adapter, q_cmd=np.array(req["proprio"]["joint_pos"]), q_start=np.array(req["proprio"]["joint_pos"]))
        obs.step = i
        t0 = time.perf_counter()
        app.policy.reset()
        ch = ActServer._check_chunk(app.policy.predict_chunk(obs))
        dt = (time.perf_counter() - t0) * 1000
        log.info("warmup %d: chunk %s in %.1f ms", i, ch.targets.shape, dt)
        app.lat_ema_ms = dt
    app.policy.reset()


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000)))
    p.add_argument("--policy", choices=["dummy", "replay", "lerobot"], default="dummy")
    p.add_argument("--horizon", type=int, default=50, help="chunk length for dummy/replay")
    p.add_argument("--dummy-mode", choices=["sine", "hold", "reach"], default="sine")
    p.add_argument("--amplitude", type=float, default=0.1)
    p.add_argument("--reach-offset", default="0.6,0,0,0,0,0")
    p.add_argument("--replay", help="trajectory file, or lerobot:<repo_id>:<episode>")
    p.add_argument("--replay-absolute", action="store_true", help="do not shift the trajectory to the start pose")
    p.add_argument("--replay-use", choices=["state", "action"], default="state")
    p.add_argument("--replay-gripper-col", type=int, default=None)
    p.add_argument("--replay-fps", type=float, default=None, help="source rate if the file does not say (default 20)")
    p.add_argument("--checkpoint", help="LeRobot checkpoint folder (pretrained_model) or cached hub id")
    p.add_argument("--device", default="cuda")
    p.add_argument("--camera-map", default="", help="policy_key=camera,... e.g. observation.images.wrist=top")
    p.add_argument("--missing-camera", default="zeros", help="'zeros' or a camera name to copy into unmapped keys")
    p.add_argument("--state-keys", default="", help="e.g. joint_pos,gripper (default from checkpoint state dim)")
    p.add_argument("--action-mode", choices=["absolute", "delta", "step_delta"], default="absolute")
    p.add_argument("--gripper-index", type=int, default=6, help="-1: the policy has no gripper output")
    p.add_argument("--gripper-in", choices=["opening", "closedness", "finger_rad"], default="opening")
    p.add_argument("--instruction", default=None, help="fallback language instruction")
    p.add_argument("--num-steps", type=int, default=None, help="override flow-matching steps")
    p.add_argument("--slow-ms", type=float, default=0.0, help="add this much latency per chunk (testing)")
    p.add_argument("--slow-busy", action="store_true", help="burn CPU holding the GIL instead of sleeping")
    p.add_argument("--slow-jitter-ms", type=float, default=0.0)
    p.add_argument("--reply-chunk", type=int, default=1)
    p.add_argument("--execute-n", type=int, default=10)
    p.add_argument("--wait-ms", type=float, default=25.0)
    p.add_argument("--track-cap", type=float, default=0.2)
    p.add_argument("--cap-lag-steps", type=int, default=-1)
    p.add_argument("--blend-steps", type=int, default=0)
    p.add_argument("--max-delta", type=float, default=MAX_DELTA)
    p.add_argument("--gripper-hysteresis", action="store_true")
    p.add_argument("--grip-close-below", type=float, default=0.4)
    p.add_argument("--grip-open-above", type=float, default=0.6)
    p.add_argument("--adapter", default=None, help="JSON or JSON file mapping request fields (see DEFAULT_ADAPTER)")
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--debug-fields", action="store_true")
    p.add_argument("--offline", action="store_true", help="set HF_HUB_OFFLINE=1 before loading")
    p.add_argument("--log-level", default="INFO")
    p.add_argument("--unsafe-no-cap", action="store_true", help=argparse.SUPPRESS)  # tests only
    args = p.parse_args(argv)
    logging.basicConfig(level=args.log_level, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stderr)
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    if not 1 <= args.reply_chunk <= MAX_CHUNK:
        raise SystemExit("--reply-chunk must be 1..16")
    if not 0 < args.max_delta <= MAX_DELTA:
        raise SystemExit("--max-delta must be in (0, 0.05]")
    if not 0 < args.track_cap < MAX_TRACKING_ERROR:
        raise SystemExit("--track-cap must be below 0.25")
    if args.unsafe_no_cap:
        args.track_cap = 1e9
    sys.setswitchinterval(0.001)  # the HTTP thread gets the GIL back quickly from Python-heavy inference

    cfg = ServerConfig(reply_chunk=args.reply_chunk, execute_n=args.execute_n, wait_ms=args.wait_ms,
                       max_delta=args.max_delta, track_cap=args.track_cap, cap_lag_steps=args.cap_lag_steps,
                       blend_steps=args.blend_steps, gripper_hysteresis=args.gripper_hysteresis,
                       grip_close_below=args.grip_close_below, grip_open_above=args.grip_open_above,
                       debug_fields=args.debug_fields)
    policy = make_policy(args)
    app = ActServer(policy, cfg, load_adapter(args.adapter))
    Handler.app = app
    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    httpd.daemon_threads = True
    httpd.request_queue_size = 64
    threading.Thread(target=httpd.serve_forever, name="http", daemon=True).start()
    log.info("serving on http://%s:%d (healthz up, not ready yet); policy %s; %s", args.host, args.port, policy.name, cfg)
    try:
        t0 = time.perf_counter()
        policy.load()
        warmup(app, args.warmup)
        app.ready = True
        log.info("ready after %.1f s", time.perf_counter() - t0)
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        pass
    finally:
        httpd.shutdown()
        sys.stderr.flush()
        os._exit(0)  # do not wait for (or abort inside) a torch call in the inference thread


if __name__ == "__main__":
    main()
