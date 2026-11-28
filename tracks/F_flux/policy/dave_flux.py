"""DAVE: FLUX 3 Action (DROID checkpoint + our LoRA) behind the Reality Check Policy class (schema v3).

/weights layout (everything local, nothing fetched):
  droid/            black-forest-labs/flux-3-action-droid root package: config.json, model.safetensors
  base/video_vae.safetensors, base/text_encoder/    from black-forest-labs/flux-3-action-base (pinned revision)
  adapter/          our LoRA checkpoint folder (pretrained_model or pretrained_model_ema); optional: without it the
                    plain DROID policy runs (zero-shot, for timing checks)
  dave_flux.json    {"steps", "guidance", "guidance_action", "n_exec", "grip_thresh", "vae_single", "merge"}

Channels: the model works in DROID's 8 channels = [q1..q6, 0 (unused seventh joint), gripper CLOSED fraction].
In: six measured joints + 0 + (1 - gripper opening). Out: absolute joint targets + closed fraction, mapped back to
six joints + gripper OPEN command. Trained at our native 20 Hz, so one predicted action = one control step.

Joint deltas: as in the SmolVLA wrapper, the arm follows a commanded target the observation does not include, so we
rebuild it from the clamped deltas we returned (target(k) = HOME_Q + sum of deltas before step k) and send
delta_i = clip(a_i - target_i, +-0.05 rad).

Video VAE: on GPUs without compiled NATTEN kernels (the judged RTX PRO 6000 with torch 2.14) the reference
conditioning encode (frame repeated to a 45-frame chunk) needs thousands of GiB under the flex backend. With
"vae_single" the single frame is encoded directly (T=1); tracks/F_flux/modal_f.py::infer_test measures how far the
actions move because of that.
"""
from __future__ import annotations

import base64
import io
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from rc_sdk.policy import Policy

HOME_Q = np.array([-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307], dtype=np.float64)
MAX_D = 0.05
LIMITS = np.array([6.28319, 6.28319, 2.792526803190927, 6.28319, 6.28319, 6.28319])
CAMS = ("wrist", "left", "right")
KEYS = {"wrist": "observation.images.wrist_image_left", "left": "observation.images.exterior_image_1_left",
        "right": "observation.images.exterior_image_2_left"}
PUBLIC = ("bolt_to_tray", "bolt_and_nut_to_fixture")
DEFAULTS = {"steps": 2, "guidance": 4.0, "guidance_action": 1.0, "n_exec": 16, "grip_thresh": 0.5,
            "vae_single": True, "merge": True, "smooth_deg": 3, "flange_vmax": 0.40,
            "n_seeds": 1, "temporal_w": 0.0, "empty_below": 0.03, "miss_calls": 2, "retry_open_steps": 32,
            "max_retries": 8}


def _p(*a: Any) -> None:
    print("[dave-flux]", *a, flush=True)


def weights_dir() -> Path:
    return Path(os.environ.get("RC_WEIGHTS_DIR") or "/weights")


def build_policy(w: Path, st: dict, device: str = "cuda"):
    """Load DROID base (+ adapter) from local folders. Returns the plain Flux3Policy (adapter merged if asked)."""
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.flux3 import Flux3Policy

    cfg = PreTrainedConfig.from_pretrained(str(w / "droid"))
    cfg.video_vae_id = str(w / "base" / "video_vae.safetensors")
    cfg.text_encoder_id = str(w / "base" / "text_encoder")
    cfg.device = device
    cfg.compile_model = False
    cfg.dtype = torch.bfloat16  # full fine-tunes are trained with fp32 master weights; inference runs in bf16
    cfg.use_peft = False
    policy = Flux3Policy.from_pretrained(str(w / "droid"), config=cfg)
    if (w / "adapter" / "adapter_config.json").is_file():
        from peft import PeftModel

        policy = PeftModel.from_pretrained(policy, str(w / "adapter"))
        if st.get("merge", True):
            try:
                policy = policy.merge_and_unload()
            except Exception as e:  # noqa: BLE001
                _p("merge_and_unload failed, running unmerged:", repr(e)[:200])
                policy = policy.get_base_model()
        else:
            policy = policy.get_base_model()
        _p("adapter loaded from", w / "adapter")
    else:
        _p("NO adapter: plain DROID checkpoint")
    policy = policy.to(device).eval()
    policy.config.num_inference_steps = int(st["steps"])
    policy.config.guidance_scale = float(st["guidance"])
    policy.config.guidance_scale_action = float(st["guidance_action"])
    vae = policy.frozen.video_vae
    enc = vae.encode_task if st.get("vae_single", True) else vae.encode
    cache: dict = {}

    def encode_cached(video, *a, **k):
        """Same frames -> same latents: with several sampler seeds per call (n_seeds) the video VAE, the slowest
        part on the judged GPU, runs once."""
        key = (tuple(video.shape), float(video.float().sum()), float(video.float().abs().max()))
        if cache.get("key") != key:
            cache["key"], cache["val"] = key, enc(video, *a, **k)
        return cache["val"]

    vae.encode = encode_cached
    torch.cuda.empty_cache() if device == "cuda" else None
    return policy


def predict(policy, images: dict[str, np.ndarray], joints, grip_open: float, task: str, seed: int = 0,
            rel_k=None) -> np.ndarray:
    """images: view -> HxWx3 uint8 (360x640). Returns (32, 7): six absolute joint targets + gripper OPEN fraction.
    seed picks the sampler's starting noise (average several seeds to cut the sampling jitter)."""
    import torch

    policy.config.inference_seed = int(seed)

    dev = next(policy.dit.parameters()).device
    batch: dict[str, Any] = {"task": [task]}
    for v in CAMS:
        arr = np.asarray(images[v], dtype=np.float32) / 255.0
        batch[KEYS[v]] = torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))[None].to(dev)
    state = list(joints) + [0.0, 1.0 - float(grip_open)]
    batch["observation.state"] = torch.tensor([state], dtype=torch.float32, device=dev)
    with torch.inference_mode():
        a = policy.predict_action_chunk(batch)[0].float().cpu().numpy()  # (32, 8)
    q = a[:, :6]
    if rel_k:  # model trained on (action - state) * k per joint (tracks/F_flux/flux_data.py REL_K)
        q = np.asarray(joints, dtype=np.float64)[None, :6] + q / np.asarray(rel_k, dtype=np.float64)[None]
    return np.concatenate([q, 1.0 - a[:, 7:8]], axis=1)


def smooth_chunk(a: np.ndarray, anchor: np.ndarray, deg: int = 3) -> np.ndarray:
    """Replace the joint part of a predicted chunk by a smooth curve through `anchor`.

    The sampler leaves step-to-step jitter of about 0.01 rad on each predicted action, five times the real motion
    per step (measured, modal_f.py::infer_test), and that jitter alone exceeds the 0.6 m/s flange limit. Per joint,
    fit q(t) = anchor + c1 t + ... + c_deg t^deg (t = 1..N, least squares) to the predictions: the curve starts at
    the pose the arm is commanded to now, and the noise averages out over the chunk. Gripper column untouched."""
    n = len(a)
    t = np.arange(1, n + 1, dtype=np.float64) / n
    A = np.stack([t ** k for k in range(1, deg + 1)], axis=1)
    coef, *_ = np.linalg.lstsq(A, a[:, :6].astype(np.float64) - anchor[None, :6], rcond=None)
    out = a.astype(np.float64).copy()
    out[:, :6] = anchor[None, :6] + A @ coef
    return out


# UR10e / UR12e nominal DH parameters (a, d, alpha), metres: enough to bound the flange speed of a joint step.
_DH = ((0.0, 0.1807, np.pi / 2), (-0.6127, 0.0, 0.0), (-0.57155, 0.0, 0.0),
       (0.0, 0.17415, np.pi / 2), (0.0, 0.11985, -np.pi / 2), (0.0, 0.11655, 0.0))


def flange_pos(q: np.ndarray) -> np.ndarray:
    """Position of the flange (tool0) for joint angles q, in the DH base frame (only differences are used)."""
    T = np.eye(4)
    for th, (a, d, al) in zip(q, _DH):
        ct, st, ca, sa = np.cos(th), np.sin(th), np.cos(al), np.sin(al)
        T = T @ np.array([[ct, -st * ca, st * sa, a * ct], [st, ct * ca, -ct * sa, a * st],
                          [0.0, sa, ca, d], [0.0, 0.0, 0.0, 1.0]])
    return T[:3, 3]


def follow_path(a: np.ndarray, start: np.ndarray, n_out: int, vcap: float, dt: float = 0.05):
    """Walk along a predicted chunk without breaking the flange speed limit, keeping the gripper in step.

    a: (N, 7) absolute joint targets + gripper for the next N control steps; start: the target commanded now.
    Returns n_out (delta6, gripper) pairs. Each output step advances along the chunk by one chunk step, or by less
    when one step would move the flange faster than vcap (m/s). The gripper value is the chunk's value AT THE
    PROGRESS REACHED, so a slowed-down approach does not close the gripper early (with a plain per-step cap the arm
    lagged its plan and the gripper closed on nothing: simulator, step-400 checkpoint, 8 of 8 episodes)."""
    pts = np.vstack([start[None, :6], a[:, :6]])  # pts[k] = target after k chunk steps

    def at(u: float) -> np.ndarray:
        u = min(max(u, 0.0), len(pts) - 1.0)
        k = min(int(u), len(pts) - 2)
        return pts[k] + (u - k) * (pts[k + 1] - pts[k])

    out, tgt, u = [], start[:6].astype(np.float64).copy(), 0.0
    for _ in range(n_out):
        u2 = min(u + 1.0, len(pts) - 1.0)
        for _it in range(3):  # shrink the advance until the flange speed fits
            d = np.clip(at(u2) - tgt, -MAX_D, MAX_D)
            d = np.clip(tgt + d, -LIMITS, LIMITS) - tgt
            v = float(np.linalg.norm(flange_pos(tgt + d) - flange_pos(tgt))) / dt
            if vcap <= 0 or v <= vcap or u2 - u < 1e-3:
                break
            u2 = u + (u2 - u) * 0.95 * vcap / v
        tgt = tgt + d
        u = u2
        g = float(a[min(len(a) - 1, max(0, int(np.ceil(u - 1e-9)) - 1)), 6])
        out.append((d, g))
    return out


class _Episode:
    def __init__(self) -> None:
        self.deltas: dict[int, np.ndarray] = {}
        self.memo: dict[int, dict[str, Any]] = {}
        self.last: tuple[int, np.ndarray] | None = None  # (step, chunk) of the previous call
        self.last_grip = 1.0       # gripper command of the last action we returned
        self.miss_calls = 0        # consecutive calls with the gripper commanded closed and reading empty
        self.open_until = -1       # retry: force the gripper open until this step
        self.retries = 0

    def target_at(self, step: int) -> np.ndarray:
        t = HOME_Q.copy()
        for k in sorted(self.deltas):
            if k >= step:
                break
            t = np.clip(t + self.deltas[k], -LIMITS, LIMITS)
        return t


class DaveFlux(Policy):
    def load(self) -> None:
        import torch

        t0 = time.perf_counter()
        w = weights_dir()
        self.st = dict(DEFAULTS)
        if (w / "dave_flux.json").is_file():
            self.st.update(json.loads((w / "dave_flux.json").read_text()))
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        _p("torch", torch.__version__, torch.cuda.get_device_name(0) if dev == "cuda" else "cpu", "settings", self.st)
        self.policy = build_policy(w, self.st, dev)
        self.episodes: dict[str, _Episode] = {}
        _p(f"load {time.perf_counter() - t0:.1f} s")
        blank = {v: np.zeros((360, 640, 3), np.uint8) for v in CAMS}
        for i in range(2):  # warm the kernels and the text cache
            t1 = time.perf_counter()
            predict(self.policy, blank, HOME_Q, 1.0, "Move the object from the table into the tray.",
                    rel_k=self.st.get("rel_k"))
            _p(f"warm call {i}: {(time.perf_counter() - t1) * 1000:.0f} ms"
               + (f", gpu peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB" if dev == "cuda" else ""))

    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        from PIL import Image

        eid, step = str(obs.get("episode_id")), int(obs.get("step", 0))
        ep = self.episodes.get(eid)
        if ep is None:
            if len(self.episodes) > 64:
                self.episodes.clear()
            ep = self.episodes[eid] = _Episode()
        if step in ep.memo:
            return ep.memo[step]
        t = time.perf_counter()
        images = {}
        for v in CAMS:
            with Image.open(io.BytesIO(base64.b64decode(obs["images"][v]))) as im:
                im = im.convert("RGB")
                if im.size != (640, 360):
                    im = im.resize((640, 360))
                images[v] = np.asarray(im)
        pr = obs["proprio"]
        # ensemble 1: average several sampler seeds (cuts the step-to-step jitter; the VAE encode is cached)
        a = np.mean([predict(self.policy, images, pr["joint_pos"], float(pr["gripper"]),
                             str(obs.get("instruction") or ""), seed=k, rel_k=self.st.get("rel_k"))
                     for k in range(max(1, int(self.st.get("n_seeds", 1))))], axis=0)
        # ensemble 2: blend with what the previous chunk predicted for these same steps (temporal ensembling)
        w = float(self.st.get("temporal_w", 0.0))
        if w > 0 and ep.last is not None:
            s0, prev = ep.last
            off = step - s0
            if 0 < off < len(prev):
                n = len(prev) - off
                a[:n, :6] = (1 - w) * a[:n, :6] + w * prev[off:, :6]
        ep.last = (step, a.copy())
        tgt = ep.target_at(step)
        if int(self.st.get("smooth_deg", 3)) > 0:
            a = smooth_chunk(a, tgt, int(self.st.get("smooth_deg", 3)))
        # Retry rule: a learned policy that has only seen successful demos has no recovery. If it has held the
        # gripper closed for two calls in a row while the gripper reads fully closed (nothing between the fingers),
        # open it for a while so the policy sees an open gripper and tries the grasp again.
        g_meas = float(pr["gripper"])
        if ep.last_grip < 0.5 and g_meas < float(self.st.get("empty_below", 0.03)):
            ep.miss_calls += 1
        else:
            ep.miss_calls = 0
        if (ep.miss_calls >= int(self.st.get("miss_calls", 2)) and step >= ep.open_until
                and ep.retries < int(self.st.get("max_retries", 8))):
            ep.open_until = step + int(self.st.get("retry_open_steps", 32))
            ep.retries += 1
            ep.miss_calls = 0
        thr = float(self.st["grip_thresh"])
        n_out = max(1, min(16, int(self.st["n_exec"]), len(a)))
        actions = []
        for i, (d, g) in enumerate(follow_path(a, tgt, n_out, float(self.st.get("flange_vmax", 0.40)))):
            g = float(np.clip(g, 0.0, 1.0))
            if thr >= 0:
                g = 0.0 if g < thr else 1.0
            elif g < 0.9:  # continuous command; squeeze_offset closes a little further than predicted (for models
                g = max(0.0, g - float(self.st.get("squeeze_offset", 0.0)))  # trained on the MEASURED opening)
            if step + i < ep.open_until:
                g = 1.0
            ep.deltas[step + i] = d
            ep.last_grip = g
            actions.append({"type": "joint_delta", "values": [float(x) for x in d], "gripper": g})
        out = {"type": "action_chunk", "actions": actions}
        ep.memo[step] = out
        if obs.get("task_id") in PUBLIC and step % 80 == 0:  # never log hidden tasks
            moved = float(np.linalg.norm(sum(np.asarray(x["values"]) for x in actions)))
            _p(f"{obs.get('task_id')} step {step} act {(time.perf_counter() - t) * 1000:.0f} ms "
               f"grip {actions[0]['gripper']:.0f}->{actions[-1]['gripper']:.0f} meas {g_meas:.2f} "
               f"moved {moved:.3f} rad retries {ep.retries}")
        return out
