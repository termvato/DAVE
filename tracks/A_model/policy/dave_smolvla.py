"""DAVE: fine-tuned LeRobot SmolVLA behind the Reality Check Policy class (schema v3).

Weights: the mounted snapshot (RC_WEIGHTS_DIR, /weights) holds the LeRobot checkpoint at its root (config.json,
model.safetensors, policy_{pre,post}processor*, tokenizer/) and the SmolVLM2 backbone config + tokenizer files in
smolvlm2/ (no backbone weights: model.safetensors already holds them, load_vlm_weights is false). Nothing is fetched.

Actions: the model predicts a chunk of ABSOLUTE next joint positions (+ gripper 0 closed .. 1 open, same convention
as the API). The arm follows a commanded target the observation does not include (docs/api.md, "How actions move the
arm"): target(step k) = HOME_Q + sum of the clamped deltas applied before step k. We keep, per episode, the clamped
delta we returned for every step index, rebuild the target from that history, and send
delta_i = clip(a_i - target_i, +-0.05 rad), target_{i+1} = target_i + delta_i. A chunk of N_EXEC actions per call.
"""
from __future__ import annotations

import base64
import io
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from rc_sdk.policy import Policy

from .ur_fk import JOINT_RANGES, box_margin, flange

HOME_Q = np.array([-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307], dtype=np.float64)
MAX_D = 0.05
LIMITS = np.array([6.28319, 6.28319, 2.792526803190927, 6.28319, 6.28319, 6.28319])
N_EXEC = int(os.environ.get("DAVE_N_EXEC", "16"))  # actions returned per /act call (1..16)
# Steps between two model calls. Above N_EXEC the calls in between return the next actions of the SAME predicted
# chunk (no inference): fewer replans, less dithering between two plans at a grasp. 0 = replan at every call.
N_REPLAN = int(os.environ.get("DAVE_N_REPLAN", "0"))
PUBLIC = ("bolt_to_tray", "bolt_and_nut_to_fixture")
CAMS = ("wrist", "left", "right")
# FLUX 3 Action's DROID checkpoint (a LoRA adapter in /weights/flux_adapter, tracks/F_train/modal_flux.py): its camera
# names, and 8 state/action channels = 7 joints + gripper CLOSED fraction. Ours: 6 joints + gripper OPEN fraction.
DROID_VIEW = {"wrist_image_left": "wrist", "exterior_image_1_left": "left", "exterior_image_2_left": "right"}
# Gripper calibration, real data -> sim: on the real arm "open" reads and is commanded as 0.8 (sim: 1.0), and grasps
# are often commanded at 0.3-0.4 against the part (force-limited real gripper). The sim gripper is position-driven, so
# a partial command may not squeeze. State in: sim opening x GRIP_IN_SCALE. Command out: < GRIP_THRESH -> 0 (close
# fully), else 1 (open). GRIP_THRESH < 0 passes the model's value through unchanged.
GRIP_IN_SCALE = float(os.environ.get("DAVE_GRIP_IN_SCALE", "0.8"))
GRIP_THRESH = float(os.environ.get("DAVE_GRIP_THRESH", "0.6"))
# "real_map": public tasks get the real dataset's task strings (models trained on the organisers' data only);
# "instruction": every task gets the instruction it comes with (models trained on sim episodes, whose task string is
# the episode's instruction). Overridden by /weights/dave_policy.json {"task_text", "n_exec", "grip_in_scale",
# "grip_thresh"} so each package carries its own settings.
TASK_TEXT = os.environ.get("DAVE_TASK_TEXT", "real_map")
# The engine ends the episode (protective stop) when the flange goes over 0.6 m/s; the 0.05 rad clamp alone allows
# more than twice that. Every returned step is shrunk so the commanded flange move stays under FLANGE_VMAX and the
# commanded flange leads the arm's flange by at most FLANGE_LEAD (the servo catches up faster than it is commanded).
# Same two rules as the demonstrations' expert (tracks/beta/expert_lib.py: 0.45 m/s, 0.04 m); the arm's position
# inside a chunk is estimated (it closes SERVO_GAIN of its lead per step), hence the lower speed.
DT = 0.05
FLANGE_VMAX = float(os.environ.get("DAVE_FLANGE_VMAX", "0.40"))  # m/s
FLANGE_LEAD = float(os.environ.get("DAVE_FLANGE_LEAD", "0.04"))  # m
SERVO_GAIN = 0.4
BOX_CLEAR = 0.02  # m: a step that would bring a joint origin closer than this to the safety box is not taken
JOINT_CLEAR = float(np.radians(2.0))  # joints 1 and 3 stay this far inside the box's joint limits
REL_MANUAL = False  # model predicts joints relative to the observed joints (ACT/SmolVLA trained with relative="manual")
# Training-set phrasings (organisers' dataset task strings). Public tasks are mapped onto them; hidden tasks get the
# instruction they come with.
TRAY = "Move the object from the table into the tray."
NUT = "Pick the hex nut and seat it in the matching hexagonal pocket on the fixture."
BOLT = "Pick the bolt and insert it into the matching round hole on the fixture."


def _p(*a: Any) -> None:
    print("[dave]", *a, flush=True)


def _read(path: str) -> str:
    try:
        return Path(path).read_text().strip()[:120]
    except Exception as e:  # noqa: BLE001
        return f"n/a ({type(e).__name__})"


def weights_dir() -> Path:
    return Path(os.environ.get("RC_WEIGHTS_DIR") or "/weights")


class _Episode:
    def __init__(self, eid: str):
        self.eid = eid
        self.deltas: dict[int, np.ndarray] = {}  # step index -> clamped joint delta we returned for it
        self.grips: dict[int, float] = {}
        self.memo: dict[int, dict[str, Any]] = {}
        self.phase = 0  # bolt_and_nut_to_fixture: 0 = bolt, 1 = nut
        self.chunk: np.ndarray | None = None  # the last predicted chunk and the step it was predicted at
        self.chunk_step = 0

    def target_at(self, step: int) -> np.ndarray:
        t = HOME_Q.copy()
        for k in sorted(self.deltas):
            if k >= step:
                break
            t = np.clip(t + self.deltas[k], -LIMITS, LIMITS)
        return t


class DaveSmolVLA(Policy):
    def load(self) -> None:
        import platform
        import sys

        t0 = time.perf_counter()
        w = weights_dir()
        root = w / "flux_adapter" if (w / "flux_adapter" / "adapter_config.json").is_file() else w
        if root == w and (not (w / "config.json").is_file() or not (w / "model.safetensors").is_file()):
            raise RuntimeError(f"{w} has no config.json / model.safetensors")
        _p("python", sys.version.split()[0], platform.machine(), "cpus", os.cpu_count(),
           "| memory.max", _read("/sys/fs/cgroup/memory.max"))
        global N_EXEC, GRIP_IN_SCALE, GRIP_THRESH, TASK_TEXT, REL_MANUAL, FLANGE_VMAX, N_REPLAN
        if (w / "dave_policy.json").is_file():
            import json

            st = json.loads((w / "dave_policy.json").read_text())
            N_EXEC = int(st.get("n_exec", N_EXEC))
            GRIP_IN_SCALE = float(st.get("grip_in_scale", GRIP_IN_SCALE))
            GRIP_THRESH = float(st.get("grip_thresh", GRIP_THRESH))
            TASK_TEXT = str(st.get("task_text", TASK_TEXT))
            REL_MANUAL = bool(st.get("relative_manual", False))
            FLANGE_VMAX = float(st.get("flange_vmax", FLANGE_VMAX))
            N_REPLAN = int(os.environ.get("DAVE_N_REPLAN") or st.get("n_replan", N_REPLAN))
        if os.environ.get("DAVE_N_EXEC_FORCE"):  # local/Modal scoring sweeps only
            N_EXEC = int(os.environ["DAVE_N_EXEC_FORCE"])
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        _p("torch", torch.__version__, "cuda", torch.version.cuda,
           torch.cuda.get_device_name(0) if dev == "cuda" else "cpu")
        cfg = PreTrainedConfig.from_pretrained(str(root))
        cfg.device = dev
        overrides: dict[str, Any] = {"device_processor": {"device": dev}}
        if cfg.type == "smolvla":
            cfg.load_vlm_weights = False
            if (w / "smolvlm2").is_dir():  # saved preprocessor names the hub id; offline it is the bundled copy
                cfg.vlm_model_name = str(w / "smolvlm2")
                overrides["tokenizer_processor"] = {"tokenizer_name": str(w / "smolvlm2")}
        elif cfg.type in ("pi05", "pi0"):
            if (w / "paligemma_tok").is_dir():
                cfg.text_tokenizer_name = str(w / "paligemma_tok")
                overrides["tokenizer_processor"] = {"tokenizer_name": str(w / "paligemma_tok")}
            if dev == "cuda":
                cfg.dtype = torch.bfloat16  # trained fp32; bf16 for inference speed (briefing trap 4)
        elif cfg.type == "act":
            cfg.pretrained_backbone_weights = None
        if hasattr(cfg, "compile_model"):
            cfg.compile_model = False
        self.droid = cfg.type == "flux3"
        if self.droid:  # the adapter names its complete base (/weights/flux_droid); same steps as LeRobot's factory
            from peft import PeftConfig, PeftModel

            adapter = PeftConfig.from_pretrained(str(root))
            base = get_policy_class(cfg.type).from_pretrained(adapter.base_model_name_or_path)
            self.policy = PeftModel.from_pretrained(base, str(root), config=adapter).to(dev).eval()
        else:
            cfg.n_action_steps = max(cfg.n_action_steps, N_EXEC)
            self.policy = get_policy_class(cfg.type).from_pretrained(str(w), config=cfg).to(dev).eval()
        self.pre, self.post = make_pre_post_processors(
            self.policy.config, pretrained_path=str(root), preprocessor_overrides=overrides)
        self.dev = dev
        self.img_keys = [k for k in self.policy.config.input_features if k.startswith("observation.images.")]
        self.has_vel = "observation.velocity" in self.policy.config.input_features
        self.episodes: dict[str, _Episode] = {}
        _p("inputs", list(self.policy.config.input_features), "chunk", self.policy.config.chunk_size,
           "n_exec", N_EXEC, "grip", GRIP_IN_SCALE, GRIP_THRESH, "text", TASK_TEXT, "rel_manual", REL_MANUAL, f"load {time.perf_counter() - t0:.1f} s")
        # warm the kernels once so the first judged call is not slow
        dummy = {"proprio": {"joint_pos": HOME_Q.tolist(), "joint_vel": [0.0] * 6, "gripper": 1.0},
                 "instruction": TRAY, "images": None}
        t1 = time.perf_counter()
        self._infer(dummy, TRAY, warm=True)
        _p(f"warm chunk {(time.perf_counter() - t1) * 1000:.0f} ms;"
           f" gpu mem {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB" if dev == "cuda" else "")

    # ------------------------------------------------------------------------------------------------ model
    def _images(self, obs: dict[str, Any], warm: bool) -> dict[str, Any]:
        import torch
        from PIL import Image

        out = {}
        for key in self.img_keys:
            view = key.rsplit(".", 1)[-1]
            view = DROID_VIEW.get(view, view)
            group = "images"
            if view.startswith("goal_"):  # goal views of the finished scene (Track B features goal_{wrist,left,right})
                group, view = "goal", view[5:]
            if warm or view not in CAMS:
                out[key] = torch.zeros(3, 360, 640)
                continue
            with Image.open(io.BytesIO(base64.b64decode(obs[group][view]))) as im:
                arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
            out[key] = torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))
        return out

    def _infer(self, obs: dict[str, Any], task: str, warm: bool = False) -> np.ndarray:
        import torch

        pr = obs["proprio"]
        grip = float(pr["gripper"]) * GRIP_IN_SCALE
        state = list(pr["joint_pos"]) + ([0.0, 1.0 - grip] if self.droid else [grip])
        frame: dict[str, Any] = {"observation.state": torch.tensor(state, dtype=torch.float32), "task": task}
        if self.has_vel:
            frame["observation.velocity"] = torch.tensor(pr.get("joint_vel") or [0.0] * 6, dtype=torch.float32)
        frame.update(self._images(obs, warm))
        batch = self.pre(frame)
        with torch.inference_mode():
            chunk = self.policy.predict_action_chunk(batch)
            chunk = self.post(chunk)
        a = chunk.detach().float().cpu().numpy()
        while a.ndim > 2:
            a = a[0]
        if self.droid:
            a = np.concatenate([a[:, :6], 1.0 - a[:, 7:8]], axis=1)
        if REL_MANUAL:
            a = a.copy()
            a[:, :6] += np.asarray(pr["joint_pos"], dtype=a.dtype)
        return a  # (chunk_size, 7) absolute joints + gripper

    # ------------------------------------------------------------------------------------------------ act
    def _task_text(self, obs: dict[str, Any], ep: _Episode, step: int) -> str:
        tid = obs.get("task_id")
        if TASK_TEXT == "instruction":
            return str(obs.get("instruction") or "")
        if tid == "bolt_to_tray":
            return TRAY
        if tid == "bolt_and_nut_to_fixture":
            # bolt first; switch to the nut once the gripper has closed for a while and then reopened
            if ep.phase == 0:
                g = [ep.grips[k] for k in sorted(ep.grips) if k < step]
                closed = sum(1 for x in g if x < 0.5)
                if (closed >= 20 and g and g[-1] > 0.6) or step >= 700:
                    ep.phase = 1
            return BOLT if ep.phase == 0 else NUT
        return str(obs.get("instruction") or "")

    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        eid, step = str(obs.get("episode_id")), int(obs.get("step", 0))
        ep = self.episodes.get(eid)
        if ep is None:
            if len(self.episodes) > 64:
                self.episodes.clear()
            ep = self.episodes[eid] = _Episode(eid)
        if step in ep.memo:
            return ep.memo[step]
        t = time.perf_counter()
        task = self._task_text(obs, ep, step)
        every = max(N_REPLAN, 1)
        if ep.chunk is None or step - ep.chunk_step >= min(every, len(ep.chunk)) or step < ep.chunk_step:
            ep.chunk, ep.chunk_step = self._infer(obs, task), step
        a = ep.chunk[step - ep.chunk_step:]
        tgt = ep.target_at(step)
        actions = []
        n = max(1, min(16, N_EXEC, len(a), max(every, N_EXEC) - (step - ep.chunk_step)))
        arm = flange(np.asarray(obs["proprio"]["joint_pos"], dtype=np.float64))  # measured now, estimated after
        for i in range(n):
            d = np.clip(a[i, :6] - tgt, -MAX_D, MAX_D)
            d = np.clip(tgt + d, -LIMITS, LIMITS) - tgt
            for j, (lo, hi) in JOINT_RANGES.items():  # the box's own joint limits (a step outside is a stop)
                d[j] = float(np.clip(tgt[j] + d[j], min(lo + JOINT_CLEAR, tgt[j]), max(hi - JOINT_CLEAR, tgt[j]))) - tgt[j]
            here = flange(tgt)
            dist = float(np.linalg.norm(flange(tgt + d) - here))
            if dist > FLANGE_VMAX * DT:
                d = d * (FLANGE_VMAX * DT / dist)
            lead0 = float(np.linalg.norm(here - arm))
            lead = float(np.linalg.norm(flange(tgt + d) - arm))
            if lead > FLANGE_LEAD:
                d = d * (0.0 if lead0 >= FLANGE_LEAD else float(np.clip((FLANGE_LEAD - lead0) / max(lead - lead0, 1e-9), 0.0, 1.0)))
            if box_margin(tgt + d) < min(BOX_CLEAR, box_margin(tgt)):  # towards the box wall: hold instead
                d = d * 0.0
            tgt = tgt + d
            arm = arm + SERVO_GAIN * (flange(tgt) - arm)
            g = float(np.clip(a[i, 6], 0.0, 1.0)) if a.shape[1] > 6 else 1.0
            if GRIP_THRESH >= 0:
                g = 0.0 if g < GRIP_THRESH else 1.0
            ep.deltas[step + i] = d
            ep.grips[step + i] = g
            actions.append({"type": "joint_delta", "values": [float(x) for x in d], "gripper": g})
        out = {"type": "action_chunk", "actions": actions}
        ep.memo[step] = out
        dbg = os.environ.get("DAVE_DEBUG_DIR")  # local debugging only; unset in submissions
        if dbg and obs.get("task_id") in PUBLIC and step % 96 == 0:
            d = Path(dbg) / f"{obs.get('task_id')}_{eid[:8]}"
            d.mkdir(parents=True, exist_ok=True)
            for v in CAMS:
                (d / f"{step:04d}_{v}.jpg").write_bytes(base64.b64decode(obs["images"][v]))
            with open(d / "trace.txt", "a") as f:
                f.write(f"{step} ee {np.round(obs['proprio']['ee_pos'], 3).tolist()} grip_meas "
                        f"{obs['proprio']['gripper']:.2f} q {np.round(obs['proprio']['joint_pos'], 3).tolist()} "
                        f"a0 {np.round(a[0], 3).tolist()} a15 {np.round(a[min(15, len(a) - 1)], 3).tolist()}\n")
        if obs.get("task_id") in PUBLIC and (step == 0 or step % 200 == 0):  # never log hidden tasks
            _p(f"{obs.get('task_id')} step {step} task {task[:30]!r} act {(time.perf_counter() - t) * 1000:.0f} ms"
               f" grip {actions[0]['gripper']:.2f}")
        return out


DavePolicy = DaveSmolVLA  # generic name: any LeRobot policy type (smolvla, pi05, act) packaged by modal_a.py
