"""Reality Check policy entry point: camera-only code-as-policy (perception + scripted skills).

manifest.json: {"contract": "v0", "schema_version": 3, "entry_point": "rcpolicy.policy:CodePolicy"}
/weights layout: assets/{ur12e,robotiq_2f140,wrist_mount}/..., segnet.safetensors
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

# Build 15 feature defaults (each measured on the 48x8 against build 14). An explicit environment value wins,
# so any feature can be switched off for an A/B with e.g. RCP_SIDECAM=0.
BUILD_DEFAULTS = {
    "RCP_SIDECAM": "1",   # side cameras: find parts the wrist misses (MV: 353 -> 359/384)
    "RCP_EPMEM": "1",     # per-episode memory: ghosts, clear-all goals re-resolved
    "RCP_RETARGET": "1",  # keep the close-look fixture fit, release shifted by the twin residual (R2C)
    "RCP_R2C": "1",       # render-and-compare refine of xy/yaw/tilt ...
    "RCP_R2C_MODE": "refine",  # ... only within the heuristic's own pose mode (R2C B2: Q 0.853 -> 0.898)
    "RCP_FIXER": "1",     # stall detector + look/gvtrust/reparse rungs (FIX-lite: 357 -> 360/384, enforce 353 -> 358)
    "RCP_MV2": "1",       # side views skip the wrist re-survey after a twin checkpoint; side height says lying bolts
    "RCP_GOALSIDE": "1",  # current vs goal side images: decoys stay, goal parts move, reopen a goal left on the table
}
for _k, _v in BUILD_DEFAULTS.items():
    os.environ.setdefault(_k, _v)

try:
    from rc_sdk.policy import Policy
except Exception:  # noqa: BLE001 - dev harness without rc_sdk
    class Policy:  # type: ignore[no-redef]
        pass


def weights_dir() -> Path:
    return Path(os.environ.get("RC_WEIGHTS_DIR") or "/weights")


def _log(msg: str) -> None:
    print(msg, flush=True)


class CodePolicy(Policy):
    def load(self) -> None:
        os.environ.setdefault("MUJOCO_GL", "egl")
        wd = weights_dir()
        if not (wd / "segnet.safetensors").is_file():
            raise RuntimeError(f"{wd}/segnet.safetensors missing")
        from .agent import Agent
        from .perception import Perceiver
        from .robot import Robot
        from .segnet import Segmenter
        t0 = time.time()
        self.robot = Robot(str(wd / "assets"))
        self.segmenter = Segmenter(str(wd / "segnet.safetensors"))
        if (wd / "segnet_side.safetensors").is_file():
            os.environ.setdefault("RCP_SIDENET_PATH", str(wd / "segnet_side.safetensors"))
        if (wd / "segnet_robust.safetensors").is_file():
            from .segnet import DualSegmenter
            self.segmenter = DualSegmenter(self.segmenter, Segmenter(str(wd / "segnet_robust.safetensors")))
        import numpy as np
        self.segmenter(np.zeros((360, 640, 3), np.uint8))  # warm up
        if hasattr(self.segmenter, "robust"):
            self.segmenter.robust(np.zeros((360, 640, 3), np.uint8))
        self.perceiver = Perceiver(self.robot, self.segmenter, log=_log)
        self.agent = Agent(self.robot, self.perceiver, log=_log)
        self._setup_twin(wd)
        self._last: dict = {}
        self._expected_step = None
        _log(f"[policy] loaded in {time.time() - t0:.1f}s (device {self.segmenter.device})")

    def _setup_twin(self, wd: Path) -> None:
        """Engine code from the repo + engine assets from /weights, assembled under /scratch (writable)."""
        import shutil
        here = Path(__file__).resolve().parent
        if not (here / "vendor_engine").is_dir() or not (wd / "engine_assets").is_dir():
            _log("[policy] twin unavailable: running the built-in skills")
            return
        scratch = Path(os.environ.get("RC_SCRATCH", "/scratch")) / "rc_twin"
        dst = scratch / "rc_engine"
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(here / "vendor_engine" / "rc_engine", dst)
        (dst / "assets").symlink_to(wd / "engine_assets", target_is_directory=True)
        from .twin import Twin
        t0 = time.time()
        self.agent.twin = Twin(str(scratch), str(here / "bexpert"), log=_log)
        _log(f"[policy] twin ready in {time.time() - t0:.1f}s")

    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        key = (obs.get("episode_id"), obs.get("step"))
        if key in self._last:
            return self._last[key]
        t0 = time.time()
        try:
            acts = self.agent.act(obs)
        except Exception as exc:  # noqa: BLE001
            import traceback
            _log(f"[policy] act error {exc!r}\n{traceback.format_exc()}")
            acts = [([0.0] * 6, self.agent.motion.grip)]
        acts = acts[:16] or [([0.0] * 6, 1.0)]
        out = {"type": "action_chunk",
               "actions": [{"type": "joint_delta", "values": [float(v) for v in d], "gripper": float(g)}
                           for d, g in acts]}
        self._last = {key: out}
        dt = time.time() - t0
        if dt > 0.5:
            _log(f"[policy] step {obs.get('step')} act {dt:.2f}s")
        return out
