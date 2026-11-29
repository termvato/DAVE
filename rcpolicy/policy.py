from __future__ import annotations
import os
import sys
import time
from pathlib import Path
from typing import Any
BUILD_DEFAULTS = {'RCP_SIDECAM': '1', 'RCP_EPMEM': '1', 'RCP_RETARGET': '1', 'RCP_R2C': '1', 'RCP_R2C_MODE': 'refine', 'RCP_FIXER': '1', 'RCP_MV2': '1', 'RCP_GOALSIDE': '1', 'RCP_PFIX': '1', 'RCP_TRAYFIX': '1', 'RCP_HOMESURVEY': '1', 'RCP_SIDE_INSERT': '1', 'RCP_WASHFIX': '1', 'RCP_WORDFIX': '1', 'SK_STANDSTEP': '0.049', 'RCP_LEARNCORR': '1'}
for _k, _v in BUILD_DEFAULTS.items():
    os.environ.setdefault(_k, _v)
try:
    from rc_sdk.policy import Policy
except Exception:

    class Policy:
        pass

def weights_dir() -> Path:
    return Path(os.environ.get('RC_WEIGHTS_DIR') or '/weights')

def _log(msg: str) -> None:
    print(msg, flush=True)

class CodePolicy(Policy):

    def load(self) -> None:
        os.environ.setdefault('MUJOCO_GL', 'egl')
        wd = weights_dir()
        if not (wd / 'segnet.safetensors').is_file():
            raise RuntimeError(f'{wd}/segnet.safetensors missing')
        from .agent import Agent
        from .perception import Perceiver
        from .robot import Robot
        from .segnet import Segmenter
        t0 = time.time()
        self.robot = Robot(str(wd / 'assets'))
        self.segmenter = Segmenter(str(wd / 'segnet.safetensors'))
        if (wd / 'segnet_side.safetensors').is_file():
            os.environ.setdefault('RCP_SIDENET_PATH', str(wd / 'segnet_side.safetensors'))
        if (wd / 'learncorr.safetensors').is_file():
            os.environ.setdefault('RCP_LEARNCORR_W', str(wd / 'learncorr.safetensors'))
        if (wd / 'segnet_robust.safetensors').is_file():
            from .segnet import DualSegmenter
            self.segmenter = DualSegmenter(self.segmenter, Segmenter(str(wd / 'segnet_robust.safetensors')))
        import numpy as np
        self.segmenter(np.zeros((360, 640, 3), np.uint8))
        if hasattr(self.segmenter, 'robust'):
            self.segmenter.robust(np.zeros((360, 640, 3), np.uint8))
        self.perceiver = Perceiver(self.robot, self.segmenter, log=_log)
        self.agent = Agent(self.robot, self.perceiver, log=_log)
        self._setup_twin(wd)
        self._last: dict = {}
        self._expected_step = None
        _log(f'[policy] loaded in {time.time() - t0:.1f}s (device {self.segmenter.device})')

    def _setup_twin(self, wd: Path) -> None:
        import shutil
        here = Path(__file__).resolve().parent
        if not (here / 'vendor_engine').is_dir() or not (wd / 'engine_assets').is_dir():
            _log('[policy] twin unavailable: running the built-in skills')
            return
        scratch = Path(os.environ.get('RC_SCRATCH', '/scratch')) / 'rc_twin'
        dst = scratch / 'rc_engine'
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(here / 'vendor_engine' / 'rc_engine', dst)
        (dst / 'assets').symlink_to(wd / 'engine_assets', target_is_directory=True)
        from .twin import Twin
        t0 = time.time()
        self.agent.twin = Twin(str(scratch), str(here / 'bexpert'), log=_log)
        _log(f'[policy] twin ready in {time.time() - t0:.1f}s')

    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        key = (obs.get('episode_id'), obs.get('step'))
        if key in self._last:
            return self._last[key]
        t0 = time.time()
        try:
            acts = self.agent.act(obs)
        except Exception as exc:
            import traceback
            _log(f'[policy] act error {exc!r}\n{traceback.format_exc()}')
            acts = [([0.0] * 6, self.agent.motion.grip)]
        acts = acts[:16] or [([0.0] * 6, 1.0)]
        out = {'type': 'action_chunk', 'actions': [{'type': 'joint_delta', 'values': [float(v) for v in d], 'gripper': float(g)} for d, g in acts]}
        self._last = {key: out}
        dt = time.time() - t0
        if dt > 0.5:
            _log(f'[policy] step {obs.get('step')} act {dt:.2f}s')
        return out
