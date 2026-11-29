from __future__ import annotations
import os
import sys
import time
from pathlib import Path
from typing import Any
_a = {'RCP_SIDECAM': '1', 'RCP_EPMEM': '1', 'RCP_RETARGET': '1', 'RCP_R2C': '1', 'RCP_R2C_MODE': 'refine', 'RCP_FIXER': '1', 'RCP_MV2': '1', 'RCP_GOALSIDE': '1', 'RCP_PFIX': '1', 'RCP_TRAYFIX': '1', 'RCP_HOMESURVEY': '1', 'RCP_SIDE_INSERT': '1', 'RCP_WASHFIX': '1', 'RCP_WORDFIX': '1', 'SK_STANDSTEP': '0.049', 'RCP_LEARNCORR': '1', 'RCP_NUT_NOCK': '1', 'RCP_NUT_NOCK_RB': '1', 'RC_NUT_EDGE_DIRECT': '1', 'RCP_SETTLE_WAIT': '1', 'RCP_REALQ0': '1', 'RCP_TRAYFAST': '1', 'RC_B30_AFTER_TOPPLE': '1', 'RCP_LOOKYAW': '1', 'RC_B1_FAST': '1', 'RC_B1_DIRECT': '0', 'RC_PHASE_SEARCH': '1', 'RC_PS_TRAYONLY': '1', 'RC_PS_PRESETS_ONLY': '1', 'RC_PHASE_SEARCH_BUDGET': '10', 'RC_PHASE_SEARCH_EP_BUDGET': '10', 'RC_PS_MAXGOALS': '1', 'RC_PS_MAXSTEP': '150', 'RCP_RETIME': '1', 'RC_THREADGRASP': '1', 'RCP_NUTSIZE_RELAX': '0', 'RCP_NUTTRAY_TOL': '0', 'RCP_TRAYSPREAD_NUT': '0', 'RCP_PRESS_FAST': '0', 'RCP_NO_PUSHOVER': '0', 'RCP_VIEW_MOD': '0', 'RCP_LC_SKIPBOLT': '0', 'RCP_CARRY_BLEND': '0', 'RCP_NUT_SKEW': '0'}
for _k, _v in _a.items():
    os.environ.setdefault(_k, _v)
try:
    from rc_sdk.policy import Policy
except Exception:

    class Policy:
        pass

def weights_dir() -> Path:
    return Path(os.environ.get('RC_WEIGHTS_DIR') or '/weights')

def _b(msg: str) -> None:
    print(msg, flush=True)

class CodePolicy(Policy):

    def load(self) -> None:
        os.environ.setdefault('MUJOCO_GL', 'egl')
        _d = weights_dir()
        if not (_d / 'segnet.safetensors').is_file():
            raise RuntimeError(f'{_d}/segnet.safetensors missing')
        from .agent import Agent
        from .perception import Perceiver
        from .robot import Robot
        from .segnet import Segmenter
        _c = time.time()
        self.robot = Robot(str(_d / 'assets'))
        self.segmenter = Segmenter(str(_d / 'segnet.safetensors'))
        if (_d / 'segnet_side.safetensors').is_file():
            os.environ.setdefault('RCP_SIDENET_PATH', str(_d / 'segnet_side.safetensors'))
        if (_d / 'learncorr.safetensors').is_file():
            os.environ.setdefault('RCP_LEARNCORR_W', str(_d / 'learncorr.safetensors'))
        if (_d / 'segnet_robust.safetensors').is_file():
            from .segnet import DualSegmenter
            self.segmenter = DualSegmenter(self.segmenter, Segmenter(str(_d / 'segnet_robust.safetensors')))
        import numpy as np
        self.segmenter(np.zeros((360, 640, 3), np.uint8))
        if hasattr(self.segmenter, 'robust'):
            self.segmenter.robust(np.zeros((360, 640, 3), np.uint8))
        self.perceiver = Perceiver(self.robot, self.segmenter, log=_b)
        self.agent = Agent(self.robot, self.perceiver, log=_b)
        self._setup_twin(_d)
        self._last: dict = {}
        self._expected_step = None
        _b(f'[policy] loaded in {time.time() - _c:.1f}s (device {self.segmenter.device})')

    def _setup_twin(self, wd: Path) -> None:
        import shutil
        here = Path(__file__).resolve().parent
        if not (here / 'vendor_engine').is_dir() or not (wd / 'engine_assets').is_dir():
            _b('[policy] twin unavailable: running the built-in skills')
            return
        scratch = Path(os.environ.get('RC_SCRATCH', '/scratch')) / 'rc_twin'
        _e = scratch / 'rc_engine'
        if _e.exists():
            shutil.rmtree(_e)
        shutil.copytree(here / 'vendor_engine' / 'rc_engine', _e)
        (_e / 'assets').symlink_to(wd / 'engine_assets', target_is_directory=True)
        from .twin import Twin
        _f = time.time()
        self.agent.twin = Twin(str(scratch), str(here / 'bexpert'), log=_b)
        _b(f'[policy] twin ready in {time.time() - _f:.1f}s')

    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        key = (obs.get('episode_id'), obs.get('step'))
        if key in self._last:
            return self._last[key]
        _g = time.time()
        try:
            acts = self.agent.act(obs)
        except Exception as exc:
            import traceback
            _b(f'[policy] act error {exc!r}\n{traceback.format_exc()}')
            acts = [([0.0] * 6, self.agent.motion.grip)]
        acts = acts[:16] or [([0.0] * 6, 1.0)]
        out = {'type': 'action_chunk', 'actions': [{'type': 'joint_delta', 'values': [float(v) for v in d], 'gripper': float(g)} for d, g in acts]}
        self._last = {key: out}
        dt = time.time() - _g
        if dt > 0.5:
            _b(f'[policy] step {obs.get('step')} act {dt:.2f}s')
        return out
