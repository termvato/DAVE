"""Dev harness: the contestant engine in-process (no HTTP), with ground truth for perception tests.

Run with the hack .venv: MUJOCO_GL=egl env -u PYTHONPATH /home/termvato/VatoLabs/reality-check-hack/.venv/bin/python
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
ENGINE = Path(os.environ.get("RC_ENGINE_DIR", "/home/termvato/VatoLabs/reality-check-hack/reality-check-contestant-pack/reality-check-practice/engine"))
ASSETS = ENGINE / "rc_engine" / "assets"
sys.path.insert(0, str(ENGINE))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from rc_engine.tasks import builtin_catalog  # noqa: E402
from rc_engine.cell import BASE_Z  # noqa: E402

_CAT = None


PACKS = Path(__file__).resolve().parent.parent / "packs"


def catalog():
    global _CAT
    if _CAT is None:
        _CAT = builtin_catalog()
        from rc_engine.packs import load_packs
        load_packs(str(PACKS), _CAT)
        extra = os.environ.get("RC_EXTRA_PACKS")
        if extra:
            for d in extra.split(":"):
                try:
                    load_packs(d, _CAT)
                except Exception as exc:  # noqa: BLE001
                    print("pack load failed", d, exc)
    return _CAT


def all_tasks() -> list[str]:
    cat = catalog()
    return ["bolt_to_tray", "bolt_and_nut_to_fixture"] + sorted(t for t in cat.factories if t.startswith("syn_"))


def make(task: str):
    return catalog().make(task)


def obs_dict(env, raw, step: int = 0) -> dict:
    """Policy-side observation with decoded numpy images (no JPEG round trip)."""
    goal = env.spec.episode_goal.frames()
    return {
        "step": step, "task_id": env.spec.task_id, "instruction": env.spec.instruction,
        "images_np": dict(raw.images), "goal_np": dict(goal),
        "proprio": {"joint_pos": raw.joint_pos.tolist(), "joint_vel": raw.joint_vel.tolist(),
                    "gripper": float(raw.gripper), "ee_pos": raw.ee_pos.tolist(), "ee_quat": raw.ee_quat.tolist()},
    }


def truth(env) -> dict:
    """Ground truth in the robot BASE frame: fixture pose, parts (type, pos, rot)."""
    fp = env.fixture_pose
    parts = {}
    for name, tp in env._parts.items():
        pos, rot = env.part_pose(name)
        if pos[2] < -0.1:  # clutter parked off-table
            continue
        parts[name] = {"part_id": tp.part.part_id, "shape": tp.part.shape,
                       "pos": pos - np.array([0, 0, BASE_Z]), "rot": rot}
    goals = [(g.part, g.seat, getattr(g, "on", None), getattr(g, "pose", None)) for g in env.task.goals]
    return {"fixture": (fp.x, fp.y, fp.yaw), "parts": parts, "goals": goals}
