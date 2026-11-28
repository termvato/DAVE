"""Ground-truth segmentation from the engine: per-pixel label for wrist/left/right views.

Labels: 0 background, 1 fixture, 2 robot (arm, gripper, mount), 3+k part k (index into env part list).
"""
from __future__ import annotations

import mujoco
import numpy as np

FIXTURE, ROBOT, PART0 = 1, 2, 3


def geom_labels(env) -> tuple[np.ndarray, list[str]]:
    m = env.model
    lab = np.zeros(m.ngeom, dtype=np.int32)
    names = list(env.part_body)
    body_to_part = {b: i for i, b in enumerate(env.part_body.values())}
    fixture_body = m.body("fixture").id if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "fixture") >= 0 else -1
    for g in range(m.ngeom):
        b = int(m.geom_bodyid[g])
        if b in body_to_part:
            lab[g] = PART0 + body_to_part[b]
        elif env._robot_geom[g]:
            lab[g] = ROBOT
        else:
            # walk up to see if under fixture body
            bb = b
            while bb > 0 and bb != fixture_body:
                bb = int(m.body_parentid[bb])
            if bb == fixture_body and fixture_body > 0:
                lab[g] = FIXTURE
    return lab, names


_SEG = {}


def render_seg(env, camera: str, data=None, size=(640, 360)) -> np.ndarray:
    key = (id(env.model), size)
    r = _SEG.get(key)
    if r is None:
        r = mujoco.Renderer(env.model, size[1], size[0])
        r.enable_segmentation_rendering()
        _SEG[key] = r
    d = env.data if data is None else data
    r.update_scene(d, camera=camera)
    seg = r.render()
    lab, _ = geom_labels(env)
    ids = seg[..., 0]
    types = seg[..., 1]
    out = np.zeros(ids.shape, np.int32)
    geom = (types == int(mujoco.mjtObj.mjOBJ_GEOM)) & (ids >= 0)
    out[geom] = lab[ids[geom]]
    return out
