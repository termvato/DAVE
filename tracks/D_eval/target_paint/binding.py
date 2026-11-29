import numpy as np

from . import sidecam
from .geometry import KIT
from .paint_residual import residual
from .perception import get_image
from .robot import TABLE_Z, project


def read_support(obs):
    if not isinstance(obs.get("goal"), dict):
        return {}
    result = {}
    saw_departure = False
    for cam in ("left", "right"):
        if cam not in obs["goal"]:
            continue
        a, b = get_image(obs, cam), get_image(obs, cam, goal=True)
        if a.shape != b.shape:
            continue
        source, support = residual({cam: (a, b)}, True)
        saw_departure |= source is not None
        if support is not None:
            _, _, _, mask = support
            y, x = np.where(mask)
            result[cam] = np.array([np.median(x), np.median(y)])
    return result if saw_departure else {}


def bind(agent, world, bolts):
    home = agent._paint_home
    if home is None:
        return None
    if agent._paint_pixels is None:
        agent._paint_pixels = read_support(home)
    cameras = sidecam.nominal_cams()
    votes = []
    for cam, uv in agent._paint_pixels.items():
        calibrated = getattr(getattr(agent.perceiver, "side", None), "cal", {}).get(cam)
        cp, rot = calibrated[:2] if calibrated is not None else cameras[cam]
        scores = []
        for name in bolts:
            part = world.parts[name]
            xy = part.pos[:2]
            kit = KIT[part.part_id]
            heights = TABLE_Z + np.linspace(0, kit["L"] + kit["hh"], 12)
            axis = np.column_stack([np.full(12, xy[0]), np.full(12, xy[1]), heights])
            projection = project(sidecam.K(cam), cp, rot, axis)
            scores.append((float(np.min(np.linalg.norm(projection - uv, axis=1))), name))
        scores.sort()
        if scores[0][0] < 35 and scores[1][0] - scores[0][0] > 18:
            votes.append(scores[0][1])
    if votes and len(set(votes)) == 1:
        return votes[0]
    return None
