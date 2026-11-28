"""Read-only probe of the sub-12 instruction -> goals path. No simulator, no model: robot/cv2 are stubbed."""
import copy
import importlib
import sys
import types

import numpy as np

import os

# a checkout of the submit branch: git worktree add --detach /tmp/rc_submit origin/submit
SUB = os.environ.get("RC_SUBMIT", "/tmp/rc_submit")
pkg = types.ModuleType("rcpolicy")
pkg.__path__ = [SUB + "/rcpolicy"]
sys.modules["rcpolicy"] = pkg
robot = types.ModuleType("rcpolicy.robot")
robot.TABLE_Z, robot.IMG_H, robot.IMG_W = -0.187, 360, 640
robot.backproject_plane = robot.project = None
sys.modules["rcpolicy.robot"] = robot
sys.modules.setdefault("cv2", types.ModuleType("cv2"))
tp = importlib.import_module("rcpolicy.task_parse")
G = importlib.import_module("rcpolicy.geometry")
P = importlib.import_module("rcpolicy.perception")
FIX = G.NOMINAL

SIZE_CONF = {"bolt_m16x50": 900, "bolt_m24x70": 2200, "bolt_m30x100": 4200, "nut_m24": 1100, "nut_m30": 1800,
             "nut_m36": 2600, "washer_m33": 2400, "clutter": 300}


def scene(spec):
    """spec: list of (part_id, x, y[, pose]) -> {name: PartState} named like perception does (cls, cls#2)."""
    out = {}
    for item in spec:
        pid, x, y = item[:3]
        name, i = pid, 1
        while name in out:
            i += 1
            name = f"{pid}#{i}"
        extra = {"pose": item[3]} if len(item) > 3 else {}
        out[name] = G.PartState(name, pid, np.array([x, y, -0.18]), np.eye(3), conf=SIZE_CONF[pid], extra=extra)
    return out


class Fake:
    variant = 0
    robot = None

    def __init__(self):
        self.lines = []

    def seg(self, img):
        return None

    def log(self, s):
        self.lines.append(s)


def run(text, parts, filled=None):
    """Same calls, same order as Perceiver.initial lines 591, 715-721. filled=None: goal view fit failed."""
    table = copy.deepcopy(parts)
    mentions = tp.parse(text)
    goals = tp.resolve(mentions, table, FIX, alt=False)
    ordered = any(m.get("ordered") for m in mentions)
    goals = tp.apply_seat_words(text, goals, table)
    fake = Fake()
    P.get_image = lambda obs, cam, goal=False: None
    P.goal_view_seats = lambda img, lab, rob: (set(filled or ()), FIX)
    goals = P.Perceiver.merge_goal_view(fake, {"instruction": text}, goals, table)
    goals = P.dedupe_seats(goals, table, fake.log)
    retyped = {n: p.part_id for n, p in table.items() if p.part_id != parts[n].part_id}
    return dict(mentions=mentions, goals=goals, ordered=ordered, log=fake.lines, retyped=retyped)


def short(m):
    keys = ("kind", "mod", "dest", "count", "hole_mod", "seat_mod", "on_kind", "standing", "not_mod", "exclude")
    return {k: m[k] for k in keys if m.get(k) not in (None, False, 1) or k in ("kind", "mod", "dest")}
