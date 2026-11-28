"""Track beta clutter: more, varied, clustered and piled clutter than the judged engine draws (in-process only).

The judged engine draws 0-4 kit nuts / washers spread over free table. For data we draw, per episode (seeded):
  - count: 80 % "judged" 0-4 parts, 20 % "heavy" 5-12 parts
  - parts: any of the 51 SimReady sizes (kit + data/beta_parts), bolts included (about 1 in 5); 40 % of draws come
    from the kit's own clutter pool (M12-M20 nuts / washers) so the judged look stays common
  - look: one of the 4 dataset materials (nylon, steel, brass, aluminium) or the engine's grey PLA; mass stays the
    engine's PLA (the real kit is printed; brass M52 would be ~4 kg, over the 2F-140's payload)
  - jig: half the episodes recolour the fixture body (any hue), half keep the real print's cyan
  - placement: one or two loose clusters near the task parts (not over the whole table), never on a goal part's
    grasp zone (the expert has no clear-the-pile skill yet); with 4+ parts, often a pile: parts dropped on top of each
    other at one spot and settled by the physics before the episode starts (the goal views see the same pile)

The engine builds its clutter bodies when the env is constructed, so every episode gets a new env:
  env, info = make_env(task, seed)    # then env.reset(seed, options=...) as usual
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import expert_lib  # noqa: F401  (puts the engine on sys.path)
from rc_engine.tasks import tabletop as T

HERE = Path(__file__).resolve().parent
PARTS_MANIFEST = HERE.parents[1] / "data" / "beta_parts" / "manifest.json"
KIT_CLUTTER = ("nut_m12", "nut_m16", "nut_m20", "washer_m12", "washer_m16", "washer_m20")
MAX_CLUTTER = 12
P_HEAVY = 0.20
P_KIT_DRAW = 0.40
P_BOLT = 0.20
P_PLA_LOOK = 0.30
P_PILE = 0.40  # of episodes with 4+ clutter parts
P_JIG_COLOUR = 0.50  # episodes whose fixture (jig) gets a random colour instead of the real print's cyan


@dataclass
class ClutterPlan:
    heavy: bool
    parts: list[str]
    looks: list[str]  # material name or "pla"
    pile: list[int] = field(default_factory=list)  # indices into parts that form a pile
    jig_rgb: list[float] | None = None  # fixture body colour; None = the engine's cyan (with its own shading)


_EXTRA: dict | None = None


def extra_kit() -> dict:
    global _EXTRA
    if _EXTRA is None:
        _EXTRA = T._load_kit(PARTS_MANIFEST.resolve())  # noqa: SLF001
    return _EXTRA


def kit() -> dict:
    return {**T.KIT, **extra_kit()}


def plan(seed: int) -> ClutterPlan:
    rng = np.random.default_rng([seed, 0xC1])
    k = kit()
    bolts = sorted(p for p in k if k[p].shape == "bolt")
    others = sorted(p for p in k if k[p].shape != "bolt")
    heavy = bool(rng.random() < P_HEAVY)
    n = int(rng.integers(5, MAX_CLUTTER + 1)) if heavy else int(rng.integers(0, 5))
    parts = []
    for _ in range(n):
        if rng.random() < P_KIT_DRAW:
            parts.append(str(rng.choice(KIT_CLUTTER)))
        elif rng.random() < P_BOLT:
            parts.append(str(rng.choice(bolts)))
        else:
            parts.append(str(rng.choice(others)))
    mats = list(_materials())
    looks = ["pla" if rng.random() < P_PLA_LOOK else str(rng.choice(mats)) for _ in parts]
    pile: list[int] = []
    if n >= 4 and rng.random() < P_PILE:
        size = int(rng.integers(3, min(n, 5) + 1))
        pile = sorted(int(i) for i in rng.choice(n, size=size, replace=False))
    jig = None
    if rng.random() < P_JIG_COLOUR:  # any hue, not too grey, not too dark or washed out
        import colorsys
        jig = [round(c, 3) for c in colorsys.hsv_to_rgb(float(rng.random()), float(rng.uniform(0.35, 0.9)),
                                                        float(rng.uniform(0.45, 0.95)))]
    return ClutterPlan(heavy, parts, looks, pile, jig)


def _materials() -> dict:
    import json
    return json.loads(PARTS_MANIFEST.read_text())["materials"]


class BetaEnv(T.TabletopEnv):
    """TabletopEnv with a ClutterPlan: its own clutter pool, clustered / piled placement and material looks."""

    beta_plan: ClutterPlan = ClutterPlan(False, [], [])

    def __init__(self, task, plan_: ClutterPlan, **kw):
        type(self).beta_plan = plan_  # _eval_clutter is a staticmethod called from __init__
        self.beta_plan = plan_
        super().__init__(task, **kw)

    @staticmethod
    def _eval_clutter(task) -> tuple:
        k = kit()
        p = BetaEnv.beta_plan
        out = []
        for i, pid in enumerate(p.parts):
            kk = len(task.clutter) + i
            parked = (T._SHELF[0][0] + 0.05 + 0.12 * (kk % 6), T._SHELF[1][0] + 0.12 + 0.25 * (kk // 6))  # noqa: SLF001
            out.append(T.TaskPart(f"clutter{kk}", k[pid], T.Spawn(parked, (0.0, 0.0), 0.0, 0.0)))
        return tuple(out)

    # ---------------------------------------------------------------- placement
    def _draw_clutter(self, ep, profile, layout, shapes) -> None:
        pool = self.clutter_pool[len(self.task.clutter):]  # ours only; the task's own pool stays parked
        if not pool:
            return
        rng = np.random.default_rng([ep.seed, 0xC2])
        anchors = list(shapes.values())
        loose: list = []  # clutter shapes outside the pile
        zones = []
        keep_clear = [n for g in self.task.goals for n in (g.part, g.on) if n]
        if self.task.task_id.startswith("p_"):  # paired tasks (gen_pairs.py): same clutter for either target
            keep_clear = [p.name for p in self.task.parts]
        for name in dict.fromkeys(keep_clear):
            start, part = layout[name], self._parts[name].part
            zones.append(T.grasp_zone(part, start.xy, start.yaw) if start.pose == "lying"
                         else T.clear_around(start.shape(part)))
        (x0, x1), (y0, y1) = T.CLUTTER_REGION
        sigma = 0.05 if self.beta_plan.heavy else 0.035
        n_clusters = 2 if (len(pool) > 6 and rng.random() < 0.5) else 1
        centres = [self._cluster_centre(rng, anchors, ep) for _ in range(n_clusters)]
        pile = set(self.beta_plan.pile)
        pile_centre = centres[0]
        pile_shapes: list = []
        for i, tp in enumerate(pool):
            in_pile = i in pile
            for attempt in range(150):
                yaw = float(rng.uniform(-math.pi, math.pi))
                c = pile_centre if in_pile else centres[i % n_clusters]
                spread = 0.012 if in_pile else sigma * (1.0 + attempt / 50)
                xy = np.clip(c + rng.normal(0.0, spread, 2), [x0, y0], [x1, y1])
                s = T.shape_of(tp.part, xy, yaw)
                if not self._free(s, ep.fixture):
                    continue
                if any(T.gap(s, z) < 0.0 for z in zones):
                    continue
                if any(T.gap(s, o) < 0.005 for o in anchors):  # off the task parts
                    continue
                if any(T.gap(s, o) < 0.002 for o in (loose if in_pile else loose + pile_shapes)):
                    continue
                (pile_shapes if in_pile else loose).append(s)
                ep.clutter_pose[tp.name] = (xy, yaw)
                break

    def _cluster_centre(self, rng, anchors, ep) -> np.ndarray:
        (x0, x1), (y0, y1) = T.CLUTTER_REGION
        for _ in range(200):
            a = anchors[int(rng.integers(0, len(anchors)))] if anchors else None
            base = 0.5 * (a.caps[0][0] + a.caps[0][1]) if a is not None else np.array([0.5 * (x0 + x1), 0.5 * (y0 + y1)])
            ang, r = float(rng.uniform(-math.pi, math.pi)), float(rng.uniform(0.07, 0.16))
            c = base + r * np.array([math.cos(ang), math.sin(ang)])
            if x0 + 0.03 < c[0] < x1 - 0.03 and y0 + 0.03 < c[1] < y1 - 0.03:
                return c
        return np.array([0.5 * (x0 + x1), 0.5 * (y0 + y1)])

    # ---------------------------------------------------------------- piles: stack, then let physics settle
    def _initial_state(self, data, ep, layout) -> None:
        super()._initial_state(data, ep, layout)
        pool = self.clutter_pool[len(self.task.clutter):]
        members = [pool[i].name for i in self.beta_plan.pile if pool[i].name in ep.clutter_pose]
        if len(members) < 2:
            return
        import mujoco
        rng = np.random.default_rng([ep.seed, 0xC3])
        z = 0.0
        for name in members:
            part = self._parts[name].part
            xy, yaw = ep.clutter_pose[name]
            h = 2 * part.lying_radius
            tilt = float(rng.uniform(-0.25, 0.25))
            q = T._quat_mul(T._yaw_quat(yaw), np.array([math.cos(tilt / 2), math.sin(tilt / 2), 0.0, 0.0]))  # noqa: SLF001
            self._set_part(data, name, np.array([xy[0], xy[1], z + 0.5 * h + 0.004]), q)
            z += h + 0.002
        mujoco.mj_forward(self.model, data)
        for k in range(3000):  # settle until the pile is still (up to 6 s of sim time)
            mujoco.mj_step(self.model, data)
            if k >= 200 and k % 50 == 0 and float(np.abs(data.qvel).max()) < 0.01:
                break

    # ---------------------------------------------------------------- looks (visual only)
    def _apply_episode(self, ep) -> None:
        super()._apply_episode(ep)
        if self.beta_plan.jig_rgb is not None:
            self.model.mat_rgba[self.model.material("mat_fixture_body").id, :3] = self.beta_plan.jig_rgb
        mats = _materials()
        pool = self.clutter_pool[len(self.task.clutter):]
        for tp, look in zip(pool, self.beta_plan.looks):
            if look == "pla":
                continue
            mid = self.model.material(f"mat_{tp.name}").id
            self.model.mat_rgba[mid] = mats[look]["rgba"]
            self.model.mat_specular[mid] = mats[look]["specular"]
            self.model.mat_shininess[mid] = mats[look]["shininess"]


def make_env(task, seed: int, **kw) -> tuple[BetaEnv, ClutterPlan]:
    """A fresh env for this episode's clutter plan. `task`: a task id or a TableTask."""
    p = plan(seed)
    return BetaEnv(task, p, **kw), p
