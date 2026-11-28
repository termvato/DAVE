"""One rep, verbose: part state at every phase change (true state). For finding why a skill fails.
  diag.py <task> <seed> [expert=skills] [part]"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "B_data"))
sys.path.insert(0, str(HERE))
os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np  # noqa: E402
from expert_lib import Ctl  # noqa: E402
from rc_engine.tasks.tabletop import TabletopEnv, load_task_file  # noqa: E402

task, seed = sys.argv[1], int(sys.argv[2])
expert = sys.argv[3] if len(sys.argv) > 3 else "skills"
if expert == "b":
    import experts as mod
else:
    mod = __import__(expert)
if task in ("bolt_to_tray", "bolt_and_nut_to_fixture"):
    env = TabletopEnv(task)
else:
    p = Path(task) if Path(task).exists() else HERE.parent / "B_data" / "tasks_gen" / f"{task}.json"
    env = TabletopEnv(load_task_file(p, default_visibility="public"))
env.render = False
env.reset(seed)
part = sys.argv[4] if len(sys.argv) > 4 else env.task.goals[0].part
ctl = Ctl(env)
state = {"n": 0, "f": 0.0}


def desc():
    pos, R = env.part_pose(part)
    pr = env._parts[part].part
    if pr.shape == "bolt":
        pts = env.bolt_points(part)
        tilt = math.degrees(math.acos(max(-1, min(1, R[2, 0]))))
        return (f"tip {np.round(pts['tip'], 3)} head {np.round(pts['head'], 3)} tilt(head-up) {tilt:5.1f}"
                f" touch {part in env._contact_parts()} grip {env.data.qpos[env.grip_qadr]:.3f}")
    tilt = math.degrees(math.acos(min(1, abs(R[2, 2]))))
    return f"pos {np.round(pos, 3)} tilt {tilt:5.1f} touch {part in env._contact_parts()}"


state["Rl"] = None


def part_contacts():
    m, d = env.model, env.data
    b = env.part_body[part]
    out = set()
    for c in d.contact[:d.ncon]:
        g1, g2 = int(c.geom1), int(c.geom2)
        if m.geom_bodyid[g1] == b:
            out.add(m.geom(g2).name or m.body(m.geom_bodyid[g2]).name)
        elif m.geom_bodyid[g2] == b:
            out.add(m.geom(g1).name or m.body(m.geom_bodyid[g1]).name)
    return out


def on_step(kind, _x):
    if kind != "post":
        return
    if os.environ.get("DIAG_SLIP") and part in env._contact_parts():
        pg, Rg = ctl.tcp()
        _p, R = env.part_pose(part)
        Rl = Rg.T @ R
        if state["Rl"] is None:
            state["Rl"] = Rl
        else:
            from expert_lib import rot_angle
            a = math.degrees(rot_angle(Rl, state["Rl"]))
            if a > 2.0:
                print(f"   step {env.step_count} tcp {np.round(pg,3)} in-hand turn {a:.1f} deg, contacts {sorted(part_contacts())}")
                state["Rl"] = Rl
    elif part not in env._contact_parts():
        state["Rl"] = None
    f = env.safety_peaks.get("tcp_force_n", 0.0)
    if f > state["f"] + 50:
        print(f"   step {env.step_count} force peak {f:.0f}")
        state["f"] = f
    if len(ctl.log.phases) != state["n"]:
        state["n"] = len(ctl.log.phases)
        st, name = ctl.log.phases[-1]
        print(f"[{st:4d}] {name:<40} {desc()}")


ctl.on_step = on_step
print("start", desc())
r = mod.run_expert(ctl)
print("end  ", desc())
print({k: r[k] for k in ("success", "score", "quality", "quality_limit", "steps", "error")})
for g in env.task.goals:
    print(g.part, g.seat, env.goal_measures(g))
