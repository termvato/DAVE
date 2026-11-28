import sys, math, numpy as np
from pathlib import Path
from expert_lib import Ctl
import experts
from rc_engine.tasks.tabletop import TabletopEnv, load_task_file
env = TabletopEnv(load_task_file(Path(sys.argv[1]), default_visibility="public")); env.render = False
for s in range(4000, 4000 + int(sys.argv[2])):
    env.reset(s); sc = experts.Scene(env)
    st = {g.part: ("up" if sc.part(g.part).shape == "bolt" and abs(sc.pose(g.part)[1][2, 0]) > 0.7 else
                   ("edge" if sc.part(g.part).shape == "nut" and experts.is_on_edge(sc, g.part) else "flat")) for g in env.task.goals}
    r = experts.run_expert(Ctl(env))
    if r["success"] and "-a" not in sys.argv: continue
    ms = {g.part: [(m.label.split()[-1], round(m.err * 1000 if "tilt" not in m.label and "align" not in m.label else math.degrees(m.err), 1)) for m in (env.goal_measures(g) or [])] for g in env.task.goals}
    print(s, r["success"], st, [p[1][:60] for p in r["phases"] if "retry" in p[1]][:3], ms, r["error"])
