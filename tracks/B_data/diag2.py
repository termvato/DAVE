import sys, numpy as np, math
from expert_lib import Ctl, TabletopEnv
import experts
from experts import run_expert, Scene
task=sys.argv[1]; seeds=[int(s) for s in sys.argv[2].split(",")]
env=TabletopEnv(task); env.render=False
for s in seeds:
    env.reset(s); sc=Scene(env)
    names=[n for n in env.part_body if not n.startswith("clutter")]
    starts={n: (np.round(sc.pose(n)[0],3), np.round(sc.pose(n)[1][:,0],2), np.round(sc.pose(n)[1][2,2],2)) for n in names}
    ctl=Ctl(env); r=run_expert(ctl)
    print("== seed",s,"ok",r["success"],r["steps"],r["error"]); print("   start",starts)
    print("   phases", r["phases"])
    ev=env.evaluate()
    for g in ev.goals:
        print("   goal", g.goal.part, g.goal.seat, "pose_ok",g.pose_ok,"rel",g.released,"rest",g.at_rest, "q",round(g.quality,2), g.quality_limit)
        ms=env.goal_measures(g.goal)
        if ms: print("     ", [(m.label, round(m.err*1000,2) if 'tilt' not in m.label and 'align' not in m.label else round(math.degrees(m.err),1), round(m.tol*1000,2) if 'tilt' not in m.label and 'align' not in m.label else round(math.degrees(m.tol),1)) for m in ms])
    print("   decoys", ev.violations)
    for n in names: print("   end", n, np.round(sc.pose(n)[0],3), np.round(sc.pose(n)[1][:,0],2))
    for g in env.task.goals: print("   seat", g.seat, np.round(env.seats[g.seat].xy,3))
