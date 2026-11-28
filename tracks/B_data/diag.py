import sys, numpy as np
from expert_lib import Ctl, TabletopEnv
from experts import run_expert, Scene
task=sys.argv[1]; seeds=[int(s) for s in sys.argv[2].split(",")]
env=TabletopEnv(task); env.render=False
for s in seeds:
    env.reset(s); sc=Scene(env)
    starts={n: (np.round(sc.pose(n)[0],3), np.round(sc.pose(n)[1][:,0],2)) for n in env.part_body if not n.startswith("clutter")}
    ctl=Ctl(env)
    log=[]
    def hook(kind, x):
        if kind=="post" and env.step_count%10==0:
            n=env.task.goals[0].part; p,R=sc.pose(n); log.append((env.step_count, np.round(p,3), round(float(R[2,0]),2), ctl.env._contact_parts()))
    ctl.on_step=hook
    r=run_expert(ctl)
    print("seed",s,"start",starts, r["success"], r["error"], r["phases"])
    ev=env.evaluate()
    for g in ev.goals: print("  goal", g.goal.part, "pose_ok",g.pose_ok,"rel",g.released,"rest",g.at_rest,"wrong",g.wrong_seat if hasattr(g,"wrong_seat") else g)
    for n in starts: print("  end", n, np.round(sc.pose(n)[0],3), np.round(sc.pose(n)[1][:,0],2))
    for l in log[:14]: print("   ", l)
