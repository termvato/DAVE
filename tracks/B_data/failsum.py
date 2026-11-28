import sys, json, time
from multiprocessing import get_context
from collections import Counter
def work(args):
    task, seeds = args
    import os; os.environ.setdefault("MUJOCO_GL","egl")
    from expert_lib import Ctl, TabletopEnv
    import experts
    env=TabletopEnv(task); env.render=False; out=[]
    for s in seeds:
        env.reset(s); sc=experts.Scene(env)
        names=[g.part for g in env.task.goals]
        start={n:("onedge" if sc.part(n).shape=="nut" and experts.is_on_edge(sc,n) else ("up" if sc.part(n).shape=="bolt" and abs(sc.pose(n)[1][2,0])>0.7 else "lying")) for n in names}
        ctl=Ctl(env); r=experts.run_expert(ctl)
        ev=env.evaluate()
        out.append((s, r["success"], r["steps"], round(r["score"],1), round(r["quality"],2), r["quality_limit"], start, [p[1] for p in r["phases"] if "retry" in p[1]], {g.goal.part: g.pose_ok for g in ev.goals}, r["error"]))
    return out
if __name__=="__main__":
    task=sys.argv[1]; a,b=map(int,sys.argv[2].split("-")); seeds=list(range(a,b+1))
    chunks=[seeds[i::6] for i in range(6)]
    with get_context("spawn").Pool(6) as p: res=[x for c in p.map(work,[(task,c) for c in chunks]) for x in c]
    res.sort()
    for r in res:
        if not r[1] or "-v" in sys.argv: print(r)
    ok=[r for r in res if r[1]]
    print("success",len(ok),"/",len(res), "mean pts", round(sum(r[3] for r in res)/len(res),2), "mean steps ok", round(sum(r[2] for r in ok)/max(1,len(ok)),1), "Q ok", round(sum(r[4] for r in ok)/max(1,len(ok)),3))
    c=Counter(); 
    for r in res:
        for k,v in r[8].items(): c[(k,v)]+=1
    print(c)
