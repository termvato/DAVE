import sys, glob, json
from expert_lib import Ctl
import experts
from rc_engine.tasks.tabletop import TabletopEnv, load_task_file
from pathlib import Path
for f in sorted(glob.glob(sys.argv[1])):
    try:
        task = load_task_file(Path(f), default_visibility="public")
        env = TabletopEnv(task); env.render = False
    except Exception as e:
        print(f, "LOAD ERR", e); continue
    ok=0; n=int(sys.argv[2]); errs=[]; steps=[]
    for s in range(3000, 3000+n):
        env.reset(s); ctl=Ctl(env); r=experts.run_expert(ctl); ok+=r["success"]
        if r["success"]: steps.append(r["steps"])
        else: errs.append([p[1][:50] for p in r["phases"] if "retry" in p[1]][:2])
    print(Path(f).stem, f"{ok}/{n}", "steps", round(sum(steps)/max(1,len(steps))), errs[:3])
