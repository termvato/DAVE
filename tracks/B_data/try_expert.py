import sys, time, json
from expert_lib import Ctl, TabletopEnv
from experts import run_expert
task = sys.argv[1]; seeds = [int(s) for s in sys.argv[2].split(",")] if "," in sys.argv[2] else range(*map(int, sys.argv[2].split("-")))
env = TabletopEnv(task); env.render = False
ok = 0
for s in seeds:
    env.reset(s); t=time.time()
    ctl = Ctl(env)
    r = run_expert(ctl)
    ok += r["success"]
    pose = [n for n in env.task.parts]
    print(s, "OK " if r["success"] else "BAD", r["steps"], round(r["score"],2), round(r["quality"],3), r["quality_limit"], r["error"], f"{time.time()-t:.1f}s", [p for p in r["phases"] if "retry" in p[1]][:2])
    if "-v" in sys.argv: print(r["phases"])
print("success", ok, "/", len(list(seeds)))
