import sys, numpy as np, math
from expert_lib import Ctl, TabletopEnv
from experts import run_expert, Scene, gripper_meas
task=sys.argv[1]; s=int(sys.argv[2]); part=sys.argv[3]; a,b=map(int,sys.argv[4].split("-"))
env=TabletopEnv(task); env.render=False; env.reset(s); sc=Scene(env)
ctl=Ctl(env)
def hook(kind,x):
    if kind=="post" and a<=env.step_count<=b and env.step_count%int(sys.argv[5] if len(sys.argv)>5 else 3)==0:
        p,R=sc.pose(part); t,Rt=ctl.tcp(); 
        print(env.step_count, "part",np.round(p,3), "ax",np.round(R[:,0],2),"tcp",np.round(t,3),"appr",np.round(Rt[:,2],2),"g",round(gripper_meas(ctl),3), "touch", env._contact_parts(), "qerr", round(float(np.max(np.abs(env.data.qpos[:6]-env.target))),3))
ctl.on_step=hook
r=run_expert(ctl); print(r["phases"])
