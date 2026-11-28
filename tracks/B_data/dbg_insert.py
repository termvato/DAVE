import sys, math, numpy as np
from expert_lib import Ctl, TabletopEnv
import experts
from experts import *
seed=int(sys.argv[1])
env=TabletopEnv("bolt_and_nut_to_fixture"); env.render=False; env.reset(seed); sc=Scene(env); ctl=Ctl(env)
orig=experts.insert_bolt
def dbg(ctl, sc, name, seat_id):
    seat=sc.seat(seat_id); part=sc.part(name)
    p_l,R_l=in_hand(ctl,sc,name)
    print("in-hand p",np.round(p_l,3),"bolt axis in gripper",np.round(R_l[:,0],2), "holding", holding(ctl,name))
    for k in range(0,24,2):
        R_part=Rz(k*math.pi/12)@experts._HEAD_UP; Rg=R_part@R_l.T
        tip_t=np.array([seat.xy[0],seat.xy[1],seat.top_z-experts.BOLT_TIP_DEPTH])
        p_part=tip_t-R_part@np.array([part.tip_x,0,0]); pg=p_part-Rg@p_l
        q,err=ctl.kin.ik(pg,Rg,ctl.q,iters=120)
        c=ctl.kin.contacts(q) if err<0.003 else None
        print(k, "appr",np.round(Rg[:,2],2),"pg",np.round(pg,3),"err",round(err,4),"contacts",c[:3] if c else c)
    return orig(ctl,sc,name,seat_id)
experts.insert_bolt=dbg
r=run_expert(ctl); print(r["phases"])
