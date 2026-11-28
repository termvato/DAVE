import sys, glob
sys.path.insert(0, sys.argv[2])
import numpy as np, pandas as pd, mujoco
from rc_engine import embodiment as E
np.set_printoptions(precision=3, suppress=True, linewidth=220)
R = sys.argv[1]
m = E.robot_spec().compile(); d = mujoco.MjData(m)
site = m.site(E.GRIPPERFRAME).id; qadr = [m.jnt_qposadr[m.joint(j).id] for j in E.ARM_JOINTS]; base = m.body("base_link").id
def fk(q):
    d.qpos[qadr] = q; mujoco.mj_kinematics(m, d); Rb = d.xmat[base].reshape(3, 3)
    return Rb.T @ (d.site_xpos[site] - d.xpos[base]), Rb.T @ d.site_xmat[site].reshape(3, 3)[:, 2]
df = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(R + "/data/chunk-000/*.parquet"))]).sort_values("index")
names = {0: "tray", 1: "nut->pocket", 2: "bolt->hole"}
out = {1: [], 2: [], 0: []}
for e, g in df.groupby("episode_index"):
    S_ = np.stack(g["observation.state"].values).astype(float); A = np.stack(g["action"].values).astype(float); t = int(g["task_index"].iloc[0])
    closed = A[:, 6] < 0.4
    if not closed.any(): continue
    i0 = int(np.argmax(closed)); after = np.where(~closed[i0:])[0]
    if not len(after): continue
    i1 = i0 + int(after[0])
    p, z = fk(S_[i1, :6])
    out[t].append((e, p[0], p[1], p[2] + 0.187, z[2], *(p + 0.12 * z)[:2]))
for t in (2, 1, 0):
    a = np.array(out[t]); vert = a[:, 4] < -0.97
    print(f"\n{names[t]}: {len(a)} releases, {vert.sum()} with the gripper within ~14 deg of vertical")
    print("  palm x (vertical ones, sorted):", np.sort(a[vert, 1]))
    print("  palm y (vertical ones, sorted):", np.sort(a[vert, 2]))
    print("  palm height above table:", np.sort(a[vert, 3])[[0, len(a[vert]) // 2, -1]] if vert.any() else "")
print("\nnominal seats (base x; y): holes x 0.5115 / 0.5975 / 0.680 at y 0.002 ; pockets x 0.5115 / 0.589 / 0.6715 at y -0.068 ; tray centre (0.594, 0.083)")
print("if the fixture were 49 mm nearer the robot: holes 0.4625 / 0.5485 / 0.631 ; pockets 0.4625 / 0.540 / 0.6225 ; tray 0.545")
