import sys, glob, json
sys.path.insert(0, sys.argv[2])
import numpy as np, pandas as pd, mujoco
from rc_engine import embodiment as E, cell
from rc_engine.tasks import tabletop as tt
R = sys.argv[1]
spec = E.robot_spec(); m = spec.compile(); d = mujoco.MjData(m)
site = m.site(E.GRIPPERFRAME).id; qadr = [m.jnt_qposadr[m.joint(j).id] for j in E.ARM_JOINTS]; base = m.body("base_link").id
def fk(q):
    d.qpos[qadr] = q; mujoco.mj_kinematics(m, d); Rb = d.xmat[base].reshape(3, 3)
    return Rb.T @ (d.site_xpos[site] - d.xpos[base])
boxes = []
for name in ("bolt_to_tray", "bolt_and_nut_to_fixture"):
    raw = json.load(open(f"{sys.argv[2]}/rc_engine/assets/tasks/{name}.json"))
    for v in raw.get("variants", [raw]):
        for p in v["parts"]:
            sp = p["spawn"]; boxes.append((name, p["id"], sp["xy"], sp.get("jitter"))); print("SIM spawn", name, p["id"], p["part"], "xy", sp["xy"], "jitter ±", sp.get("jitter"))
df = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(R + "/data/chunk-000/*.parquet"))]).sort_values("index").reset_index(drop=True)
S = np.stack(df["observation.state"].values).astype(float); A = np.stack(df["action"].values).astype(float); ep = df["episode_index"].values; ti = df["task_index"].values
HOME = np.array(E.HOME_Q); picks = []
for e in np.unique(ep):
    mk = ep == e; a = A[mk]; s = S[mk]; c = a[:, 6] < 0.4
    if c.any():
        p = fk(s[int(np.argmax(c)), :6]); picks.append((e, ti[mk][0], p[0], p[1], np.abs(s[0, :6] - HOME).max(), s[0, 6], s[:, 6].max()))
P = pd.DataFrame(picks, columns=["ep", "task", "x", "y", "start_dev", "g0", "gmax"])
def inbox(x, y, c, j, pad=0.03): return (abs(x - c[0]) <= j[0] + pad) & (abs(y - c[1]) <= j[1] + pad)
for nm, pid, c, j in boxes:
    if j: print(f"real picks inside sim spawn box (+3 cm) of {nm}/{pid}: {int(inbox(P.x, P.y, c, j).sum())} of {len(P)}")
print("real pick y sign: y<-0.10:", int((P.y < -0.10).sum()), " -0.10..0.05:", int(((P.y >= -0.10) & (P.y < 0.05)).sum()), " y>=0.05:", int((P.y >= 0.05).sum()))
print("real pick x: <0.70:", int((P.x < 0.70).sum()), " 0.70-0.80:", int(((P.x >= 0.7) & (P.x < 0.8)).sum()), " >=0.80:", int((P.x >= 0.8).sum()))
print("episodes starting with gripper reading >0.9:", P[P.g0 > 0.9].ep.tolist(), "| off-home starts (>0.1 rad):", P[P.start_dev > 0.1].ep.tolist())
try:
    c = pd.read_csv(R + "/annotations/task_classifications.csv"); print("annotation columns:", list(c.columns)); print(c.head(3).to_string()[:600])
    for col in c.columns:
        if c[col].nunique() < 8: print(col, c[col].value_counts().to_dict())
except Exception as ex: print("annot:", ex)
man = json.load(open(R + "/manifest.json")); print("manifest keys:", list(man)[:15]); print({k: man[k] for k in man if not isinstance(man[k], (list, dict))})
