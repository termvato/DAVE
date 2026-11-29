import sys, glob, json, os
sys.path.insert(0, sys.argv[2])
import numpy as np, pandas as pd, mujoco
from rc_engine import embodiment as E, cell
np.set_printoptions(precision=3, suppress=True, linewidth=200)
R = sys.argv[1]
spec = E.robot_spec(); m = spec.compile(); d = mujoco.MjData(m)
site = m.site(E.GRIPPERFRAME).id
qadr = [m.jnt_qposadr[m.joint(j).id] for j in E.ARM_JOINTS]
base = m.body("base_link").id
def fk(q):
    d.qpos[qadr] = q; mujoco.mj_kinematics(m, d)
    Rb = d.xmat[base].reshape(3, 3); pb = d.xpos[base]
    p = Rb.T @ (d.site_xpos[site] - pb); Rm = Rb.T @ d.site_xmat[site].reshape(3, 3)
    return p, Rm
p0, R0 = fk(np.array(E.HOME_Q)); print("sim HOME palm in base:", p0, "approach(z) axis:", R0[:, 2], "| table top z in base:", cell.CELL["table_z_in_base"])
df = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(R + "/data/chunk-000/*.parquet"))]).sort_values("index").reset_index(drop=True)
S = np.stack(df["observation.state"].values).astype(float); A = np.stack(df["action"].values).astype(float)
ep = df["episode_index"].values; ti = df["task_index"].values
P = np.zeros((len(S), 3)); Z = np.zeros((len(S), 3))
for i, s in enumerate(S):
    P[i], Rm = fk(s[:6]); Z[i] = Rm[:, 2]
TABLE = cell.CELL["table_z_in_base"]
print("\npalm position extents in base frame (m): min", P.min(0), "max", P.max(0))
print("palm height above table: min %.3f  p1 %.3f  median %.3f max %.3f" % ((P[:, 2] - TABLE).min(), np.percentile(P[:, 2] - TABLE, 1), np.median(P[:, 2] - TABLE), (P[:, 2] - TABLE).max()))
print("approach axis z-component (−1 = straight down): mean %.3f  p5 %.3f p95 %.3f" % (Z[:, 2].mean(), np.percentile(Z[:, 2], 5), np.percentile(Z[:, 2], 95)))
rows = []
for e in np.unique(ep):
    mk = ep == e; s, a, p = S[mk], A[mk], P[mk]
    closed = a[:, 6] < 0.4
    if not closed.any(): rows.append(dict(ep=e, task=ti[mk][0], pick=None)); continue
    i0 = int(np.argmax(closed)); after = np.where(~closed[i0:])[0]; i1 = i0 + int(after[0]) if len(after) else len(a) - 1
    rows.append(dict(ep=e, task=ti[mk][0], px=p[i0, 0], py=p[i0, 1], pz=p[i0, 2] - TABLE, rx=p[i1, 0], ry=p[i1, 1], rz=p[i1, 2] - TABLE, minz=(p[:, 2] - TABLE).min(), released=bool(len(after))))
T = pd.DataFrame(rows)
names = {0: "to_tray", 1: "nut_to_fixture", 2: "bolt_to_fixture"}
for t, g in T.groupby("task"):
    g = g.dropna(subset=["px"])
    print(f"\n{names[t]} ({len(g)} eps): PICK palm xy mean ({g.px.mean():.3f},{g.py.mean():.3f}) range x[{g.px.min():.3f},{g.px.max():.3f}] y[{g.py.min():.3f},{g.py.max():.3f}] height {g.pz.mean():.3f}")
    print(f"   RELEASE palm xy mean ({g.rx.mean():.3f},{g.ry.mean():.3f}) range x[{g.rx.min():.3f},{g.rx.max():.3f}] y[{g.ry.min():.3f},{g.ry.max():.3f}] height {g.rz.mean():.3f} sd xy ({g.rx.std():.3f},{g.ry.std():.3f}) released {g.released.sum()}/{len(g)}")
# sim seats at nominal fixture pose
from rc_engine.tasks import tabletop as tt
try:
    for task in tt._public_tasks():
        print("\nSIM task", task.task_id)
        for name, seat in task.seats.items():
            c = getattr(seat, "centre", None) or getattr(seat, "xy", None) or seat
            print("   seat", name, c if not hasattr(c, "__dict__") else {k: v for k, v in vars(c).items() if k in ("centre", "xy", "pos", "kind", "z", "floor_z")})
        for v in ([task] if not getattr(task, "variants", None) else task.variants):
            for tp in getattr(v, "parts", ()):
                print("   part", tp.id, "spawn", getattr(tp.spawn, "xy", None), "jitter", getattr(tp.spawn, "jitter", None))
except Exception as ex:
    print("sim seat query failed:", type(ex).__name__, ex)
print("\nfixture nominal (base):", cell.FIXTURE_NOMINAL, "| world z offset BASE_Z", cell.BASE_Z)
