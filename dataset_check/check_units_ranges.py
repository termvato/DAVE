import sys, glob, json
import numpy as np, pandas as pd
R = sys.argv[1]
np.set_printoptions(precision=3, suppress=True, linewidth=200)
df = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(R + "/data/chunk-000/*.parquet"))]).sort_values("index").reset_index(drop=True)
tasks = pd.read_parquet(R + "/meta/tasks.parquet"); print("tasks:\n", tasks.reset_index().to_string())
S = np.stack(df["observation.state"].values).astype(float); A = np.stack(df["action"].values).astype(float); V = np.stack(df["observation.velocity"].values).astype(float)
ep = df["episode_index"].values; ti = df["task_index"].values
print("frames", len(df), "episodes", len(np.unique(ep)), "NaN/inf:", (~np.isfinite(S)).sum(), (~np.isfinite(A)).sum(), (~np.isfinite(V)).sum())
HOME = np.array([-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307])
LIM = np.array([2*np.pi, 2*np.pi, np.deg2rad(160), 2*np.pi, 2*np.pi, 2*np.pi])
J = ["pan", "lift", "elbow", "w1", "w2", "w3", "grip"]
print("\n== extents (rad; gripper 0..1) ==")
print("      ", J); print("state min", S.min(0)); print("state max", S.max(0)); print("act   min", A.min(0)); print("act   max", A.max(0))
print("sim limit ±", LIM, "| frames outside:", (np.abs(S[:, :6]) > LIM).sum(0), "action outside:", (np.abs(A[:, :6]) > LIM).sum(0))
print("looks like degrees? max|state|", np.abs(S[:, :6]).max().round(2))
# per-episode
rows = []
dts = []
for e in np.unique(ep):
    m = ep == e; s, a, v = S[m], A[m], V[m]; t = df["timestamp"].values[m]
    dts.append(np.diff(t))
    rows.append(dict(ep=e, task=ti[m][0], n=m.sum(), start_dev=np.abs(s[0, :6] - HOME).max(), start_dev_j=int(np.abs(s[0, :6] - HOME).argmax()),
                     g0=s[0, 6], gmin=s[:, 6].min(), gmax=s[:, 6].max(), agmin=a[:, 6].min(), agmax=a[:, 6].max(),
                     end_dev=np.abs(s[-1, :6] - HOME).max()))
E = pd.DataFrame(rows)
dts = np.concatenate(dts)
print("\n== timing == dt median %.4f min %.4f max %.4f ; frames/episode min %d median %d max %d (sim cap 1200)" % (np.median(dts), dts.min(), dts.max(), E.n.min(), E.n.median(), E.n.max()))
print("episodes > 1200 frames:", (E.n > 1200).sum(), "| by task:", E.groupby("task").n.agg(["count", "median", "max"]).to_dict("index"))
print("\n== start pose vs sim HOME_Q ==")
first = np.stack([S[ep == e][0] for e in np.unique(ep)])
print("HOME_Q       ", HOME); print("mean start   ", first[:, :6].mean(0)); print("max |dev|/jnt", np.abs(first[:, :6] - HOME).max(0))
print("episodes with start dev > 0.02 rad:", (E.start_dev > 0.02).sum(), "> 0.1:", (E.start_dev > 0.1).sum())
print(E.sort_values("start_dev", ascending=False).head(6)[["ep", "task", "n", "start_dev", "start_dev_j", "g0"]].to_string())
print("\n== action semantics ==")
same = np.r_[ep[1:] == ep[:-1], False]
d_as = (A - S)[:, :6]                       # action - current state
d_an = (A[:-1] - S[1:])[same[:-1]][:, :6]   # action[t] - state[t+1]
d_ss = (S[1:] - S[:-1])[same[:-1]][:, :6]   # state step
d_aa = (A[1:] - A[:-1])[same[:-1]][:, :6]   # command step
for name, d in [("action - state[t]", d_as), ("action[t] - state[t+1]", d_an), ("state[t+1]-state[t]", d_ss), ("action[t+1]-action[t]", d_aa)]:
    print(f"{name:24s} max|.| {np.abs(d).max(0)}  p99 {np.percentile(np.abs(d),99,axis=0)}  frac>0.05 {(np.abs(d)>0.05).mean(0)}")
print("frames where ANY joint needs >0.05 rad/step: command step %.4f, action-state %.4f" % ((np.abs(d_aa) > 0.05).any(1).mean(), (np.abs(d_as) > 0.05).any(1).mean()))
print("lag: mean|action-state[t]| %.4f vs mean|action[t]-state[t+1]| %.4f" % (np.abs(d_as).mean(), np.abs(d_an).mean()))
print("\n== velocity units == finite-diff(state)*20 vs observation.velocity")
fd = d_ss * 20; vv = V[:-1][same[:-1]]
for j in range(6):
    c = np.corrcoef(fd[:, j], vv[:, j])[0, 1]; k = (fd[:, j] @ vv[:, j]) / max(vv[:, j] @ vv[:, j], 1e-12)
    print(f"  {J[j]:5s} corr {c:.3f} slope {k:.3f} max|vel| {np.abs(V[:, j]).max():.3f} rad/s")
print("\n== gripper ==")
g, ag = S[:, 6], A[:, 6]
print("state  hist", np.histogram(g, bins=np.linspace(0, 1, 11))[0], "min %.3f max %.3f" % (g.min(), g.max()))
print("action hist", np.histogram(ag, bins=np.linspace(0, 1, 11))[0], "min %.3f max %.3f" % (ag.min(), ag.max()))
print("action distinct values:", len(np.unique(ag.round(3))), np.unique(ag.round(2))[:25])
print("episode start gripper: min %.3f median %.3f max %.3f | per-episode max opening: min %.3f median %.3f max %.3f" % (E.g0.min(), E.g0.median(), E.g0.max(), E.gmax.min(), E.gmax.median(), E.gmax.max()))
print("per-episode min state %.3f..%.3f, min command %.3f..%.3f" % (E.gmin.min(), E.gmin.max(), E.agmin.min(), E.agmin.max()))
print("episodes where gripper never closes below 0.6:", (E.gmin > 0.6).sum(), "| command<state-0.1 while closed (squeeze) frames:", ((ag < g - 0.1)).mean().round(3))
print("\n== stats.json vs recomputed ==")
st = json.load(open(R + "/meta/stats.json"))
for k, X in [("observation.state", S), ("action", A)]:
    print(k, "min diff", np.abs(np.array(st[k]["min"]) - X.min(0)).max().round(5), "max diff", np.abs(np.array(st[k]["max"]) - X.max(0)).max().round(5),
          "mean diff", np.abs(np.array(st[k]["mean"]) - X.mean(0)).max().round(5), "| has q01/q99:", "q01" in st[k], "| std min", np.array(st[k]["std"]).min().round(4))
print("idle frames (no joint cmd change >1e-4 and gripper same): %.3f" % ((np.abs(d_aa) < 1e-4).all(1) & (np.abs((A[1:] - A[:-1])[same[:-1]][:, 6]) < 1e-3)).mean())
