"""Real gripper reading while a part is held: per episode, runs of 10+ frames with the gripper commanded shut."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
root = Path(sys.argv[1])
df = pd.concat([pd.read_parquet(f) for f in sorted((root / "data").rglob("*.parquet"))])
tasks = pd.read_parquet(root / "meta" / "tasks.parquet")
print(tasks.to_string()[:600]); print(df.columns.tolist(), len(df), df["episode_index"].nunique())
rows = []
for (ep, ti), g in df.groupby(["episode_index", "task_index"]):
    st = np.stack(g["observation.state"].values)[:, 6]; ac = np.stack(g["action"].values)[:, 6]
    shut = ac < 0.05
    i = 0
    while i < len(shut):
        if shut[i]:
            j = i
            while j < len(shut) and shut[j]: j += 1
            if j - i >= 10:
                mid = st[i + (j - i) // 4: j - (j - i) // 4]
                rows.append((ti, ep, j - i, float(np.median(mid))))
            i = j
        else:
            i += 1
    free = np.abs(np.diff(ac)) < 1e-6
r = pd.DataFrame(rows, columns=["task", "ep", "n", "reading"])
for ti, g in r.groupby("task"):
    print("task", ti, "runs", len(g), "episodes", g.ep.nunique(), "median", round(g.reading.median(), 3), "p10-p90", round(g.reading.quantile(.1), 3), round(g.reading.quantile(.9), 3), "hist", np.histogram(g.reading, bins=[0, .05, .15, .19, .21, .25, .29, .32, .4, 1])[0].tolist())
st0 = df.groupby("episode_index").first()["observation.state"].apply(lambda s: s[6])
print("first reading per episode: median", round(st0.median(), 3), "min", round(st0.min(), 3), "max", round(st0.max(), 3))
