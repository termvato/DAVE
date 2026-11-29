"""Step responses of the real gripper in the recordings: the command changes by 0.15 or more within 2 frames and then
stays (within 0.02) for 12 frames. Prints dead time, rate and time to steady for closing and for opening steps."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(sys.argv[1])
df = pd.concat([pd.read_parquet(f) for f in sorted((root / "data").rglob("*.parquet"))])
rows = []
for ep, g in df.groupby("episode_index"):
    g = g.sort_values("frame_index")
    st = np.stack(g["observation.state"].values)[:, 6]
    ac = np.stack(g["action"].values)[:, 6]
    k = 2
    while k < len(ac) - 26:
        jump = ac[k] - ac[k - 2]
        if abs(jump) >= 0.15 and np.max(np.abs(ac[k:k + 12] - ac[k])) < 0.02 and abs(ac[k - 2] - ac[k - 3 if k >= 3 else 0]) < 0.02:
            first = k - 1 if abs(ac[k - 1] - ac[k - 2]) > 0.02 else k   # frame at which the command first changed
            r0 = st[first]
            seg = st[first:first + 26]
            moved = next((j for j in range(1, 26) if abs(seg[j] - r0) > 0.008), None)
            steady = next((j for j in range((moved or 1), 24) if abs(seg[j + 1] - seg[j]) < 0.005 and abs(seg[j + 2] - seg[j + 1]) < 0.005), None)
            d = np.diff(seg)
            rows.append(dict(ep=ep, k=first, dir="close" if jump < 0 else "open", c0=float(ac[k - 2]), c1=float(ac[k]), r0=float(r0),
                             dead=moved, steady=steady, end=float(seg[steady]) if steady is not None else float("nan"),
                             rate=float(np.max(np.abs(d))), reading=[round(float(x), 2) for x in seg[:16]]))
            k += 12
        else:
            k += 1
ev = pd.DataFrame(rows)
q = lambda s: f"median {s.median():.3g}, min {s.min():.3g}, max {s.max():.3g}"
for d in ("close", "open"):
    e = ev[ev.dir == d]
    print(f"\n== {d} steps: {len(e)} in {e.ep.nunique()} episodes")
    if e.empty:
        continue
    print("  command:", q(e.c0), "->", q(e.c1))
    print("  frames to the first movement:", q(e.dead.dropna()), "| histogram", dict(sorted(e.dead.dropna().astype(int).value_counts().items())))
    print("  fastest change per frame:", q(e.rate))
    print("  frames from the command to a steady reading:", q(e.steady.dropna()), "| histogram", dict(sorted(e.steady.dropna().astype(int).value_counts().items())))
    print("  reading travelled:", q((e.r0 - e.end).abs()))
    for _, r in e.head(6).iterrows():
        print(f"    ep {r.ep} frame {r.k}: command {r.c0:.2f} -> {r.c1:.2f}; reading {r.reading}")
