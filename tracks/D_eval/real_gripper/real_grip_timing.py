"""Real gripper timing in the organisers' recordings: from a close (or open) command to the reading going steady.

  python -I real_grip_timing.py DATASET_DIR

Per close event (command drops below 0.05 from 0.05 or more): the reading at the command, frames until the reading
first moves (dead time), frames until it is steady (two frames in a row within 0.005 of the frame before), the
steady value, and the fastest per-frame change. The same for open events (command rises by 0.2 or more in one frame).
One frame = 50 ms.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(sys.argv[1])
df = pd.concat([pd.read_parquet(f) for f in sorted((root / "data").rglob("*.parquet"))])
print("frames", len(df), "episodes", df["episode_index"].nunique())


def events(kind):
    rows = []
    for ep, g in df.groupby("episode_index"):
        g = g.sort_values("frame_index")
        st = np.stack(g["observation.state"].values)[:, 6]
        ac = np.stack(g["action"].values)[:, 6]
        for k in range(1, len(ac) - 30):
            if kind == "close" and not (ac[k] < 0.05 <= ac[k - 1]):
                continue
            if kind == "open" and not (ac[k] - ac[k - 1] >= 0.2):
                continue
            r0 = st[k]
            seg = st[k:k + 31]
            moved = next((j for j in range(1, 31) if abs(seg[j] - r0) > 0.008), None)
            steady = next((j for j in range((moved or 1), 29) if abs(seg[j + 1] - seg[j]) < 0.005 and abs(seg[j + 2] - seg[j + 1]) < 0.005), None)
            d = np.diff(seg)
            rate = float(np.max(-d) if kind == "close" else np.max(d))
            rows.append(dict(ep=ep, k=k, cmd_before=float(ac[k - 1]), cmd=float(ac[k]), r0=float(r0), dead=moved, steady=steady,
                             end=float(seg[steady]) if steady is not None else float("nan"), rate=rate))
    return pd.DataFrame(rows)


for kind in ("close", "open"):
    ev = events(kind)
    print(f"\n== {kind} events: {len(ev)} in {ev.ep.nunique()} episodes")
    if ev.empty:
        continue
    q = lambda s: f"median {s.median():.3g}, 10th to 90th {s.quantile(.1):.3g} to {s.quantile(.9):.3g}, min {s.min():.3g}, max {s.max():.3g}"
    print("  command before -> at the event:", q(ev.cmd_before), "->", f"{ev.cmd.median():.3f}")
    print("  reading at the command:", q(ev.r0))
    print("  frames to first movement of the reading (dead time):", q(ev.dead.dropna()), f"| never moved in 30 frames: {int(ev.dead.isna().sum())}")
    print("  frames from the command to a steady reading:", q(ev.steady.dropna()), f"| not steady in 30 frames: {int(ev.steady.isna().sum())}")
    print("  steady reading:", q(ev.end.dropna()))
    print("  fastest change per frame:", q(ev.rate))
    held = ev[(ev.end > 0.05)] if kind == "close" else ev
    if kind == "close":
        print(f"  closes that end on a part (steady reading above 0.05): {len(held)}")
        print("    reading travelled:", q(held.r0 - held.end))
        print("    frames from the command to steady:", q(held.steady.dropna()))
        print("    histogram of frames to steady:", dict(sorted(held.steady.dropna().astype(int).value_counts().items())))
        emp = ev[(ev.end <= 0.05)]
        print(f"  closes that end shut on nothing (steady reading 0.05 or less): {len(emp)}; frames to steady:", q(emp.steady.dropna()) if len(emp) else "-")
