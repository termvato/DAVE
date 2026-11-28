"""Measure held gripper readings in release-pocket-labelled M30 recordings.

Inputs are rows.json from real_sizes.py, participant_selection.json from the dataset's
curation directory, and the directory of the corresponding LeRobot data parquet files.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def held_readings(data_dir, sizes, selection):
    m30 = {r["ep"] for r in sizes if r["size"] == "nut_m30" and r["seat"] == "pocket"}
    seen = set()
    for path in sorted(data_dir.rglob("*.parquet")):
        table = pq.read_table(path, columns=["episode_index", "frame_index", "observation.state", "action"])
        ids = np.asarray(table["episode_index"])
        frames = np.asarray(table["frame_index"])
        grip = np.stack(table["observation.state"].to_pylist())[:, 6]
        cmd = np.stack(table["action"].to_pylist())[:, 6]
        for ep in sorted(m30.intersection(ids)):
            if ep in seen:
                raise ValueError(f"Episode {ep} spans files; merge the frame slices first")
            seen.add(ep)
            source = selection[ep]
            if source.get("task_outcome") != "task_success":
                continue
            idx = np.flatnonzero(ids == ep)
            idx = idx[np.argsort(frames[idx])]
            closed = np.flatnonzero(cmd[idx] < 0.4)
            if not len(closed):
                continue
            segments = np.split(closed, np.flatnonzero(np.diff(closed) > 1) + 1)
            for segment in segments:
                if len(segment) < 8:
                    continue
                middle = idx[segment[len(segment)//4:3*len(segment)//4]]
                yield dict(episode=int(ep), source=source["kind"], close=int(frames[idx[segment[0]]]),
                           last_closed=int(frames[idx[segment[-1]]]), open_grip=float(grip[idx[0]]),
                           hold_median=float(np.median(grip[middle])), hold_min=float(grip[middle].min()),
                           hold_max=float(grip[middle].max()))
    if seen != m30:
        raise ValueError(f"Missing episodes {m30 - seen}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data_dir", "sizes_json", "selection_json", "out_csv"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    rows = list(held_readings(args.data_dir, json.loads(args.sizes_json.read_text()),
                              json.loads(args.selection_json.read_text())))
    with args.out_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
