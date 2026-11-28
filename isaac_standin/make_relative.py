"""Make a RELATIVE-action copy of a LeRobot dataset: arm action = target minus measured joints (per frame), gripper
action stays absolute [0, 1]. Videos are hard-linked (no extra disk); parquet data and stats.json are rewritten.

  env -u PYTHONPATH .venv/bin/python isaac_standin/make_relative.py data/datamix/agg data/datamix/agg_rel

Execute with standin_gen.py --action_mode delta: each chunk element k is added to the joints MEASURED at the step it
is executed (the same form as the scripted expert, which re-plans from the measured state every step), clipped to
+-0.05 rad. Absolute-target ACT on this data was 0/160 (16_datamix_prelim.md 1.2).
"""
import glob
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

src, dst = sys.argv[1], sys.argv[2]
assert not os.path.exists(dst), f"{dst} exists"
os.makedirs(dst)
subprocess.run(["cp", "-al", os.path.join(src, "videos"), os.path.join(dst, "videos")], check=True)
for d in ("meta", "data"):
    shutil.copytree(os.path.join(src, d), os.path.join(dst, d))
for f in glob.glob(os.path.join(src, "*.json")):
    shutil.copy(f, dst)
allA = []
for f in sorted(glob.glob(f"{dst}/data/*/*.parquet")):
    t = pq.read_table(f)
    A = np.array(t.column("action").to_pylist(), np.float32)
    S = np.array(t.column("observation.state").to_pylist(), np.float32)
    A[:, :6] -= S[:, :6]
    allA.append(A)
    t = t.set_column(t.schema.get_field_index("action"), "action",
                     pa.array(A.tolist(), type=t.schema.field("action").type))
    pq.write_table(t, f)
A = np.concatenate(allA)
st = json.load(open(f"{dst}/meta/stats.json"))
st["action"] = dict(min=A.min(0).tolist(), max=A.max(0).tolist(), mean=A.mean(0).tolist(), std=A.std(0).tolist(),
                    count=[len(A)], **{f"q{p:02d}": np.quantile(A, p / 100, axis=0).tolist() for p in (1, 10, 50, 90, 99)})
json.dump(st, open(f"{dst}/meta/stats.json", "w"), indent=4)
info = json.load(open(f"{dst}/meta/info.json"))
info["features"]["action"]["names"] = ["d_shoulder_pan", "d_shoulder_lift", "d_elbow", "d_wrist_1", "d_wrist_2",
                                       "d_wrist_3", "gripper"]
json.dump(info, open(f"{dst}/meta/info.json", "w"), indent=4)
print("frames", len(A), "action std", np.round(A.std(0), 4))
# note: per-episode stats in meta/episodes are left as they were (training reads meta/stats.json)
