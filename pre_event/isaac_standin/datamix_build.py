"""Data-mix rehearsal, stage 2: aggregate the converted shards into ONE LeRobot dataset and write the arm definitions.

All arms train on the same dataset (same normalisation stats) and differ only in `--dataset.episodes`.
  env -u PYTHONPATH .venv/bin/python isaac_standin/datamix_build.py [--out data/datamix]
Writes <out>/agg (dataset), <out>/agg/manifest_all.json (episode -> source), <out>/arms.json.
"""
import argparse
import glob
import json
import os
import random
import time
from pathlib import Path

from lerobot.datasets.aggregate import aggregate_datasets

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="data/datamix")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
out = Path(a.out)
shards = sorted(p for p in glob.glob(str(out / "shards" / "*")) if os.path.exists(os.path.join(p, "meta", "info.json")))
assert shards, "no shards"
t = time.time()
agg = out / "agg"
if not agg.exists():
    aggregate_datasets([f"local/{Path(s).name}" for s in shards], "local/datamix", roots=[Path(s) for s in shards],
                       aggr_root=agg)
agg_s = time.time() - t
man = []
for s in shards:
    for m in json.load(open(os.path.join(s, "manifest.json"))):
        man.append(dict(m, shard=Path(s).name))
for i, m in enumerate(man):
    m["episode_index"] = i
json.dump(man, open(agg / "manifest_all.json", "w"))
info = json.load(open(agg / "meta" / "info.json"))
assert info["total_episodes"] == len(man), (info["total_episodes"], len(man))

rng = random.Random(a.seed)
pool = lambda pred: [m["episode_index"] for m in man if pred(m)]
clean = pool(lambda m: m["style"] == "clean" and m["kind"] == "nominal")
tele = pool(lambda m: m["style"] == "teleop")
recov = pool(lambda m: m["kind"].startswith("recovery"))
rng.shuffle(clean)
rng.shuffle(tele)
rng.shuffle(recov)
print(f"pools: clean {len(clean)}, teleop {len(tele)}, recovery {len(recov)}")
assert len(clean) >= 800 and len(tele) >= 200 and len(recov) >= 30
arms = {
    "A1": dict(desc="200 clean scripted", episodes=clean[:200]),
    "A2": dict(desc="800 clean scripted (A1 + 600)", episodes=clean[:800]),
    "A3": dict(desc="200 emulated tele-op (slow, noisy, pauses; executed-action labels)", episodes=tele[:200]),
    "A4": dict(desc="170 clean (from A1) + 30 recovery starts (15%)", episodes=clean[:170] + recov[:30]),
    "A5": dict(desc="320 clean (A1 + 120) + 80 emulated tele-op (20%)", episodes=clean[:320] + tele[:80]),
}
fr = {m["episode_index"]: m["frames"] for m in man}
for k, v in arms.items():
    v["episodes"] = sorted(v["episodes"])
    v["n_episodes"] = len(v["episodes"])
    v["n_frames"] = sum(fr[e] for e in v["episodes"])
    print(k, v["desc"], v["n_episodes"], "episodes", v["n_frames"], "frames")
json.dump(dict(dataset=str(agg), total_episodes=len(man), aggregate_s=round(agg_s, 1), arms=arms),
          open(out / "arms.json", "w"), indent=1)
print(f"aggregate {agg_s:.1f}s; wrote {out / 'arms.json'}")
