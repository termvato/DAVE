#!/usr/bin/env bash
# Train one data-mix arm locally (RTX 4070 laptop, fp32), keeping only the learning-curve checkpoints.
# Usage (project root): bash isaac_standin/local_train_arm.sh ARM SEED STEPS KEEP DATA OUT
#   e.g. bash isaac_standin/local_train_arm.sh A1 1 40000 2000,5000,10000,20000,30000,40000 agg_rel data/datamix/runs/A1R_s1
set -u
cd "$(dirname "$0")/.."
ARM=$1; SEED=$2; STEPS=$3; KEEP=$4; DATA=$5; OUT=$6
EPS=$(env -u PYTHONPATH .venv/bin/python -c "import json;print(','.join(map(str,json.load(open('data/datamix/arms.json'))['arms']['$ARM']['episodes'])))")
prune() {  # keep only $KEEP (weights only) and the newest checkpoint
  while sleep 20; do
    ls -d "$OUT"/checkpoints/0* 2>/dev/null | sort | head -n -1 | while read -r ck; do
      n=$((10#$(basename "$ck")))
      if [[ ",$KEEP,$STEPS," == *",$n,"* ]]; then rm -rf "$ck/training_state"; else rm -rf "$ck"; fi
    done
  done
}
prune & PP=$!
T0=$(date +%s)
env -u PYTHONPATH .venv/bin/lerobot-train --policy.type=act --dataset.repo_id=local/datamix --dataset.root=data/datamix/$DATA \
  "--dataset.episodes=[$EPS]" --policy.chunk_size=50 --policy.n_action_steps=10 --batch_size=16 --steps=$STEPS \
  --num_workers=8 --policy.push_to_hub=false --wandb.enable=false --output_dir=$OUT --job_name=$(basename $OUT) \
  --save_freq=1000 --log_freq=500 --seed=$SEED > "$OUT.log" 2>&1
rc=$?
T1=$(date +%s)
sleep 25; kill $PP
for ck in "$OUT"/checkpoints/0*; do n=$((10#$(basename "$ck"))); [[ ",$KEEP,$STEPS," == *",$n,"* ]] || rm -rf "$ck"; rm -rf "$ck/training_state"; done
echo "{\"arm\": \"${ARM}R\", \"seed\": $SEED, \"steps\": $STEPS, \"gpu\": \"RTX4070-laptop\", \"train_wall_s\": $((T1 - T0)), \"rc\": $rc, \"data\": \"$DATA\"}" > "$OUT.summary.json"
cat "$OUT.summary.json"
