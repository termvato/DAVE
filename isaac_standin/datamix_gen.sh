#!/usr/bin/env bash
# Data-mix rehearsal, stage 1: generate stand-in demos with Isaac and convert them to LeRobot shards, streaming
# (conversion of launch k overlaps generation of launch k+1; raw npz files are deleted once converted).
# Usage (from the project root): bash isaac_standin/datamix_gen.sh
# Then: env -u PYTHONPATH .venv/bin/python isaac_standin/datamix_build.py   (aggregate + arm episode lists)
set -u
cd "$(dirname "$0")/.."
OUT=${OUT:-data/datamix}
SHARDS=${SHARDS:-8}
NENV=${NENV:-32}
mkdir -p "$OUT/logs" "$OUT/shards"
T="$OUT/logs/timing.tsv"
stamp() { echo -e "$(date +%s.%N)\t$1\t$2" >> "$T"; }

convert() {  # raw_dir label tag
  local raw=$1 label=$2 tag=$3
  stamp conv_start "$tag"
  for i in $(seq 0 $((SHARDS - 1))); do
    env -u PYTHONPATH .venv/bin/python isaac_standin/npz_to_lerobot.py --raw "$raw" --root "$OUT/shards/${tag}_$i" \
      --repo_id "local/${tag}_$i" --label "$label" --minimal --shard "$i/$SHARDS" --delete_src \
      > "$OUT/logs/conv_${tag}_$i.log" 2>&1 &
  done
  wait
  rmdir "$raw" 2>/dev/null
  stamp conv_end "$tag"
}

gen() {  # tag style seed num_batches max_steps [extra flags]
  local tag=$1 style=$2 seed=$3 nb=$4 ms=$5
  shift 5
  stamp gen_start "$tag"
  PYTHONUNBUFFERED=1 ~/IsaacLab/isaaclab.sh -p isaac_standin/standin_gen.py --headless --cameras --num_envs "$NENV" \
    --num_batches "$nb" --seed "$seed" --style "$style" --max_steps "$ms" --save_dir "$OUT/raw_$tag" \
    --stats_json "$OUT/logs/gen_$tag.json" "$@" > "$OUT/logs/gen_$tag.log" 2>&1
  stamp gen_end "$tag"
}

# tag style seed batches max_steps label extra
SPECS=(
  "clean_s1 clean 1 4 400 action"
  "clean_s2 clean 2 4 400 action"
  "clean_s3 clean 3 4 400 action"
  "clean_s4 clean 4 4 400 action"
  "clean_s5 clean 5 4 400 action"
  "clean_s6 clean 6 4 400 action"
  "clean_s7 clean 7 4 400 action"
  "teleop_s101 teleop 101 4 500 action_exec"
  "teleop_s102 teleop 102 4 500 action_exec"
  "recov_s201 clean 201 2 500 action --recovery_frac 1.0"
)
prev=""
for spec in "${SPECS[@]}"; do
  read -r tag style seed nb ms label extra <<< "$spec"
  # shellcheck disable=SC2086
  gen "$tag" "$style" "$seed" "$nb" "$ms" $extra
  [ -n "$prev" ] && wait "$prev"
  convert "$OUT/raw_$tag" "$label" "$tag" &
  prev=$!
done
wait
stamp all_done gen_convert
