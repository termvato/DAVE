#!/usr/bin/env bash
# Run several evals one checkpoint per Isaac launch (each about 5 min), with a GPU temperature gate between launches:
# if the GPU is at or above HOT (85 C) wait until it is below COOL (75 C). Laptop-safe.
# Usage: bash isaac_standin/datamix_eval_queue.sh OUT_JSON "BANK NAME=CKPT" ["BANK NAME=CKPT" ...]
set -u
cd "$(dirname "$0")/.."
OUT=$1; shift
HOT=${HOT:-85}; COOL=${COOL:-75}
temp() { nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader | head -1; }
for job in "$@"; do
  read -r bank spec <<< "$job"
  t=$(temp)
  if [ "$t" -ge "$HOT" ]; then
    echo "$(date +%T) GPU $t C >= $HOT: pausing"
    while [ "$(temp)" -ge "$COOL" ]; do sleep 15; done
  fi
  echo "$(date +%T) start ${spec%%=*} on $bank (GPU $(temp) C)"
  BANK=$bank bash isaac_standin/datamix_eval.sh "$OUT" "$spec" | grep -v total
  echo "$(date +%T) done ${spec%%=*} (GPU $(temp) C)"
done
