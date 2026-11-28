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
  # wait for the previous Isaac process to release GPU memory (a launch right after another once failed with
  # vkAllocateMemory and hung)
  for _ in $(seq 1 24); do
    [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -lt 1500 ] && break
    sleep 5
  done
  sleep 5
  echo "$(date +%T) start ${spec%%=*} on $bank (GPU $(temp) C)"
  BANK=$bank bash isaac_standin/datamix_eval.sh "$OUT" "$spec" | grep -v total
  echo "$(date +%T) done ${spec%%=*} (GPU $(temp) C)"
done
