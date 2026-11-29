#!/usr/bin/env bash
# Generate labelled wrist images for the perception net: one Isaac launch per seed (64 envs = 64 camera jitters),
# each waits for a free, cool GPU. Seeds 101.. = training; 909 = held-out test (other camera poses and states).
# Usage: bash isaac_standin/cap/gen_percep.sh "101 102 103 909" [BATCHES]
cd /home/termvato/VatoLabs/reality-check-hack/pre_event
SEEDS=${1:-"101 102 103 909"}
NB=${2:-3}
for s in $SEEDS; do
  nb=$NB; [ "$s" = "909" ] && nb=1
  bash isaac_standin/cap/run_when_free.sh data/cap/logs/gen_s$s.log ~/IsaacLab/isaaclab.sh -p \
    isaac_standin/cap/cap_standin.py --headless --mode gen --num_envs 64 --num_batches $nb --seed $s --max_steps 400 \
    --cam_rot_jitter_deg 1.0 --out_dir data/cap/percep --eval_json isaac_standin/cap/results/gen_s$s.json
  grep -E "^\[cap\]" data/cap/logs/gen_s$s.log
done
