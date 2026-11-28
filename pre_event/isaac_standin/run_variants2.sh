#!/bin/bash
cd /home/termvato/VatoLabs/reality-check-hack/pre_event
OUT=isaac_standin/results
run() { name=$1; n=$2; shift; shift
  PYTHONUNBUFFERED=1 timeout 1500 ~/IsaacLab/isaaclab.sh -p isaac_standin/standin_gen.py --headless --num_envs $n \
    --num_batches 3 --stats_json $OUT/$name.json "$@" > $OUT/$name.log 2>&1
  echo "$name: $(grep SUMMARY $OUT/$name.log | cut -c1-500)"; }
run E3_thin_preshape0p6 32 --part_height 0.02 --wall_h 0.006 --preshape 0.6
run E4_thin_tipclear8mm 32 --part_height 0.02 --wall_h 0.006 --tip_clear 0.008
run D2_120hz_iters4 32 --part_iters 4 --robot_iters 4
run D3_60hz_iters16 32 --physics_hz 60
run I_state_64envs 64
