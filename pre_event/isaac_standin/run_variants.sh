#!/bin/bash
# Physics / gripper variants, no cameras, 32 envs x 3 batches = 96 episodes each.
cd /home/termvato/VatoLabs/reality-check-hack/pre_event
OUT=isaac_standin/results; mkdir -p $OUT
run() { name=$1; shift
  PYTHONUNBUFFERED=1 timeout 1500 ~/IsaacLab/isaaclab.sh -p isaac_standin/standin_gen.py --headless --num_envs 32 \
    --num_batches 3 --stats_json $OUT/$name.json "$@" > $OUT/$name.log 2>&1
  echo "$name: $(grep SUMMARY $OUT/$name.log | cut -c1-400)"; }
run A_default
run B_asset_gripper --gripper_profile asset
run C_clear1p5mm --clearance 0.0015
run D_60hz_iters4 --physics_hz 60 --part_iters 4 --robot_iters 4
run E_thin20mm --part_height 0.02 --wall_h 0.006
run F_asset_gains --arm_gains asset
