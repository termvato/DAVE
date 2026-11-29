#!/bin/bash
# Task 3 grasp/lift and place runs (event asset pack parts). Run from pre_event/. Each launch is under 2 min.
# Heat rule: wait while the GPU is at or above 85 C until it is below 75 C.
cd "$(dirname "$0")/.." || exit 1
R=event_scene/results
mkdir -p $R
cool() {
  t=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits)
  if [ "$t" -ge 85 ]; then
    echo "GPU $t C: cooling"; while [ "$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits)" -ge 75 ]; do sleep 20; done
  fi
}
run() {  # name, args...
  name=$1; shift; cool
  echo "== $name: $*"
  PYTHONUNBUFFERED=1 timeout 600 ~/IsaacLab/isaaclab.sh -p event_scene/event_gen.py --headless "$@" \
    --stats_json $R/$name.json > $R/$name.log 2>&1
  grep -E "SUMMARY" $R/$name.log | python3 -c "
import sys, json
for l in sys.stdin:
    s = json.loads(l.split('SUMMARY ', 1)[1])
    print('  ', s['success'], '/', s['episodes'], 'first-try', s['success_first_try'], 'fails', s['fails'],
          'median t', s.get('t_success_s_median'), 'by_scen', {k: f\"{v['success']}/{v['n']}\" for k, v in s['by_scenario'].items()},
          'by_size', {k: f\"{v['success']}/{v['n']}\" for k, v in s['by_size'].items()}, 'xy', s.get('xy_err_mm_median'), 'eps/h', s['episodes_per_hour'])"
}
set_lift() {
run L1_nut_mimic   --kind nut --scenarios nut_flat,nut_side --task lift --num_envs 32 --num_batches 2
run L2_nut_standin_gripper --kind nut --scenarios nut_flat,nut_side --task lift --num_envs 32 --num_batches 2 --inner_mimic 0 --tip_clear 0.008
run L3_bolt_mimic  --kind bolt --scenarios bolt_lying,bolt_head_down --task lift --num_envs 32 --num_batches 2
run L4_bolt_standin_gripper --kind bolt --scenarios bolt_lying,bolt_head_down --task lift --num_envs 32 --num_batches 2 --inner_mimic 0
run L5_washer_mimic --kind washer --sizes M16,M20,M24 --scenarios washer_flat --task lift --num_envs 32 --num_batches 2
run L6_large_nut_mimic --kind nut --sizes M30,M36,M42 --scenarios nut_flat,nut_side --task lift --num_envs 32 --num_batches 2
run L7_large_washer_mimic --kind washer --sizes M30,M36,M42 --scenarios washer_flat --task lift --num_envs 32 --num_batches 2
run L8_large_bolt_mimic --kind bolt --sizes M27,M30 --scenarios bolt_lying,bolt_head_down --task lift --num_envs 32 --num_batches 2
}
set_bolt2() {  # after switching lying-bolt grasps to the centre of mass; then a 4x stiffer finger drive
run L3b_bolt_com --kind bolt --scenarios bolt_lying,bolt_head_down --task lift --num_envs 32 --num_batches 2
run L3c_bolt_com_stiff45 --kind bolt --scenarios bolt_lying,bolt_head_down --task lift --num_envs 32 --num_batches 2 --finger_stiffness 45
run L8b_large_bolt_stiff45 --kind bolt --sizes M27,M30 --scenarios bolt_lying,bolt_head_down --task lift --num_envs 32 --num_batches 2 --finger_stiffness 45
}
set_washer2() {  # z-tolerance 1.5 mm at the end of the descent; close angle logged vs width
run L9_nut_closeq --kind nut --sizes M16,M24,M36,M48 --scenarios nut_flat,nut_side --task lift --num_envs 32 --num_batches 1
run L5b_washer_tol --kind washer --sizes M16,M20,M24 --scenarios washer_flat --task lift --num_envs 32 --num_batches 2 --descend_tol 0.0015
run L7b_large_washer_tol --kind washer --sizes M30,M36,M42 --scenarios washer_flat --task lift --num_envs 32 --num_batches 2 --descend_tol 0.0015
}
set_place() {
run P1_nut_peg   --kind nut --scenarios nut_flat --task place --fixture peg --num_envs 32 --num_batches 2
run P2_nut_hex   --kind nut --scenarios nut_flat --task place --fixture hex --num_envs 32 --num_batches 2
run P3_washer_peg --kind washer --sizes M16,M20,M24 --scenarios washer_flat --task place --fixture peg --num_envs 32 --num_batches 2
}
set_rooms() {  # Task 4: rooms as background, 3 cameras, contact sheet (6 envs = 2 per room)
run R1_rooms_6env --kind nut --scenarios nut_flat --task place --fixture peg --rooms workshop,office,bay --num_envs 6 \
    --num_batches 1 --sheet $R/sheet_rooms.png --sheet_envs 6
}
set_rooms_mem() {  # what fits in 8 GB: rooms + 3 cameras at 224
run R2_rooms_32env --kind nut --scenarios nut_flat --task place --fixture peg --rooms workshop,office,bay --num_envs 32 --num_batches 1 --cameras
run R3_norooms_32env_cams --kind nut --scenarios nut_flat --task place --fixture peg --num_envs 32 --num_batches 1 --cameras
}
"${@:-set_lift}"
