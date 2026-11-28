#!/bin/bash
# usage: dev/bank.sh OUTDIR [extra run.py args...]   (hidden-like bank: B's generated tasks, seeds 0-3)
# Segmenter on CPU and 3 streams, so the shared laptop GPU does not run out of memory.
OUT=$1; shift
mkdir -p $OUT
export RC_EXTRA_PACKS=/home/termvato/VatoLabs/reality-check-hack/tracks/B_data/tasks_gen MUJOCO_GL=egl RCP_SEG_DEVICE=cpu
TASKS=(g_b16n24 g_b24n36 g_b30n30 g_b24_hole_d30 g_b30_hole_d16 g_n24_pocket_d36 g_n36_pocket g_w33_m24 g_w33_on_b30 g_b30_thru_w33 g_n30_tray g_b16n36_bf)
for i in 0 1 2; do
  (for j in 0 1 2 3; do t=${TASKS[$((i*4+j))]}; timeout 1500 env -u PYTHONPATH /home/termvato/VatoLabs/reality-check-hack/.venv/bin/python dev/run.py --task $t --seeds 0-3 --twin --quiet "$@" > $OUT/$t.log 2>&1; grep -E "^\{|TASK|Traceback|rror" $OUT/$t.log > $OUT/$t.txt; done) &
done
wait
grep -h TASK $OUT/*.txt
