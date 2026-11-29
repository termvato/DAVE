#!/usr/bin/env bash
# Practice loop (track D): each round draws FRESH hidden-like tasks from Track B's tasks_gen (4 per group, new seeds),
# runs the build like judging (dave_eval --set practice), mines the failures and posts the cause table path.
# Never uses sealed/blind sets. The build must already be on the rc-track-d volume (any dave_eval run uploads it).
#   tracks/D_eval/practice_loop.sh BUILD [FIRST_ROUND] [ROUNDS] [--safety]
set -uo pipefail
B=${1:?build name on the rc-track-d volume}
R0=${2:-1}
N=${3:-1}
SAFE=${4:-}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"
PY="env -u PYTHONPATH $ROOT/.venv/bin/python"
for ((r = R0; r < R0 + N; r++)); do
  LOG=tracks/D_eval/results_${B}_practice_r$r.log
  env -u PYTHONPATH .venv/bin/modal run tracks/D_eval/dave_eval.py --build "$B" --skip-upload --set practice \
    --practice-round "$r" $SAFE > "$LOG" 2>&1
  J=$(ls -t tracks/D_eval/results/${B}_practice_*_round${r}_*.json 2>/dev/null | head -1)
  if [ -z "$J" ]; then echo "round $r: no results JSON (see $LOG)"; continue; fi
  OUT=tracks/D_eval/results/failures_${B}_practice_r$r.md
  $PY tracks/D_eval/fail_mine.py "$J" --out "$OUT" | head -30
  $PY notifier.py "D practice round $r ($B, fresh tasks_gen draw): failure table $OUT" --status info --who D
done
