#!/usr/bin/env bash
# Data-mix rehearsal, stage 4: closed-loop eval of several checkpoints on the SAME logged initial states.
# Usage (project root): bash isaac_standin/datamix_eval.sh <eval_json> NAME=CKPT_DIR [NAME=CKPT_DIR ...]
#   e.g. bash isaac_standin/datamix_eval.sh data/datamix/eval_s1.json A1_s1@10000=data/datamix/ckpt/A1_s1/010000
# Env: BANK (default data/datamix/bank_eval160.json), NENV (must equal the bank's num_envs, 32), MAXSTEPS (500),
#      EXEC_N (10), PORT (8765). Results are appended to <eval_json> (one run can be resumed with more policies).
set -u
cd "$(dirname "$0")/.."
OUTJ=$1
shift
BANK=${BANK:-data/datamix/bank_eval160.json}
NENV=${NENV:-32}
MAXSTEPS=${MAXSTEPS:-500}
EXEC_N=${EXEC_N:-10}
SPARSE=${SPARSE:-0}
AMODE=${AMODE:-abs}
PORT=${PORT:-8765}
LOG=data/datamix/logs
mkdir -p "$LOG"
ARGS=()
NAMES=()
for spec in "$@"; do
  ARGS+=(--ckpt "$spec")
  NAMES+=("${spec%%=*}")
done
POL=$(IFS=,; echo "${NAMES[*]}")
tag=$(basename "$OUTJ" .json)
env -u PYTHONPATH .venv/bin/python isaac_standin/policy_batch_server.py --port "$PORT" "${ARGS[@]}" \
  > "$LOG/server_$tag.log" 2>&1 &
SPID=$!
trap 'kill $SPID 2>/dev/null' EXIT
for _ in $(seq 1 120); do curl -s "localhost:$PORT/policies" > /dev/null && break; sleep 1; done
echo -e "$(date +%s.%N)\teval_start\t$tag\t$POL" >> "$LOG/timing.tsv"
PYTHONUNBUFFERED=1 timeout ${EVAL_TIMEOUT:-1200} ~/IsaacLab/isaaclab.sh -p isaac_standin/standin_gen.py --headless --num_envs "$NENV" \
  --bank_in "$BANK" --policy_url "http://127.0.0.1:$PORT" --policies "$POL" --max_steps "$MAXSTEPS" \
  --exec_n "$EXEC_N" --sparse_render "$SPARSE" --action_mode "$AMODE" --eval_json "$OUTJ" > "$LOG/eval_$tag.log" 2>&1
rc=$?
echo -e "$(date +%s.%N)\teval_end\t$tag\trc=$rc" >> "$LOG/timing.tsv"
grep -E '^\[eval\]' "$LOG/eval_$tag.log" | grep -v batch
exit $rc
