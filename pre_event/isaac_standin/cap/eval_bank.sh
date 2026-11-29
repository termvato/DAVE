#!/usr/bin/env bash
# Closed-loop eval on the logged 160-state bank (same states as the data-mix ACT evals). One Isaac launch per call.
# Usage: bash isaac_standin/cap/eval_bank.sh NAME --ctrl expert|cap_priv|cap [more cap_standin.py args]
cd /home/termvato/VatoLabs/reality-check-hack/pre_event
NAME=$1; shift
bash isaac_standin/cap/run_when_free.sh data/cap/logs/eval_$NAME.log ~/IsaacLab/isaaclab.sh -p \
  isaac_standin/cap/cap_standin.py --headless --mode eval --num_envs 32 --bank_in isaac_standin/cap/bank_eval160.json \
  --max_steps 500 --tag "$NAME" --eval_json isaac_standin/cap/results/eval_$NAME.json "$@"
grep -E "^\[cap\]|final phases|Traceback|Error" data/cap/logs/eval_$NAME.log | cut -c1-300
