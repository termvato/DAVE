#!/bin/bash
# mu sim2sim: one arm = both public tasks, 16 seeds, normal + enforced, forced real-arm test copy. $1 = name tag, $2 = noise JSON ('' = nominal). Env: RC_MIRROR, TREES, CODE (tree dir name), SKIP=1 (reuse uploaded build)
cd "${RC_MIRROR:?set RC_MIRROR to the evaluator mirror (see README)}"
unset PYTHONPATH
export RC_EVAL_GPU=A10G
exec /home/esechkin/MarmotLab/DAVE/.venv/bin/modal run tracks/D_eval/dave_eval.py \
  --code-dir "${TREES:?set TREES}"/${CODE:-mu-s29r}/repo --hf termvato/DAVE-policy --revision sub-27 \
  --set cal --reps 16 --groups none --safety --no-post --per-container 4 --cell ${SKIP:+--skip-upload} --name-tag "$1" ${2:+--noise "$2"}
