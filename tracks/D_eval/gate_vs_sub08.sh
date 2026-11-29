#!/usr/bin/env bash
# Auto-gate the next Track C build (track D): wait until C's build folder changes (then 60 s quiet), snapshot it,
# run dave_eval on dev + hard + blind (normal + RC_SAFETY_STOP=enforce), then predict.py (judged total) and the
# per-set PROXY vs sub-05. Prints GATE lines; summary in tracks/D_eval/results/gate_<name>.txt.
#   tracks/D_eval/gate_next_c.sh [BUILD_DIR] [AFTER_EPOCH]
set -uo pipefail
B=${1:-/home/termvato/VatoLabs/rc-trackC/tracks/C_code_policy/build}
AFTER=${2:-$(find "$B" -printf '%T@\n' | sort -n | tail -1 | cut -d. -f1)}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"
M="env -u PYTHONPATH $ROOT/.venv/bin/modal"
PY="env -u PYTHONPATH $ROOT/.venv/bin/python"
while true; do
  m=$(find "$B" -printf '%T@\n' 2>/dev/null | sort -n | tail -1 | cut -d. -f1)
  if [ -n "$m" ] && [ "$m" -gt "$AFTER" ] && [ $(( $(date +%s) - m )) -gt 60 ]; then break; fi
  sleep 30
done
NAME=c_$(date -d @"$m" +%H%M%S)
SNAP=$(mktemp -d)/$NAME
mkdir -p "$SNAP" && cp -r "$B/repo" "$SNAP/repo" && cp -r "$B/weights" "$SNAP/weights" && chmod -R u+rw,go+r "$SNAP"
echo "GATE new build $NAME (snapshot $SNAP, commit $(git -C "$B/repo" rev-parse --short HEAD 2>/dev/null || echo n/a))"
L=tracks/D_eval/results_${NAME}
$M run tracks/D_eval/dave_eval.py --per-container 1 --build "$NAME" --code-dir "$SNAP/repo" --weights-dir "$SNAP/weights" --safety \
  > "${L}_dev.log" 2>&1 &
sleep 120  # let the first run upload the build before the others start
$M run tracks/D_eval/dave_eval.py --per-container 1 --build "$NAME" --skip-upload --set hard --safety > "${L}_hard.log" 2>&1 &
$M run tracks/D_eval/dave_eval.py --per-container 1 --build "$NAME" --skip-upload --set blind --safety > "${L}_blind.log" 2>&1 &
wait
OUT=tracks/D_eval/results/gate_${NAME}.txt
{
  for s in dev hard blind; do grep -h "^D eval $NAME \[$s" "${L}_$s.log"; done
  for s in dev hard blind; do grep -h "^D eval sub08 \[$s, 8 reps, normal\]" /tmp/claude-1000/-home-termvato-VatoLabs-reality-check-hack/599c28cc-49fb-4fcf-be20-9009d2ef8875/scratchpad/sub08_*.log 2>/dev/null | head -1; done
  $PY tracks/D_eval/predict.py --set hard --cand "$NAME,sub08" --model logit | grep -E "leave-one-out RMS|PREDICT"
} > "$OUT"
sed 's/^/GATE /' "$OUT"
echo "GATE done $NAME"
