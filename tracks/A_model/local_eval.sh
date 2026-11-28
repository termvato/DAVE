#!/usr/bin/env bash
# Score a policy package on the local engine (native, not the judged image).
#   tracks/A_model/local_eval.sh WEIGHTS_DIR OUT_JSON [SEEDS] [TASKS] [POLICY_PORT] [ENGINE_URL]
# Needs the engine already running, e.g. (from reality-check-practice/engine):
#   MUJOCO_GL=egl env -u PYTHONPATH .venv/bin/python -m rc_engine --port 8191
# Extra policy env (DAVE_N_EXEC, DAVE_GRIP_THRESH, ...) passes through.
set -euo pipefail
W=$(realpath "$1"); OUT=$(realpath -m "$2"); SEEDS=${3:-0-1}; TASKS=${4:-bolt_to_tray,bolt_and_nut_to_fixture}
PORT=${5:-8181}; ENGINE=${6:-http://127.0.0.1:8191}
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$HERE/../.." && pwd)
PACK="$ROOT/reality-check-contestant-pack/reality-check-practice"
REPO=$(mktemp -d); cp -r "$PACK/starter/." "$REPO/"; cp "$HERE/manifest.json" "$REPO/"; cp "$HERE"/policy/*.py "$REPO/policy/"
LOG="${OUT%.json}.policy.log"
(cd "$REPO" && RC_WEIGHTS_DIR="$W" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=rc_sdk:. \
  exec "$ROOT/.venv/bin/python" -m rc_sdk --manifest manifest.json --port "$PORT") > "$LOG" 2>&1 &
PID=$!
trap 'kill $PID 2>/dev/null || true; rm -rf "$REPO"' EXIT
until curl -s -m 2 "http://127.0.0.1:$PORT/readyz" | grep -q '"ready": *true'; do
  kill -0 $PID 2>/dev/null || { echo "policy server died, see $LOG"; tail -20 "$LOG"; exit 1; }; sleep 2; done
cd "$PACK/runner"
env -u PYTHONPATH uv run python -m rc_runner.practice --engine "$ENGINE" --policy "http://127.0.0.1:$PORT" \
  --tasks "$TASKS" --seeds "$SEEDS" --judged > "$OUT.txt" 2>&1 || true
grep -v '^{' "$OUT.txt" | tail -30
grep '^{' "$OUT.txt" | tail -1 > "$OUT"
