#!/usr/bin/env bash
# Run an Isaac command only when no other Isaac/kit process is on the GPU and the GPU is below 85 C
# (shared laptop GPU; owner's rule). Usage: bash run_when_free.sh LOGFILE cmd args...
LOG=$1; shift
free=0
while true; do
  # busy = any Isaac/kit process or any other python (e.g. a policy server that precedes an Isaac eval) on the GPU
  busy=0
  for pid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do
    if ps -o args= -p "$pid" 2>/dev/null | grep -q -E "kit|isaac|policy_batch_server"; then busy=$((busy+1)); fi
  done
  # also busy while another agent's eval queue / policy server / stand-in launch exists (even before it is on the GPU)
  if pgrep -f "datamix_eval|policy_batch_server|standin_gen.py" >/dev/null; then busy=$((busy+1)); fi
  temp=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader)
  if [ "$busy" -eq 0 ] && [ "$temp" -lt 85 ]; then free=$((free+1)); else free=0; fi
  if [ "$free" -ge 5 ]; then break; fi
  if [ "$temp" -ge 85 ]; then
    while [ "$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader)" -ge 75 ]; do sleep 30; done
  fi
  sleep 2
done
echo "[run_when_free] start $(date +%T) temp ${temp}C" | tee -a "$LOG"
cd /home/termvato/VatoLabs/reality-check-hack/pre_event
PYTHONUNBUFFERED=1 "$@" >> "$LOG" 2>&1
echo "[run_when_free] end $(date +%T) rc=$? temp $(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader)C" | tee -a "$LOG"
