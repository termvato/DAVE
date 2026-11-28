#!/usr/bin/env bash
# Judged-image check + Modal referee of one Track C build (or any starter-layout build).
#   tracks/A_model/check_c_build.sh [BUILD_DIR] [BANK]
# BUILD_DIR holds repo/ (code, manifest.json at its root) and weights/. Snapshots it first, so a rebuild during the
# upload does not mix two builds. Prints one SUMMARY line per stage; results in tracks/A_model/outputs/.
set -uo pipefail
B=${1:-/home/termvato/VatoLabs/rc-trackC/tracks/C_code_policy/build}
BANK=${2:-public}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
MODAL="env -u PYTHONPATH $ROOT/.venv/bin/modal"
STAMP=$(date -r "$B" +%H%M%S)
SNAP=$(mktemp -d)/c_$STAMP
mkdir -p "$SNAP" && cp -r "$B/repo" "$SNAP/repo" && cp -r "$B/weights" "$SNAP/weights"
chmod -R u+rw,go+r "$SNAP"
NAME=trackC_$STAMP
cd "$ROOT"
echo "SUMMARY build $NAME snapshot $SNAP"
$MODAL run tracks/A_model/modal_a.py::check_build --code-dir "$SNAP/repo" --weights-dir "$SNAP/weights" \
  --name "$NAME" --mode rtx > "tracks/A_model/outputs/build_${NAME}.log" 2>&1
python3 - "$ROOT/tracks/A_model/outputs/build_${NAME}_rtx.json" <<'EOF'
import json, sys
try:
    r = json.load(open(sys.argv[1]))
    print("SUMMARY judged-image check:", json.dumps({k: r.get(k) for k in ("selftest_rc", "ready", "load_s", "act_ms_first",
          "act_ms_p50", "act_ms_max", "actions_per_call", "gpu_mem")}), "| selftest:", (r.get("selftest_tail") or [""])[-1])
except Exception as e:
    print("SUMMARY judged-image check FAILED to produce a result:", repr(e))
EOF
for SAFE in "" "--safety"; do
  LABEL=${NAME}_${BANK}${SAFE:+_safe}
  $MODAL run tracks/A_model/modal_a.py::score --package "build_$NAME" --code "$NAME" --bank "$BANK" \
    --label "$LABEL" $SAFE > "tracks/A_model/outputs/score_${LABEL}.log" 2>&1
  python3 - "$ROOT/tracks/A_model/outputs/score_${LABEL}.json" "$LABEL" <<'EOF'
import json, sys
try:
    s = json.load(open(sys.argv[1]))["summary"]
    parts = [f"{t}: {s[t]['success']}/{s[t]['n']} succ, {s[t]['mean_points']} pts, act p50 {s[t]['act_p50_ms']} ms, "
             f"ends {s[t]['end_reasons']}" for t in ("bolt_to_tray", "bolt_and_nut_to_fixture") if t in s]
    print(f"SUMMARY referee {sys.argv[2]}: " + "; ".join(parts) + f"; public mean {s['est_public_mean']}; errors {s['errors']}")
except Exception as e:
    print(f"SUMMARY referee {sys.argv[2]} FAILED:", repr(e))
EOF
done
echo "SUMMARY done $NAME"
