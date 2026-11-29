#!/bin/bash
# Static checks for the readable package (no simulator). Usage: bash verify_static.sh
set -e
S=/tmp/claude-1000/-home-termvato-VatoLabs-reality-check-hack/599c28cc-49fb-4fcf-be20-9009d2ef8875/scratchpad
W=$S/plain_work; PY=$HOME/VatoLabs/reality-check-hack/.venv/bin/python; T=$W/verify_$(date +%H%M%S); mkdir $T
echo "1. pipeline reproduces the submitted package from plain source"
mkdir $T/rebuilt; git -C $S/hold_wt archive hold47 | tar -x -C $T/rebuilt
env -u PYTHONPATH python3 -I $HOME/VatoLabs/reality-check-hack/tools/scramble_public.py $T/rebuilt > /dev/null
env -u PYTHONPATH python3 -I /tmp/claude-1000/sp/real/port_realarm_v3.py $T/rebuilt --cue > /dev/null
diff -rq -x __pycache__ $T/rebuilt $S/c_47 && echo "   identical"
echo "2. readable package vs submitted: compiled bytecode"
env -u PYTHONPATH $PY -I $W/tools/codeeq.py $S/c_47 $W/pkg | tail -1
echo "3. round trip: unmodified scrambler on a copy of the readable package"
cp -r $W/pkg $T/roundtrip; env -u PYTHONPATH python3 -I $HOME/VatoLabs/reality-check-hack/tools/scramble_public.py $T/roundtrip | tail -1 | sed "s|$T/||"
diff -rq -x __pycache__ $T/roundtrip $S/c_47 | sed "s|$S/||g; s|plain_work/verify_[0-9]*/||" || true
env -u PYTHONPATH $PY -I $W/tools/codeeq.py $S/c_47 $T/roundtrip | tail -1
echo "4. round trip with the port's own names shielded (extra file with one string, perception's _rg spelled _rgq during the run)"
cp -r $W/pkg $T/shield; sed -i 's/\b_rg\b/_rgq/g' $T/shield/rcpolicy/perception.py
echo '_SHIELD = "_rgwas _rgany _rgw _rgc _rgn _rgraw _rgtw _rgfirm _rgj _lagm _lage _lagset _lk _q0d _v0d _ct _vv _rgq age earlier_q earlier_grip real_to_twin _real_extra"' > $T/shield/zz_shield.py
env -u PYTHONPATH python3 -I $HOME/VatoLabs/reality-check-hack/tools/scramble_public.py $T/shield | tail -1 | sed "s|$T/||"
sed -i 's/\b_rgq\b/_rg/g' $T/shield/rcpolicy/perception.py
diff -r -x __pycache__ -x zz_shield.py $S/c_47 $T/shield | grep -c '^<' | sed 's/^/   differing lines: /' || true
diff -r -x __pycache__ -x zz_shield.py $S/c_47 $T/shield | grep '^[<>]' | cut -c1-170 || true
