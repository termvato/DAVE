set -e; V=$1; BR=$2
S=/tmp/claude-1000/-home-termvato-VatoLabs-reality-check-hack/599c28cc-49fb-4fcf-be20-9009d2ef8875/scratchpad; R=/tmp/claude-1000/sp/real; D=$S/c_$V; PY=~/VatoLabs/reality-check-hack/.venv/bin/python
rm -rf $D; mkdir $D; git -C $S/hold_wt archive $BR | tar -x -C $D
env -u PYTHONPATH python3 ~/VatoLabs/reality-check-hack/tools/scramble_public.py $D | tail -1
env -u PYTHONPATH python3 -I $R/port_realarm_v3.py $D --cue 2>&1 | head -1 | cut -c1-120
grep -c "RCP_LAGTOL=2" $D/rcpolicy/agent.py; grep -o "'RCP_REALQ0': '1'" $D/rcpolicy/policy.py
mkdir -p $S/fs_$V
cd $D && CUDA_VISIBLE_DEVICES="" RC_SCRATCH=$S/fs_$V timeout 900 env -u PYTHONPATH $PY scripts/selftest.py --weights $S/b28/weights 2>&1 | tail -1
cd ~/VatoLabs/reality-check-hack; CUDA_VISIBLE_DEVICES="" RC_SCRATCH=$S/fs_$V timeout 900 env -u PYTHONPATH .venv/bin/python /home/termvato/VatoLabs/rc-REAL/tracks/D_eval/real_replay.py --repo $D --weights $S/b28/weights > $R/replay_c$V.log 2>&1 || true; grep "TOTAL" $R/replay_c$V.log
cd $S; for ep in "bolt_to_tray 1" "bolt_and_nut_to_fixture 0"; do set -- $ep; RC_SCRATCH=$S/fs_$V CUDA_VISIBLE_DEVICES="" RCP_ACT_BUDGET=400 WEIGHTS=$S/b28/weights timeout 900 env -u PYTHONPATH $PY -I det.py $D $R/detc$V.txt $1 $2 > $R/detc$V.log 2>&1; echo "$1 $2: $(tail -1 $R/detc$V.log | cut -c1-80) $(md5sum $R/detc$V.txt | cut -c1-10)"; done
