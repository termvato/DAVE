#!/usr/bin/env bash
# All closed-loop evals of the rehearsal (v2 controller), one Isaac launch each (each waits for a free GPU).
cd /home/termvato/VatoLabs/reality-check-hack/pre_event
W=data/cap/capnet.pt
bash isaac_standin/cap/eval_bank.sh cap_v2 --ctrl cap --weights $W --sheet isaac_standin/cap/results/sheet_cap_env0.png
bash isaac_standin/cap/eval_bank.sh cap_priv_v2 --ctrl cap_priv
bash isaac_standin/cap/eval_bank.sh cap_v2_rot2 --ctrl cap --weights $W --cam_rot_jitter_deg 2.0
bash isaac_standin/cap/eval_bank.sh cyl_priv --ctrl cap_priv --part cylinder
bash isaac_standin/cap/eval_bank.sh cyl_cap --ctrl cap --weights $W --part cylinder
