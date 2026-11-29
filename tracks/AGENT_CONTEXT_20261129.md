# Shared context for lead-spawned agents (29 Nov, Reality Check hackathon, team DAVE)

Read this first, then your own brief. Building ends Sun 12:30 London. We are #4 at 84.81; top 3 needs about 87.

## The task and the score
UR12e + Robotiq 2F-140 in MuJoCo, 20 Hz. Each rep: 70 + Q * (5 + 10 * log2(1200 / steps)) if finished, under 15 if
not. Q = seat precision (1.0 for tray goals). So: finishing is everything, then STEPS (halving steps = +10 points),
then precision. Judged sub-20/22: bolt_to_tray 102.3 (161-225 steps), bolt_and_nut_to_fixture 86.4 (465-604 steps),
hidden 83.4 / 95.2 / 65.7 (one rep fails) / 82.3.

## Where the steps go (measured tonight)
- Before the first plan: 45 steps on tray reps, 103-106 on bolt+nut (survey trip about 12, fixture close look about
  26, each part close look 12-33).
- The home wrist view at step 0 fits the fixture as well as the survey view (IoU 0.99, within 1 mm).
- Of all executed steps only about 23 % are at a physical limit (joint step 0.049 rad or flange 0.52 m/s), about
  20 % are not moving, 57 % move below both limits (mostly contact and carry phases, slow for stability).
- Expert alone on bolt+nut: about 360 steps; a standing/leaning bolt costs about 150 (grasp, lay down, push over,
  re-approach, regrasp). 24 % of expert steps are waits (grasp holds, insert servo, settles).
- 13 of 20 local failures: exactly one bolt never placed. Repeatable ones: the gripper closes on air on a bolt in tray
  tasks (hd_tray_three, s_all_tray4), or no reachable plan for a standing M24 into the tray.

## Code
- Your worktree: ~/VatoLabs/rc-A<NAME> (branch agent/<NAME>, from explore/S22 51dfc0e). Policy: tracks/C_code_policy/rcpolicy
  (agent.py = plan/execute loop, perception.py, twin.py = MuJoCo twin + plan/replay, sidecam.py, fixer.py).
  The scripted expert is NOT in the worktree: it is the snapshot dir /tmp/claude-1000/bsnap_s22 (experts.py, skills.py,
  expert_lib.py; the twin loads it). If you must change the expert, copy that dir to /tmp/claude-1000/bsnap_<NAME>,
  edit the copy, pass it with --bdata, and say so in your report (give a diff).
- Local run (CPU + the one 8 GB GPU, shared with other agents: at most ONE dev/run.py process at a time per agent,
  at most 6 seeds per task per run):
    cd ~/VatoLabs/rc-A<NAME>/tracks/C_code_policy
    R=/home/termvato/VatoLabs/reality-check-hack/tracks
    export RC_EXTRA_PACKS=$R/B_data/tasks_gen:$R/D_eval/packs_hard/packs:$R/D_eval/packs_sweep/packs MUJOCO_GL=egl \
      RCP_SIDECAM=1 RCP_EPMEM=1 RCP_RETARGET=1 RCP_R2C=1 RCP_R2C_MODE=refine RCP_FIXER=1 RCP_MV2=1 RCP_GOALSIDE=1
    M=~/VatoLabs/rc-MV2/tracks/C_code_policy/data
    env -u PYTHONPATH ~/VatoLabs/reality-check-hack/.venv/bin/python dev/run.py --task bolt_to_tray --seeds 0-5 \
      --twin --bdata /tmp/claude-1000/bsnap_s22 --segnet $M/segnet_v1.safetensors,$M/segnet_v3.safetensors
  Log lines carry the step ("@82 [agent] ..."); each episode prints one JSON line (success, steps, quality, score).
  Add --quiet for only the JSON lines. Task names: the public two, plus e.g. hd_bn_dec, hd_bn_var, c2_lean16,
  c2_lean16e, hd_tray_three, s_all_tray4, s_three_nuts, s_three_bolts, hd_two_bolts, s_b24_leaning, hd_wbn_three.
- Full gate (48 tasks x 8 seeds, normal + safety-enforced, on Modal, about $3-6 and 8 minutes): ONE gate per agent,
  only for your final candidate, only after local runs show the gain:
    DIR=/home/termvato/VatoLabs/rc-A<NAME> bash /tmp/claude-1000/sp/run2.sh <tag> RCP_SIDECAM=1,RCP_EPMEM=1,RCP_RETARGET=1,RCP_R2C=1,RCP_R2C_MODE=refine,RCP_FIXER=1,RCP_MV2=1,RCP_GOALSIDE=1,<YOUR_FLAG>=1
  It returns at once; results appear as "EVAL ..." lines in /tmp/claude-1000/sp/ev_<tag>_e0.log (normal) and _e1.log
  (enforced), jsons in your worktree tracks/C_code_policy/data/eval_<tag>_e*.json. Reference to beat (same seeds,
  the sub-23 candidate): normal 378/384 mean 89.36, enforced 372/384 mean 88.10, 4 protective stops. (If your gate
  must use a changed expert, edit the add_local_dir("/tmp/claude-1000/bsnap_s22" line in dev/modal_seg.py to your copy.)
  Compare: python3 ~/VatoLabs/reality-check-hack/tools/evsum.py <ref.json> <yours.json>
  (reference jsons: ~/VatoLabs/rc-S22/tracks/C_code_policy/data/eval_s23_e0.json and _e1.json).

## Rules
- Every change behind an env flag that is OFF by default (os.environ.get("RCP_X", "0") == "1"), small diff, in your
  worktree only. Commit on your branch with plain messages, NO Claude attribution lines. Do not push anywhere, do not
  touch other worktrees, the public repo, tags or Hugging Face. Do not post on GitHub or Discord.
- Never trade finishes for speed: a change that loses finishes locally is not a candidate.
- The real arm: anything you add must be inert when self.robot.real_cam is True, unless it is plainly safe there.
- Run Python with `env -u PYTHONPATH`. Stop processes by PID, never pkill -f. Do not install packages.
- Rival code (public repos krishnanefx/reality-check-hack-2026, tng4480/kestrel-loop; clones in
  /tmp/claude-1000/rivals/) has no licence: read it for technique, write your own code, copy nothing verbatim.
- Report back (final message): what you changed (files, flag), local before/after numbers (tasks, seeds, steps,
  finishes, Q), the gate numbers if you ran one, the commit hash, and what you would do next. Mark each number
  [measured]; say plainly if something did not work.
