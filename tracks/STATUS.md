# Shared status board (everyone reads this before starting work; update your own section when something changes)

Updated: Sat 28 Nov 14:25 CET by lead. Executing tracks/PLAN_EXEC.md.

## Score
Leaderboard: sub-04 judged 31.06 (tray 103.5, bolt+nut 64.4, hidden 19.6 / 3.7 / 24.8 / 5.6). Previous #1 was 31.02.
sub-04 (C build 2) ready / being submitted: local public 82.6; 50.2 with the safety stop enforced.

## Focus (Vato): WIN. Main path = camera-only scripted policy (C) running B's expert in a twin. Hidden tasks = 75 %.
Order: fixture seating for every part x seat -> hidden-task goal reading -> contact forces (real arm) -> speed.

## Decisions (Vato, 14:25 CET)
- No pi0.5 or VLA work by the lead's agents; scripted policy is the path to win. Daniel keeps a VLA / real-video backup track.
- Vato: lead, submissions, synthetic data choices; coordinates through the lead session + Discord.

## Who owns what
| track | owner | now | hands to |
|---|---|---|---|
| B expert + data | agent-B (Vato owns data) | [15:10] expert v7 (true state, bank full): bolt+nut 97/100 87.7 Q 0.84 (enforced 95/100 86.0); tray 100/100 110.6 (enforced 99/100). All nut pairings 16/16; washer over holes 15-16/16 enforced; M24 hole 15-16/16; M30 hole 12-14/16. Self-collision now in IK checks. Speed: ~332 steps, tuning saturated (reconfigurations + lay-down dominate). API for C: experts.expert_generic / do_goal. Datasets: rc_sim_tray_v1, rc_sim_fix_v1, rc_sim_d1_v1, rc_sim_d2_v1 on rc-sim-data; D0/D3/D4 paused | C pulls expert; A gets datasets + task packs |
| B-skills | agent "skills" (branch track/B-skills, tracks/B_skills/) + Aymeric if free | PLAN_EXEC item 5: M30 bolt->hole, washer, standing/leaning parts, gentle descents | B integrates |
| C camera policy | agent-C (worktree ~/VatoLabs/rc-trackC, branch track/C-code-policy) | build 3 ready in build/ (commit 27f1a20, awaiting D gating): hidden-like bank 36/48 local; next: bolt-in-hole reliability, joint size assignment, real-frame blob filtering | lead packages build/ as sub-NN |
| D evaluator | agent-D (new, 14:50) | [15:10] dave_eval.py sets dev / hard (new: packs_hard, engine features: variants, same-type decoys, standing/on-edge, stacks, 3-part ordered) / practice (fresh tasks_gen draw per round) / blind / sealed; predict.py = judged-total prediction with interval, calibrated on sub-03/sub-04 judged; fail_mine.py = failure stages per episode; C build watcher re-armed (posts to Discord). Running: sub-03/04/05 on dev + hard (calibration), sub-05 gate | everyone: ask D to score a build |
| A learned models | agent-A (background) | SmolVLA recipe check; pi0.5 ready for overnight | - |
| real-video variations | Daniel | [13:50 UK] DONE [measured]: 5 private datasets in HF org DAVE-realityhack: `rc-real-clean-v1` (original pixels), `rc-real-nopeople-v1` (people painted out, all 3 cameras), `rc-real-nopeople-var1/2/3-v1` (plus lighting and camera-shift variation). LeRobot v3, 90 episodes, frame counts equal to the source. All have gripper open = 1.0 (set `DAVE_GRIP_IN_SCALE=1`) and sim-style instructions. Limit: gripper pixels under a hand are missing in the 59 hand-guided episodes. Not load-tested in LeRobot. Code `tracks/E_real_video/`, findings `dataset_check/` | A (and Daniel's FLUX 3 Action LoRA test) |
| intel | watcher (every 15 min) | tracks/D_eval/intel/rivals.md | all |
| research | 2 agents | open-source data/models; independent review + plan | lead |


## Exploration bets (Sat 15:00 CET; each on its own branch, gated by D before merging)
- E1 keypoint pose detector (branch explore/E1-keypoints) — replaces/augments segnet sizing.
- E2 VLM goal reader once per episode (branch explore/E2-vlm-goals) — hidden-task goals from goal images.
- E3 place-the-part + wrist visual servo + contact stop (branch explore/E3-servo) — precision + insertion.
- Rival benchmark: kestrel-loop through our evaluator vs sub-05 (if their licence allows).
Lead state for continuity: LEAD_STATE.md.

## Interfaces
- Submit repo (public): github.com/termvato/dave-policy (tags sub-NN). Weights: huggingface.co/termvato/DAVE-policy (same tags). Only the lead packages; only Vato submits.
- Team repo termvato/DAVE is PRIVATE. Pull main often; branch per track.
- Score a build: D's evaluator (proxy total) or B's referee. Always report normal AND RC_SAFETY_STOP=enforce.
- Post milestones to Discord with notifier.py; log runs with runlog.py.

## Open problems (take one, say so in Discord)
1. Part size misclassification between surveys (C).  2. Contact forces (B): bolt+nut enforced 94/100 vs 96 normal; reps >150 N 3/100 (was 12). Remaining: washer over holes under enforce, a few bolt transits.
3. M30 bolt -> hole (B / skills): 11-15/16 now (straighten in hand before insert); skills agent may beat it.  4. Washer: done in B expert (flat over each hole 16/16, onto standing M30 16/16, M30 through washer 8/8) [measured, true state].
5. Instruction phrasings outside the public pool (Daniel, from 14:07 UK: measuring sub-05 on off-pool wordings, same seeds, on Modal); goal-image reading for unseen tasks (C).
