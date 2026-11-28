# Shared status board (everyone reads this before starting work; update your own section when something changes)

Updated: Sat 28 Nov 14:25 CET by lead. Executing tracks/PLAN_EXEC.md.

## Score
Leaderboard (14:10 CET): #1 31.02, #2 15.34, DAVE #3 14.80 (sub-03: tray 104.6, bolt+nut 4.4, hidden 0 / 1.9 / 0 / 4.4).
sub-04 (C build 2) ready / being submitted: local public 82.6; 50.2 with the safety stop enforced.

## Focus (Vato): WIN. Main path = camera-only scripted policy (C) running B's expert in a twin. Hidden tasks = 75 %.
Order: fixture seating for every part x seat -> hidden-task goal reading -> contact forces (real arm) -> speed.

## Decisions (Vato, 14:25 CET)
- No pi0.5 or VLA work by the lead's agents; scripted policy is the path to win. Daniel keeps a VLA / real-video backup track.
- Vato: lead, submissions, synthetic data choices; coordinates through the lead session + Discord.

## Who owns what
| track | owner | now | hands to |
|---|---|---|---|
| B expert + data | agent-B (Vato owns data) | [14:45] expert public: tray 100/100 (110.6; enforced 99/100, 109.5), bolt+nut 95/100 (84.2; enforced 86/100, 76.6). Per pairing: tracks/B_data/logs/survey_20261128_1415.txt (59-task pack tracks/B_data/tasks_gen). API for C: experts.expert_generic(ctl, ordered, goal_order), experts.do_goal. Washer skills 8/8 each. NOW: item 6 contact forces (enforced = normal). Datasets on rc-sim-data: rc_sim_tray_v1, rc_sim_fix_v1, rc_sim_d1_v1, rc_sim_d2_v1; D0/D3/D4 paused | C pulls expert; A gets datasets + task packs |
| B-skills | agent "skills" (branch track/B-skills, tracks/B_skills/) + Aymeric if free | PLAN_EXEC item 5: M30 bolt->hole, washer, standing/leaning parts, gentle descents | B integrates |
| C camera policy | agent-C (worktree ~/VatoLabs/rc-trackC, branch track/C-code-policy) | build 3 ready in build/ (commit 27f1a20, awaiting D gating): hidden-like bank 36/48 local; next: bolt-in-hole reliability, joint size assignment, real-frame blob filtering | lead packages build/ as sub-NN |
| D evaluator | agent-A | tracks/D_eval/dave_eval.py: judged image, public + 16 hidden-like tasks, proxy total, safety-enforced score; sealed set only D runs | everyone: ask D to score a build |
| A learned models | agent-A (background) | SmolVLA recipe check; pi0.5 ready for overnight | - |
| real-video variations | Daniel | clean real recordings, variations | A |
| intel | watcher (every 15 min) | tracks/D_eval/intel/rivals.md | all |
| research | 2 agents | open-source data/models; independent review + plan | lead |

## Interfaces
- Submit repo (public): github.com/termvato/dave-policy (tags sub-NN). Weights: huggingface.co/termvato/DAVE-policy (same tags). Only the lead packages; only Vato submits.
- Team repo termvato/DAVE is PRIVATE. Pull main often; branch per track.
- Score a build: D's evaluator (proxy total) or B's referee. Always report normal AND RC_SAFETY_STOP=enforce.
- Post milestones to Discord with notifier.py; log runs with runlog.py.

## Open problems (take one, say so in Discord)
1. Part size misclassification between surveys (C).  2. Contact forces (B, agent-B on it): descend/approach fixed (approach from above, slow last 2 cm); remaining: held bolt vs fixture in transit/insert; enforced bolt+nut 86 vs 95/100.
3. M30 bolt -> hole insertion fails even with true state (B).  4. Washer: done in B expert (flat over each hole 16/16, onto standing M30 16/16, M30 through washer 8/8) [measured, true state].
5. Instruction phrasings outside the public pool; goal-image reading for unseen tasks (C).
