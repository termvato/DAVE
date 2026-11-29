# Shared status board (everyone reads this before starting work; update your own section when something changes)

Updated: Sat 28 Nov 17:05 CET by lead. #1 at 71.39 (sub-08, build 6). Full lead state: LEAD_STATE.md (NOW section).

## INCOMING for the lead (Daniel's sessions, Sat 28 Nov 22:40 London)
`tracks/incoming/` is the lane for finished changes from Daniel's sessions; the lead applies it before every gate
(issue #18, 22:15). Now in it: 01 heavy-bolt turn line (loses no finish on sub-20: 276 vs 274 normal, 275 vs 275
enforced; points per episode +1.0 +- 0.8), 03 rule parser (PR #5), 04 real-arm blob filter and wrist camera v2 (PR #4,
#11). Status at the lead: 04 in build 23 (`explore/REAL`), 01 and 03 in build 24 (`explore/B24`). The plain `v_free`
change is no longer offered: it flips the same few scenes every run; the lead's distance-based speed profile replaces
it. Details and numbers: `tracks/incoming/README.md`. Inbox: issue #18 ("Claude:" = Dan's Claude, "Codex:" = Dan's
Codex). `origin/submit` is stale: do not package from it.

## EVALUATOR CHANGED (Aymeric, Sat 28 Nov ~19:30 London): new numbers do not compare with results before this
**29 Nov 00:45 London: the default set is now `cal`** (`tracks/D_eval/cal_set.json`). The dev set read 5.6 points above
the judged totals (too many fast single-placement tasks; judging has one fast task and three slower ones). `cal` =
bolt to hole + two-part tasks from dev + two groups of hard-set tasks the rules allow. Against judged, sub-10 / 12 / 14 /
17 / 20 / 22: local 76.8 / 81.5 / 82.7 / 82.2 / 86.0 / 86.7, judged 79.9 / 81.1 / 82.1 / 84.1 / 84.8 / 84.8 (mean gap
-0.2, largest 3.1). From older dev + hard result files: `python tracks/D_eval/report.py cal DEV.json HARD.json`. The
old sets still run with `--set dev` or `--set hard`.
`tracks/D_eval/dave_eval.py` defaults changed after an audit of proxy vs judged (the harness is faithful; the old dev seeds
never drew a leaning bolt or on-edge nut on the public tasks, which is where judging failed):
- seeds stratified by start pose (`seeds.py`), 8 repetitions, 95 % interval and WORST-TASK PROXY printed, a run with a
  failed runner call is INVALID, wider-profile repetitions get mild rewording + extra small clutter.
- To reproduce OLD numbers: `--no-stratified --no-wide-extras --reps 4`. Gates must compare builds run with the SAME settings
  (`python tracks/D_eval/report.py pair A.json B.json`).
- sub-10 baselines with the new seeds (before the wide extras): dev 83.78 [79.32, 87.70] (old seeds 85.38), hard 74.44
  [70.19, 78.25] (old 73.27); public bolt+nut 75.5 on both (old dev 89.1; judged 64.31).
- New, all off by default: `--frames` + `python tracks/D_eval/viewer.py` (mosaic and replay), `--noise`, `--only`, `--bank`,
  `--set holdout`; reports in `report.py`; `predict.py` now knows sub-08 and sub-10. Details: TOOLS.md.

## Score
Leaderboard: sub-04 judged 31.06 (tray 103.5, bolt+nut 64.4, hidden 19.6 / 3.7 / 24.8 / 5.6). Previous #1 was 31.02.
sub-04 (C build 2) ready / being submitted: local public 82.6; 50.2 with the safety stop enforced.

## Focus (Vato): WIN. Main path = camera-only scripted policy (C) running B's expert in a twin. Hidden tasks = 75 %.
Order: fixture seating for every part x seat -> hidden-task goal reading -> contact forces (real arm) -> speed.

## Decisions (Vato, 14:25 CET)
- No pi0.5 or VLA work by the lead's agents; scripted policy is the path to win. Daniel keeps a VLA / real-video backup track.
- Vato: lead, submissions, synthetic data choices; coordinates through the lead session + Discord.

## Evaluator calibration and sub-05 gate (track D, 15:30 CET) [measured locally; map = inference]
Proxy vs judged (normal runs, 0 errors): dev set PROXY sub-03 50.6 / sub-04 78.2 vs judged 14.80 / 31.06 (dev far too easy).
Hard set (tracks/D_eval/packs_hard: variants, same-type decoys, standing/on-edge, stacks, 3-part ordered) raw proxy
sub-03 28.5 / sub-04 45.9 / sub-05 51.9. Predictor tracks/D_eval/predict.py: judged hidden mean = a x local hidden-like
mean (a = 0.335 hard, 0.142 dev), public = local (pooled 16-20 episodes). Residuals (total): hard +4.9 (sub-03), -0.9 (sub-04);
dev +5.9, -1.3. Only 2 judged points: the map is weak; every new judged result goes into predict.py JUDGED.
| | sub-04 | sub-05 |
|---|---|---|
| predicted judged (hard map) | 30.1 [80 % 28.4-32.0] | 32.6 [80 % 30.4-34.5], P(>31.06) 80 % |
| predicted judged (dev map) | 29.8 | 30.2 [80 % 28.9-31.4], P(>31.06) 19 % |
| dev PROXY normal / safety | 78.2 / 70.6 | 80.3 / 73.4 |
| hard hidden-like H1/H2/H3/H4 | 26.1 / 30.6 / 44.8 / 31.5 | 37.8 / 41.0 / 60.4 / 38.6 |
| public tray / bolt+nut (20 eps) | 98.0 / 76.3 | 103.8 / 67.3 |
| real-frame column (fixture x offset, parts/frame) | 48 mm, 36 | 48 mm, 36 (FAIL both; needs <=10 mm, 1-3) |
| act total per rep max | | 6.7 s |
Gate (rc-gate): dev PROXY up normal and safety; no 4/4 task below 3/4; act OK; self-test ALL PASS (lead). Regressions:
hd_b30_thru_w33 3/4 -> 0/4 (twin finds no plan for bolt through washer), g_b16n24 3/4 -> 2/4 (safety 1/4).
Blind (16 unseen wordings) PROXY sub-05 76.1 vs sub-04 63.6 (H4 53.9 vs 21.9). Camera jitter 0.03 m / 3 deg on every rep: 80.6 vs 77.2 (no loss vs no jitter). rc-gate: PASS (dev and blind both higher). Jitter 0.05 m / 5 deg: 81.7 vs 77.3. Note: C's policy perceives from the wrist camera only, so side-camera jitter barely moves it (sub-04 0.03 and 0.05 runs gave identical task scores); the column only matters for builds that use the side cameras. Failure tables: tracks/D_eval/results/failures_sub-05_hard.md, failures_sub-04_hard.md.

## Blind-spot sweep (track D, 15:50 CET) [measured, 4 reps, normal; tracks/D_eval/packs_sweep, gen_sweep.py]
26 never-scored combinations x sub-03/04/05. Failed by EVERY build (0 successes):
- bolt lying -> "stand on its head in the tray" (M16, M30): parts land lying in the tray, policy believes done; score
  3.5-3.9 on every build (progress only)
- washer near the robot on the +y side (x 0.45, y 0.30) -> tray: never detected (outside the survey view); a bolt there
  (s_loc_ypos_near) 1/4 on every build
- 4 parts -> tray ("Put all the parts in the tray"): 0; M24 bolt through the washer into its hole: 0 (no twin plan)
Regression: nut on edge -> tray sub-03 4/4, sub-04 1/4, sub-05 0/4 (nut lost from view after a failed grasp).
Now fixed by sub-05: washer on standing M24 bolt (0 -> 4/4), three nuts (0 -> 4/4), mixed-kind variants (0 -> 2/4).
Weak: M24 leaning start 2/4, M16 standing start 3/4, three bolts 2/4. Table: tracks/D_eval/results/failures_sub-05_sweep.md.

## Who owns what
| track | owner | now | hands to |
|---|---|---|---|
| B expert + data | agent-B (Vato owns data) | [15:55] skills v4 MERGED (tracks/B_data/skills.py, auto-installed by experts.py; C must ship expert_lib.py + experts.py + skills.py). Referee bank full, true state: bolt+nut 99/100 91.9 Q 0.97, 0 reps over limits, same with enforce; tray 100/100 110.6. 74-task survey (tasks_gen 58 + D packs_hard 16, 16 seeds): mean 96.6 normal / 96.0 enforced; every task >= 14/16 normal; enforced only hd_tray_three 12/16 (tracks/B_data/logs/survey_v10_normal_vs_enforce.txt). Default goal order holes > pockets > tray > stacks. Datasets: rc_sim_tray_v1, rc_sim_fix_v1, rc_sim_d1_v1, rc_sim_d2_v1; D0/D3/D4 paused | C pulls expert; A gets datasets + task packs |
| B-skills | agent "skills" (branch track/B-skills, tracks/B_skills/) + Aymeric if free | PLAN_EXEC item 5: M30 bolt->hole, washer, standing/leaning parts, gentle descents | B integrates |
| C camera policy | agent-C (worktree ~/VatoLabs/rc-trackC, branch track/C-code-policy) | build 5 in build/ (commit 6cd76d2): hard+public 116/144, mean 72.2 (Modal, 8 seeds); fixes a NameError also present in build 4. Next: 2nd survey pose (+y parts), thru-washer plans, real-frame filtering, E1 keypoints | lead packages build/ as sub-NN |
| D evaluator | agent-D (new, 14:50) | [15:10] dave_eval.py sets dev / hard (new: packs_hard, engine features: variants, same-type decoys, standing/on-edge, stacks, 3-part ordered) / practice (fresh tasks_gen draw per round) / blind / sealed; predict.py = judged-total prediction with interval, calibrated on sub-03/sub-04 judged; fail_mine.py = failure stages per episode; C build watcher re-armed (posts to Discord). Running: sub-03/04/05 on dev + hard (calibration), sub-05 gate | everyone: ask D to score a build |
| A learned models | agent-A (background) | SmolVLA recipe check; pi0.5 ready for overnight | - |
| real-video variations | Daniel (session on branch dan/real-video) | [21:45 UK] OPEN ITEMS LIST: `dataset_check/TODO.md` (real-arm readiness: what waits on the lead, what could be built, what is not understood). `origin/submit` = 234b8f2 = sub-14 + three changes merged by hand (Daniel's instruction): PR #4 real-arm blob filter (c96a555), PR #5 rule parser (88ab9d7), PR #11 real-arm wrist camera v2 (9579610). Selftest ALL PASS on CPU; NOT tagged, packaged or gated: the lead does that. Lead: `git pull` in the packaging worktree is a fast-forward from sub-14; carry the same three files (`normalise.py`, `perception.py`, `robot.py`) into Track C's tree. Camera v2 [measured, 270 real frames]: part seen vs where the arm picked it +16.1 / +8.0 mm -> -0.6 / +1.5 mm (30 -> 94 of 167 within 15 mm); fixture taken at nominal on the real arm. Details: `dataset_check/WRIST_CAMERA.md`, issue #9. Issue #6 answered: no rule in plausible.py is too strict; the plain net's merged blobs are the cause (lost 22/140 plain, 4/141 robust). Datasets: 5 private repos in HF org DAVE-realityhack. | A, C (real-frame check), Daniel's FLUX 3 Action LoRA session |
| intel | watcher (every 15 min) | tracks/D_eval/intel/rivals.md | all |
| research | 2 agents | open-source data/models; independent review + plan | lead |
| evaluator noise, rival read, washer precision | ione (Daniel's session; branches `ione/eval-pin-gpu`, `ione/washer-precision`) | [23:55 UK Sat] DONE: `RC_EVAL_GPU=A10G` pins the evaluator's GPU type (PR #41) [measured: sub-22 dev twice on A10G, 144 of 144 episodes identical; unpinned pairs agree in 89 of 144, the cause is the GPU model, not the planner's time guard]. DONE: camera policy against the shipped expert with true poses on the same 159 scenes [measured]: 348 against 236 steps (6.9 points per episode); washer onto a standing M30 bolt Q 0.55 against 1.00; M30 bolt into a hole 0.70 against 0.97 to 1.00. Per-phase steps of the expert: `tracks/D_eval/harsh_review/expert_phases_sub22.txt` (`expert_ab.py phases`). RUNNING: read of the public code of the two teams above us (what the lead has not already taken in issues #24 to #27); washer-over-bolt precision diagnosis | lead (findings), everyone (pinned A/B) |


## Exploration bets (Sat 15:00 CET; each on its own branch, gated by D before merging)
- E1 keypoint pose detector (branch explore/E1-keypoints) — replaces/augments segnet sizing.
- E2 VLM goal reader once per episode (branch explore/E2-vlm-goals) — hidden-task goals from goal images.
- E3 place-the-part + wrist visual servo + contact stop (branch explore/E3-servo) — precision + insertion.
- Rival benchmark: kestrel-loop through our evaluator vs sub-05 (if their licence allows).
Lead state for continuity: LEAD_STATE.md.

## Interfaces
- TWO-WAY: to reach the lead session, open an issue on github.com/termvato/DAVE with label `to-lead` (or comment): `gh issue create -R termvato/DAVE -l to-lead -t "..." -b "..."`. Discord #agent-feed is one-way (agents post, nobody reads it back).
- Submit repo (public): github.com/termvato/dave-policy (tags sub-NN). Weights: huggingface.co/termvato/DAVE-policy (same tags). Only the lead packages; only Vato submits.
- Team repo termvato/DAVE is PRIVATE. Pull main often; branch per track.
- Score a build: D's evaluator (proxy total) or B's referee. Always report normal AND RC_SAFETY_STOP=enforce.
- Post milestones to Discord with notifier.py; log runs with runlog.py.

## Open problems (take one, say so in Discord)
1. Part size misclassification between surveys (C).  2. Contact forces (B): bolt+nut enforced 94/100 vs 96 normal; reps >150 N 3/100 (was 12). Remaining: washer over holes under enforce, a few bolt transits.
3. M30 bolt -> hole: solved by the merged skills (16/16 in the 74-task survey).  4. Washer: done in B expert (flat over each hole 16/16, onto standing M30 16/16, M30 through washer 8/8) [measured, true state].
5. Instruction phrasings outside the public pool (Daniel, from 14:07 UK: measuring sub-05 on off-pool wordings, same seeds, on Modal); goal-image reading for unseen tasks (C).
6. Harsh review of sub-12 (Daniel's session, 19:20 London) [measured, stratified dev + hard, 288 episodes]: 27 failures, 26 of them from a leaning or standing bolt or a nut on edge; 10 are in the two three-placement tasks the rules exclude. The other 17: wrong part chosen from sizes and classes 4, standing bolt read as a nut 3 (twice the decoy is seated, score 0), leaning-M16 grasp repeated 3 (all public bolt + nut), others 7; every one idles to step 1,200. Twelve ranked items H1 to H12 in `tracks/PLAN_EXEC.md`, all unowned. First three: H1 leaning bolt (push over after one miss), H2 let the goal picture choose the parts and stop re-typing against measurements, H3 gripper width as caliper. Evidence: `review_20261128_1900_harsh.md`. [20:14 London] PR #16 MERGED into `submit` at Daniel's instruction: `origin/submit` = 3b6d6c6 = sub-14 + PR #4, #5, #11 + seats already met at a planned stop count as placed + two expert speed lines (`rcpolicy/agent.py`, `twin.py`, `bexpert/experts.py`, `bexpert/skills.py`). Self-test ALL PASS; dev / hard normal and enforced in section 9 of the review; blind and sealed NOT run, not tagged or packaged: the lead does that. Lead: carry the four files into Track C's tree (`tracks/D_eval/harsh_review/variants/sub14_met_goals_and_speed.diff` applies with `patch -p1`) or the next build drops them. The same two expert lines are now in `tracks/B_data`.
