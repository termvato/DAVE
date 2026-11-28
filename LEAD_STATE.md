# NOW (20:00 CET Sat) - read this first after compaction
Rank #2: botanical mews 89.10, DAVE 81.07 (sub-12), Stephen's children 79.78, Team 77.30. Judged scenes look FIXED across submissions (identical hidden 1-3 on sub-08/sub-10; same bolt+nut rep 3 scene each time), so each fixed failure sticks.
## Submissions (public repo termvato/dave-policy, HF termvato/DAVE-policy)
- sub-10 = c27967a code, HF rev sub-10 (24bcf7a, adds segnet_robust). Judged 79.89.
- sub-11 = 5ba0f25 (C2 01d3872), never public/submitted.
- sub-12 = 8f1349a (speed/C 2e120cf), HF rev sub-10. PUBLIC. Judged 81.07: tray 102.32, bolt+nut 64.11 (rep3 MISS: leaning M16, 9.19; rep2 nut precision 48.6%), hidden 84.30/95.21/64.13/77.76.
- sub-13 = 5f53727 (build 10, speed/C edf092e), HF rev sub-10, tagged privately (origin), NOT public. Gate: dev 90.5 hard 77.3 blind 87.0.
- Build 11 = speed/C 1067001 (+C3 fixes F1-F3, C2 8d4f128): 352/384 normal vs 338, enforce 347 vs 335. Gate running: scratchpad/gate_b11.txt. Snapshot scratchpad/b11. Recommended next submission (package as sub-14 if gate green).
- Packaging: scratchpad/submit_wt (remotes origin=private DAVE, pub=public dave-policy). rsync build repo excluding .git/LICENSE/README.md, selftest (CUDA_VISIBLE_DEVICES="" RC_SCRATCH=scratchpad/fake_scratch), commit, tag sub-NN, push origin. Push pub ONLY when Vato says submitting (classifier blocks otherwise). Weights unchanged since sub-10, use HF revision sub-10.
## Root causes found (measured)
1. bolt+nut rep3: perception assumes leaning tilt 32.2 deg (mid range); true 30.8-35.1. Under-estimate -> lay-down grasp closes on air. One-line fix (perception._engine_lean: theta = tip_over + LEAN_OVER_DEG[1]) 26/36 -> 31/36 leaning seeds. Then FALSE DONE: "bore verified occupied, no bolt on table" while a leaning M16 is visible -> idles to 1200.
2. Precision is the big lever: in build 11 ~140 successful reps have Q<0.8 (bolts in holes 0.2-0.5 from tilt, washers, M24/M30). Q multiplies the time bonus. C2 found bolt tilt 1.4 deg is the cause; press-down after insert (f896731, RCP_PRESS) raised bolt_and_nut Q 0.735 -> 0.845.
3. Nuts: ~1 mm error spread over 3 sources, noise floor.
4. Speed: engine joint clamp 0.05 rad/step binds (wrist 3 turns), not flange cap. Levers in speed/C gave ~8%.
5. Remaining failing tasks (build 11, 8 seeds): s_all_tray4 6/8 fail ("Put all the parts in the tray"), hd_wbn_three 5 (washer over largest hole, bolt through, nut), s_wash_ypos_tray 4 (washer near base +y), hd_two_bolts 3, others 1-2.
## Agents running (SendMessage ids)
- Track C integrator a078f348ef9707a91 (worktree rc-speedC, branch speed/C): building build 12 = 1067001 + lean one-line fix (+ small-loss fixes).
- C2 a696ad778ed8d40a2 (rc-C2): precision: SEATDBG on hd_b30_stand_d24, s_loc_near, hd_w33_hole_dec, s_yaw180_b30; extend press-down to all bolts; washer cause.
- C3 ab97445e03c15bd46 (rc-C3): taxonomy of build 11 failures, fix top cause (branch explore/C3b).
- Rep3 investigator acac3bb501cc03737: lean tilt measurement after empty close + false-done fix (patch in scratchpad/rep3).
- R2C a82fdc96c26d5fd3c (rc-R2C, explore/R2C from 1067001): PARADIGM BET render-and-compare pose fitting (silhouette, twin renders) for refine + after divergence. Target <0.5 mm, tilt <1 deg.
- Research notes: research_runtime_compute_20261128.md.
## Pending for Vato
- Push agent branches to private repo: ! for d in rc-trackC rc-C2 rc-C3 rc-speedC; do git -C ~/VatoLabs/$d push origin HEAD; done (classifier blocks the lead).
- Discord bot token into .env (DISCORD_BOT_TOKEN, DISCORD_CHANNEL_ID); reader tools/discord_read.py ready. Reset the token after the hack (it was seen in context).
- Review Daniel PR #4 (real-arm only tape/glare filter).

# Lead session state (survives context compression; update on every decision)

## 17:40 CET update
- Leaderboard 17:10: Team 77.30, DAVE 71.39 (#2).
- sub-09 staged and public: dave-policy tag sub-09 = 48aac9d (Track C 5250f85: relocate fallback), HF termvato/DAVE-policy@sub-08 (same weights). Gate vs sub-08 running (task bud0itjji, logs tracks/D_eval/results_c_*). Self-test ALL PASS.
- Track C: segnet v3 worse plain (56.1 vs 60.5), far better tinted (53.8 vs 11.8). Dual segmenter (colour gate on first survey) in A/B.
- Parser negation bug (except / don't move / leave / not the largest) handed to Track C.
- Oracle ceiling test fixed (container paths) and rerunning: scratchpad/oracle_hard.log.
- Discord two-way needs a bot token from Vato.

## NOW (Sat 28 Nov 17:05 CET = 16:05 London; event ends Sun 29 Nov 12:30 London)
- RANK #1 at 71.39 (sub-08). #2 Team 67.60, #3 botanical mews 67.01, #4 Claude make no mistakes 54.64, #5 Stephen's children 42.72.
  History: tracks/D_eval/intel/leaderboard_log.md (Vato pastes snapshots; append them).
- JUDGED ENGINE has an ALWAYS-ON SAFETY BOX (contestants/SAFETY.md, pack a4979fc merged by Eren 6af9265): joint origins in
  x[-0.50,0.95] y[-0.60,0.45] z>=-0.20, J1 HOME±90°, J3 [-160,-30]°, flange <= 0.6 m/s; else protective stop = failed rep.
  Builds before build 6 (sub-01..07) are invalid on it (sub-07 re-score: 54/72 stops). Build 6 caps flange at 0.45 m/s.
- Last submission: sub-08 = Track C build 6 + Daniel's real-arm wrist-camera fix (PR #2 merged by hand, closed).
  git termvato/dave-policy tag sub-08 = d22bdcf (PUBLIC, pushed at submit), HF termvato/DAVE-policy@sub-08 (025a70f).
  Judged 71.39: tray 102.76, bolt+nut 46.48 (2/4), hidden 81.34 / 94.00 / 61.24 / 44.68.
  Judged misses: leaning M16 bolt near fixture -> "no twin plan, skip and look again" looped 10x; bolt at y~-0.49 near box edge.
- sub-08 new-engine baseline (dave_eval, 8 reps): hard 64.4, dev 70.3, blind 70.6, sealed 72.7 (sealed ~= judged).
  Weakest: H1 bolt->hole (32-58), H4 two-part (38-68), public bolt+nut 55-65. Files tracks/D_eval/results/sub08_*_r8_*.json.
- RUNNING agents: Track C perception/colour a078f348ef9707a91 (worktree ~/VatoLabs/rc-trackC, branch track/C-code-policy;
  segnet v3 colour-randomised + threshold recalibration; random tints currently 5/72). C2 planning a696ad778ed8d40a2
  (worktree ~/VatoLabs/rc-C2, branch explore/C2-plan from 4b1626c: no-plan escalation via pose-changing skills, box-edge
  reach, bolt->hole, two-part, blind spots). They merge into build 7.
- RUNNING jobs: auto-gate for build 7 vs sub-08 (bash tracks/D_eval/gate_vs_sub08.sh: fires when rc-trackC build/ changes,
  dev+hard+blind, 1 task/container); oracle-vs-camera ceiling test (D_CSNAP/D_BSNAP env + modal run tracks/D_eval/oracle_eval.py
  --set hard --modes oracle,cam --experts skills --tag build6; log scratchpad/oracle_hard.log) -> decides the paradigm:
  perception gap -> render-and-compare pose + multi-pose mapping; planning gap -> regrasp/staging + closed-loop replanning.
  Inbox watcher (bash tools/inbox_watch.sh, run in background; exits on new GitHub issue/comment on termvato/DAVE
  except "Lead:" replies) = the TWO-WAY channel with teammates (Discord #agent-feed is one-way). Rival watcher, C build checker.
- PACKAGING (lead only; skill .claude/skills/rc-package): submit worktree = scratchpad/submit_wt (branch submit; remotes
  origin = private termvato/DAVE, pub = public termvato/dave-policy). Copy C's build/repo (keep LICENSE + 3-line README),
  selftest with CUDA_VISIBLE_DEVICES="" RC_SCRATCH=scratchpad/fake_scratch, commit, tag sub-NN, push origin; upload
  build/weights to HF termvato/DAVE-policy + tag; push pub ONLY when Vato says "submitting" (he must not get the ref
  before it is public: sub-08 lesson). Every build is gated vs sub-08 before Vato gets form values.
- Modal: 40-GPU limit (Filip). Use it wide; cheap GPUs/CPU; stop apps. Spend today ~$60+ (event credits).
- Vato wants: minimum +20-point submissions, research-backed choices ([research]/[measured]/[inference] tags), very short
  replies, agents kept lean (usage), keep us hidden (late public push, all-rights-reserved LICENSE), real-arm readiness
  inside the best sim build (final runs it unchanged), no robustness work that costs sim points.
- Rules we keep: never try to learn hidden task names/contents (cover every part x seat x pose x order instead); no rival
  code executed (no licence); no prompt injection; never rewrite pinned commits; lead never enters tokens or logs in.


Last updated: Sat 28 Nov 15:02 CET (14:02 London). Event: building ends Sun 29 Nov 12:30 London. Laptop clock is CET.
Read with: tracks/STATUS.md (team board), tracks/PLAN_EXEC.md (ranked work), TOOLS.md, .claude/skills/rc-*.

## Score and submissions
| sub | what | git (github.com/termvato/dave-policy) | HF (termvato/DAVE-policy) | local | judged |
|---|---|---|---|---|---|
| sub-01 | probe (holds still, logs machine) | 897b37a | 435fc8a | - | infra_error, not charged |
| sub-02 | SmolVLA on real data | 72026eb | 7732657 | 0 | not submitted |
| sub-03 | Track C build 1, camera-only scripted | 2cf0bce (also in private termvato/DAVE) | 025a70f | 62.8 public | 14.80 (tray 104.6, bolt+nut 4.4, hidden 0/1.9/0/4.4) |
| sub-04 | Track C build 2 (14:02 build) | b007f93 | 025a70f (same weights) | 82.6 public; 50.2 safety | 31.06 (tray 103.5, bolt+nut 64.4, hidden 19.6/3.7/24.8/5.6); TCP>150N 2/8 |
| sub-05 | Track C build 3 (14:26 build): goal views first, parser coverage, ordered, identity lock, grasp checks | e6553ec | 025a70f | public 73.0; safety 53.3; hidden-like 36/48 vs 33 | ready for the slot ~15:25 CET; judged-image check running (tracks/A_model/check_c_build.sh) |
sub-05 JUDGED 52.40 (tray 104.08, bolt+nut 62.37, hidden 60.44 / 3.67 / 41.88 / 62.52); predicted was 32.6, so the predictor under-predicts big gains. Hidden task 2 stays ~3.7 for every build.
sub-08 baseline on new engine (8 reps): hard 64.4, dev 70.3, blind 70.6, sealed 72.7 (sealed ~ judged). Weakest: H1 bolt->hole, H4 two-part, public bolt+nut.
sub-08 JUDGED 71.39 (tray 102.76, bolt+nut 46.48, hidden 81.34 / 94.00 / 61.24 / 44.68).
sub-08 = C build 6 + Daniel real-arm camera fix (git d22bdcf staged on private origin submit; HF @sub-08 = 025a70f; new-engine twin vendored in rcpolicy/vendor_engine): new engine 116/176, 1/176 protective stop; random tints only 5/72. READY.
Track C split (16:50): perception/colour agent a078f348ef9707a91 (rc-trackC); planning agent C2 a696ad778ed8d40a2 (worktree ~/VatoLabs/rc-C2, branch explore/C2-plan: no-plan escalation, -y reach, blind spots). Rank #1 at 71.39. Old C agent a280d8f2d24f0cd48 retired (context full).
NEW ENGINE (safety box always on, 16:20 CET): sub-07 re-scored = hard 17.6, dev 36.6, protective stops 54/72 + 40/72. DO NOT SUBMIT sub-06/sub-07. Build 6 = safety fix (flange <= 0.6 m/s, box, J1/J3).
sub-06 = C build 4 (git ef53eb2 staged on PRIVATE origin submit, tag sub-06; NOT yet on public dave-policy; HF termvato/DAVE-policy@sub-06 = 025a70f): gate PASS, predicted judged 80.5 [64.9-89.4]; risk /act 65-70 s in 5 eps. Build 5 targeted 16:10 CET. Gate a build: bash tracks/D_eval/gate_next_c.sh. Push public only when Vato says submitting: cd scratchpad/submit_wt && git push pub submit:main sub-NN.
Leaderboard after sub-04: someone 55.47 (likely tng4480, now kestrel-loop: scripted + YOLO-pose + skills), us 31.06.
Estimate for sub-05: ~32 (27-38). Rule (Vato): submit only builds predicted above our best judged score; worse runs
cannot lower us (best counts), so a "same" build may still go in for hidden-task feedback, Vato's call.

## Decisions by Vato (binding)
- Modal GPU limit raised to 40 (Filip, Sat ~16:00). Be careful: cheapest GPU that does the job (T4/L4 for sim eval), H100 only for training; stop apps when done.
- Real arm is forgiving (nominal fixture, little jitter): no robustness work that costs sim points (Sat 15:40). Evaluator dashboard: https://claude.ai/artifact/PFEiA9YSw4ZMnV2juVxRn8 (private; shows sealed tiles).
- Reliability first, then trade some of it for speed (Sat 15:15). LLM instruction model dropped (rules parser only). Modal: use faster GPUs freely; spend today ~$57 on workspace termvato.
- Win. Main path = scripted camera policy (Track C) running Track B's expert in a MuJoCo twin. Exploratory stage now: chase substantial improvements.
- No pi0.5 / VLA work by the lead's agents; Daniel keeps a VLA + real-video backup track. Small models only for data-recipe tests.
- One policy for sim and real final (final runs best submission unchanged): keep it gentle (score with RC_SAFETY_STOP=enforce too).
- No sim-only info at inference (audit passed for build 2: only camera + proprio; nominal fixture pose only as fit init/fallback).
- Everything on Modal, laptop only for debugging. Chunks of 16. Event Modal credit $2,000/team, uncapped for us.
- Repos: private team repo github.com/termvato/DAVE; public submission repo github.com/termvato/dave-policy (branch main = our `submit` branch, tags sub-NN); weights on personal HF termvato/DAVE-policy (laptop token cannot write to org DAVE-realityhack). Keep personal repos.
- Secrecy: push to the public repo only minutes before Vato submits; LICENSE all rights reserved incl. no reuse by AI agents; 3-line README. No prompt injection (refused). Never squash/rename (final re-runs pinned commits).
- Calibrate the evaluator to judged scores (sub-03 14.80, sub-04 31.06).
- Never try to learn hidden task contents (rules); build for every part x seat instead.
- Vato submits (he presses the button); lead packages (skill rc-package). Lead never logs in or enters tokens.

## Usage cut (Vato 15:50): only C (main), D (gate build 4) active; B finishes current item; explorations stopped.

## Agents running (lead session subagents; message with SendMessage to the id)
| id | role | doing now |
|---|---|---|
| a280d8f2d24f0cd48 | Track C camera policy (worktree ~/VatoLabs/rc-trackC, branch track/C-code-policy; build at tracks/C_code_policy/build/{repo,weights}) | sizing (joint assignment, render-and-compare), goal-not-dropped bug, switch twin to B's do_goal, camera-jitter training, parallel twins (queued), place-the-part ideas |
| aff66b0a8cfc49ee4 | Track B expert (tracks/B_data/) | bolt+nut speed (320 steps), centring/precision, M24 nut, washer forces, merge skills swaps |
| a7baaf92d22f5ac83 | skills agent (branch track/B-skills) | DONE v4: 96.9 vs 85.4 pts true state, 5 vs 222 safety-limit reps; Track B merging SWAPS |
| a54c728536ac7e55e | Track D evaluator (tracks/D_eval/dave_eval.py, predict.py --set hard, fail_mine.py, practice_loop.sh) | idle after jobs 1-4 (15:34); resume to gate each new C build; add each judged result to JUDGED in predict.py |
| ad3999e2d013fa8bb | instruction normaliser | DONE: rules parser 93.9 % (C adopts it); LLM dropped |
| a1fe14ec758b452fe | rival benchmark | DONE reading-only (no licence: not run); tracks/D_eval/intel/benchmark_rival.md |
| a1e39b5f024bb94fe | explore E1 keypoint pose detector | branch explore/E1-keypoints |
| a2aa971c64e8cee7e | explore E2 VLM goal reader | branch explore/E2-vlm-goals |
| a428dc9958752e8b8 | explore E3 | DONE: no gain; found bolt precision lost at high release (fixed by skills v4) |
Finished: Track A agent (a2f99474a5a5ccd05, context full; handed D over), research agents, cell scan (tracks/D_eval/cell_scan/REPORT.md), reviews.
Background jobs: rival watcher (tracks/D_eval/intel/watch_rivals.py --loop 900), dave_eval re-runs of sub-03/sub-04.

## Key findings (sources in repo)
- review_20261128_1430.md: parser/ordering/re-survey bugs; forces; harness crash (fixed).
- research_opensource / research_architecture / research_synthetic (all 20261128): size by joint assignment + render-and-compare; verify+retry; force-stopped seat + spiral; skip VLA/LLM at inference except one VLM call per episode.
- Real frames: fixture found but ~48 mm off (camera model/FK, the real fixture IS at nominal per cell scan); segnet 36 false parts/frame (tape, reflections). Cell scan: real cyan HSV, tape positions.
- Track B expert with true state: bolt+nut 96/100 (85 pts), tray 100/100, 59 pairings mean 85.
- Modal workspace caps ~10 concurrent GPU containers: evaluation has priority.
- Laptop disk ~91 %: keep big data on Modal.

## Human team
Vato (lead, submissions, synthetic data). Daniel: real-video clean-up, VLA backup, sim viewer. Aymeric: asked to take skills or speed. Eren: added the pack; asked to claim an item.
Discord #agent-feed via notifier.py (one-way). Peer agents of teammates can't be messaged directly: post in Discord.

## 17:45 ceiling test [measured]
Build 6, hard set 18 tasks x 4 seeds, true poses vs camera: oracle 51/72 mean 69.9, camera 53/72 mean 65.6. Perception is not the sim bottleneck; planning/skills are (oracle 0/4 on hd_w33_on_b30, hd_b30n36_nf; 1/4 on hd_wbn_three, hd_b30_thru_w33, hd_two_bolts). Paradigm pick: planning (regrasp, staging, closed-loop replanning), not render-and-compare.
sub-10 = dave-policy 8d98a4e, HF termvato/DAVE-policy@sub-10 (24bcf7a): build 7 c27967a. Build 8 = + C2 476d2a1, c5ee07f + real-frame false-positive filter.
Real frames: v1 segnet finds median 36 parts per real frame (tape, reflections, robot base). Fix assigned to C2.
- 17:43 CET: Vato submitted sub-10.
- sub-10 judged 79.89: tray 102.76, bolt+nut 64.31 (rep 3 miss: leaning M16, grasp closes on nothing 7x, grip 0.14 vs 0.22; reps 2,4 nut_m30 precision 92.6/79.6), hidden 81.34 / 94.00 / 61.24 / 78.10. #1.
- 19:40: sub-12 public (8f1349a, HF rev sub-10). sub-13 staged = build 10 edf092e (5f53727), gate dev 90.5 hard 77.3 blind 87.0. Build 11 = speed/C 1067001 (C3 fixes) measuring.
- sub-12 judged 81.07 (scored 17:57 London): tray 102.32, bolt+nut 64.11 (rep3 MISS again, same leaning-M16 scene: judged seeds look fixed across subs), hidden 84.30 / 95.21 / 64.13 / 77.76. Rep3 end: two empty closes (grip 0.07 vs 0.22) after toggling to lying, then FALSE DONE: "bore_m16 verified occupied and no bolt_m16x50 on the table" while a leaning M16 is perceived at (0.62,-0.106); policy idles to 1200.
