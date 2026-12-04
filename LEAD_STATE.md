# NOW (00:10 CET Sun 29 Nov = 23:10 London Sat). READ THIS FIRST AFTER COMPACTION
- Rank #4: botanical mews 91.87, Reaper Chicken.Co 89.14, Team 86.98, DAVE 84.81 (sub-20), Stephen's children 84.18.
  OUT OF THE REAL-ARM TOP 3: need about +2.2. Building ends Sun 12:30 London (13:30 CET).
- Judged: sub-20 84.81 (tray 102.28; b+n 86.37; hidden 83.41/95.19/65.67/82.29).
  sub-21 84.77 (same, hidden 3 65.43): task-3 speed search off changed nothing -> fast plans are NOT hidden 3's cause.
  NOTE: sub-21's RCP_VERIFY / RCP_PUSH do not exist in the code; only SPEEDSEARCH=0 took effect.
  b+n reps (sub-21): 465/562/604/506 steps, Q 98.2/92.6/100/100 ("limited by nut_m30 position").
  The first plan starts at step ~103-106 (survey 26, fixture close look 26, bolt look 18, nut look 12+).
- WHERE THE POINTS ARE: hidden 3 one failed rep (~+3.5 if fixed, cause unknown). Multi-part speed: b+n, hidden 1, hidden 4
  take ~500 steps; at ~300 each would score ~92 (~+4 total). Expert alone (true state) on b+n: 451 steps, of which
  ~150 = re-grip of a standing/leaning bolt (grasp, lay down at 50 deg, push over (4 of 4 scenes), re-approach,
  grasp again). 24% of expert steps are waits (hold:grasp, servo:insert, settle:grasp, lay-down/push holds).
  Slowest local tasks: s_all_tray4, c2_lean16(e), hd_bn_dec/var, hd_two_bolts, s_three_bolts, s_b24/b30_leaning.
- PUBLIC tags on termvato/dave-policy: sub-17, sub-19, sub-20, sub-21 (8b9a61a). Weights always HF rev sub-10.
- TESTED TONIGHT AND DROPPED (48x8 vs build 17; one run differs by about +-2 finishes per 144 scenes, Dan):
  incoming 01+03 (b24: mean +0.4, -2 finishes), 6/10 perturbed twins (RCP_ROBUST_K), RCP_MEMORY+FIXER_PRE
  (worse than its 4-rep control), distance speed profile SKP_PROFILE_K (k=8 +1.3 on seeds 0-7 but +0.6..0.8 and
  -3/-4 finishes on fresh seeds 8-15; k=4 and k=16 broken; MINV variant worse), near-part speed sweep (speed search
  already tunes those knobs at runtime -> manual sweeps change nothing), RCP_IDLETRIM (never chosen, steps unchanged),
  RCP_LIVE closed-loop expert (BROKEN: 335/384), RCP_PLACEFIX (neutral), RCP_CKTRUST (bolt keeps twin pose after a
  checkpoint: neutral; for nuts it hurt precision), lay-down tilt SK_LAYTHETA 65/80 (worse), SK_BLEND (no corner
  settles in transits, expert alone: -1.5..-3 % steps, not gated). Isaac Sim / GPU twins: declined (wrong target).
- CONCLUSION: policy-layer knobs are exhausted. The remaining speed is in the EXPERT SKILLS (tracks/B_data), which is
  what botanical spent their last hours on. Briefs for Devin (Vato drives Devin) A-D in this file's history / chat:
  A place-lying lay-down (no push-over; ref kestrel-loop lay_down + pick_side_bolt), B gripper waits (lift when grasp
  opening is stable, no servo settle on tray drops), C continuous transit retime (ref botanical _stream_retime),
  D nut pocket pre-release settle skip + quick topple grasp. Dan asked on issue #22 (with the kestrel reference).
- RIVALS (organisers OK'd reading/reusing public code). Nobody near the top runs a VLA.
  botanical mews (#1): github krishnanefx/reality-check-hack-2026 (many Devin branches), HF Stanleyhoo1/rc-scripted
  (scripted planner + perception model.pt + domain.pt). Tried Stanleyhoo1/rc-smolvla and cheongbowen07/pi05-rc-stock
  at ~13:50 then dropped them. Last hours: speed micro-cuts (continuous retime, tray drop without settle, M30 nut no
  pre-release settle, gripper wait knobs, bolt first on public fixture task, topple without separate look).
  Team (#3): HF Shawn404/realitycheck-policy: OpenCV random-forest part masks + small ONNX net, classical.
  Reaper Chicken.Co (#2): HanshangZhu/reality-check-policy is only the starter; real repo not found
  (members Martin Chan, Kevin/XZY). tng4480/kestrel-loop (team unknown): leaning-bolt top-down/side grasp, place-lying.
  Clones in /tmp/claude-1000/rivals/.
- 00:25 CET UPDATE: sub-22 PUBLIC (a430531, stripped) = explore/S22 505a37c; Vato submitting it. Judged result pending.
  DEVIN WORKS via issues: an issue CREATED with label `devin` does NOT trigger; remove + re-add the label fires it
  (devin-ai-integration acknowledged #24 at 23:23 London). #25-#27 relabeled 00:25. Results arrive as issue comments/PRs.
  Side-view net: neutral on both seed sets -> dropped, no new weights. Vato: slow down Modal (gates only for real candidates).
  NEXT BUILD (sub-23 candidate): rc-S22 explore/S22 + incoming 01 (heavy-bolt turn only, in /tmp/claude-1000/bsnap_s22),
  03 rule parser, 05 generic-noun parser fallback (Dan PR #28: the real final's "Move the object ... into the tray" now
  gets a goal; 249 wordings unchanged). Gate `s23` (seeds 0-7) running: logs /tmp/claude-1000/sp/ev_s23_e{0,1}.log,
  compare with build 17 373/87.83, 369/87.03 (4 stops). If it holds: package b27 from b26s base + rc-S22 HEAD rcpolicy +
  bexpert from bsnap_s22, strip, selftest, stage sub-23, push only on "give 23".
  Dan/Codex open real-arm risk (#18): real gripper reading scale (0.80 open) vs twin grasp checks could retype M30/M36 nuts.
- THE BIBLE (Vato, 29 Nov; memory public-release-bible): 1) push a sub tag public only minutes before Vato submits, best
  build in the last slot; 2) public repo = package only (research, tools, branches stay private in termvato/DAVE);
  3) every public build stripped: `python3 tools/strip_public.py <bNN>/repo` (comments + docstrings, not vendor_engine),
  then selftest (stripped b26s replayed identical to b26 on 3 real episodes); 4) no results or approach in public places.
- STAGED: sub-22 = b26s (stripped) in submit_wt, tag local only. Code: explore/S22 505a37c = explore/REAL (b23) + task 3
  RCP_MEMORY=1+RCP_FIXER_PRE=1 (memory created per task on first use). Push on Vato's "give 22".
- DEVIN: issues #24 (A place-lying lay-down), #25 (B gripper waits), #26 (C continuous transits), #27 (D nut settles)
  with label `devin` start Devin sessions; results come as PRs / issue comments -> land via tracks/incoming, gate.
  Webhook secret was pasted in chat: never stored or used; Vato rotates it after the hack.
- SIDE NET: explore/S22 + commit "Side-view segmenter" (sidecam.side_net, RCP_SIDENET_PATH, RCP_SIDENET_ONLY). Gates
  `side`, `sidef` (seeds 8-15), `sideo` (side net only) running. If it wins: weights need segnet_side.safetensors in a
  new HF revision (Vato uploads just before submitting, per the bible).
- CANDIDATE BUILDS:
  b23 (scratchpad/b23, branch explore/REAL cd041d9, pushed to origin) = sub-20 code + Daniel's real-arm fixes (04) +
  real-arm switches (REAL_FLAGS_DEFAULT turns SIDECAM, MV2, GOALSIDE, R2C, RETARGET off when the real arm is detected;
  the fixer may not re-enable them). Sim-neutral (gate 373/368). Real replay (tracks/D_eval/real_replay.py, 6 organiser
  episodes): 0 errors, side phantoms 5/6 -> 0/6. THIS IS THE BUILD TO HAVE IN FOR THE REAL-ARM FINAL. Not yet pushed public.
  b25 (scratchpad/b25) = b24 + speed profile k=8: DO NOT SHIP (fresh seeds lost finishes).
  explore/B24 (rc-B24) = explore/REAL + incoming 01, 03 + RCP_ROBUST_K + RCP_CKTRUST (all default off/neutral).
- Real arm audit (open loop, 6 real episodes): ep30 hex nut missed (read as M30 bolt), phantom M16 bolts along an edge in
  ep75, extra phantom bolt ep0/60. Real-data segmenter justified; real labels are the blocker. Codex (Dan's Claude) is
  taking the real-arm reach-target audit on explore/REAL (issue #18).
- Scans (Vato's Drive, data/scans/, 4 Stray Scanner phone LiDAR captures) = the same ones Aymeric registered in
  photoreal/measured/lidar_registration_metric.json (~2 cm, anchored on the right camera): not good enough for side
  camera metric use. Side cameras stay off on the real arm. Aymeric (HF m-ric) added to the DAVE-realityhack HF org.
- Side-view segnet trained: /vol/segside/segnet.safetensors (bolts IoU 0.89-0.97, nuts 0.65-0.85). Not wired in.
- Tooling added: tools/incoming_apply.sh (apply tracks/incoming before each gate), tools/discord_read.py now shows
  teammates' webhook posts (DISCORD_SKIP), /tmp/claude-1000/sp/run2.sh (SEEDS=8-15 for fresh seeds, PER for reps),
  expert env hooks in /tmp/claude-1000/bsnap: SKP_<P field>, SKP_PROFILE_K/VMAX/MINV, SK_LAYTHETA, SK_BLEND (defaults
  unchanged). /tmp/claude-1000/phases.py and idle.py profile expert steps per phase / wait.
- Discord bot works (dave-lead, #agents channel). Vato must reset the bot token after the hack.
- NEXT: get Devin on briefs A-D; merge what lands via tracks/incoming and gate (judge on mean + paired scenes, two seed
  sets, not finishes alone); push b23 public as the real-arm-safe base; each free slot = a task-3 rescue bundle
  built from switches that EXIST (check with grep before staging).

# NOW (22:20 CET Sat 28 Nov). READ THIS FIRST AFTER COMPACTION
- Rank #2: DAVE 84.81 (sub-20), botanical mews 90.92, Team 84.45. Building ends Sun 13:30 CET (12:30 London).
- Judged history: sub-17 84.06, sub-20 84.81 (tray 102.28, b+n 86.37; hidden 83.41/95.19/65.67/82.29).
  Hidden 1-3 barely move across builds. Hidden 3 has at least 1 fully failed rep (65 < 70), the main gap.
  Local 48x8 gains transfer weakly (+13/384 locally gave +0.75 judged).
- PUBLIC tags on termvato/dave-policy: sub-17, sub-19, sub-20 (ff0a52a = build 17 = rc-MV2 5faa6dd). Weights always HF rev sub-10.
- STAGED, not pushed: sub-21 (submit_wt 8b9a61a) = sub-20 + task "3" only: RCP_VERIFY, RCP_PUSH, no speed search
  (rc-T3 branch explore/H3 1407a7a). Vato said "we have time, keep working": push only on "give 21".
- Build 17 flags, defaults in rcpolicy/policy.py BUILD_DEFAULTS: SIDECAM, EPMEM, RETARGET, R2C (refine), FIXER, MV2, GOALSIDE.
  Per-task switches: agent.py TASK_FLAGS_DEFAULT / RCP_TASKFLAGS="3:K=V+K=V".
- 48x8 reference: build 17 (mv2b) 373/384 87.83 normal, 369 87.03 enforce, 4 stops. Jsons in rc-MV2/.../data/eval_mv2b_e*.json.
  Compare with `python3 tools/evsum.py base.json cand.json`. Run: `DIR=<worktree> bash /tmp/claude-1000/sp/run.sh TAG flags`.
- Packaging: scratchpad bNN = b14 copy, with rcpolicy taken from git archive of the commit PLUS vendor_engine and bexpert copied
  from b14 (they are not in git!). Then rsync into submit_wt, selftest, commit, tag, push pub only on "give NN".
- RUNNING:
  - Modal side-view segnet: gen segside (20 containers) then H100 train 30 min.
    Logs /tmp/claude-1000/sp/gen_segside.log and train_segside.log. Output /vol/segside/segnet.safetensors (volume rc-trackc).
    Next: wire it in as a side-only segnet = a weights change, so it needs a new HF revision.
  - MV2 agent (afc6198db4539f5e0) waiting on background work.
- Agents finished or stopped: C2, C3, R2C, MEM, Track C, MV, FIX (ae458d2144735d39b), LLM (no-go).
- Eren: HF dataset DAVE-realityhack/eren-beta-sim-t1k (957 demos, 3 cams + goal views). Masks and poses requested on issue #12.
  Aymeric scans requested on #13. Daniel issue #16 = met-goals + speed patch (not yet tested on build 17).
- Organisers: the only constraint is no internet (memory allowed). Modal reserve: keep about $50 (balance unknown).

- sub-14 judged 82.11 (rep 3 still missed; fix in build 12)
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
- Research notes: docs/research/research_runtime_compute_20261128.md.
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
Read with: tracks/STATUS.md (team board), tracks/PLAN_EXEC.md (ranked work), docs/team/TOOLS.md, .claude/skills/rc-*.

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
- docs/reviews/review_20261128_1430.md: parser/ordering/re-survey bugs; forces; harness crash (fixed).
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

## 20:20 CET Sat
- Modal was disabled about 20:05 and re-enabled by Vato about 20:20. Spend today is about $437; balance unknown.
- sub-15: build 12, speed/C 8531d35. Submit worktree commit 86fd35a, local tag only, NOT pushed. Waiting for Vato's "give 15". Local paired check clean (b+n 3/4 -> 4/4).
- Build 13 = 19a5228: 12b (SEATC, placed-set guard RCP_PLACEDG) + C2 centre and bolt seat bias (17971fc). Next is its 48x8 on Modal. This is the sub-16 candidate.
- Agents:
  - MV (ae809095158590a1d): side cameras plus per-episode memory.
  - C2: precision buckets of the 112 successful reps with Q < 0.8.
  - C3: verify-then-act plus the canonical-state funnel.
  - R2C: retarget, stacked on RCP_CENTRE.
- 20:42 sub-16 staged: build 13b 86afd88, submit commit 824da6a, local tag, not pushed. 48x8: 351/384 normal (81.43), 351/384 enforce (81.37), Q 0.832. Beats sub-15 (352/347, 81.15/80.14).
- 20:50 sub-17 staged: build 14 844a899, submit commit 2777e95, local tag, not pushed. 48x8: 353/384 normal (82.21), 351/384 enforce (81.80), Q 0.853. Best so far; supersedes sub-15/16.
- 20:55 sub-17 PUSHED public (tag sub-17 = 2777e95), on Vato's 'give 17'.
- 21:07 sub-18 staged (local tag): build 14 + side cameras only for task_id 3 (explore/T3 75bd9c3). Experiment: hidden 1,2,4 and public must stay identical to sub-17.

## PROTOCOL: integrate and ship (22:40 CET Sat)
1. Each feature is an off-by-default flag on its own branch, with a 48x8 normal + enforce result against the current best.
2. Run `python3 tools/evsum.py base.json cand.json`. Promote only if: successes >= base, mean > base, and enforce stops not above base +1.
3. Integration worktree is rc-T3 (branch explore/T3). Merge the winners there and set their flags in policy.py BUILD_DEFAULTS. dev/run.py does NOT import policy.py, so pass the same flags with --extra in run.sh.
4. Launch: `DIR=~/VatoLabs/rc-T3 bash /tmp/claude-1000/sp/run.sh bNN <flags>`.
5. Package: copy scratchpad/b14 to bNN, overwrite rcpolicy from git show HEAD, rsync into submit_wt, selftest, commit, tag locally. Push to pub only on Vato's "give NN".

Build 15 = cc11d5a: build 14 + MV (sidecam+epmem) + R2C B2 (refine + retarget, seat bias off under retarget). 48x8 tag b15 running.
Measured inputs: mv14 359/384 (83.44) normal, 354 (82.38) enforce but 5 tcp_force stops vs 3. R2C B2 353 (83.15), Q 0.898. B2b (bias on) worse: 350, 82.58.
- 21:53 sub-19 staged (local tag): build 16 = rc-FIX 97c2c41. 48x8 fixL: 360/384 84.62 normal, 358/384 84.13 enforce (4 stops, all also in b15). b14: 353 82.21 / 351 81.80.
- 21:59 sub-19 PUSHED public on Vato's 'give 19' (tag sub-19 = fe7746d).
- 22:04 sub-20 PUSHED public on Vato's 'give 20': tag sub-20 = ff0a52a, build 17 = rc-MV2 5faa6dd. 48x8: 373/384 87.83 normal, 369/384 87.03 enforce (4 stops, same as b16).
- 22:14 sub-21 staged (local tag, 8b9a61a): sub-20 + task 3 only: RCP_VERIFY, RCP_PUSH, no speed search (rc-T3 explore/H3 1407a7a).
