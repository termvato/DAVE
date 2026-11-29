# How to train the policy: wide research pass and ranked four-track plan (27 Nov 2026)

Nine research agents (raw reports in `research_raw_20261127/01..09_*.md`, each with source URLs and dates), my own
checks of local code and the organisers' repo, one paid test (H100 latency), and a fresh reviewer agent that re-read
the key numbers on primary sources (`research_raw_20261127/10_review.md`); its corrections are applied below and the
ones that touch code or the organisers' repo were re-checked by me. Tags: [read] checked on a primary
source (by me where it says "checked by me"), [snippet], [community report], [inference]. Reddit and X could not be
reached (fetches blocked, the browser extension was not connected); the community evidence below comes from about 40
GitHub issue threads, Hugging Face cards, Discourse threads and blogs instead.

## 1. Things that change the plan most

1. **The organisers' public repo defines the real-arm contract, and it differs from the sim brief** (checked by me,
   `research_orgrepo_20261127.md`). `POST /act` gets ONE top 640x480 camera, joint state, gripper opening, EE pose and a
   `task_id` ("hidden" for hidden tasks). No instruction text, no goal image. Reply: joint deltas, each clipped to
   +-0.05 rad per 50 ms (max 1 rad/s), gripper opening 0..1, or a chunk of up to 16 steps. Newest code: 600-step (30 s)
   episodes, 45 s wall budget, so all inference pauses together must stay under ~15 s. Added after review, all
   checked by me in the repo: `ACT_TIMEOUT = 100 ms` (`crates/policy-runner/src/policy.rs:11`; a slow reply is
   retried with the same step), `MAX_TRACKING_ERROR = 0.25 rad` (`episode.rs:23`; the episode fails if the command
   runs 0.25 rad ahead of the measured joints, e.g. pushing against a blocked insertion), and the one camera (Orbbec
   Gemini 336) is mounted on the WRIST bracket (`robot/gripper.urdf.xacro`); "top" is only the key name. Whether the
   SIM uses the same contract is the first question for Saturday.
2. **Plain fine-tunes do not generalise to new targets.** pi0.5 scores 93.8 % on LIBERO tasks but 0 % when only the
   destination in the instruction changes; training on that exact variant gave 90 % (LangGap, arXiv 2603.00592, Feb
   2026; 13 tasks, 260 episodes, confirmed by the reviewer). Training on one exact variant gave 90 %, but that is one
   task, 10 episodes, from a 3.75 % baseline; multi-task training on extra variants reached only 28 % on other unseen
   instructions. So hidden tasks must be covered by DATA (every part-to-slot pairing, orders, layouts), and even then
   generalisation to truly new combinations is weak. AnySlot (arXiv 2604.10432) marks the target in the image and
   reports ~90 %, but has no head-to-head against language goals [reviewer].
3. **Data variety beats model choice.** Analogue contests were won with scripted privileged-state data (MetaFine 2nd
   place: 19M-param policies from a scripted teacher, >2x the pi0 baseline; AI for Industry cable insertion: ACT on
   scripted episodes ~75 vs SmolVLA 40) [community report / abstract]. RoboCasa: 50 human demos 28.8 %, + 3000
   generated 47.6 % (authors' own) [read by agent]. RoboTwin 2.0: policies trained on clean scenes collapse under
   randomisation (pi0 46 -> 16 %, ACT 30 -> 2 %) [read by agent].
4. **Recipe bugs most teams will carry** (all checked in local LeRobot 0.6.2 by me or by two agents independently):
   - SmolVLA executes 50 actions open loop by default (`configuration_smolvla.py:29-30`); executing 10 gave 82.8 vs
     51.8 % in the paper's own ablation, and 15-23 points in independent paired runs (lerobot #4614, #2354).
   - Fine-tuning from a base checkpoint keeps the base's camera list (`policies/factory.py:304`, checked by me), so an
     added goal camera is dropped or rejected unless `input_features` is reset.
   - CORRECTED after review: the LR schedule is NOT stuck at 30k. `optim/schedulers.py:136-161` scales warmup and
     decay to `--steps` when steps < 30k (checked by me). Only runs LONGER than 30k keep a flat floor after 30k. The
     cool-down point still matters: one study found it added up to 31 points (arXiv 2611.12676) [read by agent].
   - bf16 weight storage: pi0.5 in LeRobot defaults to fp32 weights; the trap is the DOCUMENTED
     `--policy.dtype=bfloat16` flag, which drops the fp32 master copy (arXiv 2610.31859, authors' own: pi0.5
     LIBERO-Object 89.0 -> 97.7 %). SmolVLA ignores `--policy.dtype` and trains its expert in bf16, so it needs a code
     patch; the independent SmolVLA replication found only +3.4 points (95 % CI -2 to +9, lerobot #5099). For pi0.5:
     just do not pass the bf16 flag. For SmolVLA: patch only if time allows.
   - CLI default batch is 8 (`configs/train.py:133`, checked by me).
   - Padded action dims are not trained but are still integrated at inference (lerobot #5335; code path checked by
     me at `modeling_smolvla.py:325`). Effect on success not measured by anyone (unverified).
   - Offline load: SmolVLA fetches its backbone config/processor from the SmolVLM2 repo at init
     (`smolvlm_with_expert.py:90-101`, checked by me); GR00T fetches its tokenizer from gated Cosmos-Reason2-2B.
     Bundle these in our HF repo and test with `HF_HUB_OFFLINE=1`.
5. **Loss does not predict success** (openpi #1060: same loss, 0/150 vs 60/150; arXiv 2611.12676: lowest val loss at
   0 % success; BEHAVIOR post-mortems). Pick checkpoints only by closed-loop sim success, 50+ episodes each.
6. **Latency matters only if the scorer waits on the real-arm rules** (my Modal test, `RUN_LOG.md`): on an H100, one
   50-step chunk takes 161 ms (SmolVLA fp32, eager) and 192 ms (pi0.5 bf16, eager); 4 images vs 3 makes no difference;
   5 denoise steps ~95-110 ms. That is over the real runner's 100 ms `/act` timeout. Fix: answer from a cached chunk
   (compute the next chunk in a background thread while the arm executes the current one, so each `/act` returns in
   a few ms), plus compile or CUDA graphs (pi0.5 34 ms compiled on H100, independent study; GR00T 48.6 ms compiled,
   NVIDIA's own). If the sim pauses during inference, none of this matters for the sim score.

## 2. Claims from `research_prep_20261127.md` and `research_methods_20261123.md`, tested

| claim | verdict | evidence |
|---|---|---|
| SmolVLA: 20k steps ~4 h on A100 at batch 64 | confirmed as doc text; dataloader with 4 video streams is the real limit | 01 |
| SmolVLA VLM frozen by default | confirmed (connector too) | 01, `smolvlm_with_expert.py:152-160` |
| SmolVLA instruction capped at 48 tokens | confirmed, silent truncation | 01 |
| 4th goal camera "just works" | misleading: must reset input_features; no camera-ID embedding, so slot order must stay fixed; put goal LAST and always present (pi0.5 #5118 slot-shift bug) | 01, 02, 05 |
| No LeRobot policy has a goal slot | confirmed; no candidate model takes goal images natively | 03, 05 |
| pi0.5 full FT batch 64, 30k steps; LIBERO 97.5 % | misleading: the 97.5 % came from PI's LIBERO-trained checkpoint + 6k steps at batch 256 on 8xH100, 10 episodes/task | 02 |
| Expert FT beat LoRA 130/200 vs 4/110 (2610.37170) | numbers confirmed, but the "LoRA" was LeRobot's default tiny rank-32 q/v-only LoRA; full FT never tested | 02 |
| Community expert-only 1.7 % | confirmed (wsagi/Pi0.5-PickOrange), confounded by batch 8 and bf16 storage | 02 |
| `pretrained_path` resets n_action_steps to 50 | confirmed; every config field resets | 02 |
| pi0.5 fails without quantile stats | partly: fails loudly, but MEAN_STD works; real danger is degenerate q01 ~ q99 (losses 1e4-1e9) | 02 |
| "~3B is the sweet spot" points to pi0.5 | unclear: pi0, GR00T N1.x also ~3B; every report says data and recipe matter more than size | 02, 09 |
| MimicGen 66-82 % success on threading/assembly | contradicted: 66-82 % is GR1 humanoid pick-place; threading 22-51 %, gear assembly 7-47 %. Low generation success still trains good policies (8 % gen -> 76 % policy) | 04, 08 |
| Other-simulator data is small add-on, hurts on mismatch | partly contradicted: cross-scene sim data +31.5 points; misaligned cameras shrank gains but still beat none | 04 |
| Generative re-texturing breaks consistency | partly: appearance inconsistency costs 0-2 points, geometry 3.3; real blocker is cost (Cosmos ~10.8 min/episode) and a non-reproducing NVIDIA gain (IsaacLab #9033) | 04, 08 |
| SO-101 plateau at ~25 demos | true for pi0.5 on one task only; ACT climbs to 93 % at 100, pi0.5 on LIBERO 75 -> 94 % from 25 to 50 | 04 |
| Per-frame randomisation beats per-episode | confirmed for camera pose and background; for lighting, per-frame added ~0 over per-episode (lighting itself DID help over no randomisation on all 5 tasks); one sim-to-real paper, tiny camera range | 04, review |
| Co-training +38 % | correction: +37.9 percentage points (45.3 -> 83.2 %) | 04 |
| Temporal ensembling 0.00 vs receding 0.25 | confirmed (one task), and RTC paper agrees independently; exception ACT | 06 |
| BEHAVIOR winner: execute 26 of 30, inpaint 4 | confirmed; also time-compressed 1.3x; 2x hurt | 06 |
| Absolute joint 0.30 vs delta 0.00 | confirmed, one task, chunked policies; new paper: absolute actions up to +70 points on insertion (2610.40828) | 06, 09 |
| Isaac 2F-140 asset unusable as provided | mostly confirmed (forum, Isaac Sim 5.1); NVIDIA's own UR10e+2F-140 gear task teleports a closed grasp, never simulates the pick | 06 |
| "Open gripper if closed on nothing" 2.2x | overstated: 13 tasks x 3 episodes, no control | 07 |
| BEHAVIOR 2nd: 3 RFT rounds at lr 2.5e-6, modest | confirmed; later jump came from task balancing, not more rounds | 07 |
| Winner could not isolate components | confirmed | 07 |
| Seeed LeRobot team: sim transfer failed | confirmed, but it was an RL team (HIL-SERL) | 07 |
| Isaac Lab ships a LeRobot converter | contradicted: none in v2.3.2 (checked by me); write our own with `LeRobotDataset.create/add_frame/save_episode` + `aggregate_datasets` | 08 |
| Isaac Lab Mimic is the fast route | contradicted for our task: no UR Mimic config ships (checked by me), 8.2 % on gear assembly, ~8x slower with cameras | 04, 08 |
| Isaac Lab on Modal: render on L40S, not H100 | confirmed: H100 lacks RT cores (Isaac docs) and NVENC | 08 |
| LeRobot multi-dataset loading | disabled in 0.6.2 (`datasets/factory.py:202`, checked by me): merge datasets and duplicate episodes to set ratios | 04 |

## 3. Evidence by question (details and sources in the raw reports)

**Model.** pi0.5 is the most robust open VLA in independent tests (LIBERO-Plus robust average 85.3 vs GR00T N1.7
75.1, independent, confirmed by the reviewer; LIBERO-10 91/100 vs SmolVLA 38/100, lerobot #5185, a single comment,
one seed, clean scenes only; SO-101 four-task 56 vs 32.5 %; failure recovery 31 vs 3 %).
Past winners (BEHAVIOR 2025, RoCo, LeHome) built on pi0.5. No newer open PI weights exist (openpi last commit 24 Aug
2026). GR00T N1.7-3B is the licence-clean alternative in LeRobot (NVIDIA Open Model License allows derivatives; needs
NOTICE and "Built on NVIDIA Cosmos"), mid-pack on robustness. FLUX 3 Action (BFL, 7B, 23 Sep 2026) is tied 6th at
42.9 % on RoboLab-120 (Isaac, Robotiq), far above pi0.5 28.0 there, but new-embodiment training needs BFL's own repo,
the base is gated and the licence is unverified: moonshot only. X-VLA-0.9B (Apache): collapses on randomised scenes
if trained clean. Nothing released Sept-Nov 2026 is a proven upgrade (REKI 2.4B is the only new ~3B open model).

**pi0.5 recipe** (02): full fine-tune of `pi05_base` (not LoRA, not expert-only), fp32 weights with bf16 autocast,
gradient checkpointing, batch 32 per H100, lr 2.5e-5 cosine to 2.5e-6 over the actual steps, 8k-12k steps,
chunk 50, execute 10-16. Throughput ~10-16 samples/s per H100: 10k steps at batch 32 is ~7-9 h on one H100, ~3.5-4 h
on 4 [inference from LeRobot's measured 2.55 s/step on 4xH100]. Peak ~75 GB at batch 32. Inference: ship
`dtype: bfloat16` in the submitted config (fp32 runs 238 ms). Get PaliGemma access (gate type "manual") today.

**SmolVLA recipe** (01): reset features to 4 cameras + our state, batch 64, lr 1e-4, warmup 1k, cosine over actual
steps, 20-40k steps, action expert in fp32, augmentation on, trim idle frames (SmolVLA "never started" in 94/200
episodes in one study), n_action_steps ~10. Second variant with `train_expert_only=false` (closest embodiment study,
UR10e + Robotiq, arXiv 2608.23320: unfreezing helped, 200k > 50k steps; still only 78 % pick / 64 % place).

**Data formula** (04, 08): ~1000 successful demos per task (300 minimum), >= 50 per variant, variety over repeats
(Lin et al. 2410.18647). Randomise per episode at least as widely as the evaluator: part and fixture poses, camera
poses (largest single effect with table height, 2603.22876), materials, lighting (smallest effect). Keep generation
action noise on (off: 90.7 -> 72.0 % policy success). 15-20 % recovery starts (missed grasp, tilted part, part on
rim). Provided tele-op at 10-30 % of frames (50/50 is worse, < 1 % stops counting). Trim idle frames. Every pairing
of part and slot at least twice per scene, including pairings not in public tasks (LangGap).

**Data generation route** (08): a vectorised scripted expert (pattern of Isaac Lab
`scripts/environments/state_machine/lift_cube_sm.py`) reading privileged part and slot poses, many envs per GPU;
run headless state-only first, keep successes, then render the kept episodes (2-3 renders each with different camera
and lighting). Render on L40S. Match the scorer's renderer and mode exactly (IsaacLab #9033: changing only
`rendering_mode` took checkpoints from 2/4 to 0/4). Physics >= 120 Hz, solver position iterations 16-32 for small
grasped parts, drive only `finger_joint`. Timeline from "sim in hand": ~8-10 h to the first 2-5k demos, ~5-6 h if a
stand-in pipeline is pre-built on local Isaac Lab tonight [inference]. Risk: 2F-140 grasp reliability, washers worst.

**Goal image and hidden tasks** (05): goal image as the LAST image key, always present; a dataset wrapper that
uses the final frame ~50 %, the next "part seated" frame ~30 %, and drops the goal ~20 % (Octo-style future-frame
relabelling and goal dropout); augment the goal separately from the live cameras. Subtask labels in training help
even without a planner at run time (pi0.5 paper). Self-test: hold out 1-2 public tasks; per checkpoint run true
goal, swapped goal, no goal, no instruction. Goal conditioning works if a swapped goal makes the robot do what the new
goal shows at >= 70 % of normal success and removing the goal costs > 20 points.

**Insertion and execution** (06): absolute joint targets in the model, converted to clipped deltas at the /act
server (the API's delta is added to the joint COMMAND, so track it ourselves). Receding horizon only, no temporal
ensembling; execute 10-16 steps in free space, re-plan every 4-8 near contact (DVAC: adaptive re-planning on
denoising variance, training-free, pi0.5 0.948 -> 0.980 sim, faster on real). Gripper: hysteresis (close > 0.6,
open < 0.4), dwell 6-10 steps after close, reopen-and-retry if fully closed (empty). Residual RL (ResiP 54 -> 98 %)
needs full state and ~500M env steps: not in 24 h.

**Speed** (06): a finished run is worth ~60-70 points more than an unfinished one; halving time adds ~8 (at
precision ~0.8). Trim idle frames (free); 1.3x time compression except +-0.5 s around gripper events and the last
~3 cm (safe); 2-3x only on transit segments; never uniform 3x (collapses insertion to 4-7 %, DemoSpeedup; uniform 2x
did not hurt there, but the BEHAVIOR winner saw 2x hurt, so test it). Train
on reached joint positions in compressed segments (SAIL, ~55 points at high speed). Note the joint-delta clip caps
speed at 1 rad/s per joint.

**What winners did** (07): built a closed-loop evaluation harness first and used it for every decision; median teams
scored near zero (BEHAVIOR 2025 median 0.01 vs winner 0.26). Pretrained pi0.5-class backbone. Receding horizon, shorter
chunks. Cheap task-agnostic rules (reopen after failed grasp, stall -> lift and retry, best of 2-3 samples, not more).
Success-filtered synthetic data with recovery segments. Rule-only pipelines topped sim boards and scored 0 on the real
arm (RoCo): any rule must use only signals the real API has (joint state, gripper opening, EE pose).

**RL on top of BC** (09): not practical in 24 h (SimpleVLA-RL 8xA800, piRL 8xH100; a Nov 2026 chess study found
RECAP, filtered BC and residual PPO gave no gain). The cheap version that worked: DAgger-style relabelling by a
scripted expert on states the policy visits (MetaFine 2nd place; Dream Machines 28 -> 88 % with 240 corrected
rollouts, human-corrected, one industrial task).

## 4. Disagreements (unofficial vs official)

| topic | official | unofficial / independent | checkable? |
|---|---|---|---|
| SmolVLA LIBERO | 87.3 % (paper) | released checkpoint 57-77 %, 62.75 % under shipped config | yes, lerobot-eval on LIBERO (not done) |
| pi0.5 LIBERO 97.5 % in LeRobot | docs | from a LIBERO-trained checkpoint, 10 episodes/task | read, confirmed |
| fp32 master weights | +4 to +10 points (2610.31859) | +3.4, CI -2 to +9 (#5099) | cheap A/B; apply anyway |
| expert-only vs full | docs: "some cost" | PI engineer: "a lot worse"; LoRA 0/150 vs full 60/150 | not checked by us |
| `rename_map` recipe | documented | broken (#5476) | yes, preflight.py |
| Offline mode | `HF_HUB_OFFLINE` | backbone processor and tokenizer still fetched | yes, tonight |
| Cosmos augmentation robustness gain | NVIDIA | did not reproduce (#9033) | no |
| Lighting randomisation | commonly emphasised | modern VLAs barely drop under lighting shift (LIBERO-Plus 91-99 %); lighting randomisation still helped in 2603.22876, smaller than camera pose | no |
| LR schedule for short runs | 30k decay default | agents said "stuck at 30k"; code auto-scales to `--steps` (`optim/schedulers.py:136`) | checked by me: auto-scales |

## 5. Ranked plan: four parallel tracks per stage

Ground rules (from CLAUDE.md): one shared baseline and one scoring script with fixed held-out episodes and seeds,
Wilson intervals, 50+ episodes per checkpoint; each track changes ONE thing; one run log; one dataset store; the
packaging owner (P3) can drop their track each hour to submit. Roles: P1 training lead, P2 sim and data lead,
P3 packaging and inference lead, P4 evaluation and analysis lead.

### Stage 0: tonight (Fri), tools only, no policy training kept
Evidence for each: sections 1.4, 3.
- P3: `/act` server that speaks the organisers' schema v2 (and a 3-camera + goal + instruction variant), converts
  absolute joint targets to clipped deltas against our own tracked command, chunk <= 16, `/healthz` and `/readyz`.
  Must answer inside 100 ms: threaded, next chunk computed in the background while the current one executes, answers
  cached by (episode_id, step) so retries are idempotent, compile or CUDA graphs on the denoiser. Cap the command at
  < 0.25 rad from measured joints. Track total inference time per episode (45 s wall budget for 30 s of motion).
  A wrist-camera-only input path for the real-arm final. Test against the repo's mock (`mise run mock-robot`,
  `policy-runner`) if the devcontainer runs here; otherwise against a Python replay of the contract.
- P1: patched LeRobot fork: features reset for extra cameras, LR decay = steps, fp32 weights + bf16 autocast for
  SmolVLA expert and pi0.5, padded-dim loss patch (behind a flag), goal-relabel and goal-dropout dataset wrapper,
  stats sanity check (q99 - q01 ~ 0). 50-step smoke run of each on a public dataset, then delete the weights.
- P2: scripted expert + LeRobot writer on local Isaac Lab (UR10e + 2F-140 as stand-in), headless-then-render
  pipeline, grasp settings (120 Hz, solver iterations 16-32, `finger_joint` drive). Throw away all data.
- P4: local scoring harness (score formula, held-out tasks, seeds, Wilson intervals, goal-swap test, failure videos).
- Vato: [ACTION] accept the PaliGemma licence (`google/paligemma-3b-pt-224`) for every team HF account and run
  `hf auth login`; pre-download `lerobot/pi05_base`.

### Stage 1: Sat 12:00-14:00, shared baseline and answers
- All: Q&A answers decide the branch (sim contract, sim runnable by us, provided data, physics settings).
- P3: starter SmolVLA untouched -> package -> offline-load test -> SUBMIT by 13:30 (proves the pipe; winners' and
  AIC post-mortems: packaging and timing lost teams the most time).
- P4: harness running on the event sim with the held-out split; agree baseline and seeds before anyone branches.
- P2: event sim in hand -> scripted expert ported to the event's scene; check part and slot poses are readable.
- P1: data inspection: trim idle frames, drop failed or very slow demos, stats check, merge into one store.

### Stage 2: Sat 14:00-21:00, first four parallel runs (each one change vs baseline B1)
B1 = SmolVLA with the fixed recipe on the cleaned provided data (P1 trains it first, ~2-4 h on one H100).
| track | owner | change vs B1 | evidence | GPU |
|---|---|---|---|---|
| A model | P1 | pi0.5 full FT, same data, fp32 weights, 8-10k steps | 1.3, 3 Model, 02 | 1-4 H100 |
| B data | P2 | B1 recipe + first 1-3k scripted demos (all pairings, recovery starts, randomised), tele-op 20 % | 1.2-1.3, 04, 08 | L40S for gen, 1 H100 train |
| C execution | P3 | same B1 checkpoint, inference only: execute 10 vs 16, re-plan 4-8 near contact, gripper hysteresis + dwell + empty-grasp reopen, 5 vs 10 denoise steps | 06, 07 | eval only |
| D goal | P4 | B1 + goal-relabel/dropout wrapper; run the goal-swap self-test on B1 vs D | 05 | 1 H100 |
Submit hourly the best checkpoint by the harness (P3). Expected order of gains: B > A > C > D [inference].
Timing is tight (reviewer): Track A (pi0.5, ~7-9 h on one H100, ~4 h on four) and Track B (first scripted demos
~8-10 h after the sim is in hand) will NOT finish inside Stage 2; they start here and report early checkpoints
(pi0.5 at 2k-4k steps) by ~21:00. Track C can start in Stage 1 on the starter checkpoint. Evaluation is a budget
too: compare tracks as paired runs on the same seeds, 50 episodes per checkpoint, and plan GPU time for it.

### Stage 3: Sat 21:00-Sun 06:00, overnight
| track | owner | run | why |
|---|---|---|---|
| A | P1 | pi0.5 full FT on provided + all scripted data (merge of the A and B winners), 10-12k steps, save every 2k | the two biggest measured levers combined |
| B | P2 | keep generating (target ~1000/task + all pairings + recovery); then one DAgger round: roll out the best checkpoint, let the scripted expert relabel visited states | 07, 09 (MetaFine, Dream Machines) |
| C | P3 | SmolVLA on the same merged data as the fast fallback; tune inference on it | 01 |
| D | P4 | score every new checkpoint (50+ episodes, held-out tasks, goal-swap); sort failures by cause | 07 |

### Stage 4: Sun 06:00-12:30, select, tune, submit
- P4 scores the overnight checkpoints; P1 runs a short fine-tune on DAgger data at ~10x lower lr if it beat the base.
- P3 tunes inference on the best checkpoint only: execution horizon, adaptive re-planning near contact, retry rules,
  then phase-aware 1.3x speed-up (data-side, needs a retrain) only if completion is already stable.
- P2 re-runs the real-arm readiness check (built in Stage 0): wrist camera only, deltas clipped, < 100 ms replies,
  tracking-error cap, 30 s episodes.
- Keep the 10:30 and 11:30 slots for the final pick and one fallback.

### Branches decided at Q&A (Stage 1)
- **Sim not runnable by us** (only provided data + hourly leaderboard): Track B becomes data-side augmentation
  (goal relabelling, idle trimming, phase-aware time compression, camera-shift augmentation) and a stand-in scene from
  the organisers' `robot/urdf/ur12e.urdf` + wrist camera for smoke tests only; the leaderboard becomes the evaluator,
  so plan the ~24 slots as A/B pairs. The scripted-expert bet shrinks to almost nothing.
- **Sim uses the one-camera schema with no goal image or instruction:** drop Track D; condition on `task_id` with
  ~20 % dropout to "hidden"; hidden tasks then rely on scene variety in the data alone. P4 moves to scoring + Track C.
- **Scripted grasping fails in the event sim by Sat 20:00:** stop Track B's expert; fall back to replaying provided
  demos with perturbed starts (keep successes), and move P2 to Track C retry rules.

### Fewer people
3: P4's scoring folds into P3. 2: P1 does A then the overnight merge; P2 does B and scoring; P3's inference work moves
to Sunday morning. 1: pi0.5 on provided data + scripted data if the sim is runnable, nothing else.

### Skip (with why)
LoRA and expert-only (openpi #1060 LoRA 0/150 vs full 60/150, confounded by a different lr and no EMA; separately a
PI engineer expects expert-only to be "a lot worse"; Dream Machines LoRA 52.5 vs full 76 %); bf16 weight storage; temporal ensembling; Isaac Lab Mimic as
the main generator (no UR config, 8 % on gear assembly); Cosmos/GR00T-Dreams re-texturing (cost, did not reproduce);
RL fine-tuning and residual RL (compute, no gain in the chess study); GR00T N1.7 unless pi0.5 fails to load or time
(weaker independent robustness); FLUX 3 Action (gated, new-embodiment path unproven); best-of-N above 3; uniform 2x+
speed-up; checkpoint choice by loss; any rule that needs signals the real API lacks.

## 6. High-upside bets worth a parallel track
1. **Scripted privileged expert at scale + one DAgger round** (Track B). Every part-to-slot pairing, recovery starts,
   evaluator-wide randomisation, headless filter then multi-render. It attacks hidden tasks directly (LangGap: 0 %
   without coverage, 90 % with it) and most teams will only have the provided tele-op data. Risk: 2F-140 grasping in
   the event sim; pre-building the stand-in tonight cuts ~3-4 h from the critical path.
2. **A task-agnostic recovery and timing layer at inference** (Track C). Empty-grasp reopen, stall -> lift and
   retry, adaptive re-plan near contact (DVAC), gripper dwell, and a cap that keeps the command within 0.25 rad of
   the measured joints (the real runner fails the episode otherwise). Unfinished runs score < 15 and finished >= 70,
   so turning stuck runs into retries is worth more than any speed trick. Evidence is moderate: Backtrack cut
   LIBERO-Long failures 19-48 % but with a trained failure head and only +1.6 points on pi0.5; doubling the step
   budget gave only +2-4 points (stuck states, not slowness). Uses only real-API signals, so it also survives the
   real-arm final.

## 7. Questions for Saturday's Q&A (added)
1. Does the SIM `/act` use the repo's schema v2 (one top camera, task_id, joint_delta +-0.05) or 3 cameras + goal
   image + instruction? 2. Does the sim pause while the policy infers (sim time vs wall time)? 3. Physics dt, solver
iterations, 2F-140 drive mode and gains, renderer and rendering mode. 4. How is "precision" measured? 5. Episode
length: 15 s (API.md) or 30 s (code)? 6. Cold-start limit on Modal, repo size limit. 7. Can we run the event sim on
our own GPUs to generate data and score?
