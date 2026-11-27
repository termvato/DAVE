# 10. Independent review of `research_training_20261127.md` (27 Nov 2026)

Reviewer: fresh agent, did not trust the synthesis or raw reports. Every check below was done on the primary source
by me today (arXiv abs/HTML via fetch, GitHub issues and the organisers' repo via `gh api`, local LeRobot source at
`~/VatoLabs/lerobot` commit `d3793b7e3`). Tags: [read] = I read it on the primary source; [inference] = my reasoning.

## 1. Number check

| # | claim in plan | verdict | what the primary source says |
|---|---|---|---|
| 1 | LangGap 2603.00592: pi0.5 93.8 % on LIBERO | **confirmed** [read] | Table III: original 40 tasks, 750/800 = 93.8 % |
| 2 | LangGap: 0 % when only the destination changes | **confirmed** [read] | "across all 13 change-target tasks (260 episodes), the success rate is exactly 0%" (Table IX) |
| 3 | LangGap: "training on that exact variant gave 90 %" | **misleading** [read] | 0->90 % is ONE task, single-task training, 10 eval episodes; Table VI gives that task's baseline as 3.75 %, and the paper does not say it was a change-target task. **Multi-task training only went 0 -> 28 %.** Our setting is multi-task, so 28 % is the relevant number |
| 4 | AnySlot 2604.10432: "marking the target in the image transfers best" | **overstated** [read] | No ablation of language-goal vs marker-goal at inference. Closest: Table 4, training on language-only data ~0 % vs marker data 82-100 %; flat pi0.5 ~0 except 18 on "ordinal"; in-domain flat pi0.5 FT 18-42 %. Their marker comes from an image generator (Nano-Banana 2, ~11 s per call): a planning step, not a 20 Hz input |
| 5 | fp32 masters 2610.31859: pi0.5 LIBERO-Object 89.0 -> 97.7 | **confirmed** [read] | abstract: "from 89.0% to 97.7% for pi0.5 at its default rate"; single author, authors' own numbers |
| 6 | lerobot #5099: independent replication +3.4 (CI -2 to +9) | **number confirmed, attribution wrong** [read] | the +3.4 replication (Muyun99, 21 Nov) is **SmolVLA** (paper claims +10.2 for SmolVLA), not pi0.5. No independent pi0.5 replication exists. Also from the thread: LeRobot pi0.5 already defaults to `dtype=float32` (`configuration_pi05.py:35`, I confirmed locally); SmolVLA *ignores* `--policy.dtype` and builds the expert in bf16, so the fix is a code change at `smolvlm_with_expert.py` L118 (`.to(torch.float32)`) |
| 7 | n_action_steps 50 vs 10 (#4614, #2354): paper 82.8 vs 51.8, independent 15-28 pts | **confirmed, range 15-23** [read] | #4614 body: -20 pp (object, 42 vs 32/50), -23 pp (spatial, 115 vs 80/150), McNemar paired; comments: -16.7 pp, +19 (CI +14 to +25), +15 (CI +11 to +18). I did not find a 28. Paper Table 13 numbers seen only as quoted in #4614 (not opened). A sweep in #4614 shows n_action_steps=1 best (82.7 vs 76.0 % at 10, p=0.013) |
| 8 | 2603.22876: camera pose + table height largest; lighting ~0; per-frame > per-episode | **partly wrong** [read] | Spatial randomisation (CP, TH) is "the primary driver": confirmed. **Lighting ~0 is wrong**: lighting alone beat clean on all 5 real tasks (e.g. Click Bell 2.7 -> 12.3 %). Only the *per-frame vs per-episode* gain for lighting is ~0 (+0 to +2.3). Per-frame beats per-episode for CP (+2.7 to +8.4) and BG (+1.9 to +12.9). Caveat: this is a **sim-to-real** study (real-robot trials), not sim-to-sim scoring; table height was never per-frame |
| 9 | RoboCasa 28.8 / 35.0 / 47.6 | **confirmed** [read] | Fig. 6, 24 atomic tasks: Human-50 28.8, Gen-100 26.3, Gen-300 35.0, Gen-3000 47.6 % (MimicGen from human seeds; 2024). Note Gen-100 < Human-50: a few hundred generated demos are needed before they beat 50 human ones |
| 10 | DemoSpeedup: "3x collapses insertion to 4-7 %" | **confirmed with caveats** [read] | Table 5, *demo-side* constant 3x downsampling on Aloha Insertion: ACT 7 %, DP 4 %, from a weak baseline (21 / 16 %). Constant **2x** demo-side did NOT hurt (ACT 27, DP 20 %, above origin). Test-time 2x hurt (13 / 12 %). So "never uniform 2x+" is too strong for data-side 2x; it holds for test-time 2x and data-side 3x |
| 11 | Backtrack 2610.32941: 19-48 % fewer failures; doubling step budget +2-4 | **confirmed** [read] | abstract "reduces each policy's failure rate by 19-48%" on LIBERO-Long; budget doubling 2.3-3.7 pts (Table 9). But Backtrack is a *trained* failure-prediction head on policy internals + retrace, not hand rules; uplift on pi0.5 only +1.6 pts. It supports "recovery helps", not our specific rules |
| 12 | LIBERO-Plus pi0.5 85.3 vs GR00T N1.7 75.1 | **confirmed** [read] | arXiv 2609.25562 (IndustrialVLA-Bench) Table 3: 85.31 +- 0.32 vs 75.12 +- 0.28, both "protocol-faithful", run independently by the bench authors |
| 13 | lerobot #5185: SmolVLA 38/100 vs pi0.5 91/100 | **confirmed, weak evidence** [read] | a comment (sudarshan-sridhar, 23 Nov), not the issue body; LIBERO-10 clean (not robustness), two *different released checkpoints* (HuggingFaceVLA/smolvla_libero vs lerobot/pi05_libero_finetuned_v044), 10 eps/task, one seed. It compares checkpoints, not recipes |
| 14 | openpi #1060: 0/150 vs 60/150 | **confirmed, confounded** [read] | LoRA (openpi default ranks) 0/150 x2 vs full FT 60/150, identical loss and open-loop error. Confound: LoRA lr 2.5e-5 no EMA vs full 5e-5 with EMA 0.999. Isaac Sim UR3 scooping. The "PI engineer" quote in the Skip list is a *different* source (expert-only); the plan merges them |
| 15 | RoboTwin 2.0: pi0 46 -> 16, ACT 30 -> 2 | **confirmed** [read] | Table 5: pi0 46.4 -> 16.3, ACT 29.7 -> 1.7, Easy (clean) vs Hard (randomised) |
| 16 | 2611.12676: cool-down +31 pts; lowest val loss at 0 % | **confirmed** [read] | abstract "adds up to 31 points"; SO-101 chess task, 1000 sim trials/model |
| 17 | 2610.40828: absolute actions up to +70 pts on insertion | **confirmed** [read] | abstract; one VLA family, dexterous hand |

## 2. Local-code claims (LeRobot `d3793b7e3`)

| claim | verdict |
|---|---|
| SmolVLA chunk 50 / n_action_steps 50 (`configuration_smolvla.py:29-30`) | confirmed |
| CLI batch default 8 (`configs/train.py:133`) | confirmed |
| base checkpoint keeps its camera list (`factory.py:304` area: `if not cfg.input_features`) | confirmed |
| multi-dataset disabled (`datasets/factory.py:202`) | confirmed |
| padded-dim loss slice (`modeling_smolvla.py:325`) | confirmed |
| SmolVLA fetches SmolVLM2 processor at init (`smolvlm_with_expert.py:90-101`) | confirmed |
| **"LR decay is fixed at 30k steps whatever `--steps` is; a short run never cools down" (marked "checked by me")** | **WRONG.** `optim/schedulers.py:136-161` `CosineDecayWithWarmupSchedulerConfig.build` auto-scales warmup and decay to `cfg.steps` whenever `steps < 30k` (`optim/factory.py:41` passes `cfg.steps`); `configuration_pi05.py:119` says so in a comment. Raw reports 01 (line 50) and 02 (line 54) both said this correctly; the synthesis inverted it. The only real cases: runs > 30k sit at the floor LR after 30k (harmless), and `--resume` with a longer `--steps` keeps the old schedule |

## 3. Organisers' repo (checked with `gh api`, main @ `66dd8854`, 26 Nov 16:25 UTC)

Confirmed [read]: `STEPS = 600`, `BUDGET = 45 s` (`episode.rs:21-22`); API.md still says 300 steps / 15 s; one
640x480 JPEG at `images.top`; no instruction, no goal image; `joint_delta` in [-0.05, 0.05] added to the joint
command; chunk 1-16; unknown fields rejected; duplicate (episode_id, step) must be answered.

**Missed by `research_orgrepo_20261127.md` and the plan** [read]:
1. **`ACT_TIMEOUT = 100 ms`** (`crates/policy-runner/src/policy.rs:11`). A reply slower than 100 ms is a transient
   error; the runner waits >= 20 ms and resends the same `step` with a *fresh* observation, until the 45 s budget
   runs out. The plan's own measured latencies (161 ms SmolVLA, 192 ms pi0.5 per chunk on H100) **exceed this**.
   Without a threaded server that keeps computing and answers the retry from a cache keyed by (episode_id, step),
   or inference under ~100 ms (torch.compile / CUDA graphs / fewer denoise steps), every real-arm call times out and
   the episode fails. This is also why API.md says duplicates happen.
2. **The 45 s wall budget covers 600 steps (30 s) of motion**, so total inference stall must stay under ~15 s. The
   runner calls `/act` right after sending the last action of a chunk, giving 50 ms of free time; anything beyond
   holds the arm ("late"). At ~0.19 s per call: 16-step chunks = 38 calls ~7 s OK; 10-step = 60 calls ~11 s
   marginal; re-plan every 4-8 steps near contact or best-of-3 sampling can blow the budget [inference].
3. **`MAX_TRACKING_ERROR = 0.25 rad`** (`episode.rs:23`, checked in `observe()`): if any joint command gets more than
   0.25 rad from the measured position (arm blocked in contact, pushing a part into a pocket), the episode fails.
   Our absolute-target-to-delta converter must cap |q_cmd - q_meas|.
4. **The only camera is wrist-mounted.** `robot/gripper.urdf.xacro` and `robot/urdf/ur12e.urdf` mount the Orbbec
   Gemini 336 on a wrist bracket between `tool0` and the gripper ("the wrist camera bracket, the camera on it and
   the gripper under it"); `launch.xml` starts one colour stream, depth off. The JSON key `top` is just a name.
   The plan and orgrepo note call it "ONE top camera". For the real-arm final the policy must work from the **wrist**
   view alone, so Stage 4's "single top camera works" check is aimed at the wrong camera.
5. Real gripper: force 25 N, speed multiplier 0.5 (`gripper.urdf.xacro`); sim grasp settings should match it.
6. The provided demo recorder (`crates/record`) is hand-guiding on the REAL arm: JSON per episode, measured joint
   state + gripper command + one wrist JPEG, no commanded joint actions, max 60 s. If the "tele-op dataset" comes from
   this tool, it is real-arm, wrist-only, not LeRobot format, and actions must be derived from next measured state
   [inference; ask at Q&A].

## 4. Logic of the plan

- **Section 1.2 / 6.1 lean on "0 % without coverage, 90 % with it"**: the multi-task number is 28 %. Data coverage is
  still right, but the expected payoff on hidden tasks is much smaller than the plan implies.
- **Speed (1.6) "is not a constraint on model choice"**: true only if the sim pauses during inference. On the real
  arm it is a hard constraint (100 ms timeout, 45 s budget). The plan needs an inference-latency task in Stage 0.
- **Schedule is internally inconsistent.** Plan's own estimates: B1 SmolVLA 2-4 h (starts ~14:00, ready 16-18:00);
  pi0.5 10k steps ~7-9 h on 1 H100; scripted data ~8-10 h from "sim in hand" (5-6 h if pre-built). So in Stage 2
  (14-21:00) Track B gets data around 19:00-24:00 and cannot train + evaluate; Track D needs B1 first, then its own
  2-4 h run; Track A on 1 H100 does not finish. Only C (inference-only) fits Stage 2. Stage 3's "merge of A and B
  winners" depends on Stage 2 verdicts that will not exist yet.
- **Eval budget is never estimated.** 50 episodes x 30 s = 25 min serial per checkpoint/config. Track C's sweep
  (2 horizons x 2 re-plan x rules on/off x 2 denoise) is ~16 configs = ~7 h serial. At n=50 a Wilson interval is
  about +-13 pts, so smaller differences need paired designs (same seeds, McNemar), as the issue threads did.
- **P4 overload**: P4 owns the harness that everybody depends on AND trains Track D in Stage 2.
- **Track C is ranked too low / too late**: it needs no training, is required anyway for the real-arm contract, and
  most of its levers (n_action_steps 10 vs 50: +15-23 pts measured) are the best-evidenced numbers in the document.
  Run it from Stage 1 on the starter checkpoint.
- **Track D (goal image) is ranked as a full track without a condition**: if the sim uses schema v2 (no goal, no
  instruction, task_id "hidden"), D is moot. The replacement should be decided now.
- **DAgger round in Stage 3/4** needs a working scripted expert that can be queried on policy-visited states in the
  event sim plus a retrain before 11:30. Realistic only if B worked by Saturday evening.

## 5. Missing branches

1. **Sim not runnable by us** (Q7 asks, but no plan). Then: no event-sim harness, no event-sim data generation; the
   only closed-loop signal is the hourly leaderboard (~22 submissions). Plan B: build a stand-in in local Isaac Lab
   from the organisers' `ur12e.urdf` + gripper xacro (correct wrist camera mount), randomise widely, and spend
   leaderboard slots on pre-registered A/B pairs (one change each).
2. **Sim uses the one-camera schema**: train wrist-camera-only; condition on `task_id` with dropout to a "hidden"
   token (30-50 %) so the policy learns to infer the task from the scene; drop Track D; spend P4 on the harness.
3. **Scripted 2F-140 grasping fails in the event sim** (plan itself says NVIDIA's own UR10e+2F-140 task teleports the
   grasp): no fallback named. Options: object-centric replay/transform of provided demos to new poses, more weight on
   provided data, augmentation.
4. **Real-arm readiness** belongs earlier than Stage 4: the timeout/caching server, tracking-error cap and
   wrist-only input must be designed in Stage 0, not checked at 06:00 Sunday.

## 6. Tagging problems

- "LR decay fixed at 30k (checked by me)": stated as checked, is wrong.
- "Lighting ~0 effect (2603.22876)" in section 4 table: wrong; the paper shows a lighting gain, only per-frame
  lighting adds ~0.
- "Independent replication: only +3.4" placed after the pi0.5 number: replication is SmolVLA.
- "Marking the target in the image transfers best (AnySlot) [read by agent]": the paper has no such ablation.
- "LIBERO-10 91/100 vs SmolVLA 38/100, lerobot #5185" listed as "independent robustness" evidence: it is a community
  comment on clean LIBERO-10, checkpoint vs checkpoint, one seed.
- Skip list "LoRA and expert-only (0/150 vs 60/150, PI engineer)": two sources merged; the 0/150 is LoRA with an
  LR/EMA confound.
- "15-28 points" for n_action_steps: I found 15-23.
- Not checked by me (left as the plan tags them): MetaFine 2nd place, AI for Industry ACT ~75 vs SmolVLA 40, Dream
  Machines 28 -> 88, DVAC 0.948 -> 0.980, 2608.23320, SmolVLA paper Table 13 (seen only quoted in #4614).
