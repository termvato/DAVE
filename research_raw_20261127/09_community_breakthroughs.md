# 09: Community failure reports (Part A) and Sept–Nov 2026 breakthroughs (Part B)

Prepared 27 Nov 2026 for the Reality Check hackathon (UR12e + Robotiq 2F-140 in Isaac, goal image + 3 cameras + language, 20 Hz, scored offline on an H100).

Tags: **[read]** I read the primary page, code or abstract myself. **[snippet]** comes only from a search snippet or a secondary summary. **[community report]** is a forum, issue or blog claim: a lead, not a fact. **[inference]** is my own reasoning.

## 0. Coverage and limits (read first)

- **GitHub issues (the richest source).** I read about 40 threads in full with `gh` (read only): huggingface/lerobot, Physical-Intelligence/openpi, NVIDIA/Isaac-GR00T and isaac-sim/IsaacLab. Most practitioner detail from 2025–26 lives here, often with measurements.
- **Forums and blogs.** I read Open Robotics Discourse (AI for Industry Challenge threads: a UR5e cable-insertion contest, the closest analogue to our event), particula.tech, Voxel51's VLA guide, the LeHome ICRA 2026 write-up and the HF forum search.
- **Reddit and X/Twitter: not reachable.** WebFetch refuses reddit.com, and the search engine returned no Reddit or X threads for about 6 queries. Part A therefore leans on GitHub, Discourse and blogs. I make no claim about what Reddit or X say.
- **Hacker News: almost nothing.** Algolia search shows no practitioner VLA fine-tuning discussion. The only relevant thread is Show HN PhAIL (31 Mar 2026): the best VLA managed 64 units/hour against 330 for human teleop, on a real Franka [read].
- **Local code.** I checked the most important claims against LeRobot 0.6.2 source at `~/VatoLabs/lerobot` (commit d3793b7e3, 23 Oct 2026) [read].
- **Part B.** I used the arXiv API (sorted by submission date) for Sept–Nov 2026, then read the abstracts, and for two key papers the full HTML.

---

## PART A: practitioner failure stories and the fixes that worked

### A1. Normalisation bugs (the most common silent killer)

| # | Symptom | Root cause | Fix that worked / proposed | Source, date, tag |
|---|---|---|---|---|
| 1 | SmolVLA after ~100 eps: actions collapse to near-constant. Gripper span is 6.9° vs 32° in demos, and the arm never grasps | (a) LR set 10x below default. With cosine decay fixed at 30k steps, the LR sat at 2.5e-6 for 60k of 90k steps. (b) Postprocessor/stats possibly loaded from base instead of the fine-tuned checkpoint. (c) Fine-tune overwrites base stats with narrow dataset stats, so a near-zero output unnormalises to the mean | Use default lr 1e-4. Load the pre/post-processors saved with *your* checkpoint. Call `policy.reset()` per episode. PR #5091 adds a warning | lerobot #5082, 24 Oct–2 Nov 2026 [community report; code paths cited match local source [read]] |
| 2 | Idle/constant joint: a tiny jitter at rollout gives a normalised value of ~135,000. No error | `denom = std + 1e-8`. A joint with std 1.5e-6 explodes; MIN_MAX gives 4e7 | Floor the std by hand in `meta/stats.json` before training; an opt-in floor is proposed | lerobot #5289, 8–9 Nov 2026 [community report, reproduced numerically by a 2nd user] |
| 3 | FP16 inference turns constant dims into NaN | eps 1e-8 rounds to 0 in fp16 | Use bf16/fp32 for normalisation (PR #5273) | lerobot #4973, Oct 2026 [community report] |
| 4 | openpi pi0.5 loss = 4.4e9 at step 0, never converges | A quantile-normalised dim with q01≈q99 (e.g. constant roll/pitch/yaw) | Use z-score for that dim, or drop/clean it and recompute norm stats | openpi #814, Dec 2025–Feb 2026 [community report] |
| 5 | Robot does not move when trained with a train/val split | Stats computed over all 301 episodes but trained on 256 (suspected) | Recompute stats on the training split only; or train on 100% and judge by rollouts | lerobot #2853, Jan–Apr 2026 [community report] |
| 6 | ACT ignores images and replays a fixed curved trajectory | Joint order differed between ROS and LeRobot normalisation, so some normalised state dims dominated | Remap joint order. Zeroing state made the policy look at images again | AIC Discourse, jlamperez, 16 May 2026 [community report] |
| 7 | Generic: "arm returns home and stops" | Near-zero std pins a dim to the mean; a stale cached dataset keeps old stats | `lerobot-edit-dataset --operation.type recompute_stats`, then train with `--dataset.root` pointing at the new copy | particula.tech, 18 Aug, upd. 10 Nov 2026 [snippet/blog] |
| 8 | Mixed recording modes corrupt video stats; editing depth corrupts stored stats | Dataset-tool bugs | Recompute stats after any dataset edit | lerobot #5370, #5349, Nov 2026 [community report, titles only] |

**Fix pattern [inference]:** before training, print per-dim mean/std/q01/q99 for state and action, and floor any std below about 1e-3 of the range. After training, push 50 dataset frames through the *saved* pre-processor, model and post-processor. Check that the predicted action span per joint is at least 70% of the demo span. That one test catches #1, #2, #5 and #6.

### A2. Gripper not closing / closing at the wrong time

| Symptom | Cause | Fix | Source |
|---|---|---|---|
| Gripper barely moves (span 1.4°–6.9° vs 32°) | Amplitude collapse from normalisation/LR (A1 #1). A calibration file also changed between recording and inference | Same as A1 #1. Diff the calibration JSON between record and rollout | lerobot #5082, Oct 2026 [community report] |
| Gripper permanently open; arm hovers near the object; thrash | The server returned a 7-D ALOHA/LIBERO-style action for a 6-D robot (slicing `[:6]` hid the problem), plus a units mismatch | Make action dim, order and units match end-to-end; never slice blindly | openpi #899, Mar 2026 [community report] |
| Gripper never closes, or closes late | The gripper sign/scale convention differs between datasets and robot | Plot commanded vs measured gripper per episode | Voxel51 VLA guide, 12 Nov 2026 [snippet/blog] |
| pi0.5 served: 4/160 gripper sign flips vs in-process | A synthetic `empty_camera_0` was sent as a real image (mask True) | Drop the empty camera before preprocessing; then chunks are bit-identical | lerobot #5525, 26 Nov 2026 [community report, measured] |
| 2F-140 in Isaac: the gripper rotates around the grasped object; joints ignore targets | Wrong USD (use `Robotiq_2F_140_physics_edit.usd`); loose wrist–gripper joint; finger PD too strong. `finger_joint` commanded 0.7 rad reached only 0.58 under PD | Use the physics_edit asset; call `set_joint_position_target` with defaults; tune drive gains | IsaacLab #3443 (2025), #4083 (Dec 2025), #4502 (Aug 2026) [community report + NVIDIA reply] |

**Common fix not in an issue [inference]:** treat the gripper as binary at execution. Threshold the de-normalised command with hysteresis. Train on the 2F-140 command channel, not the measured finger angle, which lags and saturates on contact.

### A3. Policy freezing, stalling or oscillating mid-task

- **Stalls from idle frames.** Long idle stretches in demos teach the policy to stand still; openpi ships an idle filter for DROID. Fix: trim idle frames but keep pauses the task needs. Voxel51 guide, Nov 2026 [snippet].
- **Micro-stalls from timing.** One way to tell timing from policy: check whether the action queue was empty at each stall, then replay those frames offline. lerobot #5102, 23 Nov 2026 [community report].
- **SmolVLA "oscillating".** It produced similar chunks every step and peaked at a score of 40 in the AIC contest, with ~550 scripted episodes. lerobot-adjacent: Discourse AIC, Robin_Tomar, 16 May 2026 [community report].
- **Async server stalls.** It ran one chunk, then the robot stood still while the server kept producing chunks. Maintainers removed `async_inference` (#4836) in favour of a new remote inference engine. lerobot #2356, closed 7 Oct 2026 [read].
- **Torch.compile warm-up crash.** Warm-up on slow hardware trips a 500 ms camera-freshness watchdog. lerobot #4115, Jul 2026 [community report, title].
- **GR00T N1.7 jitter and action looping** on a G1. Unresolved; DAgger/recovery data suggested. GR00T #785, Oct 2026 [community report].

### A4. Jitter between chunks

| Report | Cause / fix | Source |
|---|---|---|
| LeRobot-trained pi0.5 shakes while openpi-trained pi0.5 on the same data is smooth | **LeRobot drops padded action dims from the flow-matching loss, but still integrates them at inference.** The padded columns drift to 1.13x the noise norm and leak into real dims through `action_in_proj`. openpi keeps them in the loss. Fix: include padded dims in the loss (or zero them each Euler step) | lerobot #2559 (Dec 2025–Nov 2026), #5335 (12 Nov 2026) [community report]. **I confirmed the code path in local 0.6.2:** `modeling_smolvla.py` L325 `losses = losses[:, :, :action_feature.shape[0]]`, noise drawn at `max_action_dim=32` (L792), `action_in_proj` over all 32 (L564) [read]. **Effect on success rate: not measured by anyone.** |
| GR00T on SO-101 stutters between chunks | Fixed by PR #373 and an RTC implementation (#320) per the maintainer | GR00T #285, Jul 2025–Sep 2026 [community report] |
| AIC UR5e: "average linear jerk 8.88 m/s³" from pi0.5/SmolVLA/ACT | The suggested fix was a lower `chunk_size` (25–50) and `n_obs_steps` 3–5 | Discourse AIC, Apr–May 2026 [community report] |
| Official LeRobot RTC docs | RTC fixes "pauses, jerky transitions" for pi0/pi0.5/SmolVLA; `execution_horizon=10`, `max_guidance_weight=10.0` | `docs/source/rtc.mdx` local [read] |

**Note [inference]:** the hackathon simulator probably steps the policy synchronously, though this is unknown. If it does, inference latency does not cause chunk-boundary jumps; disagreement between consecutive chunks does. RTC-style inpainting of the prefix, or a shorter `n_action_steps`, addresses that. Async/latency fixes only help if the scorer runs in wall-clock time.

### A5. Overfitting and memorisation (the hidden-task risk)

- **NVIDIA's own position.** The tuned GR00T Nut-Pouring model fails when objects move. NVIDIA replied that "fine-tuning setting is supposed to overfit on the task setting… we need to scale up the data", and that its training data had items at nearly the same place. GR00T #441, Mar 2026 [read]. This contradicts the "generalist VLA" framing.
- **Finetuned pi0 on LIBERO may ignore vision.** It still scored 60% with *both cameras blacked out*, against 74.6% normally. lerobot #3591, May 2026 [community report]. Also: kNN retrieval of demo chunks gets 91.7% on LIBERO with no training (arXiv 2611.13160, 9 Nov 2026) [read abstract].
- **Camera sensitivity.** A 1 cm camera shift broke an SO-101 GR00T fine-tune (GR00T #130 comment, Jun 2025 [community report]). With randomised camera poses at eval, this is our biggest generalisation risk.
- **Causal confusion.** AIC ACT models replayed the mean trajectory when the board moved. The fix ideas were more *variability* rather than more episodes ("500 episodes with wide pose variability could beat 2,000 with narrow"), heavy image augmentation, and re-observing more often. Discourse, 16 May 2026 [community report].
- **pi0 fine-tune: good on seen tasks, poor on unseen.** It began to work only above ~400 demos for simple pick-place. openpi #427, 2025 [community report].

### A6. Checkpoint selection, and loss not predicting success

This is the most consistent finding across independent sources:

- **Open-loop MAE is a poor predictor.** "Our best real-world checkpoint had MAE ≈ the worst one." lerobot #5082 [community report].
- **Same loss and open-loop error, very different closed-loop success.** pi0.5 LoRA and full fine-tune reached identical training loss and held-out open-loop action error, yet LoRA got **0/150** and full fine-tune **60/150** in closed loop (Isaac Sim UR3, 100 scripted demos). openpi #1060, 4 Oct 2026 [community report, controlled but single task].
- **Validation loss is minimal at the wrong time.** With 100 demos it is lowest at about 2k updates and has doubled by the end, while success rises from 0% to 10%. Open-loop error is 22–24 mm for every dataset size, while success ranges from 8% to 48%. **LR cool-down over the last 10% of updates adds up to +31 points** (29%→60%). arXiv 2611.12676 (chess, π0.5, 9 Nov 2026) [read full HTML].
- **Few offline metrics correlate.** Of 67 offline metrics, only 5 smoothness/directness ones correlate with insertion success (r = -0.70 to -0.80), and only within a policy family. arXiv 2610.40828, 29 Oct 2026 [read abstract].
- **SFT success does not predict post-RL success.** arXiv 2611.23676, 18 Nov 2026 [read abstract].
- **LeRobot-specific trap.** `scheduler_decay_steps` defaults to 30k regardless of `--steps`, so a 10k-step run never cools down and a 100k run is "mostly equivalent to 30k". lerobot #2354 comment, Jun 2026 [community report]; default confirmed in `configuration_smolvla.py` L82-83 [read].
- **Loss is not portable across versions.** Padding-related underestimation was fixed in v0.6.1 (#3433). particula.tech [snippet].

### A7. Camera naming and resolution mismatches

- **Resolution mismatch is silent.** LiberoEnv renders 360 px while the SmolVLA checkpoints were trained at 256 px: **0/20 vs 6/20**, Fisher p=0.02. There is no warning because `resize_imgs_with_padding=[512,512]` skips the shape check. lerobot #5185, 31 Oct 2026 [community report, measured, root cause confirmed by 3 users].
- **Partial camera-key mismatch trains and rolls out silently.** `prepare_images` raises only if *all* expected keys are missing. `pad_vector` also silently pads a wrong state width to 32. Fix: `--rename_map`, and print keys at step 0. particula.tech [snippet/blog].
- **`--policy.path` vs `--policy.pretrained_path`.** The first keeps checkpoint feature names, so you need `--rename_map`. The second silently resets `n_action_steps`→50 and `empty_cameras`→0. `load_vlm_weights` defaults to False, which means a **random VLM** if you use `--policy.type=smolvla` without the flag. particula.tech [snippet]; `load_vlm_weights: bool = False` confirmed at `configuration_smolvla.py` L86 [read].
- **Documented `rename_map` fails since #5316.** Collisions now raise, and the map is applied twice (raw batch, then processor), so no rename_map works for the Praxis DROID recipe. lerobot #5476, 23 Nov 2026 [community report].
- **Task string truncated at 48 tokens** with no warning. `tokenizer_max_length: int = 48` [read]; particula [snippet].

### A8. Offline loading failures (directly relevant: the scorer loads weights offline from one HF repo)

- **A SmolVLA checkpoint is not self-contained.** Even with `load_vlm_weights=False`, `SmolVLMWithExpertModel.__init__` calls `AutoConfig.from_pretrained("HuggingFaceTB/SmolVLM2-500M-Video-Instruct")` and `AutoProcessor.from_pretrained(...)`. The tokenizer processor also uses `tokenizer_name=config.vlm_model_name`. Confirmed at `smolvlm_with_expert.py` L90-101 and `processor_smolvla.py` L70 [read]. Under `HF_HUB_OFFLINE=1` without SmolVLM2's config, processor and tokenizer cached, loading fails with `OSError` (lerobot #5523, 26 Nov 2026 [community report, with repro]). With `load_vlm_weights=True` it also loads another 2.03 GB of backbone weights first.
- **transformers 5.x offline tokenizer.** `AutoTokenizer.from_pretrained(repo_id)` probes `config.json` first, so a tokenizer-only cache (e.g. `google/paligemma-3b-pt-224` for pi0.5) fails offline. Workaround: point at the local snapshot directory. lerobot #4131 (Jul–Oct 2026), PR #5000 [community report, reproduced by 2 users].
- **pi0.5 contacts the hub for `tokenizer_config.json` at inference.** lerobot #2566 [community report, title].

**Fix [inference]:** ship the backbone config, processor and tokenizer files (and weights if needed) *inside our single HF repo*. Rewrite `vlm_model_name` / `tokenizer_name` in the saved `config.json` and `policy_preprocessor.json` to resolve inside that snapshot. Test with `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` and an *empty* `HF_HOME` in a clean container before every submission.

### A9. Slow inference

- **pi0.5 on one H200, batch 1 (measured):**

  | Setting | ms per chunk |
  |---|---|
  | fp32 as shipped | 238 |
  | fp32 + TF32 | 148 |
  | bf16 | 154 |
  | bf16 + `torch.compile` max-autotune | **25** |
  | draft CUDA-graph denoise | 56 |

  - Compile warm-up is **389 s cold, 46 s warm cache**, and the 10 denoise steps take 86% of the time.
  - On LIBERO, the CUDA-graph path gives the same 94/100 as eager.
  - On A100, the upstream transformers CUDA-graph port takes pi0.5 bf16 from 236 to 85 ms.
  - Source: lerobot #5148, 29 Oct–2 Nov 2026 [community report, measured, careful].
- **One-pass Gaussian readout:** pi0.5 on an L4 goes 0.31 to 0.15 s per chunk, 8/8 vs 8/8 on LIBERO-Long (tiny n). lerobot #5173 (independent implementation of arXiv 2610.40271) [community report].
- **AIC with pi0.5:** ~2 s load with no warm-up, then ~200 ms per inference. The author "couldn't make it work reliably" under the cloud eval timeouts and switched to ACT. Discourse, 16 May 2026 [community report].

### A10. Precision and recipe traps (bf16, LoRA)

- **bf16 erases updates.** Keeping trainable weights in bf16 without an fp32 master copy rounds away AdamW updates smaller than 1/512 of the weight. The paper finds this in 9 of 12 VLA codebases, including LeRobot SmolVLA. Its reported gains are SmolVLA LIBERO-Object 4.3→49.3% and π0.5 5.1→80.9% at 10x lower LR, and π0.5 89.0→97.7% at the default LR. arXiv 2610.31859, 22 Oct 2026 [read abstract; single author].
  - **Independent replication** (lerobot #5099, 21 Nov 2026) at SmolVLA's *default* LR, 500 paired rollouts: the mechanism reproduces, but the gain is **+3.4 pts (95% CI −2 to +9)**, not +10.2 [community report].
  - A second user traced in code that the SmolVLA expert is built via `AutoModel.from_config(text_config)` with a bf16 config, with plain AdamW and no master copy. This is consistent with local L118 [read]; I did not check the runtime dtype.
- **LoRA vs full fine-tune.** LoRA was far worse in closed loop: openpi #1060 (0/150 vs 60/150) [community report]; GR00T maintainer: "I do observe lower performance with LoRa" (#130) [community report]. In arXiv 2611.23676, LoRA was the "least steerable" recipe and the best was a frozen VLM with full action-expert training [read abstract].

### A11. Analogous competitions (what actually won)

- **AI for Industry Challenge (UR5e/Hande cable insertion in Gazebo, cloud-scored), qualification, May 2026, Discourse [community report]:**
  - SmolVLA peaked at a score of 40.
  - ACT on ~300 classical (scripted) trajectories scored ~75.
  - ACT on ~1,000 "CheatCode" (privileged scripted) episodes got full insertion on one trial, but scores varied 75 vs 25 day to day.
  - A heuristic classical stack hit ~80% on SFP insertion.
  - RL in IsaacLab for insertion was abandoned after heavy effort.
  - Doubling image resolution enabled full insertion.
  - Per-trial specialist models were used.
- **MetaFine challenge, 2nd place** (arXiv 2611.00615, 31 Oct 2026 [read abstract]): one 19M-parameter policy per task plus an instruction classifier, all data from a **privileged scripted simulator teacher** including corrections of student mistakes. It scored **0.947, more than 2x the π0 baseline**. Making the teacher *more imitable* raised letter-insertion (4 mm clearance) from 0.44 to 0.82, then 0.88.
- **LeHome ICRA 2026 (Isaac Sim, 2x SO-101, cloth folding)** [community report]: the best of X-VLA, SmolVLA, LingBot, DP and ACT was fine-tuned SmolVLA, at 40% on the private set and 54th of ~230. The lesson was "COMPUTE MATTERS SO MUCH"; automated cuRobo data generation was not finished in time.
- **2025 LeRobot/embodied hackathon write-ups** [snippet]: ACT is often preferred for iteration speed. SmolVLA "unstable and shaking" after 1,000 steps; the default 100k steps was too long.

---

## A12. Where unofficial reports contradict official claims, and which are checkable

| # | Official claim | Unofficial counter-evidence | Checkable here? How |
|---|---|---|---|
| C1 | SmolVLA paper Table 2: LIBERO avg 87.3% | Released `lerobot/smolvla_libero` under its own shipped config (`n_action_steps=50`): **62.75%** (251/400, CI 57.9–67.3). Spatial goes 60→77 at `n_action_steps=10`. The paper's own Table 13 shows executing 50 steps averages 51.8% vs 82.8% at 10 (lerobot #2354, 18–21 Nov 2026; #4614) | **Yes, cheaply.** Same checkpoint, LIBERO, `n_action_steps` 10 vs 50, ~1 GPU-hour. Or directly in our sim with our fine-tune |
| C2 | LeRobot docs: Praxis `rename_map` "a renamed key replaces an existing one" | Fails since #5316; no map works (#5476) | Yes: run the command in a minute. Shows rename semantics are in flux, so pin the commit |
| C3 | LeRobot RTC docs: RTC gives smooth motion for SmolVLA/pi0/pi0.5 | LeRobot-trained pi0.5 shakes while openpi's is smooth; the root cause is a padded-dim loss bug that RTC does not touch (#2559, #5335) | **Yes:** train two short SmolVLA runs, with and without the padded dims in the loss. Compare chunk-to-chunk action discontinuity and sim success |
| C4 | Papers and docs present loss and open-loop error as training health signals | Several independent sources show no correlation with closed-loop success (#5082, openpi #1060, 2611.12676, 2610.40828) | Yes, implicitly: always evaluate checkpoints in closed-loop sim |
| C5 | openpi ships LoRA fine-tune configs as a low-memory path | LoRA 0/150 vs full 60/150 at identical loss (openpi #1060). Caveat: LR and EMA also differed | Partly: a short LoRA vs full run on our task (costly; not worth it in 24 h, just use full/expert-only) |
| C6 | arXiv 2610.31859: fp32 master weights give +10.2 pts for SmolVLA (default LR) | Independent replication: +3.4 pts, CI [−2, +9] (#5099) | Yes: log `param.dtype` at step 0 (seconds). Casting the expert to fp32 costs little memory for a 450M model, so do it regardless |
| C7 | GR00T/VLA marketing: generalist, adapts with few demos | NVIDIA maintainer: fine-tuning "is supposed to overfit on the task setting" (#441). A 1 cm camera move broke a fine-tune (#130) | Yes: hold out camera poses and fixture positions in our sim eval |
| C8 | SmolVLA docs: ~50 episodes is enough (25 "was not enough") | ~100 episodes collapsed (#5082, probably LR/stats). pi0 worked only at >400 demos (openpi #427). The chess study shows 100→10k demos taking success 9.9→60.2% (2611.12676) | Yes: our scripted generator makes data cheap, so test 500 vs 2,000 episodes |
| C9 | Official checkpoint configs and env defaults "just work" | 360 vs 256 px gives 0/20 vs 6/20 silently (#5185) | Yes: assert train/eval image shape equality in our wrapper |
| C10 | `transformers` and LeRobot offline mode (`HF_HUB_OFFLINE`) are supported | Tokenizer/backbone loading still reaches for hub repos (#5523, #4131, #2566) | **Yes, and must be checked:** load our HF repo in a container with an empty HF cache and network off |
| C11 | πRL / SimpleVLA-RL / RECAP: RL post-training lifts success a lot | Chess study: filtered BC, four RECAP variants, coached corrections and residual PPO all gave **no gain within noise** over plain BC. AIC participant abandoned IsaacLab RL. Published RL gains used 8xA800 or 8xH100 (SimpleVLA-RL, πRL) | Not in 24 h at reasonable cost (see B-RL) |

---

## PART B: Sept–Nov 2026 work (arXiv and blogs), one line each

Evidence quality: **A** = careful paper with numbers I read; **B** = abstract-level, authors' own numbers, plausible; **C** = abstract with no numbers, or a single small experiment. Every benchmark number below is the authors' own unless marked.

### B1. Fine-tuning recipes

| Work | Date | What | Evidence | Changes the 24 h plan? |
|---|---|---|---|---|
| VLA adaptation, chess (2611.12676) | 9 Nov | π0.5 + scripted randomised expert (93% success, retries, 8 mm offsets). Success scales 100→10k demos (9.9→60.2%). **LR cool-down over the final 10% adds up to 31 pts.** Validation loss and action error are useless for selection. Filtered BC, RECAP, coach and residual RL give no gain | A [read HTML] | **Yes.** Set `scheduler_decay_steps = total steps` (or branch-and-cool); scale scripted data; skip RL |
| bf16 update erasure (2610.31859) | 22 Oct | Keep trainable weights in fp32 | B (single author); replication says smaller effect | **Yes, cheap:** cast trainable params to fp32 |
| Right checkpoint for dexterous FT (2611.23676) | 18 Nov | π0.5: freeze the VLM, fully train the action expert; LoRA worst. SFT success does not predict post-RL success | B | Mildly: confirms `train_expert_only`-style or full FT over LoRA |
| Offline proxies for dexterous insertion (2610.40828) | 29 Oct | 281 policies, ~1,700 real trials. **Absolute actions improved VLA insertion by up to 70 pts.** ROI crop and base frame +70–100 pts for point-cloud policies. Only smoothness metrics correlate | A-/B (big real study) | **Yes:** use absolute joint targets, not deltas; select checkpoints in closed loop |
| PRISM precision forcing (2610.14704) | 10 Oct | Reweight flow-matching supervision toward precision-critical moments. Connector insertion, mating and screwing: 38.3→86.7% | B | **Possibly high upside:** a crude version (upweight loss on frames near insertion/seat) is a ~20-line change [inference] |
| Gaussian action readout (2610.40271) | 29 Oct | Replace flow sampling with a one-pass Gaussian readout; ~2x speed | B (+ community reimplementation #5173) | No (SmolVLA is already fast) |
| CoBoVLA (2611.22395) | 17 Nov | 250M model: LIBERO-Goal 91.4% vs 82.8% for SmolVLA LoRA | C | No |
| RePace demo speed-up (2611.34864) | 25 Nov | Speed up easy demo segments before fine-tuning, so the policy runs faster | C (no numbers) | **Yes, conceptually:** our score rewards speed (log2(60/t)), so generate fast transport and normal-speed seating in scripted data [inference] |

### B2. Goal-image conditioning

| Work | Date | What | Evidence | Changes plan? |
|---|---|---|---|---|
| Goal Images Are Control Targets (2610.24885) | 17 Oct | Rank goal-image generators by downstream success; ~7x over a proprietary editor | B | No (we receive goal images) |
| VisForce (2609.25785) | 22 Sep | VLA cross-attends the wrist image with a goal image | C | Weak support for feeding the goal image as an extra image token stream |
| Open-HumanWAM goal (2611.06817) | 4 Nov | Zero-shot visual-goal following via a world-action model | B | No (too big/new) |
| PILOT (2610.14335) | 9 Oct | Language→visual subgoals + VLA-initialised CEM; real UR5e 68.8% vs 13.8% policy-only | B | No |

**Finding:** no Sept–Nov paper gives a validated recipe for "goal image as an extra camera in SmolVLA/pi0.5". **[inference]:** the cheapest path is to add `observation.images.goal` as a 4th image feature; SmolVLA accepts any number of image keys. Then check for vision-ignoring with a "wrong goal image" ablation, as in lerobot #3591.

### B3. Data scaling and synthetic data / sim transfer

| Work | Date | What | Evidence | Changes plan? |
|---|---|---|---|---|
| Chess study (above) | 9 Nov | Log-linear gains from 100 to 10k scripted demos; no success below ~4k updates | A | **Yes:** generate thousands of scripted episodes, not 50 |
| πRL SFT data (2510.25889, older) | Oct 2025 (v3 Jan 2026) | ManiSkill SFT used **16,384 motion-planner episodes** | A [read] | Supports scripted mass generation |
| MetaFine 2nd place (2611.00615) | 31 Oct | Privileged scripted teacher + student-mistake corrections; make the teacher imitable | B | **Yes:** design the scripted expert to be imitable (smooth, consistent, observable corrections) |
| DataForgeVLA (2611.34287) | 25 Nov | Fully synthetic video-gen demos: 80% vs 90% real teleop (n=20) | C | No |
| 3DGS precise reaching (2610.35626) | 26 Oct | 1,500 generated wrist-cam trajectories beat 150 teleop (80.0 vs 58.7%) | B | Supports synthetic > small teleop |
| PhyVisGen (2609.25653) | 22 Sep | Synthetic-only demos: 65–95% on 5 real tasks | B | Supports top-3 real-arm run with sim-only data |
| SMART (2610.07652) | 6 Oct | >1M synthetic demos, zero-shot sim-to-real for articulated objects | B | Same direction |
| Marginal utility of exocentric views (2610.14075) | 6 Oct | Wrist-only is a strong baseline; ROI crop helps more than a head view | C | Mild: wrist camera matters most for seating |
| Homeward (2611.24455) | 18 Nov | Training-free re-rendering of an uncalibrated camera into the training view: π0.5 76.5→95.1% on LIBERO-Plus camera variants | B (~300k episodes) | **Possible high upside** for randomised camera poses, but it needs a training-view reference and depth; integration risk in 24 h |
| WACO (2611.24360) | 18 Nov | Canonicalise camera/base shift from one RGB-D frame, then fine-tune; +36.7 pts on a real UR5e | B | Idea only (no code confirmed) |

### B4. Precise insertion with VLAs

| Work | Date | What | Evidence | Changes plan? |
|---|---|---|---|---|
| PRISM (2610.14704) | 10 Oct | See B1 (38→87% on connector insertion, screws) | B | Yes (cheap variant) |
| SimPT (2610.29161) | 21 Oct | Automated sim interventions + RECAP refinement; real Ethernet insertion 72→96%, sim 76.5→79.4% | B | No (pipeline too heavy for 24 h) |
| Contact Harness (2611.29377) | 22 Nov | VLM agent + force/compliance skills: 90.7% full insertion over 15 connectors; VLA baselines ≤68.3% in sim | B | Hints that a *scripted final-seat primitive* beats an end-to-end VLA for the last mm [inference] |
| ForceBench (2610.19604) | 14 Oct | Adding wrist force to π0.5: sim 23→35%, real 40→63% | B | No (no force input in our spec) |
| Meituan-Robotics-0 (2611.08577) | 5 Nov | Ethernet insertion 70% | C | No |
| ScaleVLA (2611.21607) | 16 Nov | 552B model: charger insertion 4/10→9/10 | C | No |

### B5. Fast inference (chunking, RTC, distillation)

| Work | Date | What | Evidence | Changes plan? |
|---|---|---|---|---|
| What makes a VLA reactive (2611.15491) | 11 Nov | π0.5: **best prediction horizon ≈1 s**; best execution horizon is checkpoint-dependent; continuity matters more than latency | B | **Yes:** at 20 Hz, predict ~20–50 and execute ~10; tune `n_action_steps` per checkpoint in sim |
| DelayOPSD (2611.30534) | 23 Nov | On-policy self-distillation for async delay; SmolVLA 70.2→78.7% at 10-step delay | B | Only if the scorer is wall-clock async |
| VLA-SSD (2611.20460) | 16 Nov | One-step distilled head, 7.7x faster, −5.5% relative success | B | No |
| SOAR (2611.30363) | 23 Nov | One-step π0.5 head, 8.7 ms | C | No |
| Ground Your Steps (2611.34148) | 25 Nov | Training-free flow sampling schedule, +2.8 pts (π0.5, GR00T N1.7), code on GitHub | B | Optional late polish |
| Self-Refining VLA sampling (2611.29383) | 22 Nov | Test-time refinement, +5.3 pts on SmolVLA LIBERO; uncertainty AUC 0.851 for failure | B | Optional late polish; the uncertainty signal could trigger retries |
| FlowPAC (2611.28256) | 20 Nov | Token pruning + action caching, 2.13x speed-up | C | No |
| pi0.5 CUDA-graph / compile (lerobot #5148, transformers PR #50161) | Oct–Nov | 238→25 ms per chunk on H200 | community, measured | **Only if we use pi0.5.** Beware the 3–7 min compile warm-up under scorer timeouts |

### B-RL. Is RL on top of BC practical in 24 h? **No, not as a plan component.**

| Work | Date | Compute and setting | Verdict for 24 h |
|---|---|---|---|
| SimpleVLA-RL (2509.09674, ICLR 2026) | Sep 2025 | **8x A800 80GB**, full-param; ~512 trajectories/step; LIBERO 91→99%, one-traj SFT 48.9→96.9%; RoboTwin 2.0 38.3→68.8%. "Pushcut" shortcuts: the policy pushes instead of grasping [read] | Too heavy; shortcuts would hurt precision scoring |
| πRL (2510.25889) | Oct 2025/Jan 2026 | **8x H100**; π0.5 few-shot LIBERO 77.1→98.3%, ManiSkill 40.1→90.9% [read] | Too heavy; needs an RL-ready parallel sim with success signals |
| RECAP / π*0.6 (2511.14759) | Nov 2025 | No official training code; community "OpenPIE-0.6" self-reported, unverified [snippet] | No |
| Chess study (2611.12676) | 9 Nov 2026 | RECAP (4 variants), filtered BC, coach corrections, residual PPO (≤3° offsets): **no gain within noise** [read] | Strong negative evidence for 24 h |
| SimPT (2610.29161) | 21 Oct 2026 | RECAP-CF-LPF: +2.9 pts in sim | Gain too small for the effort |
| DSRL (2506.15799, RLinf docs) | 2025 | SAC in the noise space of a frozen π0, ~500K trainable params, black-box [snippet] | **The only plausible stretch:** cheap per step, but it needs a local copy of the scoring sim with a success/reward signal and spare GPU hours after BC is done. 2611.23676 pairs SFT with DSRL in sim |
| AIC participant (Discourse) | May 2026 | IsaacLab RL for insertion abandoned after heavy physics/controller matching | Practical warning |

**Cheaper RL-like alternative [inference]:** scripted-expert DAgger. Roll out the BC policy in our sim, have the privileged scripted expert label corrective actions at the states visited, aggregate and retrain. MetaFine 2nd place did exactly this ("corrections of the student's mistakes"). It reuses the data pipeline and needs no reward or critic. Budget one DAgger round if BC is done by about hour 14.

### B6. New open models (Sept–Nov 2026) that fit one H100

| Model | Date | Size | Evidence | Plan impact |
|---|---|---|---|---|
| REKI (2610.22178) | 15 Oct | 2.4B, VLM + flow expert; code, pretrained and fine-tuned weights released; "pose oscillations 4x rarer" | B (abstract, no numbers) | Interesting at ~3B, but not integrated with LeRobot; too risky to adopt on event day |
| FineART-VLA (2609.36416) | 29 Sep | size n/s; weights + data open; **already in LeRobot 0.6.2** (`policies/fineart_vla`) | B | Only if another agent shows it beats SmolVLA/pi0.5 on single-arm tasks; it is bimanual-focused. Also, lerobot #5184 says FineART data has `state[t] == action[t-1]` exactly |
| AIRoA-0 (2611.03815) | 2 Nov | size n/s; weights released; post-training <4 h on 8x H200 (authors) | C | No |
| GR00T N1.7 | GA Nov 2026 per a secondary source | ~3B class | [snippet] Voxel51 comparison | Possible ~3B alternative, but community reports of jitter/looping (#785) and few-shot overfitting (#441) |
| Praxis-1 (runwayml, in LeRobot docs) | ~Nov 2026 | 27B MoE per tracker [snippet] | — | Does not fit training-wise in 24 h; the rename_map recipe is broken (#5476) |
| HoloBrain-0.5, G0.7, SANA-Robot, X-World | Nov 2026 | various | C | No (unproven, not in our stack) |

Models already in LeRobot 0.6.2 (xvla, pi05, groot, wall_oss_05, eo1, molmoact2, lingbot_vla_v2, fineart_vla, smolvla) cover the ~0.5–4B range. Nothing released in Sept–Nov 2026 is a clear, proven upgrade for our setting [inference].

---

## Claims tested

| Claim | Verdict | Why |
|---|---|---|
| "Around 3B parameters is the sweet spot" (organisers) | **Unclear, leaning contradicted for a 24 h build** | Analogous contests were won with small or scripted-data policies: MetaFine 19M per-task, more than 2x π0; AIC ACT ~75 vs SmolVLA 40; the classical stack was best. Data volume/variability and recipe bugs dominated model size in every report. A 3B model also brings 2 s load times, compile warm-up and offline tokenizer traps |
| Training loss / validation loss / open-loop error predict success | **Contradicted** | 4 independent sources (A6) |
| RL on top of BC is practical in 24 h | **Contradicted (as a main track)** | 8-GPU budgets; null result in the chess study; AIC abandonment. DSRL or scripted DAgger is the only stretch |
| SmolVLA default fine-tune "just works" from the docs command | **Contradicted in detail** | `n_action_steps=50` costs 15–20 pts (C1). The decay schedule ignores `--steps`. `load_vlm_weights=False` default. Padded-dim loss bug. Silent camera/resolution mismatches |
| LoRA is a safe cheap substitute for full/expert fine-tuning | **Contradicted (weakly)** | openpi #1060; 2611.23676; GR00T maintainer remark |
| fp32 master weights give large gains | **Unclear** | Paper says yes; independent replication finds a small, non-significant effect at default LR. The fix is cheap, so apply it anyway |
| RTC fixes chunk jitter | **Partly confirmed** | It fixes boundary inconsistency from latency (docs, GR00T maintainers), not jitter from the padded-dim bug |
| More episodes always help | **Confirmed with a caveat** | Log-linear in the chess study; AIC: variability matters more than count |
| VLAs generalise to moved cameras/objects after small fine-tunes | **Contradicted** | GR00T #441 and #130; LIBERO-Plus camera-variant drops in Homeward |

---

## What this means for our plan (concrete settings)

These assume SmolVLA in LeRobot 0.6.2 as the base. Most items carry over to pi0.5.

1. **Data first, from a privileged scripted expert in Isaac.** Make it imitable: smooth, consistent grasp approach, explicit small correction motions, retries on missed grasp.
   - Randomise everything the eval randomises, *especially camera poses and fixture position*.
   - Target **≥1,000–3,000 episodes** across public tasks, not 50.
   - Record joint-position **absolute** targets at 20 Hz.
   - Speed up transport segments; keep seating at normal speed (RePace idea).
2. **Launch command shape:**
   - `--policy.path=lerobot/smolvla_base` with an explicit `--rename_map` for wrist/left/right/goal cameras, *or* `--policy.type=smolvla --policy.load_vlm_weights=true`.
   - Always pass `--policy.n_action_steps` explicitly. Print feature keys and shapes at step 0.
3. **Schedule:** `--steps=S --policy.scheduler_decay_steps=S` (cool to `decay_lr` at the end) and `--policy.scheduler_warmup_steps=1000`, lr 1e-4, batch 64.
   - Save every ~2k steps, but also produce a *cooled* endpoint.
   - **Select checkpoints only by closed-loop sim success** (≥50 randomised episodes, held-out camera poses), never by loss.
4. **Normalisation gate (5 min, before every training run):** floor any std < 1e-3·range in `meta/stats.json`. Recompute stats after any dataset edit.
   - After training, run the round-trip span test (predicted per-joint span ≥ 70% of demo span on dataset frames, through the *saved* processors).
5. **Two one-line patches worth making** [inference, low risk]:
   - (a) Keep all 32 padded action dims in the loss (`modeling_smolvla.py` L325), as openpi does.
   - (b) Cast trainable params (expert + projections) to fp32 at init and assert `param.dtype` at step 0.
   - Run A/B only if a spare GPU exists; otherwise apply both.
6. **Execution:** chunk 50 as pretrained, `n_action_steps` ≈10 (sweep 5/10/20 in sim). Add RTC (`execution_horizon=10`, `max_guidance_weight=10`) only if the scorer is asynchronous. Binarise the gripper with hysteresis.
7. **Images:** train at exactly the eval camera resolution; assert shape equality. Goal image as a 4th image key. Run a "wrong goal / blank camera" ablation to prove the policy uses vision.
8. **Precision:** upweight the flow-matching loss (×3–5) on frames within the last ~1 s before seating/release (crude PRISM) [inference]. Consider a scripted final-seat micro-primitive only if the rules allow hybrid policies.
9. **Offline packaging (hard gate before the first hourly submission):** one HF repo containing policy weights, pre/post-processor JSON, *and* the SmolVLM2 (or PaliGemma) config, processor and tokenizer files, with `vlm_model_name`/`tokenizer_name` rewritten to resolve inside the snapshot.
   - Test it in a clean container with `HF_HUB_OFFLINE=1`, an empty cache and no network.
   - Measure cold-start time; avoid `torch.compile` unless warm-up fits the scorer's limits.
10. **RL:** none on the critical path. If BC is done by about hour 14, run one round of **scripted-expert DAgger** (relabel states visited by the policy). DSRL is a stretch only for a teammate with idle GPU time.

## Surprises / high-upside ideas

- **The padded-action-dim loss bug** in LeRobot's SmolVLA/pi0/pi0.5 (#5335) is a plausible hidden cause of jitter that most teams on the starter example will have. The fix is one line. Its success impact is unmeasured.
- **The LR cool-down trap:** a LeRobot run shorter than 30k steps never anneals. Cooling added up to 31 points in a careful π0.5 study. Most teams will submit uncooled checkpoints.
- **`n_action_steps=50` shipped default** costs 15–20 LIBERO points versus 10, per independent paired measurements.
- **SmolVLA checkpoints are not self-contained offline:** backbone config, processor and tokenizer are fetched from another repo. A team that only uploads `model.safetensors` + config may fail every scored run.
- **Analogue contests reward scripted-teacher data volume over model size:** MetaFine 2nd place with 19M-parameter students, AIC ACT on CheatCode data. That makes our Isaac scripted generator likely the biggest edge, and the hourly-submission budget is best spent on data or variability ablations.
- **Homeward-style camera canonicalisation** (training-free, +19 pts for π0.5 on LIBERO-Plus camera variants) directly targets the randomised-camera-pose eval. High upside if code exists and depth is available; otherwise copy the idea by randomising camera poses heavily in training data.
- **Vision-ignoring is common:** blacked-out cameras still gave 60% on LIBERO. Hidden tasks will expose it, so run the blank-camera / wrong-goal ablation early.

## Key URLs

- **LeRobot issues:** #5082, #5289, #4973, #5185, #5476, #5523, #5148, #5173, #5099, #5335, #2559, #2853, #2354, #3591, #4131, #2356, #5525, #5102 — https://github.com/huggingface/lerobot/issues/<n>
- **openpi:** #1060, #814, #899, #427, #672 — https://github.com/Physical-Intelligence/openpi/issues/<n>
- **GR00T:** #285, #130, #441, #785 — https://github.com/NVIDIA/Isaac-GR00T/issues/<n>
- **IsaacLab:** #3443, #4083, #4502 — https://github.com/isaac-sim/IsaacLab/issues/<n>
- **AIC Discourse threads:**
  - https://discourse.openrobotics.org/t/my-first-results-pi0-5-vla-policy/53670
  - https://discourse.openrobotics.org/t/learnings-from-the-qualification-phase-and-what-next/54899
- **Blogs and guides:**
  - https://particula.tech/blog/vla-fine-tuning-0-percent-success-rate
  - https://voxel51.com/guides/vla
  - https://cwoodhayes.github.io/projects/lehome-challenge-2026/
  - HN PhAIL: https://news.ycombinator.com/item?id=47589797
- **arXiv:** 2611.12676, 2610.31859, 2611.23676, 2610.40828, 2610.14704, 2611.00615, 2611.15491, 2611.24455, 2611.24360, 2610.40271, 2611.20460, 2611.30534, 2610.29161, 2611.29377, 2611.34864, 2611.13160, 2611.34148, 2611.29383, 2610.22178, 2609.36416, 2509.09674, 2510.25889, 2506.15799 — https://arxiv.org/abs/<id>
