# 01 — SmolVLA (LeRobot) fine-tuning: best recipe, ceiling, failure modes

Research date: 27 Nov 2026. Local source: LeRobot 0.6.2 at `~/VatoLabs/lerobot` (HEAD d3793b7, 23 Oct 2026). Upstream `main` is now 0.7.x (v0.7.0 released 5 Nov 2026).
Evidence tags: [read] = I read the primary page, code or paper myself; [snippet] = from a search snippet or secondary summary only; [community report] = issue, forum or blog claim (a lead, not a fact); [inference] = my own reasoning.

---

## 0. Bottom line (TL;DR)

1. **The out-of-the-box settings are wrong for us in four ways that most teams won't notice.**
   - `n_action_steps=50` executes 2.5 s open-loop at 20 Hz. Multiple independent paired studies show it costs 15-28 pp on LIBERO, which also runs at 20 Hz.
   - The default `lerobot-train` batch size is 8, not 64.
   - The cosine LR schedule bottoms out at 30k steps whatever `--steps` says.
   - The trainable action expert is stored in bf16 with no fp32 master copy, so AdamW silently drops small updates.
2. **The 4th (goal) camera won't be used unless you force it.** When you fine-tune from `lerobot/smolvla_base`, LeRobot keeps the base checkpoint's `input_features`: three cameras `camera1..3` and a 6-D state. A goal camera is either rejected or silently dropped. Fix it with `--policy.input_features=null --policy.output_features=null`, or by editing a local copy of `config.json`. Adding cameras adds no parameters.
3. **The ceiling is low for generalisation.** Independent 2026 measurements put SmolVLA far below pi0.5 on every multi-task or compositional test I found:
   - LIBERO-10: 38/100 vs 91/100.
   - ATOM-Bench composition: 0% vs ~16%.
   - SO-101 4-task bench: 32.5% vs 56.25%, with recovery 3% vs 31%.
   - The authors' own LIBERO average (87.3%) doesn't reproduce from the released checkpoints: independent runs give 57-73%, or about 77-90% per suite with the right `n_action_steps`.

   SmolVLA is a good, cheap baseline and fallback. Its weak points are instructions it hasn't seen, colour and attribute discrimination, precise grasps and failure recovery, which are exactly what hidden tasks and seating parts reward.
4. **Best recipe** (details in section 7):
   - start from `smolvla_base`, with input features reset to 4 cameras plus a 7-D state;
   - batch 64-128, peak LR 1e-4, warmup 1k, cosine decay over the actual number of steps, 20-40k steps;
   - action expert in fp32 with bf16 autocast;
   - one arm with `train_expert_only=False` (vision encoder still frozen);
   - colour and affine augmentation on;
   - trim idle frames at the start of demos;
   - infer with `n_action_steps≈10` (sweep 5/10/25), a static camera order, and the warm-up and compile fixes.

---

## 1. Local source: what the defaults actually are (LeRobot 0.6.2)

| Setting | Class default (`configuration_smolvla.py`) | `lerobot/smolvla_base` config.json (cached snapshot 5e8d12a) | Notes |
|---|---|---|---|
| `chunk_size` / `n_action_steps` | 50 / 50 (L29-30) | 50 / 50 | 50 = 2.5 s open loop at 20 Hz. See section 3 |
| `n_obs_steps` | 1 (L28) | 1 | No history |
| normalisation | VISUAL IDENTITY, STATE MEAN_STD, ACTION MEAN_STD (L32-38) | same | Stats always come from the fine-tune dataset (lerobot_train.py L678-704) |
| `max_state_dim` / `max_action_dim` | 32 / 32 (L41-42) | 32 / 32 | Zero-padded (modeling_smolvla.py L462-471). A UR 7-D state/action fits easily |
| `resize_imgs_with_padding` | (512, 512) (L45) | [512, 512] | Aspect-preserving resize then pad (modeling_smolvla.py L403-410). The docstring at L386 wrongly says 224 |
| `empty_cameras` | 0 (L49) | 0 | Adds masked blank slots only for *missing* keys (L127-133, modeling L426-432) |
| `tokenizer_max_length` | 48 (L60) | 48 | `pad_language_to`: class "longest" (L94), base "max_length" |
| `num_steps` (flow-matching Euler steps) | 10 (L63) | 10 | |
| `freeze_vision_encoder` | True (L69) | true | |
| `train_expert_only` | True (L70) | true | Freezes the *whole* VLM, connector included (smolvlm_with_expert.py L152-160) |
| `train_state_proj` | True (L71) | true | state_proj is trainable even in expert-only mode (modeling L595-597) |
| optimizer | AdamW lr 1e-4, betas (0.9, 0.95), eps 1e-8, wd 1e-10, grad-clip 10 (L74-79, L135-143) | same | |
| scheduler | warmup 1000, cosine decay over 30,000 steps to 2.5e-6 (L81-83) | same | Auto-shrinks only if `steps < 30k` (optim/schedulers.py L145-162). If `steps > 30k`, LR sits at 2.5e-6 after step 30k |
| VLM | SmolVLM2-500M-Video-Instruct, first 16 layers, expert width ×0.75, cross-attn with SA every 2 layers (L85-99) | same | 450.0M params: vision 86M, connector 12M, text 205M, expert 98M (my count from the safetensors header) |
| `compile_model` | False, "max-autotune" (L107-108) | n/a | |
| `rtc_config` | None (L105) | n/a | `supports_rtc()` is True (modeling L150) |
| Train-script defaults | `batch_size=8`, `num_workers=4`, `steps=100_000` (configs/train.py L132-142) | n/a | The docs' command passes `--batch_size=64 --steps=20000` explicitly |
| Augmentation | `image_transforms.enable=False`. When enabled: brightness, contrast, saturation, hue, sharpness and affine (±5°, ±5% translate), up to 3 per frame, optional GPU backend (transforms/transforms.py L1452-1515) | n/a | |
| EMA | off (configs/default.py L199) | n/a | |
| Relative (delta) actions | **Not supported for SmolVLA.** pi0/pi05 have `use_relative_actions` (configuration_pi0.py L55-57) | n/a | |
| Precision | Expert built from the VLM's bf16 text config. `smolvla_base` stores 129 expert tensors in BF16 (only the 16 cross-attn K/V `nn.Linear` replacements and the projections are F32). SmolVLA ignores `policy.dtype` in 0.6.2 (no hit in grep) | n/a | See section 4.4. The fix PR #5111 is still open |

Other code facts [read]:
- **Prefix layout per camera.** Each camera gives 64 visual tokens: SigLIP at 512 px, then pixel-shuffle connector (`embed_image`, smolvlm_with_expert.py L202-215; 64 tokens confirmed by the paper and blog). The prefix is all images, then up to 48 language tokens, then **one state token** (modeling L605-697). It is fully bidirectional (`att_masks` 0) except the state token. With 4 cameras the prefix is ≈ 4×64 + 48 + 1 = 305 tokens.
- **No per-camera identity embedding.** Cameras are distinguished only by their order in `config.image_features` (and so by RoPE position). Order must be identical in training and inference [read + inference]. One user reports that swapping camera order at inference hurt results (#1763) [community report].
- **Missing-camera slot shift.** `prepare_images` appends the *present* cameras first and then blanks (modeling L391-432). If a non-last camera is missing, every later image lands in the wrong slot (issue #5118, opened 27 Oct 2026, open) [read].
- **Partial unfreeze.** With `train_expert_only=False` the VLM trains except the last text layer, the final norm and `lm_head` (smolvlm_with_expert.py L161-187). The vision tower stays frozen if `freeze_vision_encoder=True`; the connector then trains. Upstream PR #4019 (merged Jul 2026) fixed the earlier bug where these patterns didn't match and the "frozen" layers trained anyway. Our local copy has the fix (it raises on unmatched patterns, L182-187).
- **Features are not refreshed from the dataset.** `make_policy` refreshes `output_features` from the dataset but sets `input_features` only `if not cfg.input_features` (policies/factory.py L303-305). Visual consistency is checked only when there's no `rename_map` (factory.py L412-413; utils.py L233-258).
- **PEFT/LoRA.** Supported, targeting expert q/v plus the state/action projections by default (modeling L473-482; docs/source/peft_training.mdx L11-50, which also shows `--policy.input_features=null --policy.output_features=null`).
- **Tokenizer truncation.** On by default (processor/tokenizer_processor.py L81-85). A newline is appended to the task (processor_smolvla.py L68).

---

## 2. Benchmarks: who measured what

### 2.1 Authors' own (Shukor et al., arXiv 2506.01844, 2 Jun 2025) [read]

| Benchmark | SmolVLA 0.45B | Comparator | Note |
|---|---|---|---|
| LIBERO avg (S/O/G/L) | 87.3 (90/96/92/71) | pi0 3.3B 86.0; OpenVLA 76.5 | **"VLA pt.: No"**: the LIBERO models were trained from the VLM on LIBERO, *not* from `smolvla_base`. Recipe: 100k steps, batch 64 |
| Meta-World avg | 57.3 | pi0 47.9-50.5 | |
| SO-100 real, multi-task (pick-place, stack, sort) | 78.3 | pi0 61.7; ACT (single-task) 48.3 | Pretraining on community data: 51.7 → 78.3 |
| SO-101 pick-place lego | 90 in-dist / 50 OOD | ACT 70 / 40 | |
| Async vs sync (SO-100) | 73.3 vs 78.3 success; 9.7 s vs 13.75 s per task; 19 vs 9 cubes in fixed time | n/a | No ms latency reported anywhere in the paper |

Paper ablations that matter for us [read]:
- **Chunk size, LIBERO:** n=1 gives 50.0, 10 gives 84.0, 30 gives 78.5, 50 gives 80.3, 100 gives 74.5.
- **Actions executed before re-observing:** 1 gives 80.3, 10 gives 82.8, 30 gives 70.8, 50 gives 51.8.
- **State placement:** in the prefix (VLM side, with cross-attention) 80.3 vs suffix 73.3.
- **Loss:** flow matching 80.25 vs L1 regression 75.25.
- **VLM layers kept:** N=16 gives 78.5, N=32 gives 80.3.
- **Pretraining recipe:** VLM frozen, only the expert trained; AdamW (0.9, 0.95); cosine from 1e-4 to 2.5e-6; bf16 plus torch.compile.

### 2.2 Independent reproductions of the released LIBERO checkpoints (all [read] on GitHub)

| Who / when | Checkpoint, setting | Result |
|---|---|---|
| Hesh0629, #2354, 1 Nov 2025 | HuggingFaceVLA/smolvla_libero, n_action_steps=1 | S 73 / O 91 / G 83 / L 43 (paper: 90/96/92/71) |
| Lchaerin, #2354, Nov 2025 | same | S 83 / O 96 / G 87 / L 38 |
| zouyuanpeng, #3264, Apr 2026 | same, n=10 | O 93 / G 81 / S 63 / L 56, avg 73.25 |
| ivelin, #2354, 18 Nov 2026 (pre-registered) | lerobot/smolvla_libero, shipped n=50 | **62.75%** (S60/O62/G80/L49). Spatial = 77 at n=10 |
| MJHolics, #4614, 24 Sep 2026 | lerobot/smolvla_libero, libero_spatial, 150 ep each | n=1 82.7%, 5 76.7%, 10 76.0%, 25 70.7%, **50 48.7%** |
| stock-code, #4614, 17 Nov 2026 | same, libero_object 800 paired ep | n=10 90.0% vs n=50 70.6% (+19 pp, CI +14 to +25). Spatial: 77.8 vs 63.0 (+15) |
| sudarshan-sridhar, #5185, 23 Nov 2026 | HuggingFaceVLA/smolvla_libero, n=10 vs **lerobot/pi05_libero_finetuned_v044**, LIBERO-10 | **SmolVLA 38/100 vs pi0.5 91/100** |
| reobf, #2354, Jun 2026 | n/a | HuggingFaceVLA checkpoint uses 32 VLM layers and expert ×0.5, not the paper's 16 / ×0.75. A from-scratch fine-tune reached 82% max at n=10 |

Verdict: the paper's LIBERO number is not reproduced by anyone from the released checkpoints. The released `train_config.json` is said to be 25k steps at batch 32, against 100k at batch 64 in the paper (ivelin, #2354) [community report]. `n_action_steps` is the single largest factor.

### 2.3 Independent head-to-heads, 2026 (most relevant to claim e)

| Source (date) | Setup | SmolVLA | pi0.5 | Others |
|---|---|---|---|---|
| ATOM-Bench, arXiv 2606.16826 (15 Jun 2026) [read] | Franka + Robotiq 2F-85 and Cobot Magic; 15 atomic tasks × 100 demos; SmolVLA via **LoRA**, pi0.5 full FT | Atomic SR: Franka motor 17.5, instruction 11.4. **Composition SR 0.0** on both robots | Atomic SR: motor 46.2, instruction 94.3. Composition 15.8 / 16.7 | SmolVLA was the weakest of 5. The authors blame weak atomic skills, not composition. Caveat: LoRA handicaps SmolVLA |
| SO-101 failure/recovery bench, arXiv 2606.08881 v2 (Jun 2026) [read] | 4 tasks × 100 demos, 20 trials each | 32.5% avg; recovery **3.23%**; failed trials show 93% grasp instability and 94% repetition loops | 56.25%; recovery 30.77% | ACT 33.75%; Wall-X 51.25% |
| "From 12 to 200 demos", arXiv 2610.37170 (27 Oct 2026) [read] | SO-101 green-ball pick-place with distractors; SmolVLA expert-only, 20k × 64, lr 1e-4, n_action_steps 50 | 5 / 10 / **53** / 35 / 38% at 12/25/50/100/200 demos. **94/200 episodes never started moving** | expert-only 40 → 73%; **LoRA 4/110** | ACT 93% at 100 demos |
| TU Wien HSR 11-DoF, arXiv 2606.00253 (29 May 2026) [read] | Mobile manipulation; SmolVLA expert-only, 50k steps, batch 32 | 3.5/4. Best checkpoint at 40k, overfit by 50k. Gripper closes ~20 cm early | 4.0/4 (p=0.010) | n/a |
| ROS2SmolVLA, arXiv 2608.23320 (24 Aug 2026) [read] | **UR10e + Robotiq Hand-E**, 3 cameras (2 Kinect + wrist), 349 episodes, Cartesian delta actions | ID pick 78% / place 72%; OOD pick 77% / place 47%. Ignores colour in prompt (gray 20%) | n/a | **`train_expert_only=False` + `compile_model=True` "gave better learning"**. 200k steps > 50k. 25 h on L40S. Authors say it's "too low for real-world deployment" |
| Camera-conditioning, arXiv 2510.02268 (Oct 2025) [read] | RoboSuite, smolvla_base fine-tune | Lift 19.6 → 54.4 with camera-pose (Plücker) conditioning; +3 to +35 on 6 tasks | n/a | Random-crop augmentation "consistently improves" (policy not named) |
| fp32 master-weights study, arXiv 2610.31859 (22 Oct 2026) [read abstract] | LIBERO-Object | Default LR: fp32 copy adds +10.2 pp (50-step chunks) or **+4.2 pp (re-plan every 10)**. At 10× lower LR: 4.3 → 49.3% | default LR 89.0 → 97.7 | Says 99% of sampled full-weight SmolVLA fine-tunes on HF keep the expert in bf16 |
| RoboCasa instruction mismatch, #4548 (1 Sep 2026) [read] | lerobot/smolvla_robocasa, trained on bare task names | **0/41** with natural-language eval instructions vs 4/9 with training-style names | n/a | Shows instruction phrasing OOD is catastrophic |
| Federated FT, arXiv 2609.22973 (Sep 2026) | LIBERO | LoRA trails full FT by ~20 pp for SmolVLA; LoRA ≈ full for pi0.5 | n/a | [snippet] only. I couldn't verify the numbers from the abstract |

### 2.4 Inference latency (no H100 numbers exist; closest measurements)

| Source | GPU, cameras | Eager per chunk | Compiled |
|---|---|---|---|
| PR #4634 (H200, arun-elr, Oct 2026) [read] | H200, 3 cams (198 prefix tokens) | **179.4 ms** (denoise loop 149.6 ms) | 42.6 ms (loop 13.4 ms) |
| PR #4634 (RTX 4090) [read] | 1 cam | 207 ms | 42.3 ms |
| PR #4634 (RTX 5090 laptop) [read] | 3 cams | 100-112 ms | 41-45 ms. First call 52-108 s (compile) |
| PR #5067 (H20) [read] | 1 cam | 166 ms | n/a |
| Issue #2174 (RTX 4090, Oct 2025) [read] | n/a | smolvla_libero (32 layers) ≈ 370 ms, 16 layers ≈ 170 ms, **vs pi0.5 ≈ 170 ms** | n/a |

**Takeaways:**
- In LeRobot's eager implementation SmolVLA is overhead-bound: 10 denoise steps with `DynamicCache.crop` each step. It is **not faster than pi0.5 per chunk** on big GPUs [read #2174 + inference].
- On an H100 with 4 cameras, expect ≈150-200 ms eager and ≈40-50 ms with the static-KV plus compile PR [inference from the H200 and 4090 rows]. Prefix encoding is about 25-35 ms of that and grows with camera count.
- PR #4634 is not merged and not in our local 0.6.2. The built-in `compile_model=True` compiles the whole `sample_actions`, but the in-place cache crop limits the gain (#4633) [read].
- At 20 Hz with `n_action_steps=10` we need one chunk per 0.5 s, so even eager meets the budget. If the harness steps the sim synchronously with the policy, latency costs wall-clock time only [inference]. If it's real-time, use RTC or `lerobot-policy-server` style overlap.

### 2.5 Successors (Sep-Nov 2026)

- **No "SmolVLA2" from Hugging Face exists.** Searches, the LeRobot v0.6.0 and v0.7.0 release blogs, and the issue tracker show nothing [read v0.7.0 blog; snippet for the rest].
- v0.7.0 (5 Nov 2026) adds larger VLAs and WAMs instead: G0.5 (Qwen3.5-2B), LingBot-VLA 2.0 (~6B), DM0.5 (~5B), Wall-OSS-0.5 (4B), FineART-VLA, Cosmos 3, LaWAM, Long-WAM, FLUX 3. It also replaces `lerobot.async_inference` with `lerobot-policy-server` (Zenoh) [read].
- Community derivatives:
  - SmolVLA-MoE (arXiv 2610.30732, LIBERO 84.25%) [snippet].
  - VLA-0-Smol (same SmolVLM2-500M backbone, autoregressive text actions): LIBERO 94.1, but slow, and it *needs* the vision encoder fine-tuned (freezing it on PushT: 57.8 → 25%) [read].
  - FlowDAgger noise-space adaptation for SmolVLA/pi05 (PR #5219, 3 Nov 2026, open) [read].
- Upstream maintenance is ongoing (static-KV compile, SDPA backend −20% train VRAM in #4181, gradient checkpointing in #4150, fp32 weights in #5111). All are open PRs, none in our 0.6.2 [read].

---

## 3. Action chunking: the most important knob

- The paper's own ablation: executing 50 actions gives 51.8% vs 82.8% for 10 [read].
- Independent paired runs confirm on two suites and three platforms: −15 to −28 pp at 50 vs 10. n=1 is marginally better than 10 in simulation (82.7 vs 76.0) [read #4614].
- On real arms, n=1 "hunts". The robot can't commit, so 10-25 is recommended (AIWintermuteAI, #2915, Aug 2026; jdcjonathan, Oct 2026) [community report].
- LIBERO is a 20 Hz delta-action sim, the same control rate as our task. That makes these the most transferable numbers we have [inference].
- **Recommendation:** train with `chunk_size=50` (the pretrained expert's shape, and the paper's validated pairing). Evaluate with `n_action_steps ∈ {5, 10, 20}`, which is a free inference-time knob; set it in the uploaded `config.json`. Optionally retrain with `chunk_size=20-30` if precision insertion suffers; the code has no learned positional table for chunks (modeling L699-740) [read + inference].
- Note: `select_action` refills only when the queue is empty (modeling L278-288). Without RTC there is no blending between chunks [read].

---

## 4. "It only worked after I changed X" and failure reports

### 4.1 Config and plumbing traps

1. **Stale `input_features`** (#4517, 26 Aug 2026) [read].
   - Fine-tuning from `smolvla_base` keeps state [6] and three `camera1..3` keys.
   - 7 official `lerobot/smolvla_*` checkpoints and 39% of sampled `smolvla_base` fine-tunes carry wrong configs.
   - Upstream fix #4540/#5037; not in our 0.6.2 (factory.py L304).
   - **Fix:** `--policy.input_features=null --policy.output_features=null` (docs/source/peft_training.mdx L22-23).
2. **n_action_steps=50 shipped** (#4614): see section 3.
3. **LR collapses after 30k steps** (#2558, Dec 2025) [read].
   - "Model stops learning after 30k." Fix: `--policy.scheduler_decay_steps=<total steps>` (the commenter used warmup 2000, decay 45000).
   - reobf (#2354): "100k steps is mostly equivalent to 30k".
4. **Normalisation stats come from the fine-tune dataset and must ship with the checkpoint** (#5082, Oct 2026) [read].
   - Amplitude collapse (gripper span 6.9° vs 32° in demos) on ~100 episodes.
   - Suggested causes: a processor or stats mismatch at rollout, too low an LR (1e-5), and batch 8. The issue is unresolved; a warning PR (#5091) is open.
5. **Image resolution mismatch** (#5185) [read]. The env rendered 360 px while the checkpoint was trained at 256 px.
   - A small sample showed 0/20 vs 6/20, but a larger test showed no overall difference (38 vs 37/100).
   - Lesson: render at the training resolution anyway. Resizing hides the mismatch silently.
6. **Instruction phrasing** (#4548): 0/41 with natural-language prompts vs 4/9 with the training strings [read]. Pretraining-era community data had noisy and short task strings.
   - For us, hidden tasks may use new phrasing, so train with paraphrase augmentation and keep the train/eval template identical [inference].
7. **Camera order and missing cameras:** see section 1 (#1763, #5118).
8. **bf16 trainable weights:** see section 4.4.
9. **Video-decoding bottleneck.**
   - "Dataloader blazingly fast for ACT, very slow for SmolVLA/DP" on an H100 (#1488) [read].
   - 25k steps took >48 h on an A40 with image storage (#2259) [community report].
   - With 4 cameras × batch 64 = 256 frame decodes per step. Raise `num_workers` (8-16), use torchcodec, store frames at ≤256-320 px, and watch `data_s` in logs [inference].
10. **Dataset version caches.** Stale cached dataset versions caused feature mismatches (#2259) [read].

### 4.2 Training-regime reports

- **Expert-only vs partial unfreeze:**
  - ROS2SmolVLA (UR10e, the closest embodiment to ours): `train_expert_only=False` + `compile_model=True` "gave better learning" [read].
  - The released `smolvla_libero` train_config is a full fine-tune per ivelin (#2354) [community report].
  - #5082 is trying the same unfreeze; no result yet [read].
  - Paper default and 2610.37170 used expert-only (53% peak) [read].
- **Vision encoder unfreeze:**
  - One user found that features for "green duck" vs "yellow duck" were nearly identical, so the frozen VLM can't separate colours (#1774) [community report].
  - PR #4214 (a `fine_tune_vision_encoder` flag) was closed in Jul 2026 for lack of evidence [read].
  - ROS2SmolVLA's colour adherence was weak even with the VLM unfrozen and vision frozen [read].
  - VLA-0-Smol needed the vision encoder unfrozen on the same backbone [read].
  - So it's untested for SmolVLA: an ablation candidate, with a 0.1× LR multiplier on the vision tower as suggested in #1774 [inference].
- **LoRA:** consistently bad for small or flow models (pi0.5 LoRA 4/110 vs expert-only 130/200 in 2610.37170; SmolVLA LoRA about −20 pp per 2609.22973 [snippet]). Don't use LoRA for SmolVLA; it's only 450M [inference].
- **Steps and data:**
  - 50 well-structured episodes (10 per variation) worked for HF; 25 didn't (docs/source/smolvla.mdx L36-42) [read].
  - 70 episodes, batch 8, 40k steps on an A100 = 180 min (masato-ka, #2915) [community report].
  - Best checkpoint at 40k of 50k at batch 32 (2606.00253) [read].
  - 200k steps much better than 50k with 349 episodes (ROS2SmolVLA) [read].
  - Fixed 20k × 64 under-trains at 200 demos (2610.37170 caveat) [read].
- **Non-start failure:**
  - SmolVLA "never started" in 94/200 episodes (2610.37170) [read].
  - Trimming idle lead-in frames cut Diffusion Policy non-starts from 106/110 to 15/150. It wasn't tested on SmolVLA, but the mechanism is the same: idle frames teach "stay still" [read + inference].
  - Trim the stationary prefix and suffix of every teleop episode.
- **Multi-task merging:** merged LIBERO/task datasets perform worse than single-task (#1674, #1316: lidc54, kaaatsu32329: "merged 8 tasks and it was bad") [community report]. The paper claims multi-task helps (SO-100: 40 → 51.7 without pretraining) [read]. The evidence is mixed and leans negative at this model size.
- **Real-robot behaviour:** grasp instability, repetition loops, and premature gripper closing (2606.08881; 2606.00253) [read]. A hackathon team saw a shaky arm after only 1k steps [snippet].

### 4.3 Version drift

- 0.4.4 → 0.5.x reported loss is ~33% higher only because #3434 stopped counting padded actions in the mean, not because the model got worse (#3916) [read].
- The MuJoCo ≥3.4 LIBERO spatial task-5 breakage (#4390) is irrelevant to us.

### 4.4 Precision: bf16 expert (high-impact, easy)

- `smolvla_base` stores the expert in BF16 (verified from the safetensors header).
- In LeRobot 0.6.2 AdamW updates bf16 weights directly, with no fp32 master copy.
- arXiv 2610.31859 (22 Oct 2026) shows ≥79% of updates are rounded away. For SmolVLA at the default LR with 10-step re-planning, an fp32 copy gives +4.2 pp; with 50-step chunks, +10.2 pp [read abstract].
- PR #5111 (open) shows lower training loss with fp32 trainable weights plus bf16 compute [read].
- **Fix (one line):** after building the policy, `policy.model.vlm_with_expert.lm_expert.float()`, and keep `--accelerator.mixed_precision=bf16` for speed. The paper describes it as a one-line change [inference + read].

---

## 5. Claims tested

| # | Claim | Verdict | Why |
|---|---|---|---|
| a | "SmolVLA docs: 20k steps ~4 h on one A100 at batch 64" | **Confirmed as a doc statement; real throughput unclear** | `docs/source/smolvla.mdx` L50 says "20k steps will roughly take ~4 hrs on a single A100", and the example command at L57-66 uses `--batch_size=64 --steps=20000` [read]. The HF blog calls 20k "10% of training budget" and gives no time [read]. The paper's own results used 100k (sim) or 200k (real) steps [read]. Independent timings vary with the dataloader: 40k × batch 8 in 3 h on an A100 [community report]; 25k steps >48 h on an A40 with image storage [community report]; 200k in 25 h on an L40S [read]. With 4 cameras, decoding may dominate [inference]. Note the CLI default batch is 8 (configs/train.py L133), not 64 |
| b | "VLM frozen by default" | **Confirmed** (and stronger than stated) | `freeze_vision_encoder=True`, `train_expert_only=True` (configuration_smolvla.py L69-70; smolvla_base config.json L70-71). `train_expert_only` freezes *all* VLM parameters, connector and word embeddings included, and puts the VLM in eval mode (smolvlm_with_expert.py L152-160, L193-200). The action expert, state_proj (`train_state_proj=True`, L71), action in/out projections and time MLP still train. The paper says the same [read] |
| c | "Instruction tokenizer capped at 48 tokens" | **Confirmed** | `tokenizer_max_length=48` (configuration_smolvla.py L60), passed as `max_length` (processor_smolvla.py L69-74), with `truncation=True` by default (processor/tokenizer_processor.py L85). smolvla_base pads to `max_length` (policy_preprocessor.json). Longer instructions are silently truncated; a newline is appended first. You can raise it when fine-tuning, since language embeddings come from the frozen VLM and nothing learned depends on 48 [inference]. 48 tokens is plenty for "pick the M8 washer and place it on peg 3" [inference] |
| d | "SmolVLA iterates over all image features so a 4th goal camera works if fine-tuned with it" | **Partly true; misleading as stated** | It iterates over `config.image_features`, not over what's in the batch (modeling_smolvla.py L391-392). Batch images not in the config are ignored. When fine-tuning from `lerobot/smolvla_base`, the config keeps its 3 base cameras (factory.py L304-305). A 4-camera dataset with other names either fails validation (no rename_map; utils.py L257-258) or, with a rename_map to camera1-3, silently drops the 4th. It works if you reset the features (`--policy.input_features=null --policy.output_features=null`, or edit `config.json`). No new parameters are needed (64 tokens per camera, padding mask per camera). Caveats: (i) cameras have no identity embedding, so the goal image is distinguished only by its slot order, which must be fixed; (ii) pretraining used ≤3 views ("unused extra views dropped", paper §3) [read], so a 4-image prefix is out of distribution and needs real fine-tuning; (iii) with the VLM frozen, the comparison of goal vs current scene must be learned by the expert through cross-attention to frozen features [inference]. GIFT (arXiv 2609.07006, Sep 2026) injects the goal image through a zero-init conv to avoid disrupting the pretrained policy (+4.7% LIBERO) [read abstract] |
| e | "SmolVLA is too weak for multi-task generalisation vs pi0.5" | **Mostly confirmed by independent 2026 evidence; nuance below** | For: LIBERO-10 38 vs 91/100 (#5185, Nov 2026) [read]; ATOM-Bench composition 0% vs ~16%, instruction-following atomic 11.4 vs 94.3 (2606.16826) [read]; SO-101 4-task 32.5 vs 56.25%, recovery 3 vs 31% (2606.08881) [read]; 2610.37170, 38% vs 73% at 200 demos [read]; HSR 3.5 vs 4.0 (2606.00253) [read]; instruction-OOD collapse 0/41 (#4548) [read]; community reports that multi-task merging hurts [community report]. Against or nuance: the paper's SO-100 multi-task result of 78.3 vs pi0 61.7 is the authors' own, against pi0, not pi0.5, with an untuned pi0 recipe [read]. ATOM used LoRA for SmolVLA, which handicaps it. On single, simple tasks SmolVLA can match pi0.5 (pen transfer 70 vs 95; HSR close). It's cheap to train and iterate. **For hidden-task generalisation under heavy visual randomisation, the evidence says SmolVLA is the weaker bet** |

---

## 6. Key numbers (quick reference)

| Item | Value | Source |
|---|---|---|
| Params | 450.0M (expert 98M, trainable in expert-only mode ≈ 100M plus projections) | safetensors header [read] |
| Visual tokens per camera | 64 (512×512 global image, pixel shuffle) | paper/blog [read] |
| Prefix length, 4 cams | ≈305 tokens | [inference] from code |
| Paper LIBERO avg | 87.3 (trained from VLM, 100k × 64) | 2506.01844 [read] |
| Independent LIBERO, released ckpt | 62.75% (n=50); suites at n=10: S 76-78, O 89-90 | #2354, #4614 [read] |
| LIBERO-10, SmolVLA vs pi0.5 | 38 vs 91 /100 | #5185 [read] |
| n_action_steps effect (LIBERO) | 50 → 10: +15 to +28 pp | paper Table 13; #4614 [read] |
| fp32 master copy | +4.2 pp (re-plan 10) to +10.2 pp (chunk 50) at default LR | 2610.31859 [read abstract] |
| Eager latency per chunk | ~180 ms on H200 with 3 cams; ~40 ms compiled (PR #4634) | [read] |
| Compile warm-up | 22 s (warm cache) to 65-108 s (cold) | #4633, #4634 [read] |
| Training VRAM | ~4.4 GiB eager at small batch; batch 40 max on 12 GB without checkpointing | #4181, #4150 [read] |

---

## 7. What this means for our plan (concrete settings)

**Role:** a SmolVLA pipeline is the fastest end-to-end path (≈100M trainable params, an hour per run on an H100) and our **fallback or first submission**. It shouldn't be the main bet for hidden tasks [inference from section 5e].

**Recipe A, the "safe" run** (start immediately once data is in LeRobot format):

```bash
lerobot-train \
  --policy.path=lerobot/smolvla_base \
  --policy.input_features=null --policy.output_features=null \   # take 4 cams + 7-D state from dataset
  --dataset.repo_id=<ours> \
  --batch_size=64 --steps=30000 \
  --policy.optimizer_lr=1e-4 --policy.scheduler_warmup_steps=1000 \
  --policy.scheduler_decay_steps=30000 --policy.scheduler_decay_lr=2.5e-6 \
  --policy.n_action_steps=10 \
  --policy.tokenizer_max_length=48 \
  --dataset.image_transforms.enable=true --dataset.image_transforms.backend=gpu \
  --num_workers=12 --save_freq=5000 --policy.push_to_hub=false
```

Plus:
- One-line patch to cast `lm_expert` to fp32 and run `--accelerator.mixed_precision=bf16`.
- Check the expert dtype in the first log line.
- Verify that `config.json` in the output lists 4 image keys in a fixed order (e.g. `wrist, left, right, goal`) and `observation.state` [7].
- Verify that the saved `policy_preprocessor` carries our dataset stats.

**Recipe B, the "capacity" run, in parallel:**
- Same as A plus `--policy.train_expert_only=false` (vision tower stays frozen; the connector and 15/16 LM layers train). This is what ROS2SmolVLA on a UR10e found better.
- Consider LR 5e-5 for stability [inference]. Optionally add C: vision tower unfrozen at a 0.1× LR (custom param groups; needs a small subclass, see #1774).

**Data handling (high leverage):**
- Trim idle frames at the start and end of episodes.
- Keep the same instruction template in training and inference, plus 3-5 paraphrases per task so hidden-task phrasing isn't out of distribution.
- Render cameras at the training resolution (pick 256-320 px to cut decode cost; the model resizes to 512 internally anyway).
- Randomise lighting and camera pose in synthetic data. Augmentation can't replace pose diversity (LIBERO-Plus: VLAs collapse under camera-viewpoint shift [snippet]; camera-pose conditioning helped SmolVLA by +3 to +35 pp [read]).
- Gripper: keep as an absolute dimension. Joints: absolute, since SmolVLA has no relative-action option in 0.6.2 [read].

**Steps:**
- 20-40k at batch 64 for a few hundred episodes. Evaluate checkpoints every 5k in sim, not by loss.
- Open-loop MSE is a poor predictor; per-group error (arm vs gripper) tracks better (2606.00253; #5082) [read].
- If training goes past 30k, set `scheduler_decay_steps` to match.

**Inference:**
- `n_action_steps` 10 (sweep 5/10/20 in sim; it's free).
- Fixed camera order. Pass every camera every step, because a missing middle camera shifts slots (#5118).
- Call `policy.reset()` at every episode start.
- Do a warm-up call at load. Optionally cherry-pick the static-KV plus compile patch (PR #4634) for ~4× faster chunks; leave it out if the scorer is synchronous [inference].

**Expected ceiling** [inference]:
- In-distribution public tasks with randomisation: plausibly 40-70% completion after a good fine-tune (ROS2SmolVLA: 78% pick / 64% place on a UR10e).
- Hidden or compositional tasks: low (ATOM composition 0%; instruction-OOD collapse).
- Precision seating: grasp instability is SmolVLA's dominant failure (93% of failed trials in 2606.08881).

---

## 8. Surprises / high-upside ideas

1. **Most teams will ship `n_action_steps=50`** (both the class and smolvla_base defaults). Setting 10 is worth roughly +15-25 pp on a 20 Hz sim task for free [read].
2. **Most teams will silently train on 3 cameras, or crash.** The goal image is dropped unless input features are reset. Teams that copy the docs' `rename_map` pattern lose the goal image [read code].
3. **bf16 expert without a master copy.** A one-line fp32 cast is a cheap, measured gain that few will know about (paper from 22 Oct 2026) [read].
4. **Default `lerobot-train` batch size is 8,** and LR decays to 2.5e-6 by step 30k regardless of `--steps` [read].
5. **SmolVLA isn't faster than pi0.5 per chunk in eager LeRobot** on a 4090 (≈170-370 ms vs 170 ms) [read #2174]. The "small, so fast" intuition is wrong on H100s; the speed advantage is in *training* cost, not inference.
6. **Trimming idle frames** may fix the dominant "never starts" failure of flow policies (2610.37170) [read + inference].
7. **Instruction phrasing is a hidden-task killer** (0/41 vs 4/9). Paraphrase augmentation and a fixed template are cheap insurance [read + inference].
8. **FlowDAgger** (PR #5219) adapts a frozen SmolVLA or pi05 with a few-MB noise policy trained in minutes on correction data. It's a possible late-event refinement on sim-generated corrections, but untested [read + inference].
9. **Camera-pose conditioning** gave SmolVLA up to +35 pp under camera randomisation (2510.02268) [read]. Our event randomises camera poses. If extrinsics are available at test time (unknown), Plücker-ray channels are a differentiator. If not, heavy pose randomisation in synthetic data is the substitute [inference].
10. **No SmolVLA successor exists** (as of 27 Nov 2026). HF's own 2026 additions are all 2-16B models, which agrees with the organisers' "~3B sweet spot" hint [read v0.7.0 blog + inference].

---

## Sources

Local code (read):
- `~/VatoLabs/lerobot/src/lerobot/policies/smolvla/configuration_smolvla.py`
- `~/VatoLabs/lerobot/src/lerobot/policies/smolvla/modeling_smolvla.py`
- `~/VatoLabs/lerobot/src/lerobot/policies/smolvla/smolvlm_with_expert.py`
- `~/VatoLabs/lerobot/src/lerobot/policies/smolvla/processor_smolvla.py`
- `~/VatoLabs/lerobot/src/lerobot/policies/factory.py`
- `~/VatoLabs/lerobot/src/lerobot/policies/utils.py`
- `~/VatoLabs/lerobot/src/lerobot/scripts/lerobot_train.py`
- `~/VatoLabs/lerobot/src/lerobot/configs/train.py`
- `~/VatoLabs/lerobot/src/lerobot/configs/default.py`
- `~/VatoLabs/lerobot/src/lerobot/optim/schedulers.py`
- `~/VatoLabs/lerobot/src/lerobot/transforms/transforms.py`
- `~/VatoLabs/lerobot/src/lerobot/processor/tokenizer_processor.py`
- docs: `smolvla.mdx`, `peft_training.mdx`, `rename_map.mdx`, `libero.mdx`, `robocasa.mdx`
- HF cache: `lerobot/smolvla_base` snapshot 5e8d12a (`config.json`, `policy_preprocessor.json`, safetensors header)

Papers:
- SmolVLA, https://arxiv.org/abs/2506.01844 (2 Jun 2025) [read]
- ROS2SmolVLA, https://arxiv.org/abs/2608.23320 (24 Aug 2026) [read]
- fp32 master copy, https://arxiv.org/abs/2610.31859 (22 Oct 2026) [read abstract]
- 12-200 demos, https://arxiv.org/abs/2610.37170 (27 Oct 2026) [read]
- ATOM-Bench, https://arxiv.org/abs/2606.16826 (15 Jun 2026) [read]
- SO-101 failure bench, https://arxiv.org/abs/2606.08881 (Jun 2026) [read]
- HSR per-group error, https://arxiv.org/abs/2606.00253 (29 May 2026) [read]
- Camera conditioning, https://arxiv.org/abs/2510.02268 (Oct 2025) [read]
- GIFT, https://arxiv.org/abs/2609.07006 (7 Sep 2026) [read abstract]
- Federated FT, https://arxiv.org/abs/2609.22973 (Sep 2026) [snippet]
- SmolVLA-MoE, https://arxiv.org/abs/2610.30732 [snippet]
- LIBERO-Plus, https://arxiv.org/abs/2510.13626 [snippet]
- VLA-0-Smol, https://robot-learning-collective.github.io/vla-0-smol [read]

Blogs:
- https://huggingface.co/blog/smolvla (3 Jun 2025) [read]
- https://huggingface.co/blog/lerobot/lerobot-release-v070 (Nov 2026) [read]

GitHub huggingface/lerobot issues/PRs (all read):
- #1316, #1369, #1370, #1488, #1674, #1763, #1774, #2107, #2174, #2259, #2351, #2354, #2558
- #2915, #3264, #3916, #4019, #4150, #4181, #4214, #4517, #4548, #4614, #4615, #4633, #4634
- #5067, #5082, #5111, #5118, #5185, #5219

HF discussions:
- https://huggingface.co/HuggingFaceVLA/smolvla_libero/discussions/1 (79/100 LIBERO-Spatial at n=1) [read]
- https://huggingface.co/lerobot/smolvla_base/discussions (no substantive recipe threads) [read]

Unavailable:
- The Correll Lab Medium post returned 403.
- Reddit and Discord: no threads surfaced in searches. The Discord hint about multi-task merging (#1674) could not be accessed.
