# 05: Generalising to HIDDEN tasks from an instruction plus a GOAL IMAGE

Research date: 27 Nov 2026. Author: research agent 05.
Tags: [read] = I read the primary page/code (web pages went through a fetch tool that summarises, so exact table
cells are sometimes missing); [snippet] = search snippet or secondary summary only; [community report] = blog/forum;
[inference] = my reasoning.

---

## 0. TL;DR (what changes the training plan)

1. **Do not count on emergent compositional generalisation.** The best-measured recent evidence says that fine-tuned
   VLAs mostly memorise "scene layout -> motion" and ignore the instruction. pi0.5 scores 93.8% on original LIBERO
   tasks but **0% on "Change Target" tasks** (same scene, new destination in the instruction, 13 tasks, 260 episodes).
   This is exactly our "new part-to-slot assignment" case (LangGap, arXiv 2603.00592, 28 Feb 2026) [read].
   LIBERO-PRO and LIBERO-Plus show that actions stay the same under nonsense or blank instructions [read].
2. **Making the hidden variants in-distribution is the only robust route.** Use synthetic, scripted Isaac demos
   that randomise the assignment, the ordering and the fixture layout, so that any hidden combination is
   interpolation, not extrapolation. With in-distribution data, LangGap's pi0.5 goes from 3.75% to 90% on a new
   same-scene task [read]. Adding *a few* extra tasks per scene did **not** transfer to other unseen instructions.
   That generalised poorly too (6-task 28%, 16-task 6%) [read]. Coverage beats cleverness.
3. **Goal images carry more task information than language and are the right signal for assignments.** Octo trained
   on both with per-example random dropout, and it used hindsight relabelling with uniformly sampled future frames
   [read]. AnySlot (arXiv 2604.10432, May 2026) is the closest analogue to our task (slot-level placement). A flat
   language-only pi0.5 gets roughly 0 to 18% per category. pi0.5 conditioned on a **visual goal marker drawn into the
   camera images** gets roughly 90%. On a real robot it trained on 2 of 4 slots and reached 82% on all 4 [read].
4. **Local code check:** no LeRobot 0.6.2 policy has a goal-image slot. Adding `observation.images.goal` as an extra
   VISUAL feature works with SmolVLA and pi05 without code changes, with sharp caveats: no camera-identity
   embedding, a frozen VLM by default in SmolVLA, a 48-token language cap in SmolVLA, and per-sample goal dropout
   that works only in SmolVLA (section 4).
5. **Test that the goal is used before you trust it.** Use an offline goal-swap sensitivity metric on every
   checkpoint (cheap, no sim needed), then a sim swap test on held-out tasks (section 6).

---

## 1. Methods landscape

### 1.1 Goal-conditioned BC (GCBC) and hindsight relabelling
- **Hindsight relabelling.** Any future frame of any demo is a valid goal for the segment before it, so one
  demonstration yields many (state, goal, action) examples.
  - Octo uses uniform future-frame goals: *"selects a state uniformly from the future in the trajectory to assign as
    the goal image"* (arXiv 2405.12213) [read].
  - Learning-from-Play and MCIL relabel play into image-goal examples first, then attach language to under 1% of the
    data (arXiv 2005.07648, RSS 2021) [snippet].
  - BridgeData V2 GCBC samples goals 0 to 24 steps ahead in a follow-up (arXiv 2407.20635) [snippet].
- **Why it matters here.** With multi-part tasks, a goal at "next part seated" turns every sub-segment into a
  single-part "place X into Y" example. Final-frame goals cover "finish everything from here" [inference].
  Together these give a combinatorial number of (start state, goal) pairs from the same demos. That is the cheapest
  data multiplier available, and the one most aligned with new assignments and orderings [inference].
- **Caveat.** Hindsight goals come from the *same camera and the same randomisation* as the current frame. If the
  organisers' goal image is rendered from another viewpoint, lighting or material set, a policy trained only on
  same-episode, same-camera goals can learn pixel-matching shortcuts that break at test [inference]. This is the
  number one thing to check on day 1.

### 1.2 Goal images inside VLAs and generalist policies

| System | How the goal enters | Evidence relevant to us | Tag |
|---|---|---|---|
| **Octo** (May 2024, arXiv 2405.12213) | Goal image goes through a separate conv stem into its own token group (late fusion, not channel stacking). Language or goal is randomly zeroed per example. Missing modality tokens are masked. | Text claims goal conditioning is "25% higher" than language on WidowX. Table VI shows language at about 85% and goal at about 80% on different task pairs, so the paper contradicts itself. Treat the "goal > language" claim as weak. | [read] |
| **GRIF** (2023, arXiv 2307.00117) | Aligns language with (start, goal) image *pairs* contrastively. Goal encoder uses early fusion (channel stacking). | Goal-image data without language improves language-following. Biggest gain is in scenes with many possible actions. 73% text-to-goal retrieval. | [snippet] |
| **BridgeData V2 GCBC** (2023) | Observation and goal stacked channel-wise into a ResNet-34 (early fusion). | Standard strong GCBC baseline from scratch. | [snippet] |
| **RT-Trajectory** (ICLR 2024, arXiv 2311.01977) | 2D or 2.5D trajectory sketch drawn over the image, from hindsight. | Unseen tasks: 67% (2.5D) vs RT-1 16.7%, RT-2 11.1%, RT-1-Goal (goal image) 26%. Visual overlays of *where to go* generalise better than goal images or language. | [snippet] |
| **GR-1 / GR-2** (ByteDance, 2023/2024) | Predicts future frames (the policy imagines its own goal). Video pretraining. | GR-1 CALVIN unseen scenes: 53.3% to 85.4% with video pretraining. Authors' own numbers. | [snippet] |
| **SuSIE / CoT-VLA** (2023 / 2025) | Generates a subgoal image, then a goal-conditioned low-level policy. | CoT-VLA OOD real tasks: generated goals 20% / 0% vs ground-truth goals 60% / 40%. **Real goal images are worth a lot. Generating them is the hard part, and the organisers give us one for free.** | [snippet] |
| **MimicPlay** (CoRL 2023) | Goal-image-conditioned latent planner trained on human play. Low-level policy follows latent plans. | Hierarchy plus goal images for long-horizon tasks. Older; not checked in detail. | [snippet] |
| **AnySlot** (arXiv 2604.10432 v3, 29 May 2026) | Image generator plus depth puts a **blue-sphere marker at the target slot**, reprojected into head and wrist cameras. pi0.5 is fully fine-tuned on these overlays with a fixed prompt. | SlotBench (RoboTwin) about 90% average across 9 categories. Flat pi0.5 language-only gets 18% (ordinal) and about 0 elsewhere. With the same data and no goal supervision, success is near 0 (Table 4). Real robot: 50 demos on 2 of 4 slots, **82% on all 4**. No overlay-vs-token ablation. | [read] |
| **GIFT** (arXiv 2609.07006, 7 Sep 2026, EMNLP 2026) | Adds goal-image features to pretrained VLAs via a **zero-initialised conv** (early-ish fusion that does not disturb pretrained weights). | +6.0 and +13.4 points on two SIMPLER settings, +4.7 on LIBERO after one epoch. Base VLAs are not named in the abstract. | [read, abstract] |
| **SGE-Goal** (arXiv 2610.24885, Oct 2026, WACV 2027) | Studies goal-image *quality* for GC policies on CALVIN and SIMPLER. | Success depends on "manipulation adherence" (right object, right end state), **not photorealism**. Matters if we ever synthesise or edit goals. | [read, abstract] |
| **OGPO** (arXiv 2610.12914, NeurIPS 2026) | Offline goal-conditioned RL that relabels demos with semantic key states. | Gains over SFT on LIBERO and MetaWorld. Goal-state rather than goal-image conditioned. | [snippet] |
| **GoalDex** (arXiv 2611.02171, Nov 2026) | Image-goal policy for in-hand reorientation. A VLM picks the goal image. | Sim-to-real on 5 objects. Shows the "VLM picks or parses goal, low-level follows" split. | [snippet] |

### 1.3 How to feed the goal image: options ranked for our stack

| Option | Implementation cost in LeRobot | Pro | Con |
|---|---|---|---|
| **A. Extra camera key** (`observation.images.goal`), late fusion through the VLM | ~0 code: add the feature to the dataset (section 4) | Works for SmolVLA, pi05 and any policy with `image_features`. Pretrained SigLIP features. | The model must learn which token block is the goal from position only. A frozen VLM (SmolVLA default) cannot learn a goal-vs-current comparison. +64 tokens (SmolVLA) or +256 tokens (pi05). |
| **B. Early fusion** (channel-stack goal and current, or zero-init conv as in GIFT) | Patch the vision embed | Pixel-aligned comparison, strong from scratch (Bridge GCBC) | Breaks the 3-channel pretrained SigLIP unless done as a zero-init residual. Only meaningful if the goal shares the viewpoint of a current camera. |
| **C. Difference image** (goal minus current) | Trivial | Highlights what is left to do | **Fragile under the randomisation we face** (lighting, materials, camera poses, fixture position). Meaningless if the goal camera differs from current cameras [inference]. Avoid as the sole input. |
| **D. Parse goal into structure** (slot -> part map, or marker overlay as in AnySlot / RT-Trajectory) | Needs a parser: classical vision on the known fixture, or a small VLM | Strongest evidence for unseen slot assignments (AnySlot 82% on unseen real slots, RT-Traj 67% vs 26% for goal image). Turns the hidden task into "go to the marked slot", which a policy can learn. | Pipeline engineering in 24 h. Parser errors fail the run. Marker must be reprojected into randomised camera poses (sim gives the poses at train time; at test we only see images). |
| **E. Goal -> text** (VLM writes "M8 bolt -> hole 3, nut -> hex pocket 2") appended to the instruction | Small | Reuses language channel | Language is the channel VLAs ignore most (section 2). |

**Recommendation [inference]:** use A as the baseline, everyone's default. Add D (goal parsed to per-slot markers or
an explicit target token) as the high-upside variant. Train A with hindsight relabelling and goal dropout so that
classifier-free guidance (section 5) is available.

---

## 2. Failure mode: the model ignores the goal or the instruction

- **LIBERO-PRO** (arXiv 2510.03827, v2 25 May 2026) [read]
  - With nonsense instructions ("fdsgfdsgsd"), the model executes nearly the same trajectory.
  - With the object swapped, it grasps the wrong object. With the object removed, it "grasps the air".
  - OpenVLA and pi0 drop to 0 for object displacements over 0.2 units. pi0.5 holds to about 0.4 units.
  - Results fall from over 90% to 0.0% in the generalised setting.
- **LIBERO-Plus** (arXiv 2510.13626, v3 Dec 2025, CVPR 2026) [read]
  - Language perturbation gives the *smallest* average drop (-25.3), which the authors read as instruction blindness.
  - OpenVLA-OFT on the object suite is "largely unchanged" with a **blank** instruction.
  - When the target object in the instruction is replaced, success falls "nearly to zero" and models execute the
    *original* target.
  - Per-model language columns: pi0 94.2 -> 61.0; pi0-fast 85.5 -> 63.3; OpenVLA-OFT 97.1 -> 81.5.
- **LangGap** (arXiv 2603.00592, 28 Feb 2026), pi0.5 [read]
  - Original tasks 93.8%. Extended same-scene tasks 21.4%.
  - **Change Target 0%**. Change Object 29.3%. Spatial description 11.0%.
  - Fixes: in-distribution training of the specific new task, 3.75% -> 90%. Multi-task same-scene data had "limited
    effectiveness" for unseen instructions. The 45-task mix diluted the result to 4%.
  - SmolVLA, pi0 and pi0-FAST were also evaluated on the benchmark.
- **Mechanistic study** (arXiv 2603.19233, v7 23 Nov 2026) [read, abstract]
  - Swapping task A's activations into pi0.5's action expert while it views task B's scene makes it execute task A
    in 99.6% of 1,968 episodes.
  - 4 of 5 VLAs weight the instruction below vision when the scene alone identifies the goal.
  - pi0.5's motor program is "bound to absolute workspace coordinates" (validated on a UR10e).
  - Relevance: fixture-position randomisation will hurt pi0.5 unless training covers it [inference].
- **Fixes in the literature** (all authors' own numbers, no independent replication)
  - Counterfactual relabelling (CAST arXiv 2508.13446) [community report via Label Studio blog, 23 Jul 2026].
  - Residual Semantic Steering, which subtracts the vision-only prior (arXiv 2601.04052, ACL 2026) [snippet].
  - Counterfactual Action Guidance: +9.7 points of language-following for pi0.5 on LIBERO-CF
    (arXiv 2602.17659) [snippet].
  - Habilis-beta: CFG-style instruction masking (arXiv 2602.18813) [snippet].
- **Why it happens and why it bites us** [inference]
  - When a scene identifies the task, the conditioning carries no information and gets dropped.
  - In our setting the scene does **not** identify the task when the same fixture and parts admit many assignments.
    That is good news, but only if training data contains *the same scene with different goals*.
  - If every public task has its own distinct scene or part set, the policy will learn "parts in view -> fixed
    plan" and will ignore the goal on hidden tasks.
  - **Contrastive scene pairs are mandatory.** Generate the same initial scene with 2 or more different goals.

---

## 3. Compositional generalisation: what transfers to unseen variants

| Evidence | Setting | Number | Tag |
|---|---|---|---|
| LangGap, pi0.5 | Same scene, new target location | **0%** (vs 93.8% on seen) | [read] |
| ACG-Bench, arXiv 2610.06184 (Oct 2026) | Dual-arm unseen skill compositions, pi0.5 | Baseline 5.53%, their AE-VLA 21.53% | [snippet] |
| ReGuide, arXiv 2609.38616 (29 Sep 2026) | Recombined object/destination/background. Training-free wrapper using grounded object poses. | Up to +56.8 points (sim), +75.0 points (real) | [read, abstract] |
| ACT-VLA, arXiv 2607.00351 (Jul 2026) | Synthesised compositional demos on LIBERO OOD splits | pi0 2.0% / 16.0% -> 85.9% / 90.5% (snippet numbers; abstract I read gives no numbers) | [snippet] |
| AnySlot | Unseen slots via visual marker | 82% real, all 4 slots after training on 2 | [read] |
| RT-Trajectory | Unseen skills via drawn trajectory | 67% vs 26% goal-image baseline | [snippet] |
| SuSIE (via GHIL-Glue) | CALVIN held-out env D, subgoal images | Avg chain length 2.94 (SuSIE), 3.69 (GHIL-Glue) | [snippet] |

**Reading [inference]:**
- **New part-to-slot assignments.** Transfer is good when the *target location is made explicit in image space*
  (marker, sketch, grounded pose). It is near zero when the target is only in language. A goal image is in between:
  it is in image space, but the model must find the *difference* itself.
- **New orderings.** Hindsight segments at part-seated boundaries make each "place one part" a reusable unit. The
  order is then chosen by whoever picks the next subgoal (planner, or language).
- **New fixture layouts.** These need wide layout randomisation in training (pi0.5 is bound to absolute coordinates).
  Synthetic data handles this.

---

## 4. Local source check: LeRobot 0.6.2 (`~/VatoLabs/lerobot/src/lerobot`)

### 4.1 Is there a goal-image input anywhere?
- `grep -rni goal policies/` returns only a prompt-prefix regex that strips "goal:" from instruction text, in
  `policies/molmoact2/processor_molmoact2.py:170` and `molmoact2_hf_model/modeling_molmoact2.py:136`. There is no
  goal-image feature, config field or conditioning path in any of the 31 policy directories. **Confirmed** [read].
- Nearest relatives [read]:
  - **World-model policies** that *predict* future frames rather than take a goal: `fastwam`, `lingbot_va`,
    `flux3`, `lawam`, `vla_jepa`.
  - **FineART-VLA** (`policies/fineart_vla/README.md`): pi0.5 plus a trained language head that predicts the next
    subtask (System 2).
  - **External VLM planner** in `rollout/planner.py` (section 5).

### 4.2 How extra image keys flow through

**Shared**
- `configs/policies.py:179-182`: `image_features` = every input feature with `FeatureType.VISUAL`. A new dataset key
  `observation.images.goal` is picked up automatically, in dict order. There is **no per-camera identity embedding**;
  the model can only tell the goal from the cameras by sequence position [read].
- `datasets/factory.py:63-90`: every key starting with `observation.image` gets the *same* delta indices. You cannot
  give the goal key a different temporal offset through config [read].
- `datasets/utils.py:146-160` (`delta_window`): out-of-episode indices are **clamped** to the first or last frame and
  flagged `_is_pad` [read]. Asking a camera key for a large positive offset therefore returns the episode's final
  frame.
- **Do not use that trick on a camera key.** SmolVLA takes `[:, -1]` of a 5D image tensor
  (`smolvla/modeling_smolvla.py:400`), so it would silently feed the *goal* as the *current* frame [read].

**SmolVLA**
- `smolvla/modeling_smolvla.py:385-433` `prepare_images` [read]:
  - Present keys are resized (512x512 pad, `configuration_smolvla.py:45`) and mapped to [-1, 1].
  - **Per-sample mask support**: `f"{key}_padding_mask"` in the batch sets the image mask (lines 417-420). This makes
    per-sample goal dropout possible with no model change.
  - Missing keys are padded only up to `empty_cameras` (lines 426-432; default `empty_cameras=0`, line 49). A model
    trained with the goal key will **drop** the goal slot at inference if it is absent, unless `empty_cameras>=1`.
- `smolvla/modeling_smolvla.py:605-646` `embed_prefix`: images are concatenated in order, then language, then state.
  The optional `add_image_special_tokens` wraps each image in the same start and end tokens, so it does not mark the
  goal either [read].
- `smolvla/configuration_smolvla.py:69-70` [read]:
  - **`freeze_vision_encoder=True`, `train_expert_only=True` by default.** The SigLIP encoder and the VLM layers stay
    frozen. Only the action expert's cross-attention can learn goal-vs-current comparison from frozen features.
  - For goal conditioning, set `train_expert_only=false` (or LoRA the VLM) [inference].
- `smolvla/configuration_smolvla.py:60` plus `processor_smolvla.py:73` [read]:
  - **`tokenizer_max_length=48` with truncation on** (`processor/tokenizer_processor.py:85`). Long compositional
    instructions ("put the M8 bolt in hole 3, then the washer…") will be silently cut.
  - Raise this to 128 or more, or keep instructions short.

**pi05**
- `pi05/modeling_pi05.py:1366-1442` `_preprocess_images` [read]:
  - Same pattern: resize-with-pad to 224 (`configuration_pi05.py:27`), [-1, 1].
  - **All** missing keys are padded and masked, with no `empty_cameras` cap (lines 1435-1440). Dropping the goal at
    inference works.
  - The mask is per-sample only for 5D video inputs via `{key}_is_pad` (lines 1427-1432). For 4D images the mask is
    all-ones, so **per-sample goal dropout needs a small patch** (or zero the image and accept an unmasked black
    goal).
- `pi05/modeling_pi05.py:779-795` `embed_prefix`: same ordering logic. 256 tokens per image, so the goal adds about
  256 prefix tokens [read].
- `pi05/modeling_pi05.py:1339-1340` [read]:
  - If `use_visual_memory=True` (default False, `configuration_pi05.py:50`), the goal key joins the memory history.
  - That wastes compute and duplicates a static image; exclude it if MEM is used.
- `configuration_pi05.py:107-108`: full fine-tune by default (good for goal conditioning). `tokenizer_max_length=200`
  (line 89) [read].

### 4.3 Verdict on the claim
**Claim:** "No LeRobot policy has a goal-image slot; route = add goal image as a 4th image key repeated every frame."

- **First half: CONFIRMED** for local 0.6.2.
- **Second half: CONFIRMED as a working mechanism, but incomplete as a recipe.**
  1. "Repeated every frame" with only the episode's *final* frame trains one goal per episode and wastes the
     hindsight multiplier. Better: sample the goal per item via a dataset wrapper.
     - p≈0.5: episode final frame (matches test).
     - p≈0.3: a future part-seated boundary frame.
     - p≈0.2: goal dropped.
  2. If storage forces materialising it, a constant per-episode video compresses to almost nothing [inference].
  3. SmolVLA needs `train_expert_only=false`, `empty_cameras>=1` (if goal can be absent) and a longer token cap.
  4. Keep the goal key in a fixed position (last). Optionally say in the instruction text that the last image is the
     goal. Not tested.
  5. Apply augmentation to the goal **independently** of the current cameras: different colour jitter, crop, and
     ideally a *different camera pose and lighting render* of the final state. This prevents pixel-matching
     shortcuts and covers the unknown goal-camera convention.

---

## 5. Test-time tricks

1. **Hierarchical subtasks (pi0.5 style)** (arXiv 2504.16054, section V-E, Fig. 13) [read]
   - Full high-level plus low-level inference performs best, above even a human high-level oracle.
   - **"Implicit HL"** (subtask-labelled data in training, no runtime subtask inference) is second. Most of the
     benefit comes from *training* on subtask-level labels.
   - GPT-4 zero-shot as the high-level policy is worst.
   - Takeaway: label our synthetic demos at subtask level for free (scripted, so boundaries are known) and co-train
     on "place washer in pocket 2"-style instructions. A runtime planner is optional.
2. **LeRobot ships a VLM planner** (`rollout/planner.py`) [read]
   - Based on Steerable VLA Policies (arXiv 2602.13193, RSS 2026).
   - It sends history images plus the current images to an OpenAI-compatible VLM, which returns
     `{scene, previous_command, instruction|done}` (`SUBTASK_RULES` lines 58-75).
   - `PlannerConfig.instructions` (line 90) restricts the reply to a **closed vocabulary**.
     `training_vocabulary()` (line 283) reads it from the training dataset's tasks.
   - Queries go through `QueryKind.NEXT_SUBTASK` (`inference/contracts.py:43-50`).
   - It would be easy to add the goal image as an extra content block ("Goal state:") so the VLM decides what is
     left to do [inference].
   - **Feasibility risk:** scoring is offline on Modal from one HF repo. We would have to bundle and serve a VLM
     (for example a 2 to 4B Qwen-VL) inside the scoring container, within the 3B "sweet spot" and the latency
     budget. Unknown whether the harness allows it. Organisers should be asked [inference].
3. **Classifier-free guidance on the goal** (if trained with goal dropout) [inference + snippet support]
   - Run the flow-matching velocity twice per step, with and without the goal, and combine as
     `v = v_null + w (v_goal - v_null)` with w around 1.5 to 2.
   - This forces the policy to use the goal at roughly 2x action-expert cost. Prefix KV can be cached per
     condition.
   - Related evidence: Habilis-beta instruction-masking CFG; Counterfactual Action Guidance (+9.7 points
     language-following on pi0.5); RSS vision-prior subtraction. All [snippet], all authors' own numbers.
   - Not tested on our stack. Try only after the swap test shows partial sensitivity.
4. **Goal-vs-current "what is left" without a VLM** [inference]
   - In sim, the fixture is known. A light detector or segmenter on the goal image (filled vs empty pockets, part
     type in each) yields the slot -> part map.
   - Render it as a marker overlay (AnySlot-style) or as text tokens.
   - Train with ground-truth maps from sim and run the parser only at test.
   - This is the "what most teams will not have ready" option.

---

## 6. Self-test protocol (do this, Saturday afternoon onwards)

**Splits**
- Public tasks P1..Pn.
- **Hold out 1 or 2 public tasks** chosen to mimic the hidden-task types:
  - one with a *new assignment* of already-seen parts and slots;
  - if possible, one with a *new ordering or fixture layout*.
- Remove *all* demos of the held-out tasks from teleop and synthetic data, including hindsight segments whose goal
  equals a held-out end state.
- Train model M_holdout on the rest. Keep identical hyperparameters to the full model.

**Offline goal-swap metric** (every checkpoint, minutes, no sim)
1. For N=200 validation frames from early in episodes (before the first placement), fix the flow noise seed.
2. Predict the action chunk with the true goal g, with a goal g' from another task in the *same scene* (or the same
   initial layout with a different assignment), and with the goal masked.
3. Compute `S_goal = mean ||a(g) - a(g')|| / mean ||a(g; seed1) - a(g; seed2)||`, the goal effect over the sampling
   noise floor.
4. **S_goal ≈ 1 means the goal is ignored.** Look for S_goal well above 1 (for example 3 or more), growing over
   training. Run the same test for the instruction (S_lang).

**Sim evaluation** (held-out tasks; same seeds across conditions; at least 20 episodes per cell, 50 if time allows)

| Condition | What it measures |
|---|---|
| C1: true instruction plus true goal | Held-out success (the number that predicts hidden-task score) |
| C2: same as C1 on *seen* tasks | In-distribution reference |
| C3: true instruction, **swapped goal** (another valid assignment, same scene) | Does the robot follow the goal? Score "matches provided goal" and "matches original task" separately. |
| C4: goal masked or blank | Reliance on goal |
| C5: instruction blank (or swapped) with true goal | Reliance on language |

**What says goal conditioning works**
- **C3 goal-match rate is high** (≥ 70% of C1) **and** C3 original-task match falls to about chance. The policy
  *does what the image shows*.
- **C4 is clearly below C1** (for example over 20 points lower) on tasks where the scene is ambiguous.
- **C1 held-out ≥ about 70% of C2 seen.** Below 30% means we are memorising; act on it by adding synthetic
  assignment and layout coverage, or switch to the parsed-marker route.
- **Red flag:** C3 still completes the *original* task, or C4 ≈ C1. Then the goal is ignored. Same logic applies to
  C5 for language.

**Statistics.** 20 episodes give roughly ±20 points (Wilson 95%). Compare conditions on the same seeds (paired), and
do not chase differences under 15 points with 20 episodes.

**Budget.** About 5 conditions × 2 held-out tasks × 20 episodes = 200 sim episodes per model, plus 20-episode C2
checks on 2 seen tasks. Feasible on one local GPU overnight if each episode is under 60 s [inference].

---

## 7. Claims tested

| Claim | Verdict | Why |
|---|---|---|
| "No LeRobot policy has a goal-image slot" | **Confirmed** (local 0.6.2) | grep: only a molmoact2 prompt-prefix regex. No VISUAL goal feature in any policy (section 4.1). |
| "Route = add goal image as a 4th image key repeated every frame" | **Confirmed mechanically, incomplete as a recipe** | `image_features` auto-includes any VISUAL key (`configs/policies.py:179-182`). But: SmolVLA's VLM is frozen by default (`configuration_smolvla.py:69-70`), 48-token language cap (line 60), `empty_cameras` cap on missing keys (`modeling_smolvla.py:426-432`), no camera-ID embedding. Constant final-frame goals waste the hindsight multiplier. |
| Octo "goal images beat language by 25%" (common belief) | **Unclear / internally contradicted** | Octo text says +25%. Its Table VI shows about 85% language vs 80% goal on different tasks. |
| "VLAs ignore language" | **Confirmed**, with nuance | LIBERO-PRO, LIBERO-Plus and LangGap all show it. A mechanistic study says the instruction *is* encoded, but vision dominates when the scene identifies the task. |
| "More multi-task same-scene data fixes language following on unseen instructions" | **Contradicted** (LangGap) | In-distribution training of a specific task works (3.75% -> 90%). Transfer to other unseen instructions stays low (28% at best, 6% at 16 tasks). |

---

## 8. What this means for our plan (concrete settings)

1. **Data (highest leverage)**
   - Scripted Isaac demos with per-episode random part-to-slot assignment, random ordering, and fixture pose and
     layout randomisation.
   - For every initial scene, generate **at least 2 different goals** (contrastive pairs).
   - At the end of each synthetic episode, also **render the goal from a randomised extra camera with re-randomised
     lighting** to cover whatever goal-camera convention the organisers use.
   - Log subtask boundaries (part seated) for hindsight goals and subtask text.
2. **Goal input**
   - Add `observation.images.goal`, placed last.
   - Use a dataset wrapper that samples: final frame p=0.5 / next part-seated frame p=0.3 / dropped p=0.2.
   - Pair subtask text with subtask goals and full instruction with final goals.
   - Augment the goal independently of the cameras.
3. **SmolVLA settings**
   - `--policy.train_expert_only=false`, `--policy.freeze_vision_encoder=true` (keep SigLIP frozen to save memory,
     unfreeze if budget allows).
   - `--policy.empty_cameras=1`, `--policy.tokenizer_max_length=128`.
   - Pass `observation.images.goal_padding_mask` for per-sample dropout.
4. **pi05 settings** (if a ~3B model is chosen)
   - Full fine-tune (default).
   - Patch `_preprocess_images` to honour a 4D per-sample goal mask.
   - `use_visual_memory=false`, or exclude the goal key from memory.
5. **Language**
   - Co-train subtask-level instructions (pi0.5 "implicit HL" evidence).
   - Paraphrase instructions (template diversity).
6. **Evaluation**
   - Offline swap metric on every checkpoint.
   - Sim swap and hold-out protocol before each hourly submission decision.
7. **Stretch, Sunday morning**
   - CFG on goal (w=1.5) if S_goal is above 1 but small.
   - Goal parser to marker overlay (AnySlot-style) if held-out C1 is below 50%.

---

## 9. Surprises / high-upside ideas

- **The organisers hand us the hard part of SuSIE / CoT-VLA / GIFT for free.** Those papers spend most of their
  effort *generating* the goal image. CoT-VLA shows ground-truth goals double or more the OOD success of generated
  ones. Teams that ignore the goal image throw this away [snippet + inference].
- **pi0.5 "Change Target = 0%"** is the single most important number for us. A plain fine-tune will likely fail
  hidden assignment tasks while scoring well on public ones [read].
- **Visual "where" signals beat goal images and language for unseen targets** (AnySlot 82% on unseen slots,
  RT-Trajectory 67% vs 26%). In sim we can train a cheap goal-parser with perfect labels and overlay target markers.
  Most teams will not build this [read/snippet + inference].
- **LeRobot already contains a closed-vocabulary VLM subtask planner** (`rollout/planner.py`), which most teams will
  not notice. The open question is whether a bundled local VLM can run inside the Modal scoring harness [read].
- **SmolVLA starter defaults are hostile to goal conditioning:** frozen VLM, 48-token instruction cap, and the
  `empty_cameras` masking rule. Changing three flags is a cheap edge over teams running the starter as-is [read].
- **pi0.5's motor program is bound to absolute workspace coordinates** (mechanistic study, UR10e). Fixture-pose
  randomisation must be heavy in training data, or hidden "new fixture layout" tasks will fail regardless of
  goal use [read, abstract].

## Sources (with dates)
- Octo, arXiv 2405.12213 (May 2024): https://arxiv.org/html/2405.12213v1 [read]
- LIBERO-PRO, arXiv 2510.03827 v2 (25 May 2026): https://arxiv.org/html/2510.03827v2 [read]
- LIBERO-Plus, arXiv 2510.13626 v3 (26 Dec 2025): https://arxiv.org/html/2510.13626v3 [read]
- LangGap, arXiv 2603.00592 (28 Feb 2026): https://arxiv.org/html/2603.00592 [read]
- AnySlot, arXiv 2604.10432 v3 (29 May 2026): https://arxiv.org/html/2604.10432 [read]
- GIFT, arXiv 2609.07006 (7 Sep 2026): https://arxiv.org/abs/2609.07006 [read, abstract]
- Goal Images Are Control Targets (SGE-Goal), arXiv 2610.24885 (17 Oct 2026): https://arxiv.org/abs/2610.24885 [read, abstract]
- Not All Features Are Created Equal, arXiv 2603.19233 (v7 23 Nov 2026): https://arxiv.org/abs/2603.19233 [read, abstract]
- ReGuide, arXiv 2609.38616 (29 Sep 2026): https://arxiv.org/abs/2609.38616 [read, abstract]
- ACT-VLA, arXiv 2607.00351 (1 Jul 2026): https://arxiv.org/abs/2607.00351 [read, abstract; numbers snippet]
- ACG-Bench, arXiv 2610.06184 (Oct 2026): https://arxiv.org/abs/2610.06184 [snippet]
- pi0.5, arXiv 2504.16054 (Apr 2025): https://arxiv.org/html/2504.16054v1 [read]
- Steerable VLA Policies, arXiv 2602.13193 (Feb 2026, RSS 2026): https://arxiv.org/abs/2602.13193 [snippet]
- RT-Trajectory, arXiv 2311.01977 (ICLR 2024): https://arxiv.org/pdf/2311.01977 [snippet]
- GR-1 arXiv 2312.13139 / GR-2 arXiv 2410.06158: [snippet]
- CoT-VLA arXiv 2503.22020; SuSIE arXiv 2310.10639; GHIL-Glue arXiv 2410.20018: [snippet]
- GRIF arXiv 2307.00117; MCIL arXiv 2005.07648; BridgeData V2 arXiv 2308.12952: [snippet]
- Stable Language Guidance / RSS arXiv 2601.04052 (Jan 2026, ACL 2026): [snippet]
- CFG-type guidance: Habilis-beta 2602.18813, CAG 2602.17659, ACG 2510.22201, TAG 2603.24584: [snippet]
- OGPO 2610.12914; GoalDex 2611.02171: [snippet]
- Label Studio blog "Why your VLA ignores language" (23 Jul 2026): https://labelstud.io/blog/why-your-vla-model-ignores-language-and-the-cheapest-fix-in-robotics [community report]
- Local code: ~/VatoLabs/lerobot/src/lerobot (LeRobot 0.6.2), file:line cited inline [read]
