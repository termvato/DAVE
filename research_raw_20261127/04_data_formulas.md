# 04: The data formula. Demos, synthetic mix, randomisation, recovery data and where returns diminish

Research agent report, 27 Nov 2026. Question: how many demos per task and per variation, what mix of provided tele-op and synthetic data, which randomisations matter, how to get recovery data, and where returns diminish. The goal is a policy (fine-tuned VLA) that generalises across randomised positions, cameras, lighting, materials and unseen task variants on UR12e + 2F-140 in Isaac Sim.

Evidence tags follow BRIEF_COMMON: [read] means I read the primary page, paper HTML or local code. Some long paper HTML pages were read through a fetch tool that summarises sections, so for exact table cells, re-check the paper before quoting them in public. [snippet] = search snippet or secondary summary only. [community report] = forum or blog. [inference] = my reasoning. Unless I say otherwise, every benchmark number is the authors' own measurement.

---

## 0. TL;DR

1. **Diversity beats volume, and the per-variant plateau sits around 50 demos.** Lin et al. found that demos per environment-object pair stop helping at about 50 for a diffusion policy with a pretrained encoder, while the number of distinct pairs keeps helping (power law). Spend the generation budget on more variants (part type x pocket x fixture pose x scene), not on more repeats of one variant. [read]
2. **Synthetic in-simulator data is the biggest lever available to us. Generate about 1,000 successful demos per task, and no fewer than about 300.** MimicGen reports a big jump from 200 to 1,000 generated demos and little gain from 1,000 to 5,000. RoboCasa: 50 human demos give 28.8%, 300 generated give 35.0%, and 3,000 generated give 47.6%. Sim-real co-training: 100 to 1k sim demos took one task from 75% to 95%. [read]
3. **Spatial randomisation matters most, appearance comes second, and lighting is close to irrelevant.** Measured on OpenVLA-OFT over 10k real trials: clean training gives about 7%, camera pose alone about 21%, table height alone about 25%, background about 15%, lighting about 13%, distractors about 9%, and all factors together about 40% (average real success). [read]
4. **Clean-trained policies collapse under randomisation.** RoboTwin 2.0 Easy to Hard: Pi0 goes from 46.4% to 16.3%, DP3 from 55.2% to 5.0%, ACT from 29.7% to 1.7%. If the provided tele-op data is not randomised as heavily as the evaluation, it will not generalise on its own. [read]
5. **Action noise during generation is the cheapest recovery data we can get.** In MimicGen, removing the noise raises the generation rate (Threading 51% to 84.5%) but cuts image-policy success (Square from 90.7% to 72.0%). [read]
6. **Data hygiene can matter as much as data volume.** On SO-101, a 2.8 s idle lead-in made Diffusion Policy never start (106 of 110 episodes). Trimming it raised success from 3/110 to 49/150. SmolVLA froze at the start in 47% of episodes. [read]
7. **Mix ratio.** When synthetic data is plentiful, keep the scarce "gold" data at roughly 10 to 30% of each batch. A 50/50 split is suboptimal, and below about 1 to 2% the gold data starts to wash out. [read]
8. **Self-rollouts filtered for success (RFT) give a modest gain at best.** The BEHAVIOR 2nd-place team used them. A Nov 2026 single-task study found no gain from filtered behaviour cloning or automatic corrections. Real RL on top of SFT gave large gains (5.6% to 42.8%), but that is not a weekend job. [read]

---

## 1. Key numbers table

| Finding | Number | Source (date) | Tag |
|---|---|---|---|
| Demos per env-object pair plateau | ~50 per pair recommended; plateau at ~400/800/1,600 total demos for 8/16/32 pairs | Lin et al. arXiv 2410.18647 (Oct 2024, v4 Jun 2026) | [read] |
| Diversity power law | Generalisation gap ∝ power law in #envs/#objects (6-point fit); 32 pairs give ~90% success on unseen env+object | same | [read] |
| Pretrained encoder needed | Full fine-tune DINOv2 0.90; LoRA 0.72; frozen 0.00; scratch 0.03 | same | [read] |
| MimicGen 10 src to 1,000 gen | Image policy: Square 11.3% to 90.7%; Threading 19.3% to 98.0%; 3-Piece Assembly 1.3% to 82.0%; Nut Assembly 0% to 53.3% | MimicGen arXiv 2310.17596 (Oct 2023) | [read] |
| MimicGen scaling | 200 to 1,000 big jump; 1,000 to 5,000 little gain ("diminishing returns") | same | [read] |
| MimicGen gen. success rate (DGR) | Threading 51.0/39.2/21.6 (D0/D1/D2); 3-Piece Assembly 35.6/35.5/31.3; Gear Assembly 46.9/8.2/7.1; Square 73.7/48.9/31.8; Stack 94.3 | same, Table P.1 | [read] |
| DGR does not predict policy success | Gear Assembly DGR 8.2% (D1), yet policy reaches 76% | same | [read] |
| Action noise ablation | No noise: DGR up (Threading 51 to 84.5) but image-policy Square 90.7% to 72.0% | same | [read] |
| Isaac Lab Mimic expected DGR | Franka stack ~50%; GR1T2 pick-place 65–80%; locomanip pick-place 65–82%; "as high as 70% in simple cases, as low as <1%" | local ~/IsaacLab docs teleop_imitation.rst | [read] |
| Isaac Lab Mimic visuomotor generation time | Franka stack 1,000 demos ~4 h visuomotor (vs 30 min state); GR1 nut pour 1,000 demos ~10 h on RTX 6000 Ada | same | [read] |
| SkillGen (Isaac Lab) | DGR 40–70% on cube stacking; BC policy 40–85% from 1,000 demos | local skillgen.rst | [read] |
| RoboCasa | Human-50 28.8%; Gen-100 26.3%; Gen-300 35.0%; Gen-3000 47.6% (multi-task avg) | RoboCasa arXiv 2406.02523 (Jun 2024) | [read] |
| Sim-real co-training gain | Real 45.3% to real+DC sim 81.1% to real+DC+prior 83.2% (avg +37.9 points) | Maddukuri et al. arXiv 2503.24361 (Mar 2025) | [read] |
| Co-training ratio | default 10% real / 90% sim; 1:1 suboptimal; 99% sim best on one task; 99.5–99.9% sim drops 95% to 60% | same | [read] |
| Sim volume | 1k vs 100 DC sim demos: 95% vs 75%; 10k vs 500: 67% vs 53% | same | [read] |
| Camera alignment | aligned vs default cams: 67 vs 56%; 95 vs 70%. Misaligned still beats real-only (44%, 65%) | same | [read] |
| Mixing ratio range | best target-data fraction ≈ 0.016–0.3; representation alignment explains ~50% of loss variance vs ~20% for the ratio | Lei et al. arXiv 2604.13645 (Apr 2026) | [read] |
| DR factors | real avg success: Clean 7.2, CP 21.0, TH 24.9, BG 15.4, LT 12.7, TD 8.7, All 40.4 | Jin et al. arXiv 2603.22876 (Mar 2026, v2 Jun 2026) | [read] |
| Frame-wise vs episode-wise | CP +2.7 to +8.4 pts real; BG +1.9 to +12.9; lighting 0 to +2.3 | same, Table 2 | [read] |
| RL on top of SFT | real avg 5.6% (SFT) to 33.4% (SFT+RL) to 42.8% (SFT+RL+DR) | same, Table 3 | [read] |
| Clean vs randomised | Easy to Hard: RDT 34.5 to 13.7; Pi0 46.4 to 16.3; DP3 55.2 to 5.0; ACT 29.7 to 1.7 | RoboTwin 2.0 arXiv 2506.18088 | [read] |
| DR pretraining | Pi0 on unseen tasks (50 clean demos FT, eval DR): base 22.5, clean-pretrain 24.9, DR-pretrain 29.1 | same | [read] |
| 10 real + 1k synthetic | RDT real: 9.0% to 42.0% on unseen bg cluttered | same | [read] |
| VLA demo count (LIBERO) | π0.5 Spatial: 5:29.8, 10:49.0, 25:75.0, 50:94.2; π0 Spatial 25:35.8, 50:63.0; π0.5 2–5× more sample-efficient than π0 | Chand & Villa Floran arXiv 2611.09964 (10 Nov 2026) | [read] |
| SO-101 demo count | ACT 12/25/50/100/200: 3/28/45/93/88%; π0.5 40/70/68/75/73%; SmolVLA 5/10/53/35/38% | Cowling arXiv 2610.37170 (27 Oct 2026) | [read] |
| Idle lead-in | median 2.8 s idle (17.4% of frames): untrimmed DP failed to start in 106/110; trimmed 49/150 success | same | [read] |
| Synthetic-only VLA | 50 synthetic/task + PPO: 96.0% on LIBERO, within 1.7 pts of π0.5 with 50 human/task | SynthDemo-RL arXiv 2609.21650 (18 Sep 2026) | [read abstract] |
| Generated vs tele-op on real (VLA) | π0.5 1,000 gen 93.3% vs 100 tele-op 86.7%; SmolVLA 80.0 vs 73.3; but SmolVLA FruitPacking 6.7 (gen) vs 26.7 (tele-op) | DREAM arXiv 2608.29078 (29 Aug 2026) | [read] |
| Sim pretrain to real FT | sim-init beat base-init in all 5 pairs; 32 real demos: 7/25 vs 0/25 | Kripner & Straka arXiv 2611.12676 (9 Nov 2026) | [read] |
| RFT (BEHAVIOR 2nd) | 3 rounds × ~8,500 rollouts, 1,469 kept; Q 0.192 (pre-train) to 0.224 (post-train) to 0.345 (refined balancing) | Openpi Comet arXiv 2512.10071 (Dec 2025) | [read] |
| No-recovery-data fix (BEHAVIOR 1st) | gripper heuristic "approximately doubled" success on grasp-failure tasks | Larchenko et al. arXiv 2512.06951 (Dec 2025) | [read] |
| Operator quality | worse operators need 1.55× the demos at 25 s limit, 1.11× at 100 s; 50/50 mix costs 13% more than linear | Guo et al. arXiv 2611.11947 (9 Nov 2026) | [read abstract] |
| Velocity multimodality | debiasing operator speed gives +15% ≈ 2.5× pretraining data | Shi et al. arXiv 2507.06219 (Jul 2025, v2 Jun 2026) | [read abstract] |
| Generative re-texture | Augmentron (consistent multi-view) vs real-only π0.5 OOD distractors 18.0 to 45.3%; Cosmos-Transfer1 one view = 20.6× realtime | arXiv 2611.09145 (6 Nov 2026) | [read] |
| Cross-view consistency | appearance inconsistency across views costs ~0 to 2 pts; geometric anti-coupling costs 3.3 pts | arXiv 2611.17751 (19 Nov 2026) | [read] |

---

## 2. Data scaling laws: how many demos, and of what

### 2.1 Lin et al., "Data Scaling Laws in Imitation Learning for Robotic Manipulation" (arXiv 2410.18647, Oct 2024; v4 26 Jun 2026) [read]
- Setup: a single-task diffusion policy (DINOv2 ViT-L + 1D U-Net), 40k+ UMI demos and 15k real rollouts.
- **The generalisation gap follows an approximate power law in the number of environments or objects.** Demos per environment show no power law: they rise and then plateau. For 8, 16 and 32 env-object pairs the plateau sits at about 400, 800 and 1,600 total demos, i.e. **about 50 demos per pair**.
- Recommendation: about 32 environment-object pairs × about 50 demos each, with one unique object per environment. Gives about 90% on unseen environments and objects for 4 tasks; 4 people collected the data in one afternoon.
- Several objects per environment help only when environments are few; the benefit disappears at about 16 environments.
- Encoder ablation: a pretrained encoder **and** full fine-tuning are both essential (frozen 0.00, scratch 0.03, LoRA 0.72, full 0.90). A bigger vision encoder helps (ViT-S 0.66 to ViT-L 0.90); a bigger action head does not.
- Follow-ups: "Is Diversity All You Need" (arXiv 2507.06219, v2 Jun 2026) [read abstract] finds task diversity matters more than demos per task, and that expert diversity (velocity multimodality) *hurts*. "Guiding Data Collection via Factored Scaling Curves" (arXiv 2505.07728, May 2025) [read abstract] fits per-factor scaling curves (camera pose, table height, distractors) to decide what to collect, and reports up to +26% real success over existing collection strategies.
- **Transfer to us [inference]:** in our setting, an "environment-object pair" is roughly a (part type, target pocket, fixture pose, scene/material/lighting/camera draw). Because simulator randomisation gives a new environment every episode for free, the scaling law argues for *never* repeating a configuration: every generated episode should be a fresh draw. The "50 per pair" rule then applies to *task variants* (e.g. "M8 nut into hex pocket 3"), not to scenes.

### 2.2 VLA-specific demo counts (2026)
- **"How Many Demonstrations Does a VLA Need?"** (arXiv 2611.09964, 10 Nov 2026) [read]: LIBERO, π0, π0.5 and GR00T N1 to N1.7.
  - π0.5 reaches 75.0% at 25 demos and 94.2% at 50 on Spatial, against 35.8% and 63.0% for π0.
  - On Long, π0.5 goes 63.5% (25), 66.5% (50), 81.2% (75), 86.8% (100).
  - π0.5 needs 2 to 5× fewer demos than π0. GR00T N1.5 beats N1.6 and N1.7 at low budgets on short-horizon tasks.
  - With full data, five of six models reach 97 to 99% on Spatial; at 50 demos the spread is 31 to 94%. **The low-data regime separates models.**
  - Freezing the VLM hurts the π models badly (π0.5 Long falls from 98% to 47%).
  - Simulation only; demo quality was not studied.
- **SO-101 study** (arXiv 2610.37170, 27 Oct 2026) [read]. Single real task, 40 trials per cell; training steps were fixed per recipe, which confounds the counts.
  - ACT: 3% (12 demos), 28% (25), 45% (50), 93% (100), 88% (200).
  - π0.5 expert-only fine-tune: 40%, 70%, 68%, 75%, 73%.
  - SmolVLA: 5%, 10%, 53%, 35%, 38%.
  - π0.5 LoRA barely worked (1/30 at best). The fine-tuning method mattered more than data volume.
- **LeRobot SmolVLA docs** [snippet] (https://huggingface.co/docs/lerobot/smolvla): about 50 episodes, as 5 positions × 10; "25 episodes was not enough".
- Community [community report]:
  - The HF forum thread "expected success rate for ACT with 50 episodes" (https://discuss.huggingface.co/t/what-is-the-expected-success-rate-for-a-act-trained-model-using-50-episodes/178517) says ACT is data-efficient at about 50.
  - The XLeRobot docs suggest starting at 20 episodes for iteration.
  - Practitioners repeatedly report that position coverage beats raw count, and that policies overfit to centre-of-workspace picks.
  - I found no Reddit thread with controlled numbers.

### 2.3 Comparable benchmark budgets
| Benchmark | Demos per task | Notes |
|---|---|---|
| LIBERO | 50 human/task | standard fine-tune budget; SmolVLA/π0 papers use this [snippet] |
| RoboCasa | 50 human + 100/300/3,000 MimicGen/task | Gen-3000 47.6% vs Human-50 28.8% [read] |
| RoboTwin 2.0 | 50 clean/task (leaderboard post-train); 300/task DR pretrain; others use 50 clean + 500 randomised | [read]/[snippet] |
| BEHAVIOR-1K 2025 | 200 tele-op/task × 50 tasks (10k, 1,200 h) | both top teams built on π0.5 [read] |
| GR00T N1.5 RoboCasa | 30 demos/task: N1.5 47.5% vs N1 17.4% | NVIDIA page [snippet] |

---

## 3. Synthetic generation: MimicGen, SkillGen, DexMimicGen, Isaac Lab Mimic, scripted experts

### 3.1 MimicGen (arXiv 2310.17596, Oct 2023) [read]
- Pipeline: 10 source demos per task, split into object-centric subtasks, transformed to new object poses, stitched together, executed with action noise (σ = 0.05), and kept only on success.
- 1,000 generated demos lift image policies dramatically (see table). 200 MimicGen demos match 200 human demos "in most cases".
- Source count: 10, 50 or 200 source demos change results by only about 2 to 21%; a single source demo hurt on Square.
- **The DGR on precision tasks is far lower than 66 to 82%:** Threading 51% (D0) and 21.6% (D2); Three-Piece Assembly 31 to 36%; Gear Assembly 46.9% and 7.1% (D2). Real robot: Stack 82.3%, Coffee 52.1%.
- The DGR does not predict policy quality (Gear Assembly D1: DGR 8.2%, policy 76%).
- Caveat: success-only filtering can still bias the dataset, for example towards easier initial configurations [read; authors note it].

### 3.2 Isaac Lab Mimic and SkillGen (local ~/IsaacLab v2.3.2 docs and code) [read]
- What ships:
  - Mimic envs exist only for Franka, Galbot, AgiBot and GR1 (`source/isaaclab_mimic/isaaclab_mimic/envs/`).
  - **There is no UR10e or 2F-140 Mimic env.** `Isaac-Deploy-GearAssembly-UR10e-2F140-v0` is an RSL-RL PPO env (`deploy/gear_assembly/config/ur_10e/agents/rsl_rl_ppo_cfg.py`), not an imitation or Mimic env.
  - To use Mimic we must write a MimicEnvCfg with subtask signals (grasp, place/insert) and an IK action space.
- Default datagen config (`franka_stack_ik_rel_mimic_env_cfg.py`):
  - `action_noise=0.03` per subtask, `num_interpolation_steps=5`, `nn_k=3` source selection, `subtask_term_offset_range=(10,20)`, `generation_num_trials=10`.
  - Noise can be set per subtask, so we can use less noise for the final insertion [inference].
- Pitfalls the docs list:
  - Demos that are too long.
  - Non-smooth demos ("SpaceMouse is better than Keyboard").
  - **Pauses are difficult to learn.**
  - Too many subtasks lower the DGR.
  - "Lack of action noise": noise makes policies more robust.
  - Physics replay is non-deterministic, so collect more source demos than needed.
- Throughput:
  - Franka stack visuomotor: about 4 h for 1,000 (DGR about 50%).
  - GR1 nut pour, visuomotor: about 10 h for 1,000 on an RTX 6000 Ada.
  - GR1 pick-place: 18 to 40 min for 1,000.
  - SkillGen (cuRobo motion planning between skill segments): 90 to 120 min for 1,000 cube-stack demos, DGR 40 to 70%, BC 40 to 85%.
  - **Rendering 3 cameras is the bottleneck.** [read]
- Cosmos visual augmentation workflow (augmented_imitation.rst): needs segmentation, depth and normal modalities, plus an external Cosmos Transfer1 7B run. The docs say 1,000 demos "provide good training results".

### 3.3 Other generators
- **SkillMimicGen** (arXiv 2410.18907, CoRL 2024) [snippet]: higher DGR than MimicGen in most cases; motion planning replaces the stitched free-space segments.
- **DexMimicGen** (arXiv 2410.24185) [read abstract]: 21K demos from 60 source demos.
- **DREAM** (arXiv 2608.29078, 29 Aug 2026) [read]:
  - Pipeline: TAMP source demos, then MimicGen-style augmentation, then Gaussian-splat rendering. 1,000 generated vs 100 tele-op demos, real robot, 15 trials.
  - π0.5: 93.3 vs 86.7% and 86.7 vs 80.0%.
  - SmolVLA: 80.0 vs 73.3% on BlockIntoBowl, **but 6.7 vs 26.7% on FruitPacking, with no gain beyond 500 generated demos.** Synthetic data can underperform tele-op for weaker models on longer tasks.
  - Augmentation acceptance rate: about 33%.
- **SynthDemo-RL** (arXiv 2609.21650, 18 Sep 2026) [read abstract]: a privileged-state teacher makes 50 synthetic trajectories per task, followed by SFT and then PPO. Reaches 96.0% on LIBERO with zero human demos, against about 97.7% for π0.5 with 50 human demos/task.
- **Chess sim to real** (arXiv 2611.12676, 9 Nov 2026) [read]:
  - A randomised scripted expert with closed-loop correction and re-grasp on missed grasps, 93% success; up to 10k sim episodes.
  - Sim pretraining beat base π0.5 at every real-data level; the gap is largest with 32 real demos (7/25 vs 0/25).
  - Below about 4k updates nothing works; a learning-rate cool-down adds up to 31 points.
  - **Validation loss picks a 0%-success model.**
- **GR00T N1 neural trajectories** [snippet]: +4.2, +8.8 and +6.8% at 30, 100 and 300 demos. A small add-on.

---

## 4. Co-training ratios (sim:real, synthetic:gold)

- **Maddukuri et al.** (arXiv 2503.24361, Mar 2025) [read], details in the table above.
  - Task-aware generated ("DC") data gives +35.8 points; task-agnostic prior sim data (other tasks, other scenes, different initial joints and controller gains) gives +31.5; both together +37.9.
  - Default α is 10% real. On one task, 1:1 was suboptimal, 99% sim was best, and 99.5 to 99.9% sim collapsed (95% to 60%).
  - Recommends "orders of magnitude more" sim than real.
  - Co-training stayed ahead of real-only up to 400 real demos when 4,000 generated demos were fixed.
- **Lei et al., mechanistic analysis** (arXiv 2604.13645, Apr 2026) [read]:
  - Best target fraction about 0.016 to 0.3. Representation alignment matters more than the ratio. The physics gap is harder than the visual gap.
  - Keeping domain *discernibility* (environment labels) helps: CFG-ADDA reaches 21/30 real, against 15.3/30 for plain co-training and 8.6/30 for real-only.
  - Blind alignment can hurt.
- **Augmentron** (arXiv 2611.09145, Nov 2026) [read]: with matched volume, a 50/50 real/augmented split for π0.5 gives ID 66.7 to 76.7% and OOD distractors 18.0 to 45.3%.
- **π0.5** [snippet] (arXiv 2504.16054): generalisation keeps rising with the number of distinct training environments, approaching an in-domain baseline at about 100 environments. Cross-embodiment data mattered across all conditions.
- **Sequencing alternative:** sim-pretrain then gold fine-tune (chess paper) beat base init at all levels [read]. For us both data sources live in the same simulator, so plain co-training is simpler [inference].
- **Important framing for our event [inference]:** the provided tele-op dataset is almost certainly recorded *in the competition simulator*. Our generated data would be in the same simulator, with the same cameras and the same action space, so most of the sim-real gap does not exist. The relevant evidence is therefore MimicGen, RoboCasa and the Maddukuri "DC" (task-aware) case, not cross-domain transfer. The two real differences are distribution and style: tele-op is slower, has pauses and a different velocity profile, and probably covers less randomisation; synthetic data is smoother, faster and more uniform.

---

## 5. Randomisation: which factors matter and at what granularity

- **Jin et al.** (arXiv 2603.22876, Mar 2026, v2 Jun 2026) [read].
  - Setup: OpenVLA-OFT, 100 sim demos per task per setting (RoboTwin 2.0), zero-shot sim-to-real, more than 10k real trials.
  - Lesson 1: "Spatial randomization is the primary driver". Table height and camera pose come first, then background, then lighting, then distractors. All factors together roughly doubles the best single factor.
  - Caveat: the ranges were small (camera ±1 cm translation, no rotation reported; table height ±3 cm).
  - Lesson 3, frame-wise vs episode-wise: frame-wise helps camera pose (+2.7 to +8.4) and background (+1.9 to +12.9), but lighting barely (0 to +2.3). Sim-OOD shows the same pattern.
  - Effect on in-distribution performance is not reported.
  - Photorealism helps, with marginal gains beyond "medium". Physics fidelity helps less than photorealism.
  - RL on top of SFT gives large gains.
- **RoboTwin 2.0** (arXiv 2506.18088) [read]:
  - Training on clean data and evaluating under randomisation collapses every policy class (table).
  - DR pretraining beats clean pretraining on unseen tasks (Pi0 29.1 vs 24.9).
  - Adding 1k randomised synthetic demos to 10 real demos lifted cluttered/unseen-background real success from 9.0% to 42.0%.
  - Axes used: clutter, background textures, lighting, table height (up to 3 cm), language.
- **Factored Scaling Curves** (arXiv 2505.07728) [read abstract]: camera pose, table height and distractors were the factors studied, and targeted collection beats untargeted collection.
- **Cross-view consistency study** (arXiv 2611.17751, 19 Nov 2026) [read]:
  - Diffusion Policy on LIBERO, 7 tasks. Appearance augmentation lifts held-out-appearance success from 72.6 to about 83%.
  - Whether the appearance is shared or drawn independently across views changed results by only about 0 to 2 points.
  - Geometrically inconsistent views cost 3.3 points, and a 10 cm wrist-camera offset at test time cost 33 points. **Wrist-view geometry is load-bearing:** masking the wrist camera cost 56 points.

---

## 6. Recovery and corrective data, DAgger, and self-rollouts

- **Action noise during generation** is implicit recovery data (MimicGen ablation above) [read].
- **RaC** (arXiv 2509.07953, Sep 2025) [snippet]:
  - Human interventions that first *recover* to an in-distribution state, then *correct*. Beats HG-DAgger and full-trajectory collection.
  - Claimed about 10× less data than prior state of the art on shirt hanging; performance scales with the number of recovery manoeuvres.
- **Diffusion Meets DAgger** (arXiv 2402.17768, RSS 2024) [snippet]: synthesises off-distribution eye-in-hand views with corrective labels. 80% with 8 demos vs 20% for BC on pushing; 92% vs 40% on cup stacking.
- **BEHAVIOR 2025, 1st place** (arXiv 2512.06951) [read]: success-only data with no recovery demos ("very idealized"). A heuristic that reopens the gripper when it is closed at a stage where it never was in training "approximately doubled" success on grasp-failure tasks. Their own diagnosis: undertraining was the main limit.
- **BEHAVIOR 2025, 2nd place, Openpi Comet** (arXiv 2512.10071) [read]:
  - RFT: perturb the initial pose, roll out, keep successes; 3 rounds of about 8,500 rollouts each; 1,469 kept after de-duplication and balancing.
  - Validation Q: 0.192 after pre-training, 0.224 after post-training, 0.345 after refined task balancing.
  - The per-round RFT gain is not isolated.
  - Other findings: **absolute joint actions beat delta (0.30 vs 0.00)**; action horizon 32 is best; higher resolution helps (0.30 to 0.60).
  - RFT has low sampling efficiency. No DAgger was used.
- **Negative result**, chess paper (arXiv 2611.12676) [read]: filtered BC, RECAP-style advantage conditioning, automatic-coach corrections and residual RL showed no measurable gain over BC. Single task, 25 trials.
- **LeRobot 0.6.2 local** [read]:
  - Has `docs/source/hil_data_collection.mdx`, a human-in-the-loop intervention workflow (real-robot oriented).
  - Has RA-BC sample weighting (`src/lerobot/rewards/sarm/rabc.py`, `utils/sample_weighting.py`), which down-weights chunks with negative progress.
  - **`MultiLeRobotDataset` is disabled** (`datasets/factory.py`: "isn't supported for now"), so a mix ratio needs `lerobot-edit-dataset` merge (identical features required) plus episode duplication or subsampling, or a custom sampler.

---

## 7. Data quality vs quantity

- **Idle lead-ins and pauses kill starts.**
  - SO-101: a median 2.8 s idle lead-in (17.4% of frames) meant DP never started (106/110); trimmed, 49/150 success. SmolVLA froze in 47% of episodes [read, arXiv 2610.37170].
  - Isaac Lab docs: "Pauses are difficult to learn" [read].
- **Operator speed and quality.** A 50/50 mix of better and worse operators costs 13% more than linear. Slow demos hurt more under a time limit (1.55× data needed at 25 s, 1.11× at 100 s) [read abstract, arXiv 2611.11947, 9 Nov 2026]. Velocity multimodality across operators hurts; debiasing it gave +15% [read abstract, arXiv 2507.06219].
- **Faster demos.** DemoSpeedup (arXiv 2506.05064, CoRL 2025) [snippet] downsamples high-entropy (casual) segments to get up to 3× faster execution with equal or higher success. ESPADA reports 3.6× and VOLT 2.57× [snippet]. This matters for our score: the time term is 10 × log2(60/t).
- **Filtering.** CUPID (arXiv 2506.19121, CoRL 2025) [snippet]: influence-function curation; under 33% of curated data gives state-of-the-art on RoboMimic, and it helps most in mixed-quality data.
- **Model selection.** Validation loss and action error are unreliable for choosing checkpoints [read, arXiv 2611.12676; also arXiv 2611.00283 snippet]. Isaac Lab docs also say to evaluate multiple checkpoints [read].

---

## 8. Claims tested

| # | Claim | Verdict | Why |
|---|---|---|---|
| (a) | MimicGen-style generation success 66–82% on threading/assembly in sim (authors' own) | **Contradicted** | 65–80% and 65–82% are Isaac Lab's figures for **GR1T2 humanoid pick-place** and locomanipulation pick-place (local docs), not for threading or assembly. MimicGen's own DGRs: Threading 51.0% (D0) to 21.6% (D2); Three-Piece Assembly 31–36%; Gear Assembly 46.9% to 7.1%; Frame Assembly 29–45%. Isaac Lab says "as high as 70% in simple cases, as low as <1%". Plan for **20–50%** on bolt/nut seating. The DGR also does not cap policy success (Gear D1: 8.2% DGR, 76% policy). |
| (b) | Data from a different simulator is a small add-on at best and hurts if action space/cameras mismatch | **Unclear / partly contradicted** | Maddukuri: task-agnostic prior data with different initial joints and controller gains gave **+31.5 points** (not small). Misaligned cameras reduced the gain (67 vs 56%; 95 vs 70%) but **still beat no sim data** (44%, 65%). Neither that paper nor anything I found ran a controlled action-space-mismatch experiment. The mechanistic paper shows blind alignment *can* hurt, especially across a physics gap. For a different *embodiment* (e.g. Franka LIBERO data for a UR12e with joint-space actions), the risk of action conflict is real [inference], and GO-1 found single-embodiment data enough. Net: it is not worth our weekend hours, but "hurts" is not established. |
| (c) | Generative per-frame re-texturing breaks temporal and multi-view consistency | **Partly confirmed, consequences overstated** | Independent per-frame or per-view generation does produce inconsistencies (qualitative: ghosting, missing objects, robot distortion in Cosmos-Transfer2.5 on LIBERO; RoboVIP: no compared method was multi-view consistent) [read/snippet]. But a controlled study shows *appearance* inconsistency across views costs only about 0 to 2 points; *geometric* inconsistency is what hurts (3.3 points; a 10 cm wrist offset costs 33). The real blocker for us is cost: Cosmos-Transfer1 runs at 20.6× realtime per view. Re-rendering in the simulator with randomised materials and lighting gives consistent views for free. |
| (d) | SO-101 study plateau at ~25 demos | **Partly confirmed, model-specific only** | Only π0.5 (action-expert fine-tune) plateaus at about 70% from 25 demos. ACT keeps rising to 93% at 100; SmolVLA is 10% at 25 and peaks at 53% at 50; DP peaks at 50. Steps were fixed per recipe, so the plateau is confounded with fewer passes per example. On LIBERO, π0.5 still climbs from 25 to 50 demos (75 to 94% Spatial). LeRobot docs: 25 was not enough for SmolVLA. |
| (e) | Per-frame randomisation beats per-episode | **Confirmed for camera pose and background, ~null for lighting; narrow evidence** | One paper, OpenVLA-OFT, 5 tasks, zero-shot sim-to-real, tiny camera range (±1 cm), in-distribution effect not reported. Frame-wise camera pose +2.7 to +8.4 real points; background +1.9 to +12.9; lighting 0 to +2.3. |
| (f) | Co-training lifts real performance 38% on average | **Confirmed with caveat** | It is **+37.9 percentage points** on the average (45.3% to 83.2%), not a 38% relative gain. Authors' own measurement, 6 tasks, 2 embodiments, with large task-aware generated sets (1k to 10k per task). |

---

## 9. What this means for our plan: the weekend data formula

Notation: N = number of provided tele-op demos, K = number of public tasks, n = N/K demos per task. I assume the competition simulator, or a faithful replica, can run locally for generation, and that the policy outputs absolute joint targets at 20 Hz.

### Step 0. Clean the provided data (Sat 12:00–13:30, 1 person)
- **Trim idle lead-ins and tails.** Drop leading and trailing frames where joint velocity is under a threshold and the gripper is unchanged. Also cut mid-episode pauses longer than about 0.5 s. Evidence: SO-101 DP failed to start 106/110 and recovered to 49/150 after trimming; SmolVLA froze in 47%; Isaac Lab "pauses are difficult to learn".
- **Drop failed or anomalous episodes.**
  - Unsuccessful episodes (replay them if possible).
  - Episodes longer than 2× the task median duration (slow demos cost 1.1 to 1.55× in data value).
  - Episodes with multiple re-grasps, *unless* we choose to keep them as recovery examples.
  - Use `lerobot-edit-dataset --operation.type delete_episodes`.
- **Audit coverage.** Plot the spread of initial part, fixture and camera poses in the tele-op set. If it is narrow compared with the evaluation randomisation, tele-op alone will collapse under evaluation randomisation (RoboTwin: Pi0 46 to 16%). That makes generated data mandatory, not optional.

### Step 1. Choose the generator (Sat 13:00–17:00, 2 people)
- **Primary: a privileged-state scripted expert in the competition simulator** [inference, supported by SynthDemo-RL 96% with zero human demos, the chess expert at 93% with closed-loop correction, and RoboTwin's code-generated experts].
  - It reads true part and pocket poses, runs IK-planned approach, grasp, lift, transport, pre-insert hover, descend and release, with closed-loop correction above the pocket and a re-grasp on a missed grasp.
  - Why this over Mimic: it works for **hidden-task variants with zero tele-op demos** (any part to any pocket), needs no subtask annotation, and avoids Mimic's 20 to 50% DGR on precision seating.
- **Secondary: Isaac Lab Mimic or SkillGen from the tele-op demos**, if the event environment exposes an IK/EE action interface.
  - A UR MimicEnvCfg must be written; none ships.
  - Use 10+ source demos per task (MimicGen: 10 vs 200 sources differ by only 2 to 21%) and record joint-state targets as labels.
  - Settings: `action_noise` 0.03–0.05 on transport subtasks, 0.01–0.02 on the final insert [inference from MimicGen noise ablation plus the DGR drop on precision tasks]; `nn_k=3`; few subtasks (grasp, insert).

### Step 2. How many synthetic demos
- **Per public task: target 1,000 successful episodes. Minimum useful is 300; stop adding beyond about 2,000.**
  - MimicGen: 200 to 1,000 is a big jump, 1,000 to 5,000 small.
  - RoboCasa: Gen-300 beats Human-50; Gen-3000 adds another 12.6 points.
  - Co-training: 100 to 1k took 75% to 95%; 500 to 10k took 53% to 67% on a harder multi-object task.
  - DREAM: SmolVLA flat beyond 500 on one task.
- **Per variant: about 50 or more episodes per (part type × pocket) combination, and as many distinct combinations as the fixture allows.** Lin et al.: a plateau at about 50 per env-object pair, with a power law in the number of pairs; task diversity beats depth (GO-1).
  - **Include part-to-pocket combinations not in the public tasks** (wrong-size pockets excluded) to cover the hidden tasks, which are weighted 1.5×.
  - Give each a templated instruction and a goal image rendered from the final state.
- **Budget reality** [read throughput plus inference]:
  - Isaac Lab visuomotor generation ran about 4 to 10 h per 1,000 demos on one GPU, with 1 to 2 cameras.
  - With 3 cameras, plan on parallel envs and every spare GPU; render at the policy's input resolution, not higher.
  - If throughput only allows about 300 per task by Saturday 22:00, train on that first and keep generating overnight for a second training run.

### Step 3. Randomisation in generated data
- **Per episode, matched to and slightly wider (about 1.2×) than the evaluation ranges:**
  - part poses over the full reachable tray area;
  - fixture pose;
  - table and fixture height (a top-2 factor);
  - **camera poses for left, right and wrist mount** (a top-2 factor; ranges at least as wide as the evaluation's);
  - materials and textures of parts, fixture and table;
  - room/background;
  - lighting.
  - All rendered by the simulator, so views stay consistent across time and cameras. No generative re-texturing this weekend: 20× realtime per view, and geometry errors are the harmful kind.
- **Per frame:** small camera jitter (about ±1 cm, about ±1°) and, if cheap, background texture flicker. Evidence: +3 to +13 points in Jin et al. Skip per-frame lighting (about 0 gain).
- **Training-time image augmentation** (random resized crop, colour jitter) is free and complementary [inference].
- Keep the wrist camera geometrically faithful. Masking it cost 56 points and a 10 cm offset cost 33 (arXiv 2611.17751), so do not jitter the wrist mount much.

### Step 4. Recovery and corrective data (about 15–20% of synthetic episodes)
- Keep generation action noise on (σ about 0.03–0.05) in all generated data.
- **Perturbed-start episodes:** start the expert from deliberately bad states and let it recover; label the corrective actions. Examples:
  - gripper closed on nothing;
  - part grasped off-centre or tilted;
  - part hovering 5–15 mm off the pocket axis;
  - part sitting on the fixture rim, not seated;
  - part dropped on the table.
  - Evidence: RaC (recovery data scales better than full demos), BEHAVIOR 1st place (no recovery data was the main weakness; a gripper re-open rule doubled success), DMD (+40 to 60 points).
  - Counter-evidence: chess automatic-coach corrections showed no gain, so cap this share at 15–20%.
- **Cheap safety net, a deployment-time heuristic:** "if gripper closed and the gripper aperture says empty, then open and retry". This is the BEHAVIOR-winner pattern.

### Step 5. Mix ratio for training
- Use one merged LeRobot dataset; `MultiLeRobotDataset` is disabled in 0.6.2. Duplicate or subsample episodes to hit the ratio.
- **Gold (cleaned tele-op) at 15–25% of sampled frames, synthetic at 75–85%** (of which about 15–20% are recovery episodes).
  - Evidence: Maddukuri's default of 10% gold, with 1:1 suboptimal and 0.1–0.5% gold collapsing; Lei et al.'s best gold fraction of 0.016–0.3.
  - I pick the upper half of that range [inference] because our tele-op data is in-domain (same simulator) and likely mirrors how the organisers built the hidden tasks.
- **Exception:** if the tele-op demos are slow or pause-heavy compared with synthetic, drop gold to about 10%, or time-normalise it.
  - Velocity multimodality hurts (GO-1).
  - Slow demos also lower our speed score.
  - DemoSpeedup-style downsampling of free-space segments gives 2–3× faster execution at equal success.
- **Keep domain discernibility:** tag the source in the instruction for training only, e.g. a suffix, or just keep the instructions identical [inference from CFG-ADDA]. Lowest-risk default: identical instructions; only try tags if there is time to A/B.
- If unsure between co-training and staging, co-train. Staging (synthetic pretrain, then gold fine-tune) also works (chess paper) but costs a second run.

### Step 6. Self-rollout RFT round (Sun 00:00–06:00, if the first policy reaches over 30%)
- Roll out the first policy on the public tasks and the generated variants under full randomisation, with a perturbed initial arm pose.
- Keep successful episodes. Prefer the fastest third, because the score rewards time.
- Add them at about 20% of the mix and fine-tune from the current checkpoint at a 10× lower learning rate. Openpi Comet used 2.5e-6 against 2.5e-5 for pre-training.
- Expected gain: modest. Comet's per-round gain is unreported, and the chess paper found filtered BC flat.
- If Step 6 must be cut, keep Steps 0–5.

### Step 7. Training hygiene that interacts with data
- Use absolute joint-target actions (BEHAVIOR 2nd: absolute 0.30 vs delta 0.00).
- Use chunk horizon about 30 at 20 Hz (Comet: H=32 best).
- Do not stop early: the BEHAVIOR winner and the chess paper both cite undertraining, and the chess paper needed more than 4k updates.
- Apply a short learning-rate cool-down before evaluating a checkpoint (+up to 31 points in the chess paper).
- **Select checkpoints by simulator rollouts, not validation loss.**
- Full fine-tuning (or action expert plus vision) beats LoRA by a lot: Lin 0.90 vs 0.72; SO-101 π0.5 130/200 vs 4/110.

### The formula
```
gold_clean   = trim_idle(filter_success(N tele-op))                 # expect to lose 5-20% of N
per_task_syn = clamp(1000, lo=300, hi=2000) successful episodes, each a fresh randomised draw
variants     = all valid (part x pocket) combos incl. ones not in public tasks, >= 50 eps each
recovery     = 15-20% of synthetic episodes start from perturbed/failure states
randomise    = per-episode: part pose, fixture pose, table height +-3cm, 3 camera poses (>= eval range),
               materials, room, lighting;  per-frame: +-1cm/1deg cam jitter on left/right (light on wrist)
mix          = gold 15-25% (10% if gold is slow), synthetic 75-85% of sampled frames
round 2      = + success-filtered, speed-ranked self-rollouts at ~20%, LR / 10
```
Example: K = 4 public tasks, N = 200 tele-op (50/task).
- Generate 4 × 1,000 = 4,000 synthetic episodes, 600–800 of them recovery.
- Add 1,000–2,000 episodes spread across, say, 20–40 extra part-pocket variants for hidden-task coverage.
- Upsample the 200 gold episodes to about 20% of frames.

Main sources: Lin 2410.18647; MimicGen 2310.17596; RoboCasa 2406.02523; Maddukuri 2503.24361; Lei 2604.13645; Jin 2603.22876; RoboTwin 2.0 2506.18088; SO-101 2610.37170.

---

## 10. Surprises and high-upside ideas

1. **Hidden-task coverage through compositional synthetic variants.** A privileged scripted expert can produce demos for every part-to-pocket pairing with zero human demos (SynthDemo-RL: 96% on LIBERO with zero human demos). Most teams will fine-tune only on the provided tele-op tasks; we can cover the 1.5×-weighted hidden tasks directly. [inference]
2. **Trim idle frames.** A 30-minute script that can turn a frozen policy into a working one (3/110 to 49/150 for DP; SmolVLA 47% freezes). Many teams fine-tuning SmolVLA on raw tele-op will hit this. [read]
3. **Speed comes from the data.** The score's time term rewards fast completion. Synthetic demos can be generated at a brisk but safe pace, and free-space segments can be downsampled (DemoSpeedup up to 3×). Avoid mixing very slow tele-op at a high weight. [inference + snippet]
4. **The DGR is not the ceiling.** Even at a 10–20% generation success rate on precision seating, policies trained on the filtered output can far exceed it (Gear Assembly: 8% DGR, 76% policy). Do not abandon Mimic or the scripted expert because the DGR is low; just run more trials in parallel. [read]
5. **Gripper-retry heuristic at inference.** It doubled success for the BEHAVIOR winner. It is a few lines in the policy wrapper and needs no data. [read]
6. **Validation loss lies.** Use a fixed bank of about 50 randomised simulator episodes per task as the checkpoint selector. With one leaderboard submission per hour, a local evaluator is worth one person's Saturday afternoon. [read: chess and Isaac Lab docs]
7. **If time remains: RL on top of SFT.** Jin et al. went from 5.6% to 42.8% real with GRPO plus DR on OpenVLA-OFT. The Isaac Lab UR10e gear env already ships a PPO config. RL fine-tuning of a 3B VLA overnight is risky; a post-event option rather than a plan. [read + inference]

---

## Sources (accessed 27 Nov 2026)
- Lin et al., Data Scaling Laws in IL: https://arxiv.org/abs/2410.18647 (v4 26 Jun 2026)
- MimicGen: https://arxiv.org/abs/2310.17596
- SkillMimicGen: https://arxiv.org/abs/2410.18907 ; DexMimicGen: https://arxiv.org/abs/2410.24185
- Isaac Lab v2.3.2 local docs: ~/IsaacLab/docs/source/overview/imitation-learning/{teleop_imitation,skillgen,augmented_imitation}.rst ; ~/IsaacLab/source/isaaclab_mimic/isaaclab_mimic/envs/franka_stack_ik_rel_mimic_env_cfg.py
- RoboCasa: https://arxiv.org/abs/2406.02523
- Sim-and-Real Co-Training (Maddukuri et al.): https://arxiv.org/abs/2503.24361
- Mechanistic co-training analysis: https://arxiv.org/abs/2604.13645 (15 Apr 2026)
- Sim-to-real DR study (Jin et al.): https://arxiv.org/abs/2603.22876 (24 Mar 2026, v2 29 Jun 2026)
- RoboTwin 2.0: https://arxiv.org/abs/2506.18088
- Factored Scaling Curves: https://arxiv.org/abs/2505.07728
- Is Diversity All You Need: https://arxiv.org/abs/2507.06219
- How Many Demonstrations Does a VLA Need: https://arxiv.org/abs/2611.09964 (10 Nov 2026)
- From 12 to 200 Demonstrations (SO-101): https://arxiv.org/abs/2610.37170 (27 Oct 2026)
- Validation loss vs real success: https://arxiv.org/abs/2611.00283 [snippet]
- VLA Adaptation, Robotic Chess: https://arxiv.org/abs/2611.12676 (9 Nov 2026)
- SynthDemo-RL: https://arxiv.org/abs/2609.21650 (18 Sep 2026)
- DREAM: https://arxiv.org/abs/2608.29078 (29 Aug 2026)
- Relative Value of Demonstration Data: https://arxiv.org/abs/2611.11947 (9 Nov 2026)
- Augmentron: https://arxiv.org/abs/2611.09145 (6 Nov 2026)
- Cross-view consistency study: https://arxiv.org/abs/2611.17751 (19 Nov 2026)
- RoboVIP: https://arxiv.org/abs/2601.05241 [snippet]
- Openpi Comet (BEHAVIOR 2nd): https://arxiv.org/abs/2512.10071
- BEHAVIOR 1st place: https://arxiv.org/abs/2512.06951
- RaC: https://arxiv.org/abs/2509.07953 [snippet]
- Diffusion Meets DAgger: https://arxiv.org/abs/2402.17768 [snippet]
- CUPID: https://arxiv.org/abs/2506.19121 [snippet]
- DemoSpeedup: https://arxiv.org/abs/2506.05064 [snippet]
- GR00T N1: https://arxiv.org/abs/2503.14734 [snippet]; GR00T N1.5 page: https://research.nvidia.com/labs/gear/gr00t-n1_5/ [snippet]
- π0.5: https://arxiv.org/abs/2504.16054 [snippet]
- LeRobot SmolVLA docs: https://huggingface.co/docs/lerobot/smolvla [snippet]; HF forum ACT 50 episodes: https://discuss.huggingface.co/t/what-is-the-expected-success-rate-for-a-act-trained-model-using-50-episodes/178517 [community report]
- LeRobot 0.6.2 local: ~/VatoLabs/lerobot/src/lerobot/datasets/factory.py (MultiLeRobotDataset disabled), src/lerobot/rewards/sarm/rabc.py, docs/source/hil_data_collection.mdx, docs/source/using_dataset_tools.mdx
