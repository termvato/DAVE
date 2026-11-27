# 15: Choosing and testing a data mixture. Do cheap small-policy experiments predict what wins for a big VLA?

Research agent report, 27 Nov 2026. This goes deeper than 04_data_formulas.md on one question: how to choose a training data mix (gold teleop vs synthetic vs recovery data, task balance, filtering), how to test it cheaply with small fast policies (ACT, small diffusion policy, 1 to 2 h runs), and whether that ranking carries over to pi0.5 or MolmoAct2 trained overnight. I do not repeat 04's numbers (Maddukuri ratio sweep, Lei et al. 0.016 to 0.3 target fraction, MimicGen scaling, SO-101 demo counts, idle trimming) except where needed for the argument.

Evidence tags follow BRIEF_COMMON: [read] = I read the primary page or paper HTML (long papers were read through a fetch tool that summarises sections, so re-check exact table cells before quoting publicly); [snippet] = search snippet or secondary summary; [community report] = forum, issue or blog claim; [inference] = my reasoning. Unless stated, numbers are the authors' own measurements. Part of the statistics section came from a helper agent that read the sources; I spot-checked the key ones (Cowling 2611.00283, RACE 2611.05838) myself and tag the rest as the helper reported them.

---

## 0. TL;DR

1. **There is now direct robot evidence that a cheap proxy policy can pick data for pi0.5, but only for large effects.** MetaGenSim (Georgia Tech, 14 Oct 2026) chose simulation data using a small BC-RNN proxy and then trained both a Diffusion Policy and pi0.5 on it. Real full-task success out of 80: DP 58 (curated) vs 26 (real only) vs 23 (uniform sim); pi0.5 52 vs 19 vs 30. The big winner stayed the big winner, but **the smaller "uniform sim vs real only" comparison flipped sign** (sim hurt DP by 3, helped pi0.5 by 11). [read]
2. **Other cross-model evidence points the same way: large curation gains transfer, small ratio effects do not.** CUPID curated with single-task diffusion policies and post-trained pi0 on the result: pi0 on the uncurated data "unable to reliably complete" the tasks, curated pi0 much better, but "similar to or slightly worse than" the diffusion policies it was curated for, and "not fully model-agnostic". [read] RLinf-Co: the same sim co-training lifted OpenVLA from 16.5 to 40.0% average but pi0.5 only from 26.7 to 45.9%, and **hurt pi0.5 on the task it already did well (71.9 to 68.8%)**. [read] DREAM (in 04): generated data beat teleop for pi0.5 but lost badly for SmolVLA on one task (6.7 vs 26.7%). [read]
3. **The LLM literature says small-proxy mixture ranking transfers about 80% of the time, not always.** DataDecide: ranking at 150M picks the 1B winner in about 80% of pairwise comparisons, and intermediate checkpoints predict as well as final checkpoints of equal compute. [read by helper] DoReMi: a 280M proxy's weights helped an 8B model reach baseline 2.6x faster, and a *1B* proxy was worse than the 280M one. [snippet] AutoScale (COLM 2025): the optimal mix shifts with scale; small-scale winners "may not retain their advantage". [snippet] So expect mostly-right rankings and design to detect the 20% case.
4. **Offline metrics cannot rank mixes. Use closed-loop sim rollouts.** Cowling (30 Oct 2026): held-out action error ranks policies *inversely* across architectures (Spearman +0.90 at 200 episodes; the lowest-error policy succeeded 3/110) and gives no signal among seeds trained on the same data. [read] RACE (4 Nov 2026): on DexMimicGen, validation action MSE correlates with rollout success at rho = -0.22, validation loss 0.52 (CI 0.01 to 0.93), their calibrated score 0.83. [abstract read; numbers via helper]
5. **Sample size is the binding constraint.** Telling 50% from 65% needs about 167 independent episodes per mix (alpha 0.05, power 0.8), about 85 to 115 if every mix sees the same initial states (paired, depending on correlation). STEP could not separate 59% vs 68% or 68% vs 76% within 100 trials. With 3 to 5 mixes you can only resolve gaps of about 15 points or more tonight. [read by helper; arithmetic mine]
6. **Training-seed noise is comparable to mix effects for small policies.** Four SmolVLA seeds on identical data started 2, 3, 6 and 10 of 10 rollouts; the same checkpoint retested differed by 2/10 on average; robomimic says picking by validation loss or last checkpoint is 10 to 100% worse than the best checkpoint. [read/helper] Run 2 seeds per mix, and score the average of the last 3 to 5 checkpoints.
7. **Mixture optimisation buys most when data is scarce or bad.** Re-Mix: learned weights beat uniform by 38% and human weights by 32% on Open-X, but "on full Bridge data, uniform and Re-Mix perform similarly". Its gains are biggest when subsetting to 25% of the data. [read] For a weekend with one in-simulator teleop set plus same-simulator synthetic data, the mix question is mainly gold share, recovery share and task balance, not a 20-domain weight search.
8. **Tooling trap: merged normalisation stats differ between ACT and pi0.5.** LeRobot 0.6.2 has no weighted multi-dataset sampling, so mixes must be built by merging. When stats are merged, the q01/q99 values become an envelope close to the overall min/max (`compute_stats.py:636-649`, read locally). pi0.5 normalises with these quantiles; ACT uses mean/std, which merges correctly. Recompute true quantiles for the VLA run. The only official sim weight in openpi is DROID 0.9 real / 0.1 sim (PolaRiS configs). [read; community report for the issue numbers]
9. **What transfers and what does not, as a rule of thumb.** Effects that live in the *action labels* (pauses, idle lead-ins, slow vs fast demos, gripper timing, recovery behaviour, task balance) should transfer from ACT to pi0.5, because both models copy them. Effects that live in *input robustness* (appearance randomisation, camera variety helping a from-scratch ResNet) will shrink for a VLA with pretrained vision, and effects driven by *data volume* will shrink because pi0.5 needs 2 to 5x fewer demos. [inference from items 1 to 2 and 04]

---

## 1. Key numbers

| Finding | Number | Source (date) | Tag |
|---|---|---|---|
| Proxy-curated sim data, small policy | DP real full-task /80: MetaGenSim 58, Oracle 57, IWR 33, STRAP 27, RealOnly 26, UniformGen 23 | MetaGenSim arXiv 2610.19479 (14 Oct 2026) | [read] |
| Same data, pi0.5 | /80: Oracle 56, MetaGenSim 52, UniformGen 30, RealOnly 19 | same | [read] |
| Proxy model used | BC-RNN; Diffusion Policy in the inner loop gave a *flat* rater distribution | same | [read] |
| More uniform sim can hurt | UniformGen 1,600 to 8,000 demos "stalls or degrades"; 800 targeted demos do better | same | [read] |
| Co-training ratio | DP best around alpha = 0.9 (sim share); more sim helps only with enough real demos | same, App. H | [read] |
| Sim co-training, two VLAs | OpenVLA avg 16.5 to 40.0%; pi0.5 26.7 to 45.9%; pi0.5 Pick&Place 71.9 to 68.8% (hurt) | RLinf-Co arXiv 2602.12628 (v4/v5 2026) | [read] |
| Optimal sim ratio is task-dependent | "more simulation can hurt Pick and Place"; Open Drawer has an interior optimum | same | [read] |
| CUPID curation with small DP | under 33% of curated data gives SOTA on RoboMimic MH; real Bookshelf 44 to 84%; TuckBox 0 to 84-88% | CUPID arXiv 2506.19121 (CoRL 2025) | [read] |
| CUPID data to pi0 | pi0 on base data "unable to reliably complete"; curated much better; pi0 similar to or slightly worse than the DP it was curated for; "not fully model-agnostic" | same, App. C.6 | [read] |
| CUPID rollouts needed | ranking stable at 25 to 50 rollouts (easy), 50 to 100 (Transport) | same, App. C.2 | [read] |
| Re-Mix | +38% vs uniform, +32% vs RT-X human weights (relative); RoboMimic 25% subset 59 vs 39 successes /100; full Bridge: no gain | Re-Mix arXiv 2408.14037 (Aug 2024) | [read] |
| Re-Mix reference model | discretised-action MLP; overfit reference (later checkpoint) costs over 15%; continuous actions "significantly worse" | same | [read] |
| ProMix proxy | 15M proxy weights to 50M and OpenVLA-7B (frozen backbone); 50M avg 76.2 vs uniform 68.4 vs Re-Mix 74.8; 11 vs 192 GPU-h | ProMix arXiv 2611.29873 (23 Nov 2026) | [read], see caveat in 3.2 |
| DataMIL | LIBERO-10 avg 37.8 vs BR 36.4 vs all-data 27.7 (5 seeds x 50 rollouts); same architecture for selection and training | DataMIL arXiv 2505.09603 (ICLR 2026) | [read] |
| DemInf | +5 to 10% RoboMimic; policy-free (VAE + kNN MI); favours pauses; assumes all demos successful | DemInf arXiv 2502.08623 (RSS 2025) | [read] |
| RoboDrop | gradient-compatibility curation of VLA post-training data, real success 35.0 to 67.5% | arXiv 2609.10021 (9 Sep 2026) | [read abstract] |
| TRI co-training study | chosen 9:1 robot:co-training batch ratio; 6:4 target:cross-embodiment in phase 1; raising either "degrades in-distribution performance" | arXiv 2602.01067 (1 Feb 2026) | [read] |
| pi0.5 post-training filter | post-train on MM/ME data filtered to successful episodes *below a length threshold* | pi0.5 arXiv 2504.16054 | [read] |
| GR00T N1 | real : neural trajectories sampled 1:1 in post-training; +4.2/+8.8/+6.8 at 30/100/300 demos (RoboCasa) | GR00T N1 arXiv 2503.14734 | [read] |
| LLM proxy transfer | DataDecide 150M ranks 1B winner ~80% of pairs; DoReMi 280M to 8B, 2.6x faster; RegMix 1M-param proxies picked best of 64 1B mixes | 2504.11393; 2305.10429; 2407.01492 | [read helper]/[snippet] |
| Offline metric inversion | action error vs success across policies rho = +0.90 (wrong sign) | Cowling arXiv 2611.00283 (30 Oct 2026) | [read] |
| Validation metrics vs rollouts | val action MSE rho -0.22, val loss 0.52, RACE 0.83 (DexMimicGen) | RACE arXiv 2611.05838 (4 Nov 2026) | [abstract read; numbers helper] |
| Episodes for 50 vs 65% | ~167 per arm unpaired; ~85 to 115 paired | standard formula | [inference] |
| STEP limits | 0.40 vs 0.564: 131 trials; 0.59 vs 0.68 and 0.68 vs 0.76 undecidable with N_max = 100 | STEP arXiv 2503.10966 (RSS 2025) | [read by helper] |

---

## 2. How papers and practitioners choose a data mix

### 2.1 Domain-weight optimisation (Re-Mix, ProMix)
- **Re-Mix** (Hejna, Bhateja, Jiang, Pertsch, Sadigh; arXiv 2408.14037, Aug 2024) [read].
  - Train a reference policy on the uniform mix, then run group DRO that up-weights domains where a learner's loss exceeds the reference's most. Weights come from a discrete-action MLP with a ResNet-50; the final policy is a diffusion head with ResNet-50, 400k steps. So weights *were* moved from one action head to another, but not across scale.
  - Gains: +38% vs uniform and +32% vs RT-X human weights (relative, about 10 trials per task, 4 tasks). With only 25% of the data kept, Re-Mix loses about 2.5 points while human weights lose over 10. On full Bridge, Re-Mix and uniform are about equal.
  - Pitfalls that matter for any loss-based weighting: the reference must be early-stopped (a later, overfit checkpoint cost over 15%); per-domain Gaussian action normalisation is essential (bounds normalisation gave a pure-noise domain weight 0.842); weights estimated with continuous actions were "significantly worse"; Re-Mix up-weights domains with unusual action distributions, "not necessarily desirable".
  - [inference] A loss-based DRO will happily up-weight our noisiest, least predictable source (probably slow human teleop with pauses). Do not run Re-Mix-style weighting on teleop vs synthetic; it optimises loss, not success.
- **ProMix** (Sima, Xue, Guo, HKUST; arXiv 2611.29873, v1 23 Nov 2026) [read].
  - A 15M proxy against a frozen reference; weights reused without retuning on a 50M model and OpenVLA-7B with frozen vision and language. 50M results: ProMix 76.2 +/- 0.7, Re-Mix 74.8, expert 70.3, uniform 68.4, proportional 64.1 (5 seeds, 15 tasks x 20 trials). Reports +7.3 to +11.4% relative over uniform at all scales, only in a figure. Search cost 11 GPU-h vs 192 for a 7B Re-Mix search.
  - **Caveats I would weigh heavily:** four days old, unreviewed; no rank correlation between proxy and full scale is reported; the 7B target changes architecture and freezes the backbone; and the claimed evaluation is closed-loop *real-robot* rollouts on seven different embodiments (Kinova Jaco, Google Robot, Stretch, WidowX, Franka) with 5 seeds each, which is an unusual amount of hardware for a three-author group. Treat as [read] but unverified.

### 2.2 Data attribution and demo scoring
| Method | Needs rollouts? | Needs training the policy? | Best for | Tag |
|---|---|---|---|---|
| CUPID (2506.19121) | yes, 25 to 100 | yes (influence through the policy) | strategy conflicts, spurious correlations, mixed quality | [read] |
| Demo-SCORE (2503.03707) | yes | yes (classifier on rollouts) | filtering unreliable demos | [snippet via CUPID] |
| DataMIL (2505.09603) | no (surrogate: BC loss on target demos) | many runs; "several times" a full training run | selecting prior data for a target task | [read] |
| DemInf (2502.08623) | no | no (VAE + kNN MI) | cheap filter for inconsistent operators | [read] |
| SCIZOR (2505.22626) | no | progress predictor | transition-level cuts of suboptimal or duplicate frames; +15.4% avg | [snippet] |
| RoboDrop (2609.10021) | no | one-epoch warm-up gradients | VLA post-training data; 35.0 to 67.5% real | [read abstract] |
| PSD smoothness (2605.01544, v2 7 Sep 2026) | no | no | training-free ranking of jerky/corrective teleop; used on pi0.5 | [read abstract] |
| TUCO (2610.05407, 4 Oct 2026) | yes, target-domain | influence functions | choosing sim demos for sim-real co-training | [read abstract] |
| Ambient Diffusion Policy (2606.12365, Jun 2026) | no | changes training | use suboptimal data only at high/low diffusion noise; up to +33% over co-training baselines | [read abstract] |

Notes that matter for us:
- **DemInf favours pauses** (it averages predictability over time) and assumes every demo succeeds. Trim pauses first (04 Step 0), then score [read].
- **CUPID's pi0 experiment is the only published "small policy curates, VLA trains" result for demo filtering**, and the authors call the curated sets "not fully model-agnostic". Their high-quality-only variant could *hurt* on TuckBox because the best demos induced a brittle strategy [read]. Lesson: filtering to the cleanest demos can remove the diversity the VLA needed.
- **DataMIL's surrogate (BC loss on held-out target demos)** "shows only a marginal drop" vs rollout-based selection in one MetaWorld task [read]. That is the only evidence for a loss-based proxy, and it is the same architecture in both stages.
- **MetaGenSim found the proxy needs to be data-sensitive:** with Diffusion Policy as the inner-loop proxy the rater scores were flat; BC-RNN worked [read]. [inference] A weaker, faster model can be a *better* ranking instrument than a strong one, because strong models absorb data differences. That is good for ranking, but it also means the small model exaggerates gaps the VLA will partly absorb.

### 2.3 Sim:real and synthetic:teleop ratio sweeps, beyond 04
- 04 already covers Maddukuri (default 10% real, 99% sim best on one task, collapse at 99.5%) and Lei et al. (0.016 to 0.3). New details:
  - Maddukuri's 99% optimum comes from **one** task with 20 real and 1,000 sim demos; the visible text has no per-ratio trial counts and no check that sim-eval ranking matches real-eval ranking [read].
  - MetaGenSim's own sensitivity analysis: best around 0.9 sim, and "increasing the simulation budget helps only when enough real demonstrations are available" [read].
  - RLinf-Co: the optimal ratio "is task-dependent"; on pi0.5, more sim hurt a task where real-only was already strong [read]. Its search snippets list alpha = 0.5 for OpenVLA and 0.95 to 0.98 for pi0.5 [snippet; the fetched text did not show them, so unconfirmed]. If true, **the best sim share differed by architecture**.
  - TRI co-training study (2602.01067): 9:1 robot:auxiliary data, chosen because higher auxiliary share "degrades in-distribution performance" and lower share loses generalisation [read]. Not a sim study, but the same U-shape.
  - GR00T N1: 1:1 real:neural trajectories in post-training [read]. pi0.5: weights not published; 97.6% of phase-1 examples are not target-domain [read].
- [inference] For us both sources are in the *same simulator*, so the "sim" data is not off-domain, and the ratio question is really "how much do we up-weight the scarce human teleop". The sweet spot in every study sits between about 5% and 30% gold, with a broad flat top. A small-model sweep is unlikely to resolve 10% vs 20%; it can resolve 0% vs 20% vs 50%.

### 2.4 Task balancing and filtering
- Openpi Comet (BEHAVIOR 2nd): refined task balancing moved their validation Q from 0.224 to 0.345, larger than their RFT gains [read, in 04]. Re-Mix keeps the worst domain up (min-domain SR is ProMix's headline). [inference] With hidden tasks weighted 1.5x, balance by *task variant* (part x pocket), not by episode count of whatever generated fastest.
- pi0.5's own post-training mix keeps only successful episodes **below a length threshold** [read]. That is a speed filter used by Physical Intelligence themselves, and it matters for our time term.

### 2.5 Curriculum and schedules
- I found **no robot paper** that tests annealing to high-quality or faster demos at the end of training (searched; nothing). The closest evidence:
  - Two-stage "sim pretrain, then gold fine-tune" vs co-training: the chess pi0.5 paper found sim pretraining helps most when gold data is scarce; co-training also helps [read in 04; snippet here].
  - pi0.5 itself is a two-stage schedule: broad pre-training, then post-training on filtered (successful, short) data [read].
  - TacCoRL: 15% real-only, 25% sim-real co-training, 45% after RL [snippet].
- [inference] The LLM habit of annealing on the best data in the last 10 to 20% of steps is cheap to try with ACT tonight (switch the episode list at step N via resume). But it is the kind of effect (small, optimiser-dependent) least likely to transfer. Low priority.

---

## 3. Does a small-model ranking transfer to a big pretrained VLA?

### 3.1 Evidence it does
- MetaGenSim (BC-RNN proxy to pi0.5): top two methods identical across DP and pi0.5; curated vs real-only gap +32/80 (DP) and +33/80 (pi0.5) [read].
- CUPID (diffusion-policy curation to pi0): curated beats uncurated for pi0 on both tasks [read; exact numbers only in their Fig. 15].
- Re-Mix: weights from a discrete MLP head improved a diffusion head [read]. ProMix: 15M proxy to 50M and 7B [read, unverified].
- LLMs: DoReMi (280M to 8B), RegMix (1M-param proxies to 1B and claims up to 7B), DataDecide (~80% pairwise accuracy from 150M to 1B, and intermediate checkpoints predict as well as finished ones at equal compute) [snippet/read by helper].

### 3.2 Evidence it breaks, and why
- **Sign flips on small effects.** MetaGenSim UniformGen vs RealOnly: -3/80 on DP, +11/80 on pi0.5 [read]. RLinf-Co: sim co-training +23.5 points average on OpenVLA, +19.2 on pi0.5, but -3.1 on pi0.5's strong task [read]. DREAM: generated beats teleop for pi0.5, loses 20 points for SmolVLA on FruitPacking [read, 04].
- **Data efficiency differs by 2 to 5x.** SO-101: ACT kept improving to 100 demos while pi0.5 flattened at 25 [read, 04]; LIBERO: pi0.5 needs 2 to 5x fewer demos than pi0 [read, 04]. A mix that wins for ACT because it simply has *more* in-distribution episodes may tie for pi0.5.
- **Pretrained vision absorbs appearance shift.** Lin et al.: frozen pretrained encoder 0.00, scratch 0.03, LoRA 0.72, full fine-tune 0.90 [read, 04]; i.e. the vision backbone matters enormously, and ACT's ResNet-18 sees far less of the world than PaliGemma's SigLIP. [inference] A mix that wins on ACT because its synthetic part carries more lighting/material/camera variety may win by less on pi0.5.
- **Scale-dependent optimum (LLM).** AutoScale: optimal composition moves with compute; DoReMi: a 1B proxy was worse than a 280M proxy for the 8B target [snippet].
- **Cross-architecture offline-metric inversion** (Cowling) shows the models disagree even about which held-out actions are "right" [read].
- **Training recipe can swamp the mix.** The chess paper: a learning-rate cool-down added up to 31 points and nothing worked below about 4k updates; SO-101: pi0.5 LoRA 1/30 vs expert fine-tune 70% [read, 04]. [inference] A pi0.5 run that is under-trained or mis-normalised will hide any mix effect, so the overnight run must use a recipe already known to work.

### 3.3 My synthesis [inference]
| Kind of effect found with ACT/DP | Expected to transfer to pi0.5? | Why |
|---|---|---|
| Removing idle lead-ins, pauses, slow demos | Yes, strongly | label property; SmolVLA froze 47% on untrimmed data (04) |
| Gold share 0% vs about 20% (style anchor, task coverage) | Mostly | coverage gaps are label gaps |
| Recovery episodes in or out | Likely | label property; but VLA may need fewer |
| Task/variant balance | Yes | both models underfit rare variants |
| Gold share 10% vs 20% vs 30% | Unknown; small effect | inside the flat top of every published curve |
| Extra appearance randomisation or more scenes | Shrinks | pretrained vision |
| More total episodes of the same kind | Shrinks | VLA saturates earlier |
| End-of-training annealing schedules | Unknown | optimiser-dependent |

---

## 4. Statistical design for telling mixes apart

### 4.1 Episode counts
- Standard error of one success rate p over n episodes: sqrt(p(1-p)/n). At p = 0.5: +/-14 points (95% CI) at n = 50, +/-9.8 at 100, +/-6.9 at 200.
- Unpaired n per arm for alpha = 0.05 two-sided, power 0.8: n = 7.84 (p1 q1 + p2 q2) / delta^2. 50 vs 65%: about 167. 50 vs 70%: about 90. 50 vs 80%: about 36.
- **Paired design** (every mix runs on the same logged initial states): n_paired = n_unpaired x (1 - rho), with rho the per-state outcome correlation. rho = 0.3 gives about 116 for 50 vs 65; rho = 0.5 about 83. Analyse with an exact McNemar test on discordant pairs. Nobody publishes rho for robot policies; estimate it from the first batch. [arithmetic; helper found no published rho]
- STEP (Snyder et al., RSS 2025) [read by helper]: sequential test; up to 32% fewer trials. 0.40 vs 0.564 needed 131 trials; 0.59 vs 0.68 and 0.68 vs 0.76 could not be decided with a 100-trial cap (about 500 needed). AnyRank (arXiv 2610.14603, Oct 2026) ranks several policies sequentially with up to 50% fewer evaluations [snippet].
- Five mixes means 10 pairwise tests; Bonferroni/Holm raises n about 1.7x. Prefer comparing each mix to one baseline (4 tests) or a sequential elimination.
- **Pairing pitfall in vectorised simulators:** with async or vectorised autoreset, the same episode ID can map to a different initial state (12 mismatches in one config) (arXiv 2611.00896, 31 Oct 2026) [snippet]. Log the initial state (part poses, camera poses, seed) per episode and verify before pairing. Sobol-sampled initial states lower variance (Mulligan, 2610.05882) [snippet].

### 4.2 Seeds and checkpoints
- Training seed: four SmolVLA seeds on identical data started 2, 3, 6 and 10 of 10 rollouts (p = 0.04); the same checkpoint retested differed by 2/10 on average; DP was the least repeatable (arXiv 2611.00283 / 2610.37170) [read/helper].
- Variance of a mix's estimate with k seeds: p(1-p)/(n k) + sigma_seed^2 / k. Extra episodes do not reduce the seed term. Two seeds per mix is the minimum to see whether seed noise is larger than the mix effect.
- Checkpoints: robomimic, picking by lowest validation loss or last checkpoint is 10 to 100% worse than the best; Diffusion Policy's max-minus-mean over its last 10 checkpoints is 0.02 to 0.27 [read by helper]. Score each run as the **mean over the last 3 to 5 checkpoints** (or the EMA weights), never the max: the max is selection-biased and favours the noisiest mix.

### 4.3 Offline metrics vs closed-loop success
- Cowling 2611.00283 [read]: within a policy, held-out action error correlates with success (rho -0.23 to -0.88) but no better than episode count alone, and **not at all among seeds on the same data**; across policies the ranking inverts (+0.90). Diffusion/flow hold-out *loss* rises 2 to 5x during training while action error falls.
- SIMPLER (2405.05941) [read by helper]: validation MSE vs real success Pearson 0.308; their sim evaluation 0.924.
- RACE (2611.05838) [abstract read]: val action MSE rho -0.22, val loss 0.52, RACE 0.83 on DexMimicGen; on real DP, validation metrics gave "highly negative" correlations [helper].
- **Conclusion:** action MSE on held-out demos can flag a broken run (exploding error, normalisation bugs) but cannot rank mixes, especially mixes that change *which* demos are in the held-out set. Our sim is the evaluator; that is our edge over teams who will pick by loss.

### 4.4 Early checkpoints
- LLM evidence: DataDecide, intermediate checkpoints predict about as well as final ones of equal compute [read by helper].
- Robot evidence: none found for data mixes. [inference] For ACT a 1 to 2 h run is already a "full" run on our data size; the cheaper trick is to evaluate at 50% and 100% of the run and check the ranking is stable. If it flips between those two points, the small-model ranking is not trustworthy for the VLA either.

---

## 5. Community reports

Gathered by a helper agent (it read the pages it marks [read]); I checked the LeRobot normalisation claim against local 0.6.2 code myself. There is little community evidence on ratios. Most of what exists is about tooling breaking and a handful of single-team results. Reddit, X, public Discord summaries and MolmoAct2 mixing threads gave nothing.

### 5.1 Tooling (changes the plan most)
- **LeRobot cannot sample several datasets with weights.** A maintainer wrote on 21 Oct 2026 that multi-repo training "remains unsupported, but is being worked on"; merge compatible datasets first (https://github.com/huggingface/lerobot/issues/2736) [read by helper]. Weighted sampling is planned for 0.7.0 (DATA-12, https://github.com/huggingface/lerobot/issues/3832) [read by helper]. Local 0.6.2 confirms: `MultiLeRobotDataset` raises NotImplementedError [read].
- **Merged normalisation stats are wrong for quantile-normalised policies (pi0.5, MolmoAct2).** A Particula blog (1 Sep 2026, updated to 22 Nov) reports issue #4156: in v0.6.1 merged q01/q99 were averaged, leaving 38.7 to 42.1% of frames outside q01/q99 instead of about 2%; v0.7.0 switched to a min/max envelope (https://particula.tech/blog/lerobot-dataset-merge-what-breaks) [community report].
  - **Checked locally [read]:** in our LeRobot 0.6.2, `aggregate_stats` (`src/lerobot/datasets/compute_stats.py:636-649`) already uses the envelope: merged q01 = min of the inputs' q01, merged q99 = max of their q99. The same function aggregates per-episode stats when a dataset is written (`dataset_metadata.py:682`) and in `recompute_stats` (`dataset_tools.py:1707`). So with hundreds of episodes, "q01/q99" are close to the dataset's absolute min/max, and **one outlier episode (e.g. a recovery start with an extreme joint pose) widens the action scale for every frame**.
  - pi0.5 in LeRobot normalises STATE and ACTION with QUANTILES (`policies/pi05/configuration_pi05.py:95-96`); ACT uses MEAN_STD (`policies/act/configuration_act.py:90-92`), whose merge is computed correctly (count-weighted mean and variance). **So the same mix is normalised differently for ACT and pi0.5** [read]. That is a concrete, mechanical reason an ACT mix result might not transfer: adding outlier-range synthetic or recovery episodes barely moves ACT's mean/std but can stretch pi0.5's quantile bounds.
  - Other merge pitfalls the blog lists: identical fps, robot_type and features required; mixed 2/3-camera merges broke video reads (#3883); fps stripped from scalar features (#2679); stale task_index stats (#3788); task strings differing by a space or capital become separate tasks [community report].
- **openpi** has no multi-dataset training for LeRobot-format data; issue #809 "How to use multiple datasets for PI05" is unanswered; a weighted MixtureDataset PR (#475) was closed unmerged. The only official sim/real weight found: PolaRiS configs use **DROID real 0.9 / sim co-training 0.1** for pi0, pi0-FAST and pi0.5 (`src/openpi/training/misc/polaris_config.py`, PR #821, Dec 2025) [read by helper]. That is **10% sim**, the opposite end from Maddukuri's 90% sim, but there sim is a small add-on to a huge real set.
- **GR00T N1.7** does support weighted multi-dataset fine-tuning, but by default weights each dataset by its size, so a large synthetic set dominates unless `ds_weights_alpha` or `mix_ratio` is set; a NaN-std bug for constant dimensions shared across datasets was fixed on 6 Nov 2026 (https://github.com/NVIDIA/Isaac-GR00T/issues/795) [read by helper].

### 5.2 Ratios people used, with results (all single-team, small n)
- **ACT, SO-101, HF model card** (about 2026): pretrain on 50 scripted domain-randomised sim episodes for 60k steps, then fine-tune on 50 sim + 10 real repeated 3x (about **33% real**) for 20k steps: **17/20 real** vs **5/20** for the same 10 real episodes alone. Named gaps: PD gains, unmodelled 311 ms latency, gripper unit mismatch (https://huggingface.co/omiya239532/so101_act_cotrain) [community report].
- **SO-101 Isaac Lab project issue** (20 to 26 Oct 2026): 50 scripted + 5 teleop (10:1), SmolVLA **43/60 (72%)**, 95% CI 60 to 86%. **28% of demo frames were idle and the policy "learned to hover forever"** until trimmed; needed a scripted expert with no waits plus recovery demos; run-to-run variance of 5 to 35% for the same model reported (https://github.com/Jbruslind/soarm101-isaac/issues/40) [community report].
- **NVIDIA SO-101 sim-to-real course (GR00T N1.6):** 5 real + 70 to 100 sim episodes, no numbers; an attendee write-up says the co-trained policy copied the teleoperator's habit of always using the two nearest holes (https://vionwinnie.github.io/nvidia-gtc-sim2real) [community report]. **Lesson for us:** teleop habits (which pocket, which approach) transfer into the policy even at low gold share; check our teleop set for such biases before up-weighting it.
- **Pidden blog (10 Apr 2026):** at 50 demos ACT about 40%, SmolVLA about 30%, pi0.5 about 30%, all failing the same grasp; more consistent demos mattered more than more demos (https://justintiensmith.github.io/vla-research/2026/04/10/are-vlas-overhyped-first-results-on-a-real-robot.html) [community report]. Shared failure modes across ACT and VLAs are exactly the label-level effects that transfer.

### 5.3 Failure modes worth checking in any mix
- openpi #766: pi0/pi0.5 close the gripper early and continue "as if grasped" because long chunks pre-plan the grasp (https://github.com/Physical-Intelligence/openpi/issues/766) [read by helper]. Gripper-timing differences between teleop and scripted data will show up here.
- openpi #906 (29 Oct 2026): hidden camera latency of several hundred ms biased pi0.5's first approach [community report].
- Particula episode-filtering guide (28 Aug 2026): drop timeouts, episodes under 0.5x median length, long idle runs, gripper toggles without arm motion; `delete_episodes` renumbers episodes, so record original indices first [community report].

---

## 6. Claims tested

| # | Claim | Verdict | Why |
|---|---|---|---|
| 1 | Small fast policies can choose the data mix for a big VLA | **Partly confirmed** | Large effects transfer (MetaGenSim 58 vs 26 on DP, 52 vs 19 on pi0.5; CUPID curated data helps pi0). Small effects can flip (MetaGenSim UniformGen vs RealOnly; RLinf-Co pi0.5 strong-task drop; DREAM SmolVLA vs pi0.5). LLM analogue: ~80% pairwise accuracy (DataDecide). |
| 2 | Re-Mix DRO weights help Open-X training | **Confirmed with caveat** | +38%/+32% relative, ~10 trials/task; no gain on full Bridge; loss-based, so it up-weights odd action distributions. Not suitable for teleop vs synthetic in one sim. |
| 3 | Data attribution (DataMIL, CUPID) is practical this weekend | **Contradicted for tonight** | DataMIL costs "several times" a full training run; CUPID needs 25 to 100 rollouts plus influence computation about the cost of training. DemInf/PSD/trim/length filters are the cheap options. |
| 4 | Offline action MSE can stand in for closed-loop success | **Contradicted** | Cowling (cross-policy inversion, no signal across seeds); RACE (MSE rho -0.22); SIMPLER (r 0.31). |
| 5 | 50 eval episodes per mix is enough | **Contradicted unless gaps are large** | At p = 0.5, +/-14 points; resolves about 25-point gaps unpaired, about 18 to 20 paired. 50 vs 65 needs 85 to 167. |
| 6 | VLAs need fewer demos so mix matters less | **Partly confirmed** | pi0.5 2 to 5x more sample-efficient (04); sim co-training hurt pi0.5's strong task (RLinf-Co); but curated vs uncurated still a 33/80 gap for pi0.5 (MetaGenSim). Bad data still hurts VLAs (PSD paper, CUPID pi0). |
| 7 | Pretrained vision makes augmentation/appearance diversity matter less | **Unclear, plausible** | Indirect only (Lin et al. encoder ablation; MimicLabs: camera pose and spatial layout matter most, appearance less). No paper measured augmentation benefit for ACT vs pi0.5 on the same data. |
| 8 | Faster demos late in training (schedule) help | **Unclear, untested** | No robot paper found. pi0.5 itself filters by length in post-training. |
| 9 | Mixing sim and teleop in LeRobot is a config switch | **Contradicted** | No weighted multi-dataset sampling in 0.6.2 (maintainer, Oct 2026; local code). Merge required, with identical features, and merged quantile stats need recomputing for pi0.5/MolmoAct2. |
| 10 | Community has settled sim:teleop ratios for VLAs | **Contradicted** | No measured ratio sweep for pi0.5 or SmolVLA found in community sources. Reported working points: 10:1 scripted:teleop (SmolVLA 72%), about 33% real for ACT (17/20 vs 5/20), openpi PolaRiS 10% sim on top of DROID. |

---

## 7. What this means for our plan: tonight/tomorrow's prelim data-mix experiment

Assumptions: we have (G) the cleaned provided teleop set, (S) synthetic scripted/Mimic episodes from the competition sim, optionally (R) recovery episodes from perturbed starts; a local or Modal sim evaluator that can run many randomised episodes in parallel. If any of G, S, R is not ready, drop the mixes that need it.

### 7.1 Mixes to compare (5 arms; do not add more)
| Arm | Mix (share of sampled frames) | What it answers |
|---|---|---|
| M0 | G only (trimmed) | baseline; is S needed at all? |
| M1 | S only | can we drop teleop (and its slowness)? |
| M2 | 20% G / 80% S | the 04 default |
| M3 | 50% G / 50% S | is gold under-weighted? |
| M4 | 20% G / 65% S / 15% R | does recovery data pay? (skip if R not ready) |

Why not 10% vs 20% vs 30%: every published curve is flat there and we cannot resolve it with the episodes we have (section 4). If M2 and M3 tie, pick the lower gold share for speed (gold is slower) [inference].

Implementation in LeRobot 0.6.2 [read local code]:
- `MultiLeRobotDataset` raises NotImplementedError (`src/lerobot/datasets/factory.py:202`). Merge G, S and R into one dataset once (identical fps, cameras, resolution, joint order, gripper units, absolute-joint actions, task strings), then define each arm with `--dataset.episodes=[...]`.
- `EpisodeAwareSampler` turns the episode list into a boolean mask (`src/lerobot/datasets/sampler.py:80`), so **listing an episode twice does not up-weight it**. To give G more than its natural share, subsample S, or physically merge G in twice.
- Normalisation stats come from the merged dataset's metadata, not from the subset each arm uses [inference from the code path]. Keep them identical across arms so the comparison is clean.
- **For the VLA run, recompute action/state quantiles yourself** over all frames of the chosen mix (a few lines of numpy over the parquet columns) and write them into the stats, because LeRobot's aggregation turns q01/q99 into an envelope close to min/max (section 5.1). Also print the fraction of frames outside [q01, q99]; it should be about 2%. Check for outlier joint values in recovery episodes before merging.

### 7.2 Model and steps
- **ACT** (LeRobot default, ResNet-18, chunk 50 at 20 Hz to mimic pi0.5's chunking), same hyperparameters for every arm, **fixed number of gradient steps** (not epochs) so arms with more data are not trained longer. About 40k to 60k steps at batch 8 to 16 fits 1 to 2 h on an A10G/L4-class GPU [inference; check against our own modal_train.py timings].
- Same image resolution, cameras (wrist + left + right) and goal-image input as the VLA will see; if ACT cannot take the goal image, condition on task ID and note it.
- **2 training seeds per arm** = 10 runs. If budget allows only 5, use 1 seed per arm but add a second seed for the top two arms before deciding.
- Optional second instrument: a small diffusion policy on M0/M2 only, as a cross-architecture check. If ACT and DP disagree on M0 vs M2, distrust the small-model ranking.

### 7.3 Evaluation
- A fixed bank of **150 logged initial states** (Sobol or seeded draws over part pose, fixture pose, camera poses, materials, lighting, room), split: 100 on public tasks, **50 on held-out part-pocket variants not in training** (proxy for hidden tasks, which count 1.5x). Verify initial-state fingerprints per episode before pairing.
- Evaluate checkpoints at 50%, 75% and 100% of training; score each run as the mean over the last two or three.
- Record separately: success, never-started (arm does not leave rest within 3 s), grasp failure, insert failure, timeout, and time-to-success for successes. The score depends on time, so a mix that is equally successful but 20% faster wins.

Episode budget: 10 runs x 150 states x 2 checkpoints = 3,000 episodes. At about 30 s simulated each with 16 parallel envs at real-time that is about 1.6 h of evaluator wall time [inference; re-measure]. If that is too much, run stage 1 below with 50 states and only continue the survivors.

### 7.4 Decision rule (sequential, written down before looking)
1. **Stage 1 (50 paired states, last checkpoint, both seeds):** drop any arm more than 20 points below the leader, or with never-started over 20%.
2. **Stage 2 (remaining 100 states for survivors):** compare each survivor to the leader with an exact McNemar test on discordant pairs, pooled over seeds. Holm correction.
3. **Pick:** the arm with the best `success + 0.1 x time bonus` among those not significantly worse than the leader; break ties toward (a) better held-out-variant success, then (b) lower gold share.
4. If no arm is significantly different from M2: **use M2** (the literature default) and spend the GPU on the VLA, not more ablations.
5. If the seed-to-seed spread within an arm is larger than the gap between arms, declare "no information" and use M2.

### 7.5 What result would tell us the mix finding will NOT transfer to the VLA
Treat the ACT ranking as untrustworthy for pi0.5 if any of these hold:
1. **Gap is small:** the winner beats M2 by under about 10 points, or only on public tasks and not on held-out variants. Small gaps flipped across models in MetaGenSim and RLinf-Co.
2. **The win is all appearance:** the winning arm's advantage is concentrated in episodes with large lighting/material/camera shift and vanishes on episodes near the default appearance. Pretrained VLA vision is likely to absorb that.
3. **The win is all volume:** the winning arm simply has more in-distribution episodes for the evaluated task (e.g. S only beating G only on a task with 10 teleop demos). pi0.5 needs 2 to 5x fewer demos and may already saturate on G.
4. **Ranking unstable within ACT:** flips between the 50% and 100% checkpoints, or between seeds, or between ACT and the small diffusion policy.
5. **Mechanism is optimiser-dependent:** e.g. annealing schedules or exact ratios inside 10 to 30% gold.
6. **The arms differ in action range:** if one arm (e.g. with recovery episodes) has joint or gripper values well outside the others' range, ACT (mean/std normalisation) and pi0.5 (quantile normalisation, which in LeRobot 0.6.2 becomes close to min/max) see that arm differently. Compare per-arm action min/max and 1/99% quantiles before trusting a ranking that hinges on that arm.

Conversely, trust the transfer if the win is large (15+ points), appears on held-out variants, and its mechanism is in the labels (fewer never-starts, faster completion, fewer failed grasps after recovery data, better rare-variant success).

### 7.6 Cheap VLA confirmation (if one H100 slot is free before the overnight run)
- Short pi0.5 runs on the top two arms only, same recipe as overnight, long enough to work (chess paper: nothing below about 4k updates, so at least 5k steps with LR cool-down), 100 paired states each. If the order matches ACT, go. If pi0.5 ties, choose the arm with the lower gold share and faster demos (speed term). If pi0.5 reverses ACT, trust pi0.5.

### 7.7 Things not worth doing this weekend
- Re-Mix, DataMIL or CUPID pipelines (each costs at least one extra full training plus rollouts; Re-Mix optimises loss, not success).
- Selecting mixes or checkpoints by validation loss or held-out action MSE.
- More than 5 arms, or ratio steps finer than 0% / 20% / 50%.

---

## 8. Surprises and high-upside ideas

1. **The proxy should be weak and fast, not strong.** MetaGenSim got a flat signal using Diffusion Policy as the proxy and a useful one with BC-RNN [read]. ACT trained 1 h is a good ranking instrument for big effects precisely because it is data-hungry. Read its rankings as "direction and mechanism", not effect size.
2. **pi0.5's own post-training filters by episode length** [read]. A length filter on G and S (drop the slowest 20 to 30% per task) is free, transfers as a label property, and directly helps our time score.
3. **Rank by held-out variants, not public tasks.** Hidden tasks count 1.5x and mix rankings can differ between seen and unseen tasks (TRI co-training: auxiliary data helped unseen tasks but not in-distribution) [read]. Reserve a third of the eval bank for part-pocket variants not in training.
4. **Ambient Diffusion Policy** (Jun 2026) uses low-quality data only at high diffusion noise levels and claims up to +33% over plain co-training [read abstract]. For a flow-matching VLA the analogue would be using teleop only at large flow timesteps. Not for this weekend, but a lever if slow teleop is hurting speed.
5. **RACE-style calibrated scoring** could pre-screen checkpoints without rollouts (rho 0.83 vs 0.52 for val loss) [helper]. Not needed if our sim evaluator is fast, but a fallback if the evaluator breaks.

---

## Sources (accessed 27 Nov 2026)
- Re-Mix: https://arxiv.org/abs/2408.14037 (Aug 2024) [read]
- ProMix: https://arxiv.org/abs/2611.29873 (23 Nov 2026) [read]
- DataMIL: https://arxiv.org/abs/2505.09603 (ICLR 2026) [read]
- CUPID: https://arxiv.org/abs/2506.19121 (CoRL 2025) [read]
- DemInf: https://arxiv.org/abs/2502.08623 (RSS 2025) [read]
- SCIZOR: https://arxiv.org/abs/2505.22626 [snippet]
- RoboDrop: https://arxiv.org/abs/2609.10021 (9 Sep 2026) [read abstract]
- PSD demo quality metric: https://arxiv.org/abs/2605.01544 (v2 7 Sep 2026) [read abstract]
- TUCO: https://arxiv.org/abs/2610.05407 (4 Oct 2026) [read abstract]
- Ambient Diffusion Policy: https://arxiv.org/abs/2606.12365 (10 Jun 2026) [read abstract]
- MetaGenSim / Active Generative Simulation: https://arxiv.org/abs/2610.19479 (14 Oct 2026) [read]
- RLinf-Co / Beyond Imitation: https://arxiv.org/abs/2602.12628 (Feb 2026, later versions) [read]
- TRI co-training modalities study: https://arxiv.org/abs/2602.01067 (1 Feb 2026) [read]
- TRI LBM careful examination: https://arxiv.org/abs/2507.05331 (Jul 2025) [snippet]
- Sim-and-real co-training (Maddukuri): https://arxiv.org/abs/2503.24361 [read]
- GR00T N1: https://arxiv.org/abs/2503.14734 [read]
- pi0.5: https://arxiv.org/abs/2504.16054 [read]
- What Matters in Learning from Large-Scale Datasets (MimicLabs): https://arxiv.org/abs/2506.13536 (ICLR 2025) [snippet]
- DoReMi: https://arxiv.org/abs/2305.10429 [snippet]
- RegMix: https://arxiv.org/abs/2407.01492 [snippet]
- AutoScale: https://arxiv.org/abs/2407.20177 (COLM 2025) [snippet]
- DataDecide: https://arxiv.org/abs/2504.11393 (ICML 2025) [read by helper]
- STEP: https://arxiv.org/abs/2503.10966 (RSS 2025) [read by helper]
- Robot Learning as an Empirical Science: https://arxiv.org/abs/2409.09491 [read by helper]
- AnyRank: https://arxiv.org/abs/2610.14603 (Oct 2026) [snippet]
- Paired-state verification: https://arxiv.org/abs/2611.00896 (31 Oct 2026) [snippet]
- Mulligan: https://arxiv.org/abs/2610.05882 [snippet]
- Cowling, validation loss vs real success: https://arxiv.org/abs/2611.00283 (30 Oct 2026) [read]
- RACE: https://arxiv.org/abs/2611.05838 (4 Nov 2026) [read abstract]
- SIMPLER: https://arxiv.org/abs/2405.05941 [read by helper]
- robomimic: https://arxiv.org/abs/2108.03298 [read by helper]; Diffusion Policy: https://arxiv.org/abs/2303.04137 [read by helper]
- Community (via helper): LeRobot issues https://github.com/huggingface/lerobot/issues/2736 and /3832; Particula merge blog https://particula.tech/blog/lerobot-dataset-merge-what-breaks and filtering blog https://particula.tech/blog/remove-bad-episodes-lerobot-dataset; openpi issues https://github.com/Physical-Intelligence/openpi/issues/809, /766, /906; Isaac-GR00T https://github.com/NVIDIA/Isaac-GR00T/issues/795; SO-101 ACT co-train card https://huggingface.co/omiya239532/so101_act_cotrain; soarm101-isaac https://github.com/Jbruslind/soarm101-isaac/issues/40; GTC write-up https://vionwinnie.github.io/nvidia-gtc-sim2real; Pidden blog https://justintiensmith.github.io/vla-research/2026/04/10/are-vlas-overhyped-first-results-on-a-real-robot.html; science of co-training https://science-of-co-training.github.io/
- LeRobot 0.6.2 local (also policies/pi05/configuration_pi05.py, policies/act/configuration_act.py, datasets/compute_stats.py, datasets/dataset_tools.py): ~/VatoLabs/lerobot/src/lerobot/datasets/factory.py, datasets/sampler.py, scripts/lerobot_train.py, utils/sample_weighting.py [read]
