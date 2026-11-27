# 07: What winners of robot-learning challenges did differently

Research agent report, 27 Nov 2026. Question: what did winners of comparable robot-learning challenges and hackathons do that the median team did not, what gave them a wide margin, and which tactics carry over to a 24 h sim VLA challenge (Reality Check: UR12e + 2F-140, bolts/nuts/washers into a fixture, finish-dominated score, hidden tasks x1.5, one submission/hour).

Evidence tags: [read] = I read the primary page, paper, code or data; [snippet] = search snippet or secondary summary only; [community report] = forum/blog claim; [inference] = my own reasoning. Unless I say otherwise, the benchmark numbers come from the authors or organisers and are not independently measured.

---

## 0. Executive summary

1. **The median team in these challenges scores close to zero. The winners mostly did not win on a clever model. They won because they had a working, fast, closed-loop evaluation pipeline early and used it for many short iterations.**
   - BEHAVIOR 2025: the median of 18 teams scored about 0.01 q against the winner's 0.26. 8 of 18 teams scored 0.01 or less. [read, official archived leaderboard JSON, HF space `behavior-1k/2026-challenge-leaderboard/data/2025_results.jsonl`]
   - BEHAVIOR 2026: the median of 57 entries was 0.176 against the winner's 0.683. 17 of 57 scored below 0.05. [read, same space `results.jsonl` + `published_self_reported_results.jsonl`, deadline 16 Oct 2026]
2. **Every learned-policy winner started from the strongest available pretrained VLA (the π0.5 family, about 3B parameters) rather than a small model or training from scratch.** By 2026 the top tier had moved on to world-action models of 16B and larger, and to agent/RSI hybrids.
3. **Inference-time engineering is cheap and gave the largest per-hour gains.** Examples: receding-horizon chunk execution instead of temporal ensembling; gripper "failed grasp → reopen" rules; best-of-2–3 action candidates; stage or progress tracking; slowing down near grasps.
4. **Success-filtered self-rollouts (RFT / rejection sampling) and recovery data are the standard way to scale data in sim.** In the reports, though, the gains are modest and poorly isolated. Data volume with perturbation (100 → 3000 episodes) is where the large documented jumps are.
5. **For precise insertion tasks, hybrid pipelines won in sim.** These combine a learned or perception front end with a scripted, force-aware or rule-based insertion. They were brittle on real hardware when the control interface differed. Our real-arm stage only runs the top 3, once, so sim score decides almost everything.
6. **Teams lost time on:**
   - simulator and container bring-up
   - evaluation timing limits (model load time, per-step latency)
   - joint-order and frame mismatches
   - offline gains that did not hold up in closed loop
   - submission portals closing early
   - undertraining

---

## 1. Per-competition evidence

### 1.1 BEHAVIOR Challenge 2025 (NeurIPS 2025; 50 long-horizon household tasks; OmniGibson on Isaac Sim)

**Leaderboard** [read: official archived JSON in HF space `behavior-1k/2026-challenge-leaderboard`, file `data/2025_results.jsonl`; also Table 1 of arXiv 2512.06951 and 2512.10071]

| Rank | Team | Test q | Test success |
|---|---|---|---|
| 1 | Robot Learning Collective (RLC, independent, 3 people) | 0.2599 | 0.124 |
| 2 | Comet (NVIDIA Research, 16 authors) | 0.2514 | 0.114 |
| 3 | SimpleAI Robot | 0.1591 | 0.108 |
| 4 | The North Star (Huawei) | 0.1204 | 0.076 |
| 5–18 | 14 other teams | validation q from 0.111 down to 0.0 | |

Margins:
- 1st over 2nd: 0.0085 q (3%), which is essentially a tie.
- Top 2 over 3rd: 1.6x.
- Top 2 over the median team: about 26x.

The margin that matters is "a working π0.5 pipeline plus a closed-loop evaluation loop" against "everything else".

**Winner, RLC (arXiv 2512.06951, Dec 2025)** [read, HTML v2 + team blog robot-learning-collective.github.io/winning-behavior-1k-challenge]

Model and data:
- π0.5 base trained on all 10k demos (1200+ h), 15 days on 8×H200, then task-group fine-tunes of about 1 week each. 4 checkpoints in the final submission.
- Cost about $13k, of which about $10k was sponsored compute.

Training changes:
- correlated noise for flow matching (named as the primary contribution)
- multi-sample flow matching
- learnable mixed-layer attention

Inference changes:
- **"System 2" stage tracking.** A linear head on the VLM predicts the stage. A 3-prediction vote advances, skips or rolls back the stage.
- **Action compression.** 26 predicted steps are executed as 20, a 1.3x speed-up using cubic splines. It is **disabled when the gripper state is changing**.
- **One general gripper rule.** If the gripper closes in a stage where training never had it closed, treat it as a failed grasp and fully open.
- One task-specific rollback rule.

What they said mattered:
- "Pretrained VLA models are essential." Models trained from scratch at small scale showed nothing.
- Recovery behaviour emerged only from multi-task training; single-task models never recovered.
- "Gripper correction rules were surprisingly effective."
- "None of our models fully converged … the challenge timeline, not model capacity, was the limiting factor."
- Partial successes were about half the total score.
- Evaluation instances were harder than the training distribution.

Negative and neutral results:
- 224 vs 720 px images: no change.
- Advantage weighting: no gain on one task.
- Extreme inference changes hurt: 2x speed-up, or executing only 10 of 30 steps.

**2nd, Comet / NVIDIA (arXiv 2512.10071 v3)** [read, HTML]

- π0.5 base. Multi-task pre-training at 50k steps, lr 2.5e-5, batch 64 per GPU on H200s. Single-task SFT at 15–20k steps.
- **RFT:** 3 rounds. Perturb the initial robot pose, roll out, keep the successes. About 8,500 rollouts per round; 1,469 trajectories kept after de-duplication and balancing. lr 2.5e-6 on 8 GPUs.
- Validation q: 0.192 after pre-training → 0.224 after post-training (during the challenge) → 0.345 after the challenge with "refined task balancing" and only 2 checkpoints. The paper cites an oracle "theoretical best" of 0.611.

Single-task ablations, all on `turning_on_radio`:

| Factor | Setting → score |
|---|---|
| Execution mode | temporal ensemble **0.00**, receding temporal 0.00, receding horizon **0.25** |
| Action horizon (receding) | 8 → 0.00, 16 → 0.10, **32 → 0.30**, 50 → 0.25 |
| Image resolution | 224/224 → 0.30, head 720 / wrist 480 → **0.60** |
| Action representation | delta joint 0.00, absolute joint 0.30 |
| Action sampling rate | 15 Hz 0.00, 30 Hz 0.30 |
| Proprio state | removed → 0.00 |
| Input modality | RGB+depth 0.20, RGB+point cloud 0.30, RGB 0.30 |

- Their 0.183 public validation score was low because, in their words, they "could not finish evaluation across all tasks" before the deadline. This was a time-management loss.

**Low-scoring team post-mortem: Merlyn Labs (11th, about 1.8%)** [community report, merlyn-labs.com/behavior-report]

What went wrong:
- Validation loss fell steadily while the policy barely moved in sim.
- The model over-indexed on proprioception, so it could not start from rest. Fixed with 60% proprio dropout, decayed to 10%.
- Actions were about 5x slower than the human teleoperator. Fixed by weighting action magnitude.
- Rare skills were under 2% of frames. Fixed by oversampling.

What worked: switching temporal ensembling → receding horizon on 50-step chunks raised door success from 30% to 100%.

All their gains came "within 48 h" at the very end, once the evaluation loop worked.

### 1.2 BEHAVIOR Challenge 2026 (CoRL 2026; 100 tasks; deadline 16 Oct, winners 4 Nov 2026)

**Official verified leaderboard** [read: `data/results.jsonl` in HF space `behavior-1k/2026-challenge-leaderboard`]

| Rank | Team | Method label | q | Success |
|---|---|---|---|---|
| 1 | The North Star (Huawei) | "Hiearchical Physical RSI" | **0.683** | 48.2% |
| 2 | IF1001 | VLA WAM (Cosmos 3) | 0.615 | 41.2% |
| 3 | Cyber | WAM | 0.596 | 39.6% |
| 4 | Anyverse | A²MEAS | 0.498 | 32.1% |
| 5 | Autolab | A²WLA | 0.495 | 31.0% |
| 6 | XYRobot | VLA+RSI | 0.484 | 28.9% |

- Margin of 1st over 2nd: +0.068 q (+11%).
- The 51 self-reported entries are heavily π0.5 fine-tunes. Several labelled "comet-pi0-5-low-lr-ft" scored 0.13, 0.0001 and 0.18. Their median is far below the top 6.
- I found **no write-up for The North Star's winning method**. All I have is the label "hierarchical physical RSI" (recursive self-improvement). In 2025 the same team was 4th with 0.12, so they improved year on year. [read: label; inference: likely a planner/agent over learned skills, refined by its own sim practice]

**2nd, IF1001 (arXiv 2611.13818)** [read, HTML]

Model and compute:
- Cosmos 3-Nano, a 16B world-action model. About 7,100 GPU-h for the base model plus about 6,400 GPU-h for 17 task-group LoRAs.
- They also trained on Comet's 2025 successful rollouts.

Ablations:

| Configuration | q | Success |
|---|---|---|
| Base policy | 0.434 | 21.3% |
| + task-group LoRA | 0.494 | 26.9% |
| + skill-specific routing | 0.581 | 38.1% |
| Uniform episode clock (vs stage estimation 0.494) | 0.480 | 25.2% |
| Skill-to-stage lookup on a 24-task subset (vs 0.681 for stage estimation) | 0.707 | 56.3% |

| Execution strategy | Model calls (k) | q |
|---|---|---|
| Short window | 676.7 | 0.575 |
| Long window | 340.0 | 0.549 |
| TOPP-RA | 540.3 | 0.557 |

So **re-querying more often won**.

- Unablated extras: N=5 action-candidate aggregation (mean/vote/medoid), rolling inpainting, task-specific gripper control.
- Gap to potential: instance-level cherry-picking gives q 0.891 against 0.615 official. The policy's variance is huge.

**9th, RLC again (arXiv 2611.14432)** [read, HTML]

- Single π0.5-derived checkpoint for 100 tasks, about 200k steps.
- Shared tasks went from 0.260 → 0.371. They attribute this mainly to longer training: "the 2025 model was undertrained".
- **14 tasks were routed to a coding agent** that practised on training instances, wrote recipes, then ran frozen. Its q was 0.639 against 0.108 for their learned policy on those tasks. It "worked only one to two days before the final deadline", and only 106/140 agent episodes made it into results because of time.
- Recovery data: radio success about 50% → 60–75%. Human corrections: q 0.267 → 0.367, p = 0.131, not significant.

Infrastructure findings:
- Simulators take 6–9 min to boot. Restoring a saved scene takes about 10 s instead.
- Thread caps gave a 1.73x faster evaluation.
- A full 100×10 evaluation took about 20 h and about $300.
- Regression: one task went 0.757 → 0 because a tray in evaluation sat about 41 cm off the training height.

**2026 rules worth noting** [read: behavior.stanford.edu/challenge/updates.html, 9 Oct 2026]

- The leaderboard was hidden in the final week to stop "leaderboard farming".
- No cherry-picking of the best rollouts.
- Tiled rendering was "not recommended" because its visual artefacts are out of distribution.
- Organisers asked for an inference-speed form so they could set timeouts.

### 1.3 RoboTwin Dual-Arm Collaboration Challenge (CVPR 2025 MEIS)

[read: arXiv 2506.23351 v2 (organiser report), arXiv 2506.19269 (AnchorDP3)]

Format:
- 64 teams. Round 1 in sim (single RTX 4090 inference). Round 2 in sim with domain randomisation (textures, clutter, ±3 cm table height, lighting) and **one unified model; only full completion scores**.
- Real final on AgileX hardware. The best real score was only 26.4/100.

**Sim champion, AnchorDP3 (JD-TFS), 98.7% average success** [authors' and organisers' own number]

- **Uses simulator privileged rendering to auto-label task-critical object points.** Objects are hidden and the scene re-rendered; depth-difference pixels become labels. A small segmentation net is trained on these labels.
- Point-cloud input (4 views, 4096 points, 11-D features).
- Predicts **sparse keyposes (10–30 per task)** instead of dense actions.
- Per-task tiny encoders, routed by a BERT instruction classifier, feeding a shared diffusion head.
- Data generation uses a **CPU-only rollout pass that filters failures and tags keyposes, then renders only 2 frames between anchors**. This gave 14.5x more diverse trajectories for the same compute.
- 10% of training frames come from deliberately wrong poses, as DAgger-style recovery.
- The paper has no ablations.

Organiser cross-team findings:
- Both top solutions used explicit 3D.
- More data always helped. MOMODA went from 48.2% → 95.1% by switching to π0 and scaling 100 → 3000 episodes, and cut the action rate 25 → 12 Hz.
- Simple high-level instructions beat detailed ones (VMV).
- "Many conventional strategies struggled" under randomisation.

I found **no 2026 CVPR RoboTwin challenge winner report**. GigaBrain Challenge 2026 (CVPR 2026) has a RoboTwin sim track, but its leaderboard did not load and I found no winners. [read/unclear]

### 1.4 AgiBot World Challenge (IROS 2025; ICRA 2026)

- **IROS 2025, manipulation track.** 431 teams. Winner AIR-DREAM (Tsinghua and Shanghai AI Lab), then Notonlysim and Firebot. I found no technical report. [snippet: roboticsandautomationnews 11 Nov 2025; AgiBot press release]
- **ICRA 2026, Reasoning-to-Action track.** 526 teams; over 100 beat the baseline. Online sim stage on Genie Sim 3.0, then a real G2 humanoid final.
  - Scores: PrismBot (vivo) 43.47, RP-VLA 35.66, GreenVLA 33.19, so +22% for 1st over 2nd. [read: therobotreport.com, 7 Jun 2026]
  - The only disclosed method details are **keyframe loss weighting** ("learn critical action points") and **contrastive text–action learning**. [read: vivo press release via roboticstomorrow, 11 Jun 2026; vendor PR, low evidence]

### 1.5 RoCo Challenge @ AAAI 2026: assembly, the closest task analogue

[read: arXiv 2603.15469]

Task: planetary-gear assembly on a Galaxea R1 Lite. Isaac Sim track plus a real track. Three sub-tasks: assemble from scratch, resume from partial, and recover from an error.

Results:

| Team | Approach | Sim | Real | Final |
|---|---|---|---|---|
| HD-Robo | modular: FoundationPose + depth thresholds + rule-based twist primitives | **0.256** (1st) | **0.000** | 0.077 |
| K-Lee-gends | force-triggered spiral search | 0.184 | **0.000** | 0.055 |
| IIGroup (ARC-VLA) | π0.5-based VLA, 3.6B | 0.126 | 0.344 | **0.279** (1st) |
| RoboCola | VLA ensemble | | | 0.109 (2nd) |

- Margin of 1st over 2nd overall: 2.6x.
- HD-Robo's real failure: it relied on impedance control the real interface did not support. The spiral search also worked in sim and died onsite.
- ARC-VLA:
  - wrist-camera-centric input
  - **L1 instead of L2 loss**, because L2 gradients vanish near the target, so the policy stops correcting "close enough"
  - 600 sim + 400 real episodes, including **small-offset and fail-and-reset recovery demos**
  - **action chunk cut from 50 to 20**
- RoboCola (2nd): weighted ensemble of a generalist (OpenPi) and a specialist VLA, delta actions, **rejection-sampling fine-tuning**, 7 executed steps per inference.
- Organisers: only the VLAs could recover from semantic errors (Task 3). Occlusion hurt Task 1, and wrist cameras helped.

### 1.6 Intrinsic AI for Industry Challenge 2026 (cable/connector insertion; UR5e; Gazebo sim → real workcell)

Organiser blog [read: intrinsic.ai/blog/posts/ai-for-industry-challenge, 22 Sep 2026]:
- About 5,000 developers.
- **All top-10 teams used a pose-estimation model** (Intrinsic Vision Model, CAD-mesh based).
- **About 90% used rule-based classical insertion** (spiral search, alignment corrections, F/T feedback), some with learned methods as backup. "The hand off from specialized AI to classical was the most efficient and reliable."
- Winner Team Flex used a "lateral swinging" self-aligning insertion. Their stated philosophy [snippet, LinkedIn]: "Reliability comes first … focused heavily on failure cases, recovery and making the system work repeatedly."
- Only 2 teams reached 100% in the final stage.

Qualifier leader Datameister [read: datameister.ai blog, 11 Jun 2026]:
- 293.38, first of about 160 teams, **about 1 point ahead of 2nd**.
- Composed "step-specific policies" from existing primitives, and evaluated each sub-step against its own metric.
- Reached 1st in 3 weeks.

Learned-policy participants [community report: discourse.openrobotics.org/t/my-first-results-pi0-5-vla-policy/53670, Mar–May 2026]:
- π0.5 was **dropped because cloud evaluation allowed about 2 s for model load, no warm-up, and about 200 ms per step**.
- With ACT, a **ROS vs LeRobot joint-order mismatch made the model ignore images**.
- Doubling image resolution enabled full insertion.
- ACT memorised trajectories from joint state (causal confusion) and broke when the board moved. Final about 127 points, rank 55.
- Another participant: π0.5, SmolVLA and ACT on 160 episodes all failed to plug. Total 14.28.

Classical team MacCody [read: discourse post 55120, 27 May 2026]:
- Coding-agent-built classical controller: rank 65/160.
- The agent-driven hill-climbing loop helped early.
- "Offline improvement" failed to transfer to the full loop.
- "The agent was good at improving a direction, but much worse at deciding whether the direction itself should survive."
- A single shared evaluation machine was the bottleneck.

Infrastructure post [read: discourse 53152, 11 Mar 2026]:
- GPU passthrough was the "first major blocker".
- Zombie ROS nodes polluted later tests.
- The default spawn produced a bare board that looked like a working setup.

Packaging [read: discourse 55138, 28 May 2026]:
- The submission portal closed at 16:59 PT instead of 23:59 PT. Teams that had uploaded images could not submit.

### 1.7 LeHome Challenge 2026 (ICRA 2026; bimanual cloth folding in Isaac Sim/Isaac Lab)

[read: arXiv 2606.27163, by Ilia Larchenko, the same person who won BEHAVIOR 2025]

- 1st of 62 online: 79.63% against 73.50% and 73.38%, so +6 points.
- 2nd in the real final.

Method:
- π0.5-derived VLA, about 300k steps on one H200, batch 192, cosine lr 1e-4 → 1e-5.
- **The policy also predicts success, progress and future quantities ("the policy is its own value function").** These outputs drive advantage-weighted training (AWR + RECAP), **live failure detection** and **best-of-N candidate selection**.
- **2–3 candidates beat 1; more than 3 did not help.**
- **Inference hyper-parameters tuned by Thompson sampling** against the evaluation.
- Asynchronous train and rollout via the HF Hub; 3–5 sims per rollout GPU.

The author calls it "an engineering case study, not a controlled experiment". Sim teleoperation DAgger had limited use; real DAgger was valuable.

### 1.8 LeRobot Worldwide Hackathon (June 2025) and Seeed / NVIDIA hackathons

**Worldwide Hackathon** [read: HF dataset `maringetxway/all-winners` file list]

- 30 ranked winners: 1 LeChef, 2 ez_2_ai, 3 ML6, 4 Electrify, 5 data-surgeon …
- It was judged on demo videos and community vote, not a sim score, so it is weak evidence for us.
- ML6 [read, ml6.eu blog, 27 Nov 2025] placed 3rd by community vote. They used Gaussian splatting against camera instability.
- ML6's general lessons:
  - Loss is unreliable for checkpoint choice; stop at the loss plateau and evaluate.
  - ACT went 20 eps → 60%, 100 eps → 90% (in distribution), 340 eps → 79% on a harder two-axis variation.
  - GR00T-N1 got 0 successes on full pick-and-place.

**Seeed Embodied AI Hackathon (Oct 2025)** [read: seeed.cc recap]

- US winner: GR00T N1.5, with the task **made visually distinct per subtask** because the model has no memory.
- Runner-up: SmolVLA on 170 episodes, **split into 4 sub-models** (grab, tilt, press, place).
- China winner: 300 episodes, 90% real + 10% sim with domain randomisation.

### 1.9 Older classics

- **Real Robot Challenge 2020–2021 (TriFinger):** winners in phases 2–3 used **motion planning plus hand-designed primitives**, not end-to-end learning. Only Phase 1 was won by pure RL. [snippet: arXiv 2101.02842, 2101.11597]
- **ManiSkill-ViTac 2025:** I could not find a winner method write-up. [unclear]
- **GRAIL / RoboArena:** an evaluation platform, not a competition with winners. Nothing to extract. [inference]
- **AlphaNIST (NVIDIA, Isaac Lab, arXiv 2610.13354):**
  - One RL policy for 20 NIST assembly tasks, 98.2% sim training success, binary reward.
  - Up to 256k parallel environments, so not feasible in 24 h. Still relevant as proof that scripted or RL experts for peg/nut tasks are solvable in Isaac Lab.
  - [snippet]

---

## 2. Key numbers

| Event | Winner score | 2nd | Margin | Median / typical | What the winner credited |
|---|---|---|---|---|---|
| BEHAVIOR 2025 | 0.260 q | 0.251 | +3% (tie) | about 0.01 (n=18) | pretrained π0.5, multi-task, gripper rule, stage tracking; "undertrained" |
| BEHAVIOR 2026 | 0.683 q | 0.615 | +11% | 0.176 (n=57); 17 below 0.05 | (North Star: "hierarchical physical RSI", no report) |
| RoboTwin CVPR 2025 sim | 98.7% | n/a | n/a | "many conventional strategies struggled" | privileged sim labels, keyposes, 14.5x data, 10% recovery frames |
| RoCo AAAI 2026 | 0.279 final | 0.109 | 2.6x | | L1 loss, recovery demos, chunk 50→20; sim-rule teams scored 0 real |
| AgiBot ICRA 2026 | 43.47 | 35.66 | +22% | over 100 of 526 beat baseline | keyframe loss weighting, contrastive (PR only) |
| LeHome ICRA 2026 sim | 79.6% | 73.5% | +6 pts | | self-value head, failure detection, best-of-2–3, Thompson-tuned inference |
| AI4I 2026 qualifier | 293.4 | about 292.4 | about 1 pt | VLA teams about 14–127 | modular primitives, per-step evaluation |
| AI4I 2026 final | 2 teams at 100% | | | | rule-based insertion + pose model; "reliability first" |

---

## 3. Synthesis: recurring winning moves

Ordered by how often they recur and how transferable they are to a 24 h sim UR12e assembly task.

1. **Get a scored closed-loop evaluation running in hour 1–3, and use it for every decision.** Every post-mortem says loss does not predict rollout success (Merlyn, ML6, MacCody). The winners' advantage was evaluation throughput:
   - RLC built cloud evaluation with restorable states
   - Comet "returns best π_i on validation"
   - LeHome Thompson-tuned inference parameters against rollouts
   - Comet's 2025 public validation score suffered because they ran out of evaluation time.

   [read; inference for the generalisation]
2. **Pretrained VLA backbone of about 3B (π0.5 class), fine-tuned rather than trained from scratch.** RLC: "essential". RoCo winner: π0.5. LeHome: π0.5. IF1001 went bigger (16B) once it had huge compute. With one submission per hour and 24 h, the about-3B sweet spot the organisers mention matches the evidence. Median teams use the starter model. [read; inference]
3. **Execution mode is a free 2–10x on some tasks.**
   - Receding-horizon execution of part of the chunk. Do not use temporal ensembling: Comet scored 0.00 with it; Merlyn's door task went 30 → 100% without it.
   - Moderate horizons: Comet best at 32; RoCo cut 50 → 20; IF1001's short window beat long.
   - Re-query more often near contact.
   - Absolute joint targets beat deltas for Comet, but deltas won for RoCo's 2nd. Test both on your own setup.

   [read]
4. **Inference-time rules around the gripper and failures.**
   - RLC failed-grasp → reopen rule
   - IF1001 task-specific gripper control
   - RLC disabled speed-up during gripper changes
   - LeHome live failure detection and retry
   - Cheap to write and model-agnostic. Unablated except the RLC 2.2x anecdote.

   [read]
5. **Best-of-N or candidate aggregation for flow/diffusion heads.** LeHome: N = 2–3 is the sweet spot. IF1001 aggregated N = 5 (mean/vote/medoid). This costs only inference time, and H100 inference has headroom at 20 Hz if chunks are reused. [read; inference on latency]
6. **Stage or progress conditioning, or decomposition into sub-skills.**
   - RLC System 2 stage voting
   - IF1001 progress conditioning, worth about +0.06–0.09 q with routing
   - AnchorDP3 keyposes
   - Seeed winners' sub-models and visually distinct sub-steps
   - Datameister and AI4I classical step pipelines

   For bolt, nut and washer tasks, the natural stages are: approach → grasp → lift → transport → align → insert/seat → release → retreat. [read; inference]
7. **Scaled synthetic data from scripted or privileged-state experts, with success filtering and perturbation-recovery samples.**
   - AnchorDP3: CPU-only filtering, then render only the needed frames; 10% wrong-pose frames.
   - Comet RFT: perturbed starts, keep successes.
   - RoCo winner: offset and fail-and-reset demos.
   - MOMODA: 100 → 3000 episodes took 48 → 95%.

   This is the most transferable large lever for a sim challenge where synthetic data is allowed. [read]
8. **Loss and weighting details that target precision.** RoCo: L1 rather than L2 for "last-millimetre" correction. vivo: keyframe loss weighting. Merlyn: weight small-magnitude actions so the policy is not timid. [read; vivo is PR-level]
9. **Hybrid learned + rule-based for insertion.** It wins sim leaderboards (AI4I top 10 about 90% rule-based; RoCo sim 1st). It fails on real hardware when the control interface differs. For us, sim decides rank, so a learned policy plus a scripted "seat/spiral" fallback is viable. Rules must not depend on task names, because hidden tasks are weighted 1.5x. [read; inference]
10. **Longer training beats cleverness when undertrained.** RLC in both years. In 24 h, the GPU-hours spent on training compete with GPU-hours spent on evaluation. Plan both explicitly. [read; inference]

### What lost teams time

| Cause | Evidence |
|---|---|
| Evaluation timing limits | AI4I: about 2 s load, no warm-up, about 200 ms/step, so π0.5 was dropped [community report]. BEHAVIOR 2026 needed an inference-speed form and timeouts [read]. |
| Interface mismatches | Joint order ROS vs LeRobot made ACT ignore images [community report]. Gazebo vs TF frame naming [read]. Quaternion order (the Reality Check API uses **wxyz**) [read]. |
| Simulator bring-up | 6–9 min boot [read]. GPU passthrough as "first major blocker" [read]. Zombie processes [read]. |
| Offline → online gap | MacCody [read]. Merlyn's loss fell but the robot did not move [community report]. |
| Causal confusion on proprio / trajectory memorisation | AI4I ACT [community report]; Merlyn [community report]. Fixes: proprio dropout, image augmentation, randomisation. |
| Deadline and packaging | AI4I portal closed 7 h early [read]. Comet could not finish validation [read]. RLC lost 34 of 140 agent episodes to time [read]. |
| Distribution shift in evaluation | RLC: tray 41 cm off → task 0.757 → 0 [read]. RLC: evaluation harder than demos [read]. BEHAVIOR: tiled rendering artefacts [read]. |
| Fine-tuning a prior winner's checkpoint at low lr without adaptation | BEHAVIOR 2026 "comet-pi0-5-low-lr-ft" entries at 0.13 / 0.0001 [read data; inference on cause]. |

---

## 4. Claims tested

**(a) BEHAVIOR winner's "open gripper if closed on nothing" rule gave 2.2x q-score. Partly confirmed, and overstated.**

- The paper reports a **2.2x q-score increase on 13 tasks × 3 episodes (39 episodes)**, with no variance or control. The text says it "approximately doubled our success rate in selected tasks". [read, arXiv 2512.06951 v2]
- The rule is stage-conditioned: the gripper closed where training never had it closed → fully open. The blog phrases it as "fully closed usually indicates nothing grasped". [read]
- It is not a benchmark-wide 2.2x. The 2026 paper lists the gripper rule as "not ablated". [read]
- Treat it as a strong cheap prior, not a measured 2.2x.

**(b) 2nd place used 3 rounds of success-filtered self-rollouts at lr 2.5e-6 with modest gains. Mostly confirmed.**

- N = 3 rounds, about 8,500 rollouts per round, 1,469 kept, lr 2.5e-6, perturbed initial poses. [read, arXiv 2512.10071 v3]
- No per-round gains are reported. Validation went 0.192 (pre-train) → 0.224 (post-train, challenge), which is modest.
- The later jump to 0.345 is attributed to refined task balancing, not to more RFT rounds.
- The authors also call RFT "a diagnostic mechanism" and its sample efficiency "still too low".

**(c) The winner could not identify which components mattered. Confirmed.**

- Paper: "Due to resource constraints, we could not isolate the contribution of each component." Blog: "we cannot precisely identify which components were critical."
- They did run a few small checks: image resolution, the gripper rule, advantage weighting, inference parameters.
- The 2026 follow-up again says many pieces are unablated.

[read]

**(d) A Seeed LeRobot hackathon team found direct sim transfer failed. Confirmed, with caveats.**

- At the Seeed Studio LeRobot hackathon in Mountain View, a team ported HIL-SERL (RL, not a VLA) to the SO-101 in Isaac Sim and trained 16 h. Direct transfer "was a disaster, it didn't transfer at all".
- Causes they list: robot colour, camera mount, calibration, shadows, cube colour, wrist-camera background.
- Results after that:
  - sim checkpoint + about 4 h of real RL: some picks
  - real RL from scratch with tight workspace bounds: working in about 40 min
  - their conclusion: "sim training didn't help much or at all"
- [read: indraneelpatil.github.io/blog/2026/hil-serl, 28 Mar 2026; trunc8.github.io/projects/hil-serl-lerobot, "Feb '26"]
- Caveats: the exact event date is unclear (the write-ups are from Feb–Mar 2026). It concerns sim-to-real, which only matters for our top-3 real-arm run.

---

## 5. What this means for our plan (concrete settings)

Settings are [inference] from the evidence above unless tagged.

1. **Hour 0–3: build the evaluation harness before any training.** It needs:
   - N parallel Isaac Lab envs running our exact policy server
   - the official score formula (finish → 70 + precision term; unfinished < 15)
   - randomised seeds across materials, lighting and camera poses
   - **held-out "pseudo-hidden" task variants**

   Snapshot or reset scenes instead of rebooting. Only submit a checkpoint (1 per hour) if it beats the current best on the local harness over at least 50 episodes. Use the hourly slot to calibrate local against leaderboard.
2. **Backbone.** π0.5-class (about 3B) if it loads and runs inside the Modal H100 timing budget; otherwise SmolVLA as the fallback. In the first hour, **measure cold-start load time and per-call latency on an H100.** AI4I teams lost π0.5 to timing alone.
3. **Execution.**
   - Predict chunks of about 16–32 steps at 20 Hz, execute about 8–16, re-query.
   - **No temporal ensembling.**
   - Shorter execution windows during grasp and insert stages.
   - Do not speed up near contact (RLC disabled compression during gripper changes).
4. **Gripper and failure rules, all task-agnostic:**
   - **Failed grasp:** closed fully, or below the object-width threshold, with no load → reopen, back off, retry.
   - **Stall:** no EE progress for k steps → small lift and retry.
   - **Insertion fallback:** near the goal pocket with insertion stalled → small spiral/wiggle, then release.

   Ablate each rule on the harness: one A/B run of about 50 episodes each.
5. **Best-of-N = 2–3** flow samples per query, scored by a cheap learned success/progress head or by consistency (medoid). Do not go beyond 3. [read: LeHome]
6. **Data engine, the main lever:**
   - Scripted privileged-state expert in Isaac Lab for pick → transport → align → seat.
   - **Filter to successes.** Do a cheap state-only (headless) pass first, then render only the kept episodes.
   - Inject **10–20% perturbed-start / recovery segments.**
   - Randomise everything the evaluation randomises, including camera poses.
   - Add the provided teleop data. If time allows, run 1 round of RFT on our own policy (perturbed starts, keep successes, low lr, roughly 10x below the main lr as Comet did).
7. **Loss and conditioning.**
   - L1 or Huber on actions.
   - Upweight frames near grasp, release and seat keyframes.
   - Proprio dropout of about 10–30% to avoid causal confusion.
   - Add a stage/progress head (cheap linear head) for gating rules.
   - Higher camera resolution if latency allows (Comet: 0.30 → 0.60).
8. **Absolute vs delta joints.** The real-arm API (below) is joint_delta clipped to ±0.05 rad per 50 ms. In sim, test both representations quickly on the harness.
9. **Team split for 4 people:**
   - A: evaluation harness and submission packaging, frozen early with a dry-run submission in the first 4 h
   - B: scripted expert and data generation
   - C: training runs
   - D: inference rules and best-of-N on the current best checkpoint
10. **Real-arm stage readiness (top 3 only).** The organisers' public repo `whistlerobotics/ai-engine-hackathon-2026`, last commits 26 Nov 2026 [read: API.md], defines the real-arm contract:
    - HTTP `POST /act`
    - **one "top" 640×480 JPEG only**
    - joint_pos/vel, gripper 0..1, EE pose with **wxyz quaternion**
    - response `joint_delta`, each joint **in [-0.05, 0.05] rad** per 50 ms, gripper opening 0..1, or `action_chunk` of 1–16 deltas
    - **episodes of 300 steps = 15 s**
    - `/healthz` and `/readyz` endpoints
    - duplicate step calls must be answered idempotently

    This differs from the sim brief (3 cameras + goal image). Keep an adapter ready that converts our sim outputs into clipped deltas and can run from a single camera. That is a likely mismatch for teams that reach the final.

---

## 6. Surprises / high-upside ideas

1. **The 2026 BEHAVIOR winner and 6th place used "RSI" (recursive self-improvement), and RLC's coding agent beat its own VLA 0.639 vs 0.108 on 14 tasks.**
   - Our policy runs offline on Modal, so a test-time API agent is almost certainly not allowed.
   - We can still use a coding agent *during the event* as an automated research loop: write and tune scripted experts per sub-skill, sweep inference hyper-parameters against the harness, and triage failure videos. That is the transferable part.

   [read; inference]
2. **Variance is enormous.** IF1001's instance-level cherry-picking would reach 0.891 against 0.615 official.
   - Robustness matters more than mean skill: retries, failure detection, reopen rules.
   - Since "finished" is worth 70+ and "unfinished" is below 15, **reliability of completion is worth more than precision or speed.** Tune for completion first; add speed-ups (a 1.3x chunk compression away from contact) only once completion is stable.
3. **Sim-rule pipelines topped sim leaderboards and scored 0 on real (RoCo).** If we go hybrid, make the rules use only signals that exist on the real API (joint state, gripper opening, EE pose; no F/T). Then a top-3 finish does not collapse on the arm.
4. **Privileged-render auto-labelling (AnchorDP3).** Hide objects, re-render, diff the depth. This gives free segmentation of bolts, nuts and pockets for an auxiliary head or for the scripted expert's perception. Probably few teams will have it.
5. **Training a success/progress head on our own rollouts (LeHome "policy is its own value function").** It powers three things at once: failure detection, best-of-N selection and advantage weighting. Medium effort, but high leverage over 24 h.
6. **Watch for silent evaluation-environment shifts** such as fixture height or camera pose outside the training range (RLC: one task 0.757 → 0). Randomise the fixture pose wider than the public tasks show, because hidden tasks are weighted 1.5x.

---

## Sources (accessed 27 Nov 2026)

- arXiv 2512.06951 (RLC, BEHAVIOR 2025 1st), HTML v2: https://arxiv.org/html/2512.06951 [read]
- RLC blog: https://robot-learning-collective.github.io/winning-behavior-1k-challenge [read]
- arXiv 2512.10071 v3 (Openpi Comet, 2nd): https://arxiv.org/html/2512.10071v3 [read]
- BEHAVIOR leaderboard data (2025 archive + 2026): https://huggingface.co/spaces/behavior-1k/2026-challenge-leaderboard (data/*.jsonl) [read]
- BEHAVIOR 2026 updates/rules: https://behavior.stanford.edu/challenge/updates.html [read]
- arXiv 2611.13818 (IF1001, 2026 2nd): https://arxiv.org/html/2611.13818 [read]
- arXiv 2611.14432 (RLC 2026, 9th): https://arxiv.org/html/2611.14432 [read]
- Merlyn Labs BEHAVIOR report: https://merlyn-labs.com/behavior-report [community report]
- arXiv 2506.23351 (RoboTwin CVPR 2025 report): https://arxiv.org/html/2506.23351v2 [read]
- arXiv 2506.19269 (AnchorDP3): https://arxiv.org/html/2506.19269v2 [read]
- arXiv 2603.15469 (RoCo @ AAAI 2026): https://arxiv.org/html/2603.15469 [read]
- arXiv 2606.27163 (LeHome 2026): https://arxiv.org/html/2606.27163 [read]
- Intrinsic AI for Industry blog (22 Sep 2026): https://www.intrinsic.ai/blog/posts/ai-for-industry-challenge [read]
- Datameister (11 Jun 2026): https://datameister.ai/blog/intrinsic-ai-for-industry-challenge-qualifying-first/ [read]
- Open Robotics Discourse AIC threads: /t/55120, /t/53152, /t/55138, /t/my-first-results-pi0-5-vla-policy/53670 [read / community report]
- AgiBot 2026: https://www.therobotreport.com/agibot-holds-world-challenge-2026-see-how-ai-models-perform-real-tasks/ and https://www.roboticstomorrow.com/news/2026/06/11/vivo-robotics-team-wins-icra-2026-agibot-world-challenge-reasoning-to-action-track/26701/ [read, PR-level]
- AgiBot IROS 2025: https://roboticsandautomationnews.com/2025/11/11/winners-of-agibot-world-challenge-at-iros-2025/96498/ [snippet]
- LeRobot hackathon winners list: https://huggingface.co/datasets/maringetxway/all-winners (file names) [read]; ML6: https://www.ml6.eu/en/blog/ai-robotics-a-field-report-on-imitation-learning-with-lerobot [read]
- Seeed recap: https://seeed.cc/post/2025-embodied-ai-hackathon-recap [read]
- HIL-SERL sim-transfer failure: https://indraneelpatil.github.io/blog/2026/hil-serl ; https://trunc8.github.io/projects/hil-serl-lerobot [read]
- Reality Check real-arm runner/API: https://github.com/whistlerobotics/ai-engine-hackathon-2026 (README, API.md, commits to 26 Nov 2026) [read]
- Real Robot Challenge: arXiv 2101.02842, 2101.11597 [snippet]
- AlphaNIST: arXiv 2610.13354 [snippet]
