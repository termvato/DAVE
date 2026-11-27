# 06 - Precise seating with chunked imitation policies, and finishing faster

Research date: 27 Nov 2026. Author: research agent 06.
Evidence tags: [read] = I read the primary page, code or paper; [snippet] = only a search snippet or secondary summary;
[community report] = forum, issue or blog claim; [inference] = my own reasoning.
Local code: Isaac Lab v2.3.2 at `~/IsaacLab` (git HEAD 37ddf62, 29 Jan 2026) and LeRobot 0.6.2 at `~/VatoLabs/lerobot`. I read both, read-only.

---

## 0. TL;DR

1. **Finishing is worth far more than speed.** Section 1 has the arithmetic. If precision is around 0.8, halving the time adds 8 points. One extra failure costs about 60-70. A speed-up only pays if it costs less than about 1 point of success rate for every 8-10 % of relative speed gained. Treat speed as a free gain to take only where it is safe.
2. **Execution: use a receding horizon and never use temporal ensembling (TE) for flow or diffusion VLAs.** Three independent sources say TE fails with these policies: BEHAVIOR 2nd place (0.00 vs 0.25), RTC paper Kinetix ("TE performs poorly across the board"), and RTC real robot (TE oscillation tripped protective stops). Very short execution horizons also hurt: 8 of 50 scored 0.00 in Comet, and Fixed-1 scored 0.910 vs Fixed-10 at 0.955 on LIBERO with π0.5. The best recent results use adaptive horizons: long in free space, re-plan when the model is uncertain or near contact (DVAC, training-free).
3. **Action space: absolute joint targets, with the gripper kept absolute.** The one clean ablation (Comet, single task) gives absolute 0.30 vs delta 0.00. Our own reasoning agrees for chunked, open-loop BC. RL policies that re-plan every step (Isaac Lab GearAssembly) use delta joints without trouble.
4. **Speed-ups.** A constant demo or test-time speed-up of about 1.3x looks safe: the BEHAVIOR winner used it. About 2x constant is task-dependent and hurts precise phases: BEHAVIOR 2x degraded, Comet 15 Hz scored 0.00, DemoSpeedup test-time 2x lost about 8 points on average, and SAIL naive "DP-Fast" dropped Square from 0.83 to 0.55. Phase-aware speed-up holds success at 2-4x: speed up transit, keep approach, contact and gripper events at 1x (DemoSpeedup, SAIL). SAIL found that training on *reached* poses rather than *commanded* poses was critical at high speed. We can do this cheaply.
5. **Inference speed is not our bottleneck on H100.** An independent Nov 2026 study measured π0.5 on H100 at 111.6 ms eager and 34.0 ms with compile and CUDA graphs, and one denoising step at 8.6 ms vs 1.9 ms. SmolVLA is smaller. For SmolVLA, compile only the denoising step, because the full-model compile falls back to eager. Whether latency costs us task time depends on whether the evaluator pauses the sim during inference. **Ask the organisers.**
6. **The Robotiq 2F-140 in Isaac Sim is genuinely fragile.** It has several open NVIDIA forum threads through Nov 2025 to Apr 2026, all without an official fix. NVIDIA's own Isaac Lab UR10e+2F-140 gear task **does not simulate grasp acquisition**: it writes a closed grasp straight into the joint state at reset. The finger drive is capped at 1 rad/s. Grasp timing and slip under fast motion are therefore the main speed risks.

---

## 1. Score arithmetic (why speed is secondary)

Score for a finished run = 70 + p * (5 + 10 * log2(60 / t)), where p is precision. An unfinished run scores < 15.

| t (s) | p = 0.5 | p = 0.8 | p = 1.0 |
|---|---|---|---|
| 60 | 72.5 | 74 | 75 |
| 30 | 77.5 | 82 | 85 |
| 15 | 82.5 | 90 | 95 |
| 7.5 | 87.5 | 98 | 105 |

[inference] With p = 0.8, success rate s and a failure scoring about 10, the expected score is about s * (70 + 0.8 * (5 + 10 log2(60/t))) + (1 - s) * 10.
- Halving t gains 8 * s points.
- Each percentage point of success lost costs about 0.7-0.9 points.
- So a 2x speed-up must cost less than about 9-11 success points (at s ≈ 0.8-0.9) to break even.
- A 1.3x speed-up gains only about 3 points, so it must cost less than about 3-4 success points.

Precision also multiplies the speed term. A sloppy fast seat is doubly bad.

---

## 2. Part A: precise seating with chunked imitation policies

### 2.1 Wrist cameras

- Hand-centric views cut relative out-of-distribution failure rates by 92 % in sim imitation learning and 45 % on a real robot. Third-person views remain necessary when the hand view lacks observability. Source: Hsu et al., "Vision-Based Manipulators Need to Also See from Their Hands", ICLR 2022, https://arxiv.org/abs/2203.12677 [snippet].
- A real-robot comparison found a wrist camera clearly better than a third-person camera. The authors blame fine localisation and depth-scale ambiguity in the external view. Source: Radosavovic et al., MVP 2022, https://arxiv.org/abs/2210.03109 [snippet].
- MV-UMI (Sep 2025): removing the third-person view dropped relative performance to 0.60, and a wrist-only setup fails once the target leaves the field of view. https://arxiv.org/abs/2509.18757 [snippet].
- Industrial Dexterity Benchmark (Jul-Sep 2026): grasp+insert on a cable board scored 78 % with multi-view RGB vs 36 % with a single camera, from about 100 demos per phase and 48 trials. The paper does not isolate the wrist camera. https://arxiv.org/abs/2607.14021 [read abstract].
- ACT (2023) failure analysis on Thread Velcro: "insertion is not precise enough and misses the loop ... hard to determine the exact position ... from image observations." This is precision limited by perception. https://arxiv.org/abs/2304.13705 [read].
- **[inference] This matters most for our setup.** The organisers randomise camera poses every run. The wrist camera is the only view rigidly fixed to the action frame, so it is the only view whose geometry stays the same across runs. For the final 1-2 cm of seating, the wrist view is likely the most informative input that does not depend on viewpoint. Keep all three views. Do not drop or down-weight the wrist camera. Prefer a higher wrist resolution if compute allows: Comet saw 0.30 → 0.60 from head 720 / wrist 480 vs 224, on one task (https://arxiv.org/html/2512.10071 [read]).

### 2.2 Action space: absolute joints vs delta joints vs end-effector

- **Comet, BEHAVIOR 2nd place, Table 4, single task "turning on radio", success rate:** Delta Joint 0.00, Absolute Joint 0.30. Text: "relative-action parameterization and the removal of state both lead to worse results ... absolute action anchoring and explicit system observability are essential." Episode count not stated. https://arxiv.org/html/2512.10071 [read]. Measured by the authors only.
- **Isaac Lab GearAssembly (RL, not BC)** uses `RelativeJointPositionActionCfg` with scale 0.025 rad per step at 30 Hz (`dt = 1/120`, `decimation = 4`). Files: `source/isaaclab_tasks/isaaclab_tasks/manager_based/manipulation/deploy/gear_assembly/config/ur_10e/joint_pos_env_cfg.py` (the `self.actions.arm_action` block) and `.../gear_assembly/gear_assembly_env_cfg.py` (`__post_init__`) [read].
  - The docs say the 2F-140 variant needed action scale 0.0325 on the real robot to overcome stiction (`docs/source/policy_deployment/02_gear_assembly/gear_assembly_policy.rst`, line ~335) [read].
  - [inference] Delta actions work when the policy closes the loop every step, as RL does. They fail for chunked open-loop BC because errors integrate across the chunk.
- **Factory / AutoMate in Isaac Lab** (RL, Franka) use 6-D task-space *delta* pose actions with EMA smoothing 0.2. Position delta is clipped at 2 cm per step and rotation at 0.097 rad per step. Physics runs at 120 Hz with decimation 8 (15 Hz policy). Files: `source/isaaclab_tasks/isaaclab_tasks/direct/factory/factory_env_cfg.py` (`CtrlCfg`, `FactoryEnvCfg`) and `.../direct/automate/assembly_env_cfg.py` [read].
- **ResiP base BC** (FurnitureBench) uses absolute desired end-effector pose plus a binary gripper. https://arxiv.org/html/2407.16677 [read].
- **SAIL:** the policy predicts *reached* poses rather than *commanded* poses, tracked by a high-gain controller. Swapping in commanded poses cost about 55 % success on Square at high speed. https://arxiv.org/html/2506.11948 [read].
- **LeRobot 0.6.2:**
  - `PI05Config` has `use_relative_actions=False` by default, with `relative_exclude_joints=["gripper"]` (`src/lerobot/policies/pi05/configuration_pi05.py`).
  - SmolVLA has `use_delta_joint_actions_aloha`, which raises "not ported yet" (`src/lerobot/policies/smolvla/configuration_smolvla.py`) [read].
  - So both starter models are absolute-joint by default.
- **Verdict [inference]:** keep absolute joint targets for the 6 arm joints and an absolute gripper target. The evaluator wants joint moves, so do not add an end-effector or IK layer we would have to ship. Under fixture-position randomisation, absolute joints carry no translation invariance; that has to come from vision. This is normal for VLAs.

### 2.3 Execution horizon near contact; closed-loop correction

| Source | Setting | Result | Who measured |
|---|---|---|---|
| Comet (BEHAVIOR 2nd), Table 3, radio task | receding horizon 8 / 16 / 32 / 50 | 0.00 / 0.10 / **0.30** / 0.25 | authors [read] |
| Larchenko (BEHAVIOR 1st), §9.3 | execute 26 of 30 vs "only 10 of 30" | small changes no effect; 10/30 degraded | authors [read] |
| DVAC, π0.5 LIBERO | Fixed-1 / 5 / 7 / 10 / adaptive | 0.910 / 0.948 / 0.970 / 0.955 / **0.980** | authors [read] |
| DVAC, π0.5 real robot | Fix15 / Fix40 / DVAC (cube stacking) | 0.70 (67.5 s) / 0.43 (52.8 s) / **0.77 (56.0 s)** | authors [read] |
| DVAC, π0.5 RoboTwin | full 50-step chunk vs DVAC | 0.359 → 0.416 | authors [read] |
| ResiP | DP chunk 32, execute 8, + per-step residual | chunk-level residual (ResiP-C) plateaus at 92 % vs per-step 98 % on one_leg; under force perturbation chunked methods drop 19-26 pts vs 12 for per-step | authors [read] |
| Diffusion Policy components study | action-sequence execution | +10-20 % on most tasks; real-time-control tasks prefer short horizons | third party, https://arxiv.org/abs/2412.00084 [snippet] |

Sources: DVAC "Denoising Tells When to Replan", 2 Jun 2026, https://arxiv.org/html/2606.03847 [read]. Related adaptive-horizon papers (not read in full): AutoHorizon https://arxiv.org/abs/2602.21445, VLA-Corrector https://arxiv.org/abs/2607.01804, "Knowing When to Stop" https://arxiv.org/abs/2609.00908 [snippet].

[inference] The pattern:
- Too short a horizon loses temporal consistency and causes mode switching.
- Too long loses reactivity.
- At 20 Hz, about 0.4-1.6 s of execution (8-32 actions) is the sweet spot in the papers we have.
- Near contact, re-plan more often, or better, adaptively.

DVAC is training-free. It needs only the variance of the clean-action estimate over the last 5 denoising steps, so it suits SmolVLA and π0.5 at inference.

### 2.4 Residual RL on top of BC (ResiP, arXiv 2407.16677)

Source: https://arxiv.org/html/2407.16677 [read]. Authors' own numbers, 1024 sim episodes, success %, low / medium randomisation:

| Task | DP (BC) | ResiP |
|---|---|---|
| one_leg | 54 / 26 | 98 / 76 |
| round_table | 12 / 4 | 94 / 77 |
| lamp | 7 / 2 | 97 / 70 |
| peg-in-hole (Factory) | 5 | 99 |

Other findings:
- BC plateaus: round_table stays at 56 % even with 10k demos.
- The residual is a small Gaussian MLP trained with PPO, with action scale 0.1. It sees the **full sim state**. Training used 1024 environments and up to 500M environment steps.
- Distilling to a vision student gave 78-80 % vs the 98 % teacher.

**Fit to our event [inference]:**
- At evaluation we only get images and joint state, so a state-based residual cannot ship directly. We would need teacher → vision-student distillation, which costs about 20 points of success in ResiP.
- PPO at 500M steps plus contact-rich physics at high solver counts is not a 24-hour job for a team also building the main policy.
- The useful lesson is the diagnosis: BC failures are dominated by small misalignments, such as "pushing the leg down before alignment is complete". The fix is per-step correction near contact. Cheaper alternatives are in sections 6 and 7.

Related 2026 work, from snippets only:
- ForceRFT (https://arxiv.org/abs/2609.22840) and HiL-ResRL (https://arxiv.org/abs/2606.22860) do residual RL on frozen VLAs, but both use force or torque signals we do not have.
- "From Reach to Insert" (https://arxiv.org/abs/2605.04649): pure imitation learning gets 0 % at 0.05 mm tolerance.
- AlphaNIST (9 Oct 2026, NVIDIA authors incl. Narang): sim RL reached 98.2 % on all 20 NIST ATB1 tasks from binary rewards, with no demos. https://arxiv.org/abs/2610.13354 [read abstract]. Observation modality not stated, so probably state-based.
- HIL-SERL: near-perfect real-world success in 1-2.5 h, 2x success and 1.8x faster cycle time than imitation-learning baselines. https://arxiv.org/abs/2410.21845 [read abstract].

### 2.5 Insertion benchmarks: what Isaac Lab actually does

**Factory (Isaac Lab direct workflow, Franka).**
- File `source/isaaclab_tasks/isaaclab_tasks/direct/factory/factory_env_cfg.py` [read]:
  - `dt = 1/120`, `decimation = 8`
  - PhysX `solver_type=1`, `max_position_iteration_count=192` ("Important to avoid interpenetration"), `max_velocity_iteration_count=1`
  - `bounce_threshold_velocity=0.2`, `friction_offset_threshold=0.01`, `friction_correlation_distance=0.00625`
  - `gpu_max_num_partitions=1` ("Important for stable simulation")
  - Rigid bodies use `solver_position_iteration_count=192`, `contact_offset=0.005`, `rest_offset=0.0`, `max_depenetration_velocity=5.0`.
- Tasks are in `factory_tasks_cfg.py`:
  - peg 7.986 mm into an 8.1 mm hole (about 0.11 mm diametral clearance)
  - M16 nut on bolt, thread pitch 2 mm, nut friction effectively 0.25
- Success = within 2.5 mm in XY and below a height-fraction threshold (`factory_env.py` `_get_curr_successes`).
- Grasp: at reset the gripper closes in place for **0.25 s of sim time** (`grasp_time < 0.25` loop, `factory_env.py` around line 797) before the policy starts.

**AutoMate** (`direct/automate/`). Same 120 Hz and 192-iteration physics, 5 s episodes, imitation reward from disassembly paths via soft-DTW, sampling-based curriculum (`if_sbc=True`) [read].
- Paper: 80 of 100 assemblies at ≥80 % sim success with specialists, a generalist covering 20 assemblies at ≥80 %, and zero-shot sim-to-real. https://arxiv.org/abs/2407.08028 [read abstract].

**FORGE** (`direct/forge/`). Adds force and an EMA-factor action (7-D) [read config only].

**IndustReal** (RSS 2023). SDF rewards, simulation-aware policy updates, sampling-based curricula, policy-level action integrator. https://arxiv.org/abs/2305.17110 [read abstract]. I did not verify its real-robot numbers here.

**Isaac-Deploy-GearAssembly-UR10e-2F140-v0.** Files:
- `.../deploy/gear_assembly/config/ur_10e/__init__.py` (registration)
- `joint_pos_env_cfg.py`
- `gear_assembly_env_cfg.py`
- `.../deploy/mdp/events.py`
- `docs/source/policy_deployment/02_gear_assembly/gear_assembly_policy.rst`

All [read]. Facts that matter for us:
- **It is insertion-only.** The docs say "The policy assumes the gear is already grasped by the gripper at the start of the episode". The reset event `set_robot_to_grasp_pose` runs up to 10 DLS-IK iterations to a pre-grasp pose. It then **writes finger joint positions directly into the sim**: first the grasp width, then a closed width per gear size, e.g. 2F-140 small gear 0.64 → 0.69 rad (`events.py` around lines 349-370).
- **Observations** are joint position and velocity plus the gear-shaft pose. In training the shaft pose gets ±5 mm noise to mimic FoundationPose error. There are no images; it is a state-based RL policy.
- **Physics** is 120 Hz with decimation 4 (30 Hz policy). Episodes are 6.66 s. Robot and articulation `solver_position_iteration_count=4` and `solver_velocity_iteration_count=1`, `contact_offset=0.005`. The docs say: "If you observe penetration or unstable contacts, try increasing to 8 or 16". They also say 196 gives better sim-to-real but needs a 40 GB+ GPU. Training takes about 12-24 h.
- **2F-140 actuators.** The asset defaults are in `source/isaaclab_assets/isaaclab_assets/robots/universal_robots.py` (`UR10e_ROBOTIQ_GRIPPER_CFG`):
  - `gripper_drive` on `finger_joint`: stiffness 11.25, damping 0.1, effort 10, **velocity_limit_sim 1.0**
  - `gripper_finger` on `.*_inner_finger_joint`: stiffness 0.2, effort 1.0
  - passive pad and outer joints: stiffness 0
  - The 2F-140 task **overrides** `gripper_finger` to stiffness 10, damping 0.05, effort 10, velocity 10. That is roughly 50x stiffer inner fingers, presumably to stop the fingers flopping.
- **Friction and randomisation.** Friction is fixed at 0.75 on the gears and fingers, "calibrated to real gripper". Arm stiffness is randomised at 0.75-1.5x and damping at 0.3-3x (log-uniform), with joint friction 0.3-0.7.
- **Termination.** Episodes end on gear dropped (15 cm) and on gear tilt beyond 15° roll or pitch.

[inference] Even NVIDIA's own UR10e + 2F-140 deployment example skips the simulated pick: it teleports a closed grasp into the joint state. Simulated 2F-140 grasping of small parts is hard enough that the reference task avoids it. Our hackathon tasks require the pick, so **grasp reliability will be the dominant failure mode**, ahead of insertion clearance.

### 2.6 Robotiq 2F-140 in Isaac Sim: community evidence

**"Robotiq 2F140 gripper still problematic"**, Isaac Sim 5.1.0, opened 14 Nov 2025, closed by staff 27 Apr 2026 with no fix. https://forums.developer.nvidia.com/t/robotiq-2f140-gripper-still-problematic/351434 [read] [community report].
- OP: "The 2f140 is still unusable as provided by Isaac Sim". Results depend on the solver and the GPU-dynamics toggle.
- Another user: it "sometimes penetrates the grasping target" even when attached to an arm.
- OP's later working recipe:
  - fixed joint at the base
  - keep fingers from hitting the ground, or it "explodes"
  - "change the timesteps per second to a higher value (e.g 120)"
  - velocity control on `finger_joint` at about 8 rad/s; "too big value will smash the cube".

**"Asset improvement request: robotiq 2f-140"**, Aug-Oct 2025, Isaac Sim 4.5 and 5.0. https://forums.developer.nvidia.com/t/asset-improvement-request-robotiq-2f-140/341636 [read].
- The loose asset explodes and contact is unrealistic.
- NVIDIA staff (VickNV) said: attach it to an arm with a fixed joint at `robotiq_base_link`, and "only the main `finger_joint` is intended for direct control". The GUI exposes 10 joints, while the real gripper has 1 DoF.
- Unresolved.

**"High MaxForce Causes Penetration, Low MaxForce Fails to Grasp"**, Isaac Sim 5.1.0, 27 Nov 2025. https://forums.developer.nvidia.com/t/robotiq-2f-140-gripper-high-maxforce-causes-penetration-low-maxforce-fails-to-grasp-isaac-sim/352786 [read].
- Staff: the cause is "likely a combination of gripper drive tuning and contact/asset parameters, not only maxForce".
- Closed without a fix.

**"Stable grasping in Isaac Sim"** thread: a reply says velocity commands work "way better than position commands" for the gripper. https://forums.developer.nvidia.com/t/stable-grasping-in-isaac-sim/354866 [snippet] [community report].

[inference] What this means for us:
- We do not control the evaluator's physics.
- We do control (a) our own synthetic-data sim, which should copy the evaluator's settings once known, and (b) how the policy behaves:
  - close fully
  - wait until the fingers stop
  - lift gently for the first 1-2 cm
  - avoid high accelerations while holding a part
  - avoid hitting the fixture with the fingers

### 2.7 Gripper command: binary vs continuous, and grasp timing

- No clean ablation of binary vs continuous gripper *action* exists that I could find. "Disambiguate Gripper State" (Mar 2025) argues the gripper observation mostly echoes the last command and proposes a noise-free binary gripper *state*. https://arxiv.org/abs/2503.23835 [snippet].
- ResiP's base policy uses a binary gripper [read]. LIBERO uses binary; the ODE Policy paper handles it with a classification head (https://arxiv.org/abs/2611.01729) [snippet].
- Premature closing is a documented BC failure. ACT's right arm "closes its gripper too early" on Thread Velcro [read].
- The BEHAVIOR winner's single biggest inference trick was a gripper rule. If the gripper is closed at a stage where training data never had it closed, open it. This "approximately doubled" success on selected tasks, with a 2.2x q-score gain over 39 episodes in the ablation. https://arxiv.org/html/2512.06951 [read].
- At high speed:
  - DemoSpeedup: "some gripper controllers fail at high speed", fixed by raising the gripper gain [read].
  - SAIL: acceleration is "bounded by gripper speed" and the method slows down around gripper events [read].
  - BEHAVIOR winner: speed compression disabled when the gripper state changes significantly [read].
- Isaac Lab 2F-140 `finger_joint` `velocity_limit_sim = 1.0` rad/s [read]. [inference] If the evaluator uses this asset config, a full open→close of a few tenths of a radian takes several 50 ms control steps. Factory waits 0.25 s after closing. A policy trained on sped-up demos may lift before the fingers have closed.
- **Recommendation [inference]:**
  - Predict the gripper as a continuous value in [0, 1] (the normal LeRobot path).
  - Snap it at execution with hysteresis: close if > 0.6, open if < 0.4.
  - Hold the arm still for a minimum dwell after each close command (about 0.3-0.5 s = 6-10 steps), or until gripper joint velocity is near zero. Joint state is in the observation.
  - Never time-compress demo frames within ±0.5 s of a gripper transition.

---

## 3. Part B: inference speed and finishing faster

### 3.1 Receding horizon vs temporal ensembling (TE)

- **Comet**, Table 3, success on the radio task: TE 0.00, receding temporal 0.00, receding horizon 0.25. "Temporal Ensemble and Receding Temporal fail to produce stable closed-loop behavior." https://arxiv.org/html/2512.10071 [read].
- **RTC** (Black, Galliker, Levine, NeurIPS 2025): https://arxiv.org/html/2506.07339 [read].
  - In Kinetix sim, "TE performs poorly across the board, even with an inference delay of d=0".
  - On the real robot, both TE variants could not run at +100/+200 ms injected delay because oscillation triggered protective stops.
- **ACT** (2023): TE gave +3.3 % for ACT and +4 % for BC-ConvMLP but hurt VINN. [read] (https://arxiv.org/abs/2304.13705).
  - [inference] ACT samples deterministically, using the CVAE prior mean. Averaging overlapping chunks from a *stochastic* flow or diffusion sampler averages across modes, giving between-mode actions and jitter. That explains the sign flip.

**Verdict:** use a receding horizon. If continuity between chunks is a problem, use inpainting (RTC) or prefix conditioning, not averaging.

### 3.2 Real-time chunking (RTC) and training-time RTC

- **RTC (2506.07339)** [read]:
  - Freezes the actions that will run during inference and inpaints the rest with soft masking.
  - Real robot setup: π0.5, H=50, 20 ms per step (50 Hz), **5 denoising steps**.
  - Latency on an RTX 4090 in bf16: vanilla 76 ms, RTC 97 ms, so RTC adds about 21 ms. BID is 2.3x RTC's latency.
  - RTC had the best throughput at every delay. It shows "no degradation" with injected delay, while synchronous inference "degrades linearly".
  - It performed the same motion "20 % faster than synchronous inference".
- **Training-time RTC (2512.05964**, Black, Ren, Equi, Levine, 5 Dec 2025) [read abstract]:
  - Simulates the delay during training and conditions on the action prefix. No inference-time overhead.
  - Beats inference-time RTC at higher delays in sim. On π0.6 real tasks it is at parity.
- **LeRobot 0.6.2 ships both** [read]:
  - `RTCConfig(mode="guided" | "trained", execution_horizon=10, max_guidance_weight=10.0)` in `src/lerobot/policies/rtc/configuration_rtc.py`
  - `PI05Config.rtc_training_max_delay` (0 = off) in `src/lerobot/policies/pi05/configuration_pi05.py`
  - Training-time RTC is wired only for pi05 (`grep rtc_training_max_delay` hits pi05, rtc and pretrained only). SmolVLA has `rtc_config` (guided) but no trained-RTC flag.
  - There is also `ActionInterpolator` (`src/lerobot/utils/action_interpolator.py`), which linearly interpolates N sub-actions per policy action.
- **[inference] Does RTC matter for us?** Only if the scorer runs the sim in real time while our model thinks. If it steps the sim synchronously (waits for our action), latency never adds sim seconds. Then RTC's value is only chunk-boundary smoothness, which inpainting from the previous chunk also gives. **Question for organisers: is the episode time sim time or wall time, and does the sim pause during inference?**

### 3.3 The BEHAVIOR 1st-place recipe (Larchenko, Zarin, Karnatak; arXiv 2512.06951, v2 21 Dec 2025)

[read] https://arxiv.org/html/2512.06951
- π0.5 base, H = 30 actions, 23-D.
- **Execute the first 26, keep the last 4 (a26-a29) as the inpainting constraint for the first 4 steps of the next chunk.** Correction is applied only at flow time t > 0.3 ("early denoising steps").
- **Action compression:** 26 predicted actions are played as 20 steps via cubic spline, i.e. 1.3x speed-up. Base velocity is scaled by 1.3x. Compression is disabled when the gripper state changes a lot.
- §9.3: small changes to executed count, speed-up and voting history made no significant difference. "Extreme settings (executing only 10 of a 30-step chunk, or a 2x speedup) degraded the score."
- The gripper correction rule doubled success on selected tasks (see 2.7).
- Score was 26 % q-score over 50 tasks. These are long-horizon household tasks, not precision insertion.

### 3.4 Fewer flow-matching steps, distillation, consistency

- **Defaults:** SmolVLA `num_steps = 10`, π0.5 `num_inference_steps = 10` (LeRobot configs) [read]. RTC ran π0.5 with 5 steps on the real robot [read].
- **Backtrack** (Landeg & Tambe, Stanford/ETH, 23 Oct 2026, https://arxiv.org/abs/2610.32941) [read, p.5]:
  - Ran SmolVLA with **2 flow steps**, because "this only slightly degrades performance on LIBERO and improves it on MetaWorld" (Appendix A.2), executing 10 actions per chunk.
  - Snippet of its table, SmolVLA LIBERO by steps: 1 → 75.25 %, 2 → 82.50 %, 3 → 85.00 %, 5 → 85.00 %, 7 → 85.75 %, 10 → 83.75 %. Single seed [snippet: I did not see the appendix page].
  - [inference] 3-5 steps is free. 1 step costs about 8 points without distillation.
- **One-step methods:** MeanFlow one-step VLA, 8.7x faster than SmolVLA (https://arxiv.org/abs/2603.01469) [snippet]. SnapFlow compresses π0.5 to 1 step [snippet]. Consistency Policy (Prasad et al., RSS 2024) is the classic.
  - [inference] Not worth it on an H100 at 20 Hz. See 3.5: the compiled 10-step π0.5 already fits inside one 50 ms control tick.

### 3.5 torch.compile / CUDA graphs: independent numbers

**"Where Is VLA Inference Time Spent?"** (Waseem & Ali-Eldin Hassan, 4 Nov 2026), https://arxiv.org/html/2611.06710 [read]. Independent measurement (not the model authors):
- π0.5 on **H100, batch 1: eager 111.63 ms → 33.99 ms compiled with CUDA graphs**. With 75 % visual-token pruning it is 30.69 ms.
- One π0.5 denoising step on H100: 8.6 ms eager → 1.9 ms compiled. "Small action heads issue many short kernels, leaving the GPU waiting for CPU launches."
- SmolVLA: compiling the whole call does nothing, because vision-token selection produces dynamic shapes. **Compile only the denoising step.**
  - SmolVLA on Jetson Thor: 308 ms eager → 82 ms compiled.
  - No SmolVLA H100 latency table; H100 NVL serves 12 robots at a 1200 ms budget when compiled, vs 4 eager.
- Their "VLA-Triage" rule: measure every candidate in the compiled mode and re-validate task success.

Other data points:
- **"When Faster VLA Deployment Changes Closed-Loop Behavior"** (single author, 12-16 Sep 2026), https://arxiv.org/abs/2609.14146 [read abstract]:
  - SmolVLA ONNX variants halved p99 latency but LIBERO-Spatial success fell from 70 % to 41 %. The cause was traced largely to language context width.
  - [inference] Lesson: any export or speed trick must be re-evaluated in closed loop. Our one submission per hour cannot be spent finding this out.
- Jetson Thor SmolVLA: 191 → 66 ms with reduce-overhead (https://arxiv.org/abs/2610.34717) [snippet].
- π0.5 on RTX 5090: 17.6 ms with custom kernels (NVIDIA forum, https://forums.developer.nvidia.com/t/real-time-inference-on-thor-rtx-pi0-5-gr00t-n1-6-1-7-thor-23-hz-rtx-5090-50-80hz/368788) [snippet] [community report].
- LeRobot configs expose `compile_model: bool = False`, `compile_mode = "max-autotune"` for both SmolVLA and π0.5 [read].
  - [inference] max-autotune compile can take minutes on a cold start. Check whether the Modal scorer's time budget includes that warm-up. If unsure, use "reduce-overhead" or compile only the denoise step.

### 3.6 Speeding up demonstrations

**DemoSpeedup** (Guo, Xue, Xu, Xu; CoRL 2025), https://arxiv.org/html/2506.05064v2 [read]. Method: a proxy policy estimates per-frame action entropy. Low-entropy (precision) segments are sped up at r_low ≈ 1-2x, high-entropy (casual) segments at r_high ≈ 3-4x.
- Sim averages:
  - ACT 77 % at 1.0x → test-time 2x 69 % at 1.7x → **DemoSpeedup 82 % at 2.1x**
  - DP 55 % → 45 % → **59 % at 1.9x**
  - "Test-time downsampling causes an average performance drop of over 8 %."
- Aloha Insertion (precision):
  - ACT 21 % → test-time 2x 13 % → DemoSpeedup 30 %; episode length 452 → 151 steps
  - DP 16 % → 12 % → 29 %
- Naive *constant* demo downsampling (Table 5, Aloha):
  - ACT Insertion: 2x 27 %, **3x 7 %** (the table's own baseline is 11 %, not matching Table 1)
  - DP Insertion: 2x 20 %, **3x 4 %**
  - Transfer Cube: ACT 2x 80 % / 3x 47 %
  - [inference] Constant 2x is roughly neutral; constant 3x collapses precision tasks.
- Ablations:
  - Without "replicate-before-downsample" (keeping all N phase offsets as separate training samples): 56 % → 29 %
  - Without halving the chunk length in time ("geometric consistency"): → 31 %
- Real robot, success / time: Pen-in-cup ACT 16/30 at 19.5 s → 24/30 at 8.3 s; Sort DP 32/40 at 39.3 s → 38/40 at 18.3 s.
- Caveat on the project page: suits isomorphic teleop such as VR, "may not suit keyboard-teleoperated or script-generated data". Our provided teleop data format is unknown.

**SAIL** (Ranawaka Arachchige et al.; CoRL 2025), https://arxiv.org/html/2506.11948 [read].
- Sim, success / speed-up over demo: Square DP 0.83 at 0.99x → naive DP-Fast 0.55 at 2.2x → SAIL 0.86 at 1.18x. Lift 1.00 at 3.98x. Stack 0.98 at 3.47x.
- [inference] On the one high-precision sim task (Square), SAIL keeps success only by barely speeding up (1.18x).
- Real robot, 5x target: Stacking Cups DP-Fast 0.10 vs SAIL 0.40; Pack Chicken 0.40 vs 0.90.
- Naive speed-up failure modes: action depletion pauses, imprecise grasping, controller tracking lag (collisions, missed handles), jerk from inconsistent chunks.
- Key ingredients:
  1. Predict *reached* poses, not commanded ones, with a high-gain tracker. Ablation: −55 % on Square without it.
  2. Adaptive speed: slow at "critical" segments found by AWE waypoints or gripper events. Without it: −31 %.
  3. Error-adaptive guidance, which turns off chunk-consistency guidance when tracking error is high.
- Limitation: "does not explicitly tackle the dynamics shift of robot-object interaction".

**Comet**: subsampling actions at 15 Hz instead of 30 Hz "accelerates execution but reduces temporal precision", 0.30 → 0.00 (radio task) [read].

**BEHAVIOR winner**: 1.3x fine, 2x degraded [read].

**ACT user study**: teleop at 5 Hz vs 50 Hz made humans 62 % slower [read]. [inference] Human teleop of a UR via a leader arm or spacemouse is typically slow and has pauses. Trimming idle frames (static start and end, mid-task hesitations) is a near-free speed-up that does not change precise motions.

### 3.7 Risks of speed-up for precision (synthesis)

Each is [inference], supported by the sources above.

1. **Tracking lag of the joint PD controller.**
   - With absolute joint targets on implicit PD actuators, faster target motion means larger following error and overshoot.
   - The arm arrives at the hole with a different pose and velocity than in the demos, i.e. dynamics shift.
   - SAIL's fix is to train on reached poses. For us: use the *observed* joint positions at t+1 as action labels for the arm in sped-up segments, instead of the teleop command.
2. **Gripper timing.** The finger drive is velocity-limited (1 rad/s in the Isaac Lab 2F-140 config). Compressed demos teach "lift" before the close completes, causing slips and drops. The 2F-140 penetration and slip issues get worse with acceleration while holding a part.
3. **Contact impulses.** Higher approach velocity at insertion means bigger impulses, more bounce or jamming, washer pop-off, and possible tunnelling if the evaluator's physics runs at only 60 Hz with few solver iterations.
4. **Coarser temporal resolution.** At 2x, each 50 ms step moves twice as far, so the smallest correction is twice as coarse (Comet's 15 Hz failure).
5. **Chunk-length mismatch.** If demos are sped up but the chunk length in steps is unchanged, each chunk now spans twice the wall time. That is more open-loop time. DemoSpeedup halves the chunk length for this reason.
6. **Closed-loop drift.** Faster execution with the same execution horizon in steps is fine. With the same horizon in seconds you get fewer re-plans per centimetre of motion near contact.

---

## 4. Key numbers

| Quantity | Value | Source |
|---|---|---|
| TE vs receding horizon (radio, BEHAVIOR) | 0.00 vs 0.25 | Comet 2512.10071 [read] |
| Receding horizon 8 / 16 / 32 / 50 | 0.00 / 0.10 / 0.30 / 0.25 | same [read] |
| Absolute vs delta joint | 0.30 vs 0.00 | same [read] |
| 30 Hz vs 15 Hz action sampling | 0.30 vs 0.00 | same [read] |
| BEHAVIOR 1st: chunk / exec / inpaint / speed | 30 / 26 / 4 / 1.3x (2x hurt) | 2512.06951 [read] |
| ResiP vs DP (one_leg low) | 98 % vs 54 % | 2407.16677 [read] |
| ResiP vision distillation | 78-80 % vs 98 % teacher | same [read] |
| π0.5 H100 eager → compiled + graphs | 111.6 → 34.0 ms | 2611.06710 [read] (independent) |
| π0.5 RTX 4090, 5 steps, vanilla / RTC | 76 / 97 ms | 2506.07339 [read] |
| SmolVLA 2 flow steps | slight drop on LIBERO | 2610.32941 [read p.5] |
| DVAC adaptive vs Fixed-5 (π0.5 LIBERO) | 0.980 vs 0.948 | 2606.03847 [read] |
| DemoSpeedup ACT avg | 82 % at 2.1x vs 77 % at 1x | 2506.05064 [read] |
| Constant 3x demo speed-up, Aloha insertion | 4-7 % | same [read] |
| SAIL Square: DP / naive fast / SAIL | 0.83 / 0.55 / 0.86 (1.18x) | 2506.11948 [read] |
| Factory physics | 120 Hz, 192 position iterations, 1 GPU partition | Isaac Lab `factory_env_cfg.py` [read] |
| GearAssembly 2F-140 physics | 120 Hz, decimation 4, 4 iterations (docs: raise to 8-16 if penetration) | Isaac Lab [read] |
| 2F-140 finger_joint drive | stiffness 11.25, damping 0.1, effort 10, velocity 1.0 | `universal_robots.py` [read] |
| Factory gripper-close dwell | 0.25 s | `factory_env.py` [read] |

---

## 5. Claims tested

**(a) Temporal ensembling 0.00 vs receding horizon 0.25 (BEHAVIOR 2nd place, single task): CONFIRMED.**
- Comet (arXiv 2512.10071), Table 3, row #1, "turning on radio": Temporal Ensemble 0.00, Receding Temporal 0.00, Receding Horizon 0.25. The metric is success rate.
- Caveats:
  - one task
  - episode count not stated (0.25 is not a multiple of 1/10, so not just 10 trials)
  - authors' own measurement
- Independent support from RTC (Kinetix sim and real robot).
- ACT shows TE *helps* (+3.3 %) for a deterministic-at-test CVAE policy, so the effect depends on the policy family.

**(b) The winner executed 26 of 30 actions and inpainted the last 4 (arXiv 2512.06951): CONFIRMED, with a wording fix.**
- They predict 30 and execute the first 26.
- The 4 unexecuted tail actions (a26-a29) of the previous chunk become the inpainting constraint for the **first 4 actions of the next chunk**. Correction is applied only in early denoising (t > 0.3).
- Also: the executed 26 were time-compressed to 20 steps (1.3x).

**(c) Absolute joint 0.30 vs delta joint 0.00 in one study: CONFIRMED.**
- Comet, Table 4 #5.1: Delta Joint 0.00, Absolute Joint 0.30, same single radio task.
- No independent replication found.
- In the Isaac Lab GearAssembly RL task, delta joints work fine because the policy re-plans every step. The finding applies to chunked BC.

**(d) Isaac 2F-140 asset "unusable as provided", workaround 120+ physics Hz: MOSTLY CONFIRMED, as a community report.**
- The quote is real: NVIDIA forum, 14 Nov 2025, Isaac Sim 5.1.0, user JeanLesur.
- The workaround is "change the timesteps per second to a higher value (e.g 120)". It is not "120+". It comes with:
  - a fixed joint at the base
  - keeping fingers off the ground
  - velocity control of `finger_joint` at about 8 rad/s
- No NVIDIA fix. The thread was closed by staff 27 Apr 2026.
- NVIDIA staff elsewhere: fixed joint at `robotiq_base_link`, control only `finger_joint`.
- Isaac Lab's own 2F-140 tasks run at 120 Hz physics, consistent with the workaround, but they avoid simulated grasp acquisition entirely.

---

## 6. What this means for our plan (concrete settings)

These assume a SmolVLA or π0.5 starter, 20 Hz control and absolute joint actions.

1. **Action representation**
   - 6 absolute arm-joint targets plus 1 gripper value in [0, 1].
   - Keep `use_relative_actions=False` (π0.5) and the SmolVLA default.
   - Consider replacing arm action labels with *observed next joint positions* (SAIL "reached pose"), at least in any time-compressed segments.
2. **Chunking and execution**
   - Chunk length H = 30-50 (1.5-2.5 s). Execute 10-16 steps (0.5-0.8 s) in free space. Do **not** run SmolVLA's default `n_action_steps = 50`, which is 2.5 s open-loop.
   - Near contact, re-plan every 4-8 steps. Trigger "near contact" by:
     - (i) DVAC: variance of the clean-action estimate across the last denoising steps, threshold μ + 2σ over a rolling 5-chunk window; or
     - (ii) simple rules: gripper closed and wrist joints slowing, or the arm moving downward with a part held.
   - Receding horizon only. **No temporal ensembling.**
   - For chunk continuity, inpaint the next chunk's first 2-4 actions from the previous chunk's unexecuted tail (BEHAVIOR-winner style), or use LeRobot `RTCConfig(mode="guided")`.
   - With π0.5, consider training with `rtc_training_max_delay` of about 2-4 if the evaluator runs in real time.
3. **Inference**
   - 5 flow steps (RTC used 5 for π0.5; SmolVLA at 2-3 steps loses little).
   - Compile only the denoising step. Measure the actual H100 latency on Modal with one dry run.
   - If the sim pauses during inference, latency is irrelevant and we can re-plan as often as we want. If the sim runs in real time, use RTC.
4. **Gripper**
   - Snap the gripper with hysteresis (close > 0.6, open < 0.4).
   - Enforce an arm-hold dwell after a close command until gripper joint velocity is about 0, or a minimum of 6-10 steps.
   - Add a BEHAVIOR-style sanity rule: re-open and retry if the gripper reads fully closed (empty grasp), using joint state.
5. **Speed, phased in this order**
   - (a) Trim idle frames at the start and end and mid-task pauses longer than about 0.3 s in the teleop data. This is free.
   - (b) Constant 1.3x on everything except ±0.5 s around gripper events and the final approach and seat (last about 3 cm). Use cubic-spline resampling as in the BEHAVIOR winner, and keep all phase offsets as extra samples (DemoSpeedup "replicate-before-downsample").
   - (c) Only if time allows: 2-3x on transit segments, segmented by gripper events plus end-effector height or distance-to-target. We can compute these exactly from our own synthetic sim data, so entropy estimation is unnecessary.
   - Halve the chunk horizon in steps when you speed up 2x.
   - Never apply uniform 2x+ to insertion phases.
   - A/B every speed change against a 1x baseline in our own sim with at least 50 episodes before spending a leaderboard slot. Per section 1, a 2x gain is wiped out by about 10 points of success.
6. **Synthetic data generation in our Isaac sim**
   - Physics ≥ 120 Hz.
   - Solver position iterations 16-32 for grasped small parts. Factory uses 192; GearAssembly uses 4 and says raise to 8-16 on penetration.
   - Control only `finger_joint`.
   - Contact offset 0.005 and rest offset 0.
   - Mirror the evaluator's settings as soon as we know them. Ask the organisers for physics dt, solver iterations and gripper drive settings.
7. **Residual RL:** not on the 24-hour critical path. Revisit only if someone already has a working Isaac Lab Factory-style environment with our parts *and* a distillation path to images.

---

## 7. Surprises / high-upside ideas

- **NVIDIA's own UR10e + 2F-140 example never simulates the pick.** It teleports a closed grasp into the joint state. Most teams will discover 2F-140 grasp flakiness the hard way. Spending our first hours on a robust grasp routine and grasp-retry behaviour may be the biggest edge we have.
- **The wrist camera is the only viewpoint-invariant camera under the organisers' camera-pose randomisation.** Consider training with random dropout of the side cameras so the policy leans on the wrist view for the final seat. Also consider higher wrist resolution (Comet: 224 → 480 wrist plus 720 head doubled success on one task).
- **Training on reached joint positions** (SAIL) is a one-line dataset transform. It removes controller-lag mismatch and was worth about 55 points on a precise task at high speed.
- **Backtrack** (Oct 2026): a small head on frozen VLA features predicts failure. On a trigger, the controller replays the arm's recent achieved motion in reverse and lets the policy retry. It cut LIBERO-Long failures by 19-48 % across SmolVLA and π0.5 with no new demos. https://arxiv.org/abs/2610.32941 [read].
  - A cheap rule-based version fits our task: if a seat attempt stalls (no joint progress for N steps while the part is held near the fixture), lift 2-3 cm and re-approach.
  - Unfinished runs score < 15, so retries are very valuable.
- **DVAC is training-free** and gave π0.5 both higher success (0.70 → 0.77) *and* shorter task time (67.5 → 56.0 s) on a real cube-stacking task vs a fixed short horizon. It is speed and precision together, pure inference code.
- **Doubling the episode step budget barely helps a VLA:** +2.3-3.7 pp on LIBERO-Long (Backtrack paper). Failures are mostly stuck states, not slowness. This argues again for detect-and-retry over raw speed.
- **Fast exports can silently break the policy:** SmolVLA ONNX Spatial success went from 70 % to 41 %. Validate every speed trick in closed loop.

---

## 8. Open questions for organisers

1. Is episode time measured in sim time or wall time? Does the sim pause while the policy infers?
2. What physics dt, solver iteration counts and 2F-140 drive mode (position or velocity, gains, velocity limit) does the evaluator use?
3. Is the gripper command continuous or binary at the interface? What is its range?
4. How is "precision" measured (seat depth, lateral error, orientation)?
5. Is there a cold-start or compile time limit on Modal?
