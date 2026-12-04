# Architecture research: modular pick-place-insert, 28 Nov 2026 (fast pass, about 30 min)

Question: what do 2025-2026 researchers use for camera-based pick, place and insert with unseen task combinations,
and what should change in our sub-04 policy (perception, MuJoCo twin, scripted expert, 16-action chunks)?

Tags: [read] = I opened the page (abstract or HTML) myself. [agent] = a helper agent's summary of search snippets,
not opened by anyone. [inference] = my reasoning, not checked. The page reads went through a summarising fetch
tool, so exact wording is not quoted.

## Short answer
- Good news: the strongest 2026 results come from modular systems shaped like ours (perception, explicit geometry,
  checked motion, explicit verification), not from trained VLAs. AMP1 scores 85.6% on RoboLab-120 vs 49.2% for the
  best VLA. Agent as Policy assembles AutoMate parts on a real arm (8/10), where frozen programs got 0/10. [read]
- What those systems have and we lack: (1) measuring objects with several cues and a close second look, (2) a check
  after every action, followed by a retry, (3) a compliant or force-stopped final insertion, not a pure position
  move. All three fit our offline, no-API rules without a language model.
- Limits: no paper tests bolts, nuts and washers. The agent systems are slow (AMP1 real-arm runs average 211 s of
  reasoning; AGP four-pair assembly takes 37 min), and they need a hosted LLM, so we take their loops, not the agent.

## Sources

### Apple AMP1, "On Agentic Manipulation Policies"
arXiv 2611.09892, v1 6 Nov 2026, v4 24 Nov 2026. https://arxiv.org/html/2611.09892v4 , https://apple-aiml-research.github.io/ml-amp/ [read]
- Method: a frontier LLM writes Python in a persistent interpreter against an SDK. It has no grasp or place skills.
  - Sensing: `observe`, `rgb`, `depth`, `cloud`.
  - Scene model: objects from fused calibrated RGB-D, clustered into voxels, split at contact boundaries and colour
    edges, then extruded to meshes. IDs are tracked by min-cost assignment. No learned segmenter is named.
  - Motion: `preview` checks reach, speed and joint limits; `check_collision`; `execute` runs timed waypoints.
- Verification: the scene model updates after every motion. The prompt tells the model to check that model
  against the camera images and repair it. The motion layer refuses bad plans and says why.
  - The model repaired refused plans in 40% of episodes and diagnosed execution failures in 39%.
  - Recovering from errors (clearing a collision reflex, then replanning) raised the real-arm score from 94/108
    (87.0%) to 104/108.
- Measuring before acting: the agent built a "measure container" skill in 66% of episodes and aligned grasps to
  object axes in 61%. The overview camera put object tops at about 2 cm when they were about 5 cm. A bin's box grew
  from 34 to 42 cm when the camera moved closer. So the agent hovers low and measures again before grasping.
- Why it beat VLAs, per the authors:
  - pi0.5 was "indecisive" on the real arm, grasping and dropping repeatedly.
  - The VLAs grasped excluded objects and kept chasing infeasible grasps.
  - About two thirds of AMP1's own failures were benchmark artefacts. Genuine failures were 3.9-5.9% of trials.
- Ablations (Opus 5.5):
  - All inputs: 82.8%. Without perception tools: 81.9%. Without depth: 81.1%. One camera: about 80%.
  - Text descriptions instead of images: 36.8%. Seeing the scene matters most.
  - Model choice matters: Opus 4.5 got 35.2%.
- Memory: notes plus a code library carried across practice episodes raised RoboDojo from 26.4% to 84.1%.
- Cost and time: $1.39 per episode, 34.8 model calls. The sim pauses while the agent reasons.
- Insertion tasks: none.
- Idea for us: run a "verify then retry" step after each place. Re-survey, compare with the twin's expected state,
  and redo the seat if needed. Our own data says the pipeline currently has no retry branch. [inference]

### Agent as Policy (AGP)
arXiv 2609.12541, v1 11 Sep 2026, v4 18 Nov 2026. https://arxiv.org/html/2609.12541v4 [read]
- Method: a coding agent (Codex or Claude Code) drives a real arm through 7 commands (`state`, `move_ee`,
  `move_joints`, `gripper`, ...), with mink for IK.
  - Cameras: a wrist RealSense D405 (RGB-D) and an overhead RGB camera.
  - The agent writes its own perception: depth measurement, colour regions, overhead pixel rays intersected with a
    plane at a known height, triangulation, SVD plane fits.
- Results (authors' own):
  - Four-pair AutoMate assembly from a human video: 8/10. Radial clearances 0.73-2.83 mm.
  - On the same assembly, frozen programs (GaP, ASPIRE) got 0/10. ASPIRE succeeded 20/25 times in sim but 0/10 on
    the real arm.
- Insertion: no compliance and no search. The agent lowers the pin bit by bit, checking fresh images each time.
- Failures: insertion misalignment, and a displaced part after a failed nut insertion.
- Detecting contact through motor feedback invalidates the measurements it affects.
- Idea for us: this sim-success, real-failure gap is our real-arm risk. Use a closed-loop wrist-camera check just
  above the seat, not a single open-loop plan. [inference]

### GenCHiP (code policies for high-precision contact tasks)
arXiv 2404.06645, Apr 2024. https://arxiv.org/html/2404.06645v1 [read]
- Method: LLM-written code over compliant moves. Each move has a per-axis stiffness and stops on a force or
  position threshold (for example ±0.4 force, 1 mm error).
  - The generated code wiggles sideways until the force drops, to find the opening.
  - Poses come from a Faster R-CNN keypoint model.
- Results (authors' own) on FMB peg insertion, non-compliant code vs compliant code:
  - Circle: 70% vs 100%. Star: 0% vs 80%. Half-pipe: 0% vs 50%.
  - NIST connector insertion: 0% vs 90%, and 60% with estimated poses.
- Idea for us: give the final seat move a stop condition and a small search. The single biggest documented jump
  on insertion. [read]
- Mapping to UR12e joint position control: use joint tracking error (or MuJoCo contact force in the twin and joint
  current or effort on the real arm, if the observation exposes it) as the force signal. [inference]

### Learning a Thousand Tasks in a Day (MT3)
arXiv 2511.10110, Nov 2025, Sci. Robot. 10 eadv7594. https://arxiv.org/abs/2511.10110 [read, abstract only]
- Covered on RoboPapers ep. 94.
- Method: split each task into alignment (pose estimation) and interaction (replay the demo's motion relative to
  the object). Retrieval beat behaviour cloning for both phases.
- Results (authors' own):
  - About 10x data efficiency below 10 demos per task.
  - 1,000 tasks taught in under 24 h of demonstrator time.
  - 3,450 + 2,200 real rollouts.
- Idea for us: confirms our split (perceive pose, then run a fixed object-relative seat motion). Keep the seat
  motion object-relative and identical across tasks. Only alignment should vary. [inference]

### Digital cousins (ACDC)
arXiv 2410.07408, Oct 2024, CoRL 2024. https://arxiv.org/abs/2410.07408 [read, abstract]
- Method: train on a set of similar sim scenes instead of one exact twin.
- Result (authors' own): 90% zero-shot sim-to-real for policies trained on cousins vs 25% for twin-trained.
- Idea for us: do not plan on a single perceived twin when perception is unsure. Plan on the top-2 size or pose
  hypotheses. Pick a grasp that works for both, or a cheap action that tells them apart. [inference]

### Code-agent benchmarks, VLA vs code
- CaP-X / CaP-Gym, arXiv 2603.22435, 2026. https://arxiv.org/html/2603.22435 [agent read first half; not
  re-read by me]
  - Under instruction perturbation on LIBERO-PRO, pi0.5 drops to 0.00-0.01 while the code agent keeps 0.14-0.18.
  - Under position perturbation, pi0.5 is sometimes better (libero-goal 0.38 vs 0.26).
  - Supports a modular policy for unseen instruction wording. Hidden tasks are 75% of our score.
- OmniManip, arXiv 2501.03841, Jan 2025 [agent]. Closed loop that renders the planned interaction and has a VLM
  check it before executing.
  - Idea: render-and-compare without the VLM (see change 2).
- ReKep, arXiv 2409.01652, Sep 2024 [agent]. VLM-written keypoint constraints. Real-arm success 44.3% with
  generated constraints vs 10% for VoxPoser.
  - Needs a VLM at runtime: skip.
- Visual peg-in-hole, arXiv 2205.04297 [agent]: segmentation net plus a sim-trained controller, 10/10 real
  insertions; only the segmenter was retrained on real data.
- Sub-mm seam filling with one RGB camera, arXiv 2204.07776 [agent]: vision-only sub-mm alignment.
  - Both support visual servoing on the wrist camera just above the hole.

### RoboPapers and curated lists
- RoboPapers is a podcast plus Substack (https://robopapers.substack.com) by Chris Paxton and Michael Cho, about
  94 episodes. [agent read the Substack page]
- No episode on insertion or code-as-policy was found. Relevant titles: #94 MT3 (above), #62 PolaRiS (real-to-sim
  policy evaluation), #63 NovaFlow. [agent, titles only]
- No maintained "awesome" list for code-as-policy or assembly was found in this pass.

## Ranked "change this in our policy"
Gain is for hidden-task sim score unless noted. Hours are for one person.

| # | Change | Evidence | Gain | Hours | Risk |
|---|---|---|---|---|---|
| 1 | Force-stopped, compliant final seat: descend in small steps, stop when twin contact force or joint tracking error passes a threshold, back off 1-2 mm, small lateral or spiral search (radius about 1-2 mm), retry up to N times, then release. Same code on the real arm, using joint effort or tracking error. | GenCHiP 0 to 80-90% on star and connector; AGP failures were insertion misalignment | High (insertion is a named weak spot) | 3-4 | Medium: thresholds need a sweep in the twin; adds seconds per seat (time term) |
| 2 | Render-and-compare size and pose check: for each part, render the twin from the real camera poses with each candidate size (M16/M24/M30, M24/M30/M36), take IoU with the segmenter's mask in all 3 cameras, pick the best, and log the margin. Use the same render after each place to check the seat against the observed image. | AMP1: scene model checked against images every motion; text-only input fell to 36.8%; OmniManip render-then-check | High for size classification | 3-4 | Low: MuJoCo renders are milliseconds; needs exact camera extrinsics in the twin |
| 3 | Joint size assignment: classify all parts at once, with Hungarian assignment over the size likelihoods, constrained by the inventory implied by the goal images and the instruction (counts per type and size). One uncertain part is fixed by the others. | Object-matching literature [agent]; standard [inference] | Medium-high | 1-2 | Low |
| 4 | Close second look before grasping an uncertain part: if the size margin from 2/3 is small, hover the wrist camera low over it and re-measure. Metric scale comes from the calibrated camera at a known height (AGP ray-plane method). | AMP1: overview misjudged heights 2 vs 5 cm and box sizes 34 vs 42 cm; AGP ray-plane plus triangulation | Medium | 2 | Low; costs about 1 s per uncertain part |
| 5 | Verify then retry after each place: re-survey (cheap view), compare part poses with the expected twin state, and if a part is off by more than tolerance, re-grasp and re-seat; if dropped, re-plan from the new scene. | AMP1 real-arm 87.0% to 96.3% from error recovery; diagnosed failures in 39% of episodes | High for finishing rate (unfinished scores under 15) | 2-3 | Medium: false alarms waste time; tune the tolerance |
| 6 | Gripper-width check after grasp: read the Robotiq finger position once closed and compare with the expected width per size (shank vs nut across-flats differ by several mm). Re-classify if it mismatches. | [inference]; AMP1 checks outcomes with sensor readings | Medium for size; also the real arm | 1 | Low if the 2F-140 position is in the joint state; the Isaac or MuJoCo gripper can be flaky |
| 7 | Top-2 hypothesis planning ("cousins"): when size or pose is unsure after 2-4, choose a grasp and approach valid for both, and let 6 or the seat-search outcome settle it. | ACDC 90% vs 25% | Low-medium | 2-3 | Medium complexity; do last |
| 8 | Offline practice loop (development time, not inference): run the full policy over many random hidden-like compositions in the organisers' engine and log failures by stage. Fix the expert and thresholds from the log (AMP1 "memory" applied to us). | AMP1 memory 26.4 to 84.1% on RoboDojo; MT3 alignment and interaction split | High, compounding | Ongoing, 1 h to set up | Low |

Suggested order: 8 (starts the failure log, cheap), 3, 2, 1, 5, 6, 4, 7. Changes 1 and 2 can run in parallel on two
people.

## What not to bother with now
- **Any LLM or VLM at inference** (AMP1, AGP, ReKep, VoxPoser, OmniManip as published): scoring is offline, and
  their reasoning takes minutes per task (AMP1 211 s average real-arm reasoning, AGP 37 min). Copy their loops,
  not the model.
- **Fine-tuning a VLA in the remaining hours** as the main policy: the best VLA reaches 49.2% on RoboLab-120, and
  pi0.5 collapses under instruction rewording on LIBERO-PRO. Hidden tasks reward the modular route.
- **RL insertion policies (AutoMate, IndustReal style)**: strong (AutoMate 84.5% real zero-shot generalist
  [agent]), but days of training. Change 1 gets most of the insertion gain for hours.
- **FoundationPose or other large pose models**: not in the image's package list. Our parts are few and known, so
  render-and-compare against our own CAD in MuJoCo (change 2) covers the same need.
- **Learned force or tactile models**: no tactile sensor. Thresholds on effort or tracking error suffice.

## Open checks for the team
- [CHECK] Does the observation include joint effort or current, or only positions? This decides how change 1 senses
  contact on the real arm. Tracking error from commanded vs measured position is the fallback.
- [CHECK] Are the camera extrinsics and intrinsics given exactly, so the twin renders match the real views
  (needed by change 2)?
- [CHECK] Is the Robotiq finger position in the state vector (needed by change 6)?
