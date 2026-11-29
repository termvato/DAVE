# Competitor intelligence: Reality Check, Saturday 28 Nov 2026 (sweep 17:30 to 18:15 UTC)

Read-only sweep of public Hugging Face repos (API listings, model cards, configs, commit histories; no weight
downloads) and of the public GitHub repos those cards point to (anonymous shallow clones, never executed).
Nothing was posted, liked or logged in to. Labels: **[read]** = seen on the page, in a file or in a commit message;
**[inference]** = my reading, not checked. Scores quoted from rival repos are their own claims. Times are UTC
(= London). Earlier team notes (up to about 16:00) are in `tracks/D_eval/intel/rivals.md`; this file repeats only
what is needed to stand alone and adds what is new.

Raw material: `tmp/competitors/dl/` (Hugging Face listings and small files), `tmp/competitors/gh/` (clones),
`tmp/competitors/extra.txt` (dataset aggregates), `tmp/competitors/scripts/` (the sweep scripts).

## 1. Takeaway

- **Good news: we lead (79.89 at the last pasted leaderboard) and no learned policy is anywhere near.** The best
  learned entry found is 6.88 on the leaderboard (digital-twins SmolVLA). Real-data-only fine-tunes of pi0.5, pi0
  and SmolVLA score 0 to 0.03 in sim, confirmed by three teams independently [read].
- **The threat is other camera + scripted stacks, and one is about to pass us.** "botanical mews" (67.01 on the
  board) has a newer build that scores 93.4 on public tasks and 87.6 on 33 hidden-style variants in their own
  judge-image harness, 270/280 episodes, 0 protective stops [read, verified first-hand in their
  `docs/team_bench.md`]. Their harness gave 81.0 where the judged tool gave 84.94 for the previous build [read], so
  it is not inflated on public tasks; the previous build benched 77.5 on variants and scored 67.01 officially, so
  the variants are easier than the real hidden tasks by roughly 10 points [inference]. Expect them at 75 to 88.
- **Everyone serious has converged on the same recipe**: learned keypoint or YOLO-pose perception trained on engine
  renders, a rule parser for the instruction, inverse kinematics, per-pose skills, verification and retry. The
  differences that still decide rank: bolt-in-hole precision, speed on two-part fixture tasks (rivals take 930 to
  1,000 of 1,200 steps), washer stacking, decoy rejection, protective stops, parser coverage of odd phrasings.
- **Hidden tasks, best public evidence**: seven goal kinds (tray, stand in tray, hole, pocket, washer over a bore,
  bolt through washer, washer on bolt), seats that are not the part's own size, ordering, exclusions, size words
  (smaller, larger, median), up to 2 decoys. See section 6.

## 2. Ranked list: who is dangerous and why

Leaderboard as pasted by the team (`tracks/D_eval/intel/leaderboard_log.md`, last row): DAVE 79.89, "Team" 77.30,
"botanical mews" 67.01, "Stephen's children" 56.12, organisers 55.26. "Claude, make no mistakes" was 54.64 earlier.

| rank | team (accounts) | why dangerous | evidence |
|---|---|---|---|
| 1 | **botanical mews** = GitHub [krishnanefx/reality-check-hack-2026](https://github.com/krishnanefx/reality-check-hack-2026) + fork [cheongbowen07/reality-check-hack-2026](https://github.com/cheongbowen07/reality-check-hack-2026); Hugging Face [Stanleyhoo1/rc-scripted](https://huggingface.co/Stanleyhoo1/rc-scripted), [Krishnan231/reality-check-policy](https://huggingface.co/Krishnan231/reality-check-policy) | Fastest improver. Candidate build 93.4 public / 87.6 variants, 0 protective stops. Benchmarks every build on 35 tasks x 8 seeds in the judge image and fixes a ranked failure list within the hour. Four people, each with Claude Code and Devin. | [read] team name in `CHALLENGE.md:48`; `docs/team_bench.md` (branch `isaac-flux-pipeline`); 7 controller commits 16:39 to 17:32 |
| 2 | **tng4480** (probably "Team", 77.30 [inference]) GitHub [tng4480/kestrel-loop](https://github.com/tng4480/kestrel-loop), Hugging Face [tng4480/kestrel-loop](https://huggingface.co/tng4480/kestrel-loop) | Most complete and most robust public stack: touch-based decoy check, 6 verification rounds, the best protective-stop governor seen, all seven goal kinds. 4 submissions (13:46, 14:20, 16:57, 17:30). Private dev repo with issues up to #86. | [read] commit log, `ghost/fastener_safety.py`, `ghost/fastener_teacher.py`, `ghost/planner.py` |
| 3 | **nibagon / Shawn404** GitHub [nibagon/starter](https://github.com/nibagon/starter), Hugging Face [nibagon/rc-modular-perception](https://huggingface.co/nibagon/rc-modular-perception), [Shawn404/realitycheck-policy](https://huggingface.co/Shawn404/realitycheck-policy) | Two scripted policies (random-forest masks + geometry; YOLO11s-pose + rule planner), a 452-task self-written evaluation set, goal images compared with catalogue poses. No score recorded. | [read] branches `tryout`, `modular-perception-policy`, `eval-scenes-v2` |
| 4 | **"robot go brrrr"** GitHub [snowcodeer/realitycheck-policy](https://github.com/snowcodeer/realitycheck-policy), [keanucz/realitycheck-policy](https://github.com/keanucz/realitycheck-policy); Hugging Face [nfc22/realitycheck-policy](https://huggingface.co/nfc22/realitycheck-policy) | YOLO11s-seg parts + YOLO11s-pose fixture (11 keypoints; yaw error p90 9.8 down to 1.9 deg after training on judging-limit variation). Covers the hidden-style skills. Weak: open loop per goal, no seat verification, no retry, no on-edge nut. | [read] Hugging Face commit 17:01; `policy/rc_v1/policy.py` |
| 5 | **Team Astro** = GitHub [FHL-08/reality_check_brain](https://github.com/FHL-08/reality_check_brain) + [FHL-08/reality_check_learn](https://github.com/FHL-08/reality_check_learn); Hugging Face azarath-faisal and king1atilade (Faisal, Zeus, Jack Marshall) | Largest volume of work and data (3,953 scripted sim demos over 23 tasks, 1,002 "brain" demos, a DAgger round, four stacks), but weak officially: best known total 23.42 (#45), then 19.43 (#89). Local public 12/12 at 93.14 for the scripted "brain". Spread thin. | [read] `variant_suite/leaderboard.py` (learn, commit before 81e4abe), brain README, dataset cards |
| 6 | **Hajuj / JobSeekers** GitHub [Hajuj/rc-dev](https://github.com/Hajuj/rc-dev), Hugging Face [JobSeekers/rc-policy-weights](https://huggingface.co/JobSeekers/rc-policy-weights) | Best process and tooling (arena gate with confidence intervals, goal-image reader at 98.2 % exact on unseen phrasings, fixture net at 0.57 mm p95), about 2,000 dollars of Modal, Devin orchestrator. Policy still weak: official best 0.00 before 17:31, candidate completes 31/186 locally, bolt to hole unsupported. Could jump late. | [read] `BOARD.md`, `arena/ARCH_LEADERBOARD.md`, Hugging Face cards |
| 7 | **tomandethan** GitHub [Harrishayy/rc-policy](https://github.com/Harrishayy/rc-policy), Hugging Face [tomandethan-rc/rc-policy](https://huggingface.co/tomandethan-rc/rc-policy) | Dropped pi0.5 for a 2,700-line scripted camera stack at 16:44 (wrist silhouette fitting, parser, insertion skills). Could be one of the 54 to 67 rows [inference]. | [read] manifest switch in the 16:44 snapshot |
| 8 | **londrwus** GitHub [londrwus/tabletop-ctrl-7a03](https://github.com/londrwus/tabletop-ctrl-7a03) | Anonymised 15,900-line stack with the only full goal-image parser seen and in-hand pose tracking. Public snapshot (14:29) predates the 0.6 m/s protective stop, current state unknown. | [read] `perception/goal_parse.py` |
| 9 | EddieSemenov [cre-a-team-policy](https://github.com/EddieSemenov/cre-a-team-policy) (colour thresholds, no weights, v9 at 17:21, slow 0.32 m/s, picks the largest candidate so decoys hurt); abyyworld "Sim2Real Squad" [sim2real-squad-policy](https://github.com/abyyworld/sim2real-squad-policy) (tray 10/10 at 102.8, fixture 3/10); digital-twins scripted pivot (branch `salvina/ik-perception`, not a candidate yet) | Mid-table. | [read] |
| 10 | Learned-policy teams (section 4) | Not a threat by Sunday noon unless they submit their scripted expert instead. | [read] |

Not competitors: **w3joe**, lucasucal / lucaslim, shashankdurgad are organiser accounts (section 5).
Unrelated: `Autism-Skill-Issue/pi05-lora-napkin-*` (napkin folding on a UR12e trade-show cell, openpi, uploaded 26
to 28 Nov, no Reality Check link) [read: names and tags only]; `SaPi1/hackathon-scripts` (a French translation
LoRA hackathon) [read]; `prehj/c3-rc16k-base` (LIBERO work) [read: sibling repo names].

## 3. Per team, what was read

### botanical mews (Stanley Hoo, Krishnan, Yubo Wang, Bowen Cheong) [read unless marked]
- Submitted stack: `policy.scripted_policy:RCScriptedPolicy` (branch `stanley/sim-data`). One CenterNet-style
  keypoint net on all three cameras: 13 part classes (clutter sizes are separate classes), bolt head and tip, 16
  fixture keypoints, height, nut yaw as cos/sin of 6 phi, pose class. Weights history on
  [Stanleyhoo1/rc-scripted](https://huggingface.co/Stanleyhoo1/rc-scripted): ResNet-34 10k iterations (14:39), 20k
  (15:38), ConvNeXt-tiny v3 trained on 220,078 views, batch 32, 12,000 iterations (16:10).
- Side-camera jitter solved jointly with the fixture pose; wrist camera refines part and fixture mid-episode.
- Goal: regex parser only, goal images not used. 896/896 on their own phrasing pools.
- Control: their privileged expert (1,495 lines) run on estimated poses, MuJoCo inverse kinematics, 16-action
  chunks cut at sync points, 2 retries with re-planning, flange capped at 0.48 m/s, joint step 0.045 rad.
- Real arm: `perception/domain.pt`, a MobileNetV3-small real-versus-sim classifier (real recall 0.9985, 1 false
  positive in 1,680 sim images). When 2 or more cameras say real, the fixture is taken at its nominal pose and
  parts come from side cameras only, because the wrist camera model is about 5 cm off on the real cell.
- Per task for the candidate: tray about 104 points in 164 to 187 steps; washer on bolt 96.0 in 134 steps; nut to
  pocket 97 to 99; bolt to hole 78 to 87; bolt and nut to fixture 78 to 82 in 930 to 1,000 steps.
- Their own weak spots: washer over a bore 5/8 and 7/8; bolt through washer 5/8; "head-down" not parsed and
  "cover the M24 hole" sent to the M30 hole (fixed 16:51); standing-in-tray tasks run to 1,200 steps; fixture
  precision 57 to 65 %, "limited by bolt_m16x50 position".
- Second stack (Krishnan): Mask R-CNN ResNet-50-FPN v2 with keypoint and pose heads, 26,187 samples, 8,500
  iterations, batch 16 ([card](https://huggingface.co/Krishnan231/reality-check-policy)); 175/280, variants 56.8,
  7 protective stops, nuts never seated.
- Learned work: SmolVLA, pi0.5 (30,000 steps, batch 32) and FLUX 3 Action (4,000 steps, relative joints) pipelines
  exist; no success recorded anywhere; a watcher cancels FLUX training if still 0 successes.
- Red-team set: 32 hidden-style tasks (`docs/red_team_hidden_tasks.md`, branch `controller-safety-2`): median or
  extreme size selection, exclusions, wrong-size seats, 4-goal sorts, stacks, ordering.

### tng4480 / kestrel-loop (Tejas, Ian, Alex) [read unless marked]
- Weights: one 19.8 MB YOLO11s-pose detector `det_real_v3`, initialised from the organisers' public detector in
  [w3joe/rc-qwen-visionik-policy](https://huggingface.co/w3joe/rc-qwen-visionik-policy) (`perception/detector.pt`)
  and fine-tuned on engine renders ([NOTICE](https://huggingface.co/tng4480/kestrel-loop)). `cell.json` is
  `{"extends":"real"}`.
- Perception: vendored organiser multi-view classical vision plus the detector. Step-0 part error 1.4 to 6 mm by
  their measure; a single wrist re-look is noisier (3 to 8 mm), so it is used as a change detector only.
- Goal: rule grammar with typo correction, number words, materials, colours, "other", "all three", avoid clauses,
  explicit seat sizes. No VLM, no goal image.
- Order: holes, then pockets, then tray; a stacked part after its base; ordered tasks never skip ahead.
- Decoys: size check by touch (closed pad gap against a per-part table). Their comment: a decoy in a seat zeroes
  the repetition, a skipped goal only loses that goal.
- Safety: free moves 0.55 m/s, flange cap 0.50 m/s, a governor that backs the command off when stored servo error
  against a contact would exceed 0.6 m/s on release (they measured 1.2 m/s snaps).
- Real arm: gripper reading offset -0.05, an in-air gripper self-test to tell sim from real.
- Known weak spots from their comments: M30x100 bolt looping on lay-down and re-grasp (now capped at 2 tries);
  M12 nuts and M12/M16 washers were 0 from cameras before submission 4.

### Team Astro = FHL-08 + azarath-faisal + king1atilade [read unless marked]
- Official results they recorded (file later deleted from the repo):

| submission | tray | fixture | hidden 1 | hidden 2 | hidden 3 | hidden 4 | total |
|---|---|---|---|---|---|---|---|
| #28 pi0.5 v1sft | 0 | 0 | 0 | 0 | 0 | 0 | 0.00 |
| #45 scripted | 105.94 | 4.04 | 23.34 | 3.67 | 0 | 24.56 | 23.42 |
| #89 scripted | 104.16 | 42.65 | 1.12 | 0 | 0 | 4.62 | 19.43 |

  #110 (GoalFlow weights on the submit branch) went in at 17:31, no result recorded. Hidden scores fell between #45
  and #89 when protective stops became always on [inference].
- "Brain" stack ([weights](https://huggingface.co/azarath-faisal/reality-check-brain-weights)): CAD-silhouette
  fixture fit, goal-seat occupancy, Depth-Anything-V2-Small, Qwen3-VL-4B with numbered overlays for goal reading,
  skills with lay-flat-and-regrasp, spiral bore search, hex seating, a small "viability" transformer and link
  signed-distance fields for collision safety, flange cap 0.38 m/s. Local public mean 93.14 without the VLM and
  91.74 with it, so the VLM costs them points. Branches `submit-vlm` and `submit-novlm`.
- Learned versus scripted in the same harness (32 episodes): scripted 57.69 weighted and 21/32; GoalFlowVLA alone
  0.29 and 0/32; FLUX 3 Action LoRA 0.0. Their "Championship Hybrid" is the scripted policy with GoalFlow as fallback.
- Perception net ([king1atilade/rc-perception-v1](https://huggingface.co/king1atilade/rc-perception-v1)): ResNet-34
  + FPN, 33 keypoint heatmaps at 640x360, 128,000 synthetic frames; fused-episode recall 94 to 100 % per pose class.
- Hidden-task guesses: 12 predicted packs and a 40-task suite; they read the engine's task schema as allowing `on`,
  `pose: standing`, position words, decoys, order, and several scenes under one task id.
- Rule note: azarath's pi0.5 checkpoints and Isaac data were uploaded at 08:44, before the 12:00 start [read].

### Dexterous (vikkash27, Kazybekkh) and Sharpness V Diamond Sword [read]
- Dexterous: run #33 6.40, run #88 14.52 (tray 76.19, fixture 39.99, all hidden 0). Low threat.
- Sharpness V: pi0 on real data, 0/16 public repetitions, 5 above 150 N. No threat.

### Hajuj / JobSeekers (Matteo, Sean, Ricktho, Mohamad) [read unless marked]
- Hugging Face: [JobSeekers/rc-policy-weights](https://huggingface.co/JobSeekers/rc-policy-weights) holds
  (a) `perception/fixture`: ResNet-18 + FPN, 10 keypoints (3 bores, 3 pockets, 4 corners) with soft-argmax, input
  480x270, trained on 21k renders over 31 tasks x 4 rooms including `real_cell`; held-out 930 scenes: found 100 %,
  position median 0.19 mm, p95 0.57 mm, yaw p95 0.16 deg; (b) `goal_reader`: shared ResNet-18 over three
  (goal, live) image pairs at 640x360, 19.6 M parameters, from scratch on 44,800 random legal scenes; exact goal
  state 372/372 on proxy scenes and 143/156 on held-out tasks, no wrong reading at confidence 0.95 or more. It is
  a second opinion on the parser and never commands the arm.
- Also [JobSeekers/flux-droid-ur12e-lora](https://huggingface.co/JobSeekers/flux-droid-ur12e-lora): rank-16 LoRA on
  FLUX 3 Action DROID, 25 steps only (pilot), chunk 32, absolute joints, 4 denoising steps, lr 1.92e-4;
  datasets [b20-perception-labels](https://huggingface.co/datasets/JobSeekers/b20-perception-labels) (3,600
  scan episodes, 21,600 labelled JPEGs, 31 task names listed) and
  [b20-datagen-smoke](https://huggingface.co/datasets/JobSeekers/b20-datagen-smoke) (expert 64/100, 24 speed stops).
- Submissions: #38 13:59 starter 0.00; #93 16:15 a deliberate 60 GiB memory probe 0.00; #114 17:31 candidate,
  result pending. Candidate locally: 31/186 completions, 14.91 ranked points.
- Learned: ACT on 2,067 privileged demos over 16 tasks, goal images as extra cameras, step 8,000 of 40,000 at
  16:48, their own odds of beating scripted 25 to 35 %. FLUX 3 Action compiled: 631 ms per 16-action plan, 44 GiB.
- Rules intelligence from their board: dashboard "Run rules v7" say a 60 s `/act` budget per repetition, not 90 s
  [read, their claim; CHECK against the portal]; a failed run still uses the 60 min cooldown; the 150 N force
  limit is measured but not enforced in the judged sim.

### nibagon / Shawn404, "robot go brrrr", londrwus, EddieSemenov, abyyworld
See the table in section 2; details in the group reports summarised there. Extra facts [read]:
- nibagon and Shawn404 both publish the **fixed goal-camera pose** (`goal_camera.json`: `T_base_optical`, vertical
  field of view 61.1 deg, "fixed GOAL_ARM_Q pose in official training seed 100"). Goal views are taken from a
  known wrist pose, so goal-image parts can be located by geometry.
- nibagon claims the organisers judge one of the four repetitions of every task under a wider variation; their
  guess is fixture up to +-6 cm and +-35 deg, side cameras +-5 cm, up to 4 touching clutter parts
  [read, their claim; unverified].
- nibagon caps the flange at 0.44 m/s because they measured peaks of 1.0 to 1.2 x the commanded speed (0.57 at a
  cap of 0.50). tng4480 says within 3 %. The two disagree; our own measurement should settle it.
- Kazybek / vikkash27 ("Dexterous"): scripted VisionIK calibration only
  ([card](https://huggingface.co/Kazybek/dexterous-visionik-v1)): "calibrated on public bolt-to-tray seeds 0 and
  2. Washer and fixture insertion instructions hold. Hidden tasks are untested."

## 4. Learned-policy teams (all [read] unless marked)

| team | model | data | recipe visible in configs | best recorded score |
|---|---|---|---|---|
| digital-twins ([GitHub](https://github.com/neomatrix369/digital-twins), [weights](https://huggingface.co/digital-twins-rc/smolvla)) | SmolVLA | 82 real + 258 scripted sim tray demos | chained stages 1,500 + 3,000 + 1,500 + "clean1" 3,000 steps, batch 32, lr 1e-4 cosine, warmup 200, absolute actions, 640x360 padded to 512, 10 actions per call, flange cap 0.45 m/s | **leaderboard 6.88**; `bolt_to_tray` 2/4; everything else 0 |
| chewyingying12 ([GitHub](https://github.com/chewyingying12/reality-check-policy), [weights](https://huggingface.co/chewyingying12/reality-check-xvla)) | X-VLA 0.9B | real x5 + scripted sim over 36 task definitions | chunk 32, execute 16, bf16, lr 1e-4, checkpoint 4,000 | "public sim: 25.7 pts, 1/4" (Hugging Face commit message) |
| AshuMaths1729 ([GitHub](https://github.com/AshuMaths1729/reality-check-policy), [weights](https://huggingface.co/ashuMaths/reality-check-pi05)) | pi0.5 full fine-tune | 90 real | fp32 + bf16 autocast, batch 32, lr 2.5e-5, relative joints with absolute gripper, quantile normalisation, chunk 50 execute 16, 5,000 steps | 0.03 public mean |
| tomandethan ([weights](https://huggingface.co/tomandethan-rc/rc-policy)) | pi0.5 full fine-tune | real (+ some sim) | same recipe (AshuMaths copied it), step 1,000 uploaded 13:26 | none; pivoted to scripted 16:44 |
| Sharpness V Diamond Sword ([GitHub](https://github.com/Ice-Citron/Reality-Check-Hackathon), [Sahanave/rc-qwen-pi0-policy](https://github.com/Sahanave/rc-qwen-pi0-policy), [Sahana16 weights](https://huggingface.co/Sahana16/rc-qwen-pi0-weights), shng2025 matrix) | pi0 with frozen backbone; plus a matrix of ACT, SmolVLA, pi0.5, OpenVLA, MolmoAct2, GR00T N1.7, FLUX 3 Action | 90 to 93 real only | pi0: 3,000 steps, batch 8; matrix runs: 500 steps at batch 2 (ACT 8,406 and 16,812 steps at batch 8, lr 1e-5); weights later removed from the repos | 16 public repetitions, all 0.0 |
| jimmytyt28 ([weights](https://huggingface.co/jimmytyt28/rc-smolvla-v1-plain-10k), [data](https://huggingface.co/datasets/jimmytyt28/rc-train-v1)) | SmolVLA | 66 real episodes (curated subset), instruction paraphrasing p 0.5 | 10,000 steps, batch 64, absolute actions | none |
| komiljon123 ([weights](https://huggingface.co/komiljon123/rc-smolvla-kickoff)), Stanleyhoo1 [rc-smolvla](https://huggingface.co/Stanleyhoo1/rc-smolvla), ashuMaths [smolvla](https://huggingface.co/ashuMaths/reality-check-smolvla) | SmolVLA | real only | 10,000 to 20,000 steps, batch 32, lr 1e-4, stock settings (vision frozen, expert only) | none |
| FHL-08 / azarath-faisal ([pi0.5](https://huggingface.co/azarath-faisal/reality-check-ur12e-pi05), [GoalFlow](https://huggingface.co/azarath-faisal/reality-check-ur12e-goalflow), [FLUX 3](https://huggingface.co/azarath-faisal/reality-check-ur12e-flux3)) | pi0.5 with 4 images incl. goal and end-effector deltas; GoalFlowVLA (35.7 M, DINOv2-small, 6 images, 12,000 steps, 92 sim + 90 real, 27 ms per call); FLUX 3 LoRA (chunk 16 so 75 calls x 0.96 s fit the budget) | own Isaac data 1,267 episodes uploaded 08:44, before the event start | see cards | own benchmark 14.15 / 3.70 / 2.26 total |
| king1atilade DAgger ([data](https://huggingface.co/datasets/king1atilade/rc-dagger-v1)) | that pi0.5 as student, scripted teacher, beta 0.5 | round 0: 3 episodes | | 1 tray success at 100.4; 2 fixture episodes ended in student protective stops (`plane:right`, `plane:left`) |

Pattern: real data alone gives zero in sim; sim demos from the current engine make the arm reach; coverage of
tasks in the sim data decides which tasks score; nobody has a learned policy above 26 points on public tasks.

Public sim-demo datasets that anyone (including us) can read:
- [w3joe/rc-public-sim-episodes](https://huggingface.co/datasets/w3joe/rc-public-sim-episodes) (organiser, 25 to
  26 Nov, 179 GB): 7,425 verified demos (2,841 `bolt_to_tray`, 4,584 `bolt_and_nut_to_fixture`) with goal image,
  state and joint-delta actions, engine commit 8651b1b; plus "skill v2", 1,000 skill-labelled episodes including
  200 grasp-recovery demos. Caution: recorded before the 28 Nov engine change (wrist camera turned 157.5 deg,
  pedestal), so images do not match the judged sim [inference from the pack's KNOWN-ISSUES].
- [king1atilade/rc-mujoco-demos-v1](https://huggingface.co/datasets/king1atilade/rc-mujoco-demos-v1) (team Astro,
  77 GB, MIT): 3,953 successful scripted episodes, 1.01 M frames, 23 tasks, current engine, public profile,
  commanded-target actions. Expert success from the first 60 shards: tray tasks 95 to 100 %, nut to pocket 85 to
  100 %, bolt to hole 60 to 72 %, standing bolt in tray 60 to 70 %, washer on bolt 49/50, two bolts to holes 41/44.
- [mc2722/rc-sim-mimicgen](https://huggingface.co/datasets/mc2722/rc-sim-mimicgen) (475 episodes made
  MimicGen-style from the real human demos, success-filtered) and
  [rc-sim-custom](https://huggingface.co/datasets/mc2722/rc-sim-custom) (200 episodes each for 3 bolt-to-hole, 3
  nut-to-pocket, washer-over-hole; 50 two-parts-to-tray),
  [rc-sim-bolt_to_tray](https://huggingface.co/datasets/mc2722/rc-sim-bolt_to_tray) (500),
  [rc-sim-bolt_and_nut_to_fixture](https://huggingface.co/datasets/mc2722/rc-sim-bolt_and_nut_to_fixture) (500).
  Team unknown.
- [PinkyyyC/reality-check-sim-mixed](https://huggingface.co/datasets/PinkyyyC/reality-check-sim-mixed): 521
  episodes, 191,756 frames, 158 instruction strings, real + scripted sim under widened variation, **with goal views
  as three extra cameras** and truthful instruction rewrites. Team unknown.
- [HiPeople/rc-expert-sim](https://huggingface.co/datasets/HiPeople/rc-expert-sim): 24.5 GB, 1,217 files, gated
  (manual approval), not read.
- [RA-1-618/reality-check-m1-bolt-to-tray](https://huggingface.co/datasets/RA-1-618/reality-check-m1-bolt-to-tray):
  20 expert episodes, M30 bolt to tray, 135 to 167 steps, scores 103 to 107. Team unknown.

## 5. Organiser accounts

- [w3joe/rc-qwen-visionik-policy](https://huggingface.co/w3joe/rc-qwen-visionik-policy) (now public) and
  [GitHub](https://github.com/w3joe/rc-qwen-visionik-policy): reference policy. Stock Qwen3-VL-8B plans once per
  episode from instruction + goal and camera images; classical vision; damped-least-squares inverse kinematics;
  "placement-v2" finisher. Nothing trained. Judged: 16/24, runner total 0.672, engine-v2 points 46.4 to 66.5.
  Per task: `bolt_to_tray` 4/4 in 113 steps; `bolt_and_nut_to_fixture` 3/4 in 682 steps; hidden_1 4/4 in 431
  steps; hidden_2 2/4 in 637; hidden_3 3/4 in 396; hidden_4 0/4 (step limit every time). Planner call 3.3 to
  4.8 s, per-step 2.5 ms, 19.6 GiB. This is the "organisers 55.26" row [inference].
- The same Hugging Face repo gained a **YOLO11s-pose part and fixture detector** (27 Nov) that was "retrained for
  the real-arm cell: grey PLA parts, cyan fixture, calibrated cameras" on 28 Nov 05:25 [read: commit message].
  14 classes, keypoints for bolt axis, nut and washer axes, 6 fixture seats. AGPL-3.0. tng4480 start from it.
- [w3joe/reality-check-dataset](https://huggingface.co/datasets/w3joe/reality-check-dataset): now 90 episodes,
  22,410 frames (3 removed at 10:23; a hand-guiding audit is pending and may remove more).
- [lucasucal/reality-check-contestants](https://github.com/lucasucal/reality-check-contestants): the pack.
  shashankdurgad `rc-e2e-*` and lucaslim `rc-mock-*` are end-to-end test fixtures.

## 6. Hidden tasks: what the public evidence says

- Engine-side goal kinds, per nibagon's reading of the task format: tray, stand, hole, pocket, ring (washer over a
  bore), through (bolt through washer), on_bolt [read, their claim].
- Organiser's own judged run: hidden_1 solved 4/4 in 431 steps and hidden_3 3/4 in 396 steps (single-part seat
  tasks by length [inference]); hidden_2 2/4 at 637 steps (two-part [inference]); hidden_4 0/4 (something the
  27 Nov reference could not do: a washer stack, a standing bolt or a mismatched seat [inference]).
- Task names rivals train for: JobSeekers list 29 `ex_*` tasks (for example `ex_bolt_through_washer`,
  `ex_washer_on_standing_bolt`, `ex_washer_over_bore_m30`, `ex_bolt_standing_in_tray`, `ex_two_bolts_ordered`,
  `ex_bolt_m30_to_tray_decoy`, `ex_larger_nut_to_pocket`, `ex_smaller_bolt_and_nut`); Astro's 23 tasks; botanical
  mews' 33 variants and 32 red-team tasks; nibagon's 452.
- Organiser reference after its judged run [read: commit messages on all branches of
  [w3joe/rc-qwen-visionik-policy](https://github.com/w3joe/rc-qwen-visionik-policy)]: size-parametric nuts for M24
  and M36 with decoy exclusion ("T2", "T6"); ordered goals "T3 (nut first, then bolt)" with M24/M30 bolts; washer to
  a bore plus bolt through washer, and washer onto a standing bolt; leaning bolts. The planner prompt lists
  destinations `tray`, `bore_*`, `hex_*`, `on:Pk`, `next_to:Pk`, `next_to:tray` and tags "smallest/largest",
  "nearest/farthest from the tray". The judged stack only had tray, M16 bolt to hole and M30 nut to pocket.
- Pack rules [read: `contestants/RULES.md`]: Q is the worst measurement over every part and the whole success hold;
  time counts through the end of the hold; ordered tasks count only placements made in order; unfinished scores
  15/n per placement made plus up to 4.29/n for distance closed; hidden tasks use "parts no public task uses" and
  "may tell parts apart by size alone"; "Some judged repetitions vary the scene more than the public ranges"
  (this supports nibagon's wider-variation claim in kind, not in numbers).
- **Best reconstruction [inference, all four]**: hidden 1 and hidden 3 = one part into its own seat, chosen by size
  among decoys (solved 4/4 and 3/4 in about 400 steps by a three-skill stack); hidden 2 = two placements, probably
  ordered (2/4 at 637 steps; the "T3" commit); hidden 4 = washer stacking (0/4 before the organiser had any washer
  skill, written the next morning; botanical mews' 67.01 fits three hidden tasks near 80 and one near 0 while their
  code was 0/16 on washer over a bore). Lower confidence: bolt standing in the tray, "next to" placements. The
  judged run predates the event, so the set may have changed. Check: line our own per-hidden scores up against
  Astro's (#45: 23.34, 3.67, 0, 24.56) and against this guess.
- Organiser reference today (branch `v4-engine`, 15:45 to 17:22): flange cap 0.42 m/s, 25 mm box margin, 0.045 rad
  J1/J3 margin, slipped-washer carry recheck. Real cell: auto-detected from proprioception, gripper reading scaled
  by 0.695, `ee_pos` recomputed by forward kinematics (the real one carries a 151.3 mm tool offset), camera
  extrinsics refit from 48.7 mm to 4.6 mm error. These real-cell facts matter if we reach the final.

## 7. Distribution of approaches (accounts with event activity, about 35 teams seen)

| approach | count | who |
|---|---|---|
| Camera perception + scripted skills + inverse kinematics (submitted or main line) | 11 | botanical mews, tng4480, nibagon/Shawn404, robot go brrrr, londrwus, EddieSemenov, abyyworld, tomandethan (since 16:44), Dexterous, FHL-08 brain, Hajuj/JobSeekers; digital-twins moving there |
| of which learned perception | 7 | YOLO11 (tng4480, nibagon, robot go brrrr), keypoint CNN (botanical mews, JobSeekers, Astro), Mask R-CNN (Krishnan) |
| of which classical only | 4 | EddieSemenov, abyyworld, Shawn404 forest masks, Dexterous |
| SmolVLA | 7 | digital-twins, jimmytyt28, komiljon123, ashuMaths, Stanleyhoo1 (dropped), CHANCHIPUI/Martin2115 (mock), nibagon (base only) |
| pi0.5 | 5 | ashuMaths, tomandethan (dropped), FHL-08/azarath, king1atilade (copy), botanical mews (side track); cheongbowen07 stock upload |
| pi0 + VLM planner | 1 | Sahana (planner disabled for judging) |
| FLUX 3 Action | 4 pilots | JobSeekers LoRA, azarath, shng2025 base copy, botanical mews; hz1919810 name only |
| X-VLA | 1 | chewyingying12 |
| ACT | 2 | shng2025 matrix, JobSeekers (in training) |
| GR00T, OpenVLA, MolmoAct2 | 1 | shng2025 matrix only (500 steps each) |
| VLM planner at judge time | 2 | organiser reference (Qwen3-VL-8B), FHL-08 brain (Qwen3-VL-4B, also a no-VLM branch) |
| Starter or packaging check only | 8+ | mhagog, HiPeople, hz1919810, fulkast (realityteampluto), HanshangZhu, lukaschudy, Krishnan231/rc-baseline, jimmytyt28/rc-example-policy |

## 8. Ideas worth copying or countering, tied to the repo

Top five first.

1. **Head press after a bolt drop, and bolts first** (botanical mews, `datagen/expert.py` `_press_head`,
   `policy/scripted_policy.py` `_bolts_first`, commits ddd623c and 26c070a): press the bolt head 1.5 mm at
   0.015 m/s with closed fingertips; tilt falls from 1.4 to 1.8 deg down to 0.15 to 0.7 and precision reaches 1.0
   on 7/8 seeds. Do bolts before nuts when no order is given, because the press must land before the success hold.
   This is the same `bolt_m16x50` precision limit our notes describe.
2. **Contact snap governor** (tng4480, `ghost/fastener_safety.py` `govern`, `snap_speed`, `contact_excess`): back
   the command off when the stored servo error against a contact would release above 0.6 m/s. Protective stops end
   the repetition in the new engine (digital-twins lost 3/4 fixture repetitions to them; king1atilade's DAgger log
   shows `plane:left/right` stops). Also measure our real flange overshoot: nibagon says up to 1.2 x and caps at
   0.44 m/s, tng4480 says 3 % and caps at 0.50.
3. **Decoy rejection by touch** (tng4480, `ghost/fastener_teacher.py` `TOUCH_GAP`, `touch_mismatch`): compare the
   closed pad gap with the expected part width before carrying; skip the goal rather than seat a decoy, since a
   decoy in a goal seat zeroes the repetition.
4. **Goal-image reader as a second opinion on the parser** (JobSeekers, `policy/learned/goal_net.py`,
   [card](https://huggingface.co/JobSeekers/rc-policy-weights)): a small CNN over (goal, live) pairs from three
   views, trained on 44,800 random legal scenes, overrides the parser only above 0.95 confidence; exact task
   reading on unseen phrasings rose from 83.7 % to 98.2 %. tng4480 and botanical mews use no goal image at all, so
   this is where hidden-task robustness can be bought. The goal camera pose is fixed and public (nibagon,
   Shawn404 `goal_camera.json`), so a geometric version is also possible.
5. **Speed on fixture tasks and stacks** (botanical mews): push a standing bolt over with closed fingers (about
   120 steps instead of 290, `RC_PUSH_TOPPLE`), choose the drop pose with the least wrist-3 turn (a turn of pi
   costs about 70 steps, commit 5ababfa), two-phase descents, 16-action chunks cut at sync points. Their targets
   to beat: tray 164 steps, washer on bolt 134 steps, two-part fixture 930 to 1,000 steps.

Further ideas:

6. **Real-cell facts from the organiser's own port** (w3joe `vlm_local/classical/cell.py`
   `detect_real_cell_from_obs`, commit bb380b3): gripper reading x 0.695, `ee_pos` has a 151.3 mm tool offset on the
   real arm, camera extrinsics differ by about 5 cm from nominal. Any policy that trusts `ee_pos` or nominal
   cameras will be off on the real cell.
6b. **Real-versus-sim switch for the final** (botanical mews, `policy/perception/estimator.py` line 525,
   `perception/domain.pt`): detect the real cell and fall back to nominal fixture pose and side cameras; tng4480
   use a gripper self-test and a -0.05 gripper reading offset. The organiser's real-cell detector
   ([w3joe](https://huggingface.co/w3joe/rc-qwen-visionik-policy), `perception/detector.pt`, AGPL-3.0) is a free
   cross-check for real-look perception; king1atilade publish a 200-frame real-look test set with ground truth
   ([rc-reallook-test-v1](https://huggingface.co/datasets/king1atilade/rc-reallook-test-v1)).
7. **Washer release over a bore** (botanical mews, commits 419cba4 and c25fbd4): rest it 1 mm into the face,
   unclamp to washer width + 12 mm, step the inner pad 4 mm in, lift 1.5 cm, then open. A 4 mm press hurt.
8. **Parser stress set for free**: botanical mews' failing phrasings (`docs/team_bench.md`), their 32 red-team
   tasks, nibagon's mismatched-seat and "both / all three" packs (branch `eval-scenes-v2`), JobSeekers' 13
   held-out tasks (`ho_bolt_m24_to_bore_m30`, `ho_nut_m24_to_hex_m36`).
9. **Wide-variation repetition**: test at fixture +-6 cm / +-35 deg and cameras +-5 cm (nibagon's guess);
   "robot go brrrr" cut fixture yaw error p90 from 9.8 to 1.9 deg by training on judging-limit variation.
10. **Side cameras need per-episode calibration** (king1atilade `eval_heldout.json`): recall with nominal side
    camera poses 33 to 52 % (left) and 70 to 87 % (right), against 96 to 100 % once the cameras self-calibrate from
    robot and fixture points.
11. **Judge-image bench as the gate** (botanical mews `modal_app/team_bench.py`; Hajuj `tools/eval/arena.py`):
    35 tasks x 8 seeds per build, per-task steps, protective stops and budget. Hajuj's memory probe showed 64.2 GiB
    peak without failure.
12. **If a learned track is still wanted**: only sim demos from the current engine help; cap flange speed in the
    demos (digital-twins excluded 32 demos above 0.6 m/s); scale the gripper command by 1.25 at inference (real
    open is 0.8, sim 1.0); keep the tracked target within 0.25 rad of measured joints (tomandethan `LEAK_GAP`).
    The ceiling is the scripted expert that made the data, so the direct scripted submission wins this weekend.

Counter-moves: botanical mews and tng4480 both ignore the goal image and rely on regex or grammar parsers, so
unusual phrasings and tasks that only the goal image disambiguates are where we can keep a margin; both take about
950 steps on two-part fixture tasks, so each halving there is worth about 10 points x precision on 1 public and
probably 1 to 2 hidden tasks.

## 9. What could not be determined

- Who "Team" (77.30), "Stephen's children" (56.12) and "Claude, make no mistakes" (54.64) are. No repo names them
  [read: grep over all clones]. tng4480 as "Team" is an inference from timing and strength only.
- Whether botanical mews' candidate was submitted at 16:37 and what it scored officially.
- Official per-hidden-task numbers for the top rivals. Only Astro (weak) and Dexterous recorded theirs.
- tng4480's private dev repo, tomandethan's private work repo, Shawn404's code, HiPeople's gated dataset, and the
  teams behind mc2722, PinkyyyC, RA-1-618, jimmytyt28, komiljon123, mhagog, hz1919810.
- Whether the judged `/act` budget is 60 s (Hajuj's reading of "Run rules v7") or 90 s (pack). [CHECK] on the portal.
- Whether one repetition in four really uses wider variation (nibagon's claim).
- Public posts: two web searches found no public write-up, X thread or LinkedIn post about the event today
  [read: search results only; LinkedIn and X are mostly not indexed].
- Weights were not downloaded, so detector quality claims are the teams' own.
