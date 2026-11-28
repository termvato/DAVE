# Rival repos: Reality Check, London (first sweep Sat 28 Nov 2026, ~11:50 London)

Read-only sweep of public GitHub and Hugging Face. Tags: [read] = seen in the repo/model card/API; [inference] = my
reading, not checked. Scores quoted from rivals' READMEs are their own claims, not verified. The watcher
(`watch_rivals.py`) keeps this current; new items land in `rivals_log.md`.

## Headline

1. **A classical vision + IK stack already reports 16/24 judged episodes, including 3 of 4 hidden tasks solved at
   least sometimes.** `w3joe/rc-qwen-visionik-policy`: Qwen3-VL-8B plans once per episode (instruction + goal image ->
   ordered goal list), then pure-NumPy UR12e IK with colour/shape segmentation, multi-view triangulation, grasp check
   from proprioception and per-goal skills (tray, bolt -> hole, nut -> hex pocket). README claims runner total 0.672
   (engine-v1), v2 points 46-67, on the judged runner (2 public + 4 hidden tasks x 4 reps, H100) [read]. w3joe is an
   organiser: owns the event dataset, the organiser monorepo is `w3joe/reality-check` (private), and the real-arm
   GB10 "rc02" is "Joe's checkout" in whistlerobotics PR #7 [read]. So this is an organiser reference stack, not a
   competing team, and it was published before the event for anyone to reuse [inference]. Either way it sets the bar: scripted/IK gets most of the points; hidden_4 was 0/4 and
   hidden_2 2/4 for it [read].
2. **At least one real team (tng4480) has already submitted a scripted teacher + YOLO perception policy**, vendoring
   the w3joe perception code (Apache-2.0) [read]. HF weights are only a 20 MB YOLO11s-pose part detector [read].
3. **The pi0.5 crowd is weak so far.** FHL-08 / azarath-faisal pi0.5 checkpoints score 14.15 / 3.70 / 2.26 on their
   OWN Isaac benchmark (1/8 pass at best) [read], and another account (king1atilade) repackaged their v1 checkpoint
   for submission [read]. Those weights were trained before Saturday 12:00 on their own sim data (HF upload 08:44,
   train_summary shows 3500 steps) [read], which looks like it breaks the FAQ rule on pre-event policies [inference].
   Not our job to report; noted in case it comes up.

## Refresh 13:00 London: one line per rival (latest code read)

Format: approach | data | goal image | maturity | idea worth taking (idea only, no code).

- **krishnanefx/reality-check-hack-2026** (team, pushed 12:58) [read]: privileged scripted expert in the MuJoCo
  practice engine (true poses, damped-least-squares IK on the pinch point) -> record LeRobot v3 demos -> train SmolVLA.
  Expert claims 93/96 bolt_to_tray, 74/96 bolt_and_nut_to_fixture. Goal image: not used yet. Maturity: data
  generation + Hub upload, no trained policy yet. This is the closest rival to our plan. Ideas: washer "inside grip"
  (closed fingers into the hole, open against the rim, because the 2F-140 housings hit the table before the pads
  pinch a 5 mm part); small bolt grasped by the HEAD at 3.7 cm pinch height, then a slow quarter-turn to head-up;
  try 48 hand directions and keep the one IK reaches with the arm clear of the table; "set down first" for standing
  nuts / leaning bolts (pick, turn in air, lay flat, re-grasp; pushing them over failed); null-space pull to home
  posture keeps the elbow up; turn held parts at <= 0.03 rad/step or they fly out; retry up to 4 grasps if the part
  did not rise; release a bolt 6 mm above its seated height, nut 4 mm above the pocket top. Their plan: 2 pairs,
  big overnight run from 18:30, freeze 11:00 Sunday.
- **tng4480/reality-check-submission** (team, no change since 11:35) [read]: scripted teacher skills + YOLO11s-pose
  part detector + w3joe classical perception, joint deltas. Data: detector trained on sim images [inference]. Goal
  image: via the planner/goal parser in `ghost/goals.py` [inference from file name]. Maturity: SUBMITTED (11:35).
  Idea: a learned keypoint/pose detector feeding a scripted controller is a small (20 MB) and fast submission.
- **Shawn404/realitycheck-policy** (team, HF only, 12:22; GitHub repo not public) [read]: weights are
  `part_masks_v1`: an OpenCV random-forest pixel classifier ("trained from scratch") on official sim seeds 100-123
  of both public tasks, plus `goal_camera.json` (camera pose for the goal image, fovy 61.1, taken from GOAL_ARM_Q in
  training seed 100). So: classical segmentation -> scripted/IK [inference]. Goal image: they back-project it with
  the known goal camera pose to find target seats [inference]. Maturity: weights uploaded, likely submitted or about to
  be [inference]. Idea: the goal images come from a FIXED known camera pose, so goal-image parts can be located
  geometrically instead of learned.
- **FHL-08/reality_check_learn** (+ azarath-faisal HF, king1atilade HF; one team) [read]: pi0.5 on 4 images, own
  pre-event Isaac data; PR #1 (merged 12:10) adds `rc_entry:TeamPolicy` serving `ur12e_pi05_challenge_v1_sft`, plus
  an official-cell Isaac loader and a FLUX 3 pipeline. Goal image: one of the 4 inputs, with goal dropout 0.15.
  Maturity: submission path ready, probably SUBMITTED via king1atilade's HF repo [inference]. Ideas: `/act` never
  blocks on the model (inference runs in a thread, act answers with the last plan); refuse to serve if the tokenizer
  is missing instead of silently falling back; v13 rejects a class manifest without `schema_version: 3`
  (exit 70, `policy_schema_incompatible`).
- **lukaschudy/reality-check-policy** (team, 12:41) [read]: still scaffolding plus an AGENTS.md for Devin; plans pi0.5
  / FLUX 3 Action / GR00T. Data: none yet. Goal image: planned. Maturity: starter-level. Ideas from their notes:
  recompute `meta/stats.json` after trimming LeRobot v3 episodes and fill `q01`/`q99` before pi0.5 training; FLUX
  3 Action needs `natten >= 0.21.6` (the image ships 0.21.7 with the Flex backend per KNOWN-ISSUES) [read].
- **AshuMaths1729/RealityCheck** (team, 12:44) [read]: notes + a Devin brief: SmolVLA fine-tuned on the 93 real
  episodes of `w3joe/reality-check-dataset` on Modal, later "FLUX 3 Action / Cosmos 3". Goal image: not addressed.
  Maturity: planning, no code. Idea: none new (their notes confirm the image: torch 2.14.1, transformers 5.22.2,
  lerobot 0.7.0, RTX PRO 6000 96 GB, CUDA 13, Python 3.12.3, /scratch 8 GB tmpfs).
- **Harrishayy/rc-policy + HF tomandethan-rc/rc-policy** (team "tomandethan") [read]: starter linear example; HF
  repo holds the starter checkpoint. Maturity: pipeline-check submission (starter) [inference]. Idea: their
  release script re-downloads the HF snapshot and self-tests it before submitting.
- **Ice-Citron/Reality-Check-Hackathon** (team "Sharpness V Diamond Sword", 12:42) [read]: unmodified starter.
  Maturity: starter. Nothing to take.
- **EddieSemenov**: `aiengine-nov26` is now private or deleted; new public `cre-a-team-policy` holds only the starter
  ("Baseline: example policy", 11:48) [read]. Earlier code was a SmolVLA server with a budget-aware execution horizon.
- **AhmedZekry04/Zero-Shot-Reality-Check-Hack**: now 404 (private or deleted) [read].

Leaderboard (`GET /api/leaderboard` on the event dashboard, documented in the pack's `docs/api.md` as
`[{"rank", "score"}]`, anonymous rows): NOT checked. It sits on the event's own site, which our project rules say
only Vato opens. [ACTION] for Vato or the lead if wanted: open it in the browser; it shows ranks and scores only, no
team names [read: docs/api.md].

## GitHub and Hugging Face table (first sweep, 11:50)

| Owner (label) | GitHub | HF | Last activity (UTC) | Model | Data | Notable tricks | Weights size |
|---|---|---|---|---|---|---|---|
| tng4480 (team) | [reality-check-submission](https://github.com/tng4480/reality-check-submission) | [model](https://huggingface.co/tng4480/reality-check-submission) | 28 Nov 11:35 "Submission 1: teacher + perception (dev repo 41cc0e8)" | Scripted teacher skills (`policy.teacher:TeacherPolicy`), no learned policy [read] | Detector trained on sim images (source not stated) [inference] | YOLO11s-pose part detector, w3joe classical perception, IK, joint-delta clamps, memoised act per (episode, step) [read]. Separate private dev repo [read] | 20 MB |
| w3joe (organiser) | [rc-qwen-visionik-policy](https://github.com/w3joe/rc-qwen-visionik-policy) | w3joe/rc-qwen-visionik-policy (private) | 27 Nov 03:01 (single commit) | Qwen3-VL-8B planner + classical vision-IK + "placement-v2" finisher [read] | None trained; VLM used zero-shot [read] | Goal image to VLM plan; triangulation; contact-guided seating with release gating; nudge recovery; hardcoded planner fallback. One action per /act, ~2.5 ms p50, planner 3-5 s once [read] | ~17 GB (Qwen3-VL-8B bf16) [inference] |
| FHL-08 + azarath-faisal (team) | [reality_check_learn](https://github.com/FHL-08/reality_check_learn), [reality_check_brain](https://github.com/FHL-08/reality_check_brain) | [reality-check-ur12e-pi05](https://huggingface.co/azarath-faisal/reality-check-ur12e-pi05), dataset [fasteners-4img](https://huggingface.co/datasets/azarath-faisal/reality-check-ur12e-fasteners-4img) | learn: 28 Nov 10:39; HF 08:46 | pi0.5 (`lerobot/pi05_base`) 4 images incl. goal, 30-step chunks, replan every 8 with 4-step RTC overlap; V/Q critic heads, CFG, best-of-N [read]. "brain" repo: SymSkill planner + Qwen3-VL + FoundationPose adapter + "Tactile Tamp-Flush" hex seating [read] | Own Isaac Sim 6.2 DR data, 1,267 eps; scripted expert with recovery branches; 2 RL rounds [read] | Freeze bottom 18/27 SigLIP layers, LR <= 4e-5, goal-image dropout 0.15, prompt dropout 0.10, velocity dropout; EE-delta actions [read]. Has `finetune_official_sim.py` ready for official sim data [read] | 3 x 6.75 GB (20 GB) |
| king1atilade (team) | not found | [rc-ur12e-pi05-v1sft](https://huggingface.co/king1atilade/rc-ur12e-pi05-v1sft) | HF 28 Nov 11:29 | azarath v1_sft pi0.5 copied unchanged + PaliGemma tokenizer [read] | none of their own [read] | Packaging only [read] | 6.8 GB |
| lukaschudy (team) | [reality-check-policy](https://github.com/lukaschudy/reality-check-policy) | none yet | 28 Nov 10:28 (1 commit) | Plans pi0.5 + "FLUX 3 Action"/GR00T N1.7 [read]; code is scaffolding (server, safety filter, Modal train/eval) [read] | Plans projectsim/simready-hardware fasteners + 25-30% re-grasp recovery + FLUX background aug [read] | Chunk smoothing, safety filter, weights pre-flight check. Manifest not yet starter format (schema_version 1) [read] | none |
| EddieSemenov (team) | [aiengine-nov26](https://github.com/EddieSemenov/aiengine-nov26) | none yet | 28 Nov 11:35 (active, many commits) | SmolVLA (`lerobot/smolvla_base`) 7-D state/action, 3 cameras [read] | Fake dataset so far; expects scripted expert demos [read] | Adaptive execution horizon fitted to the 60 s /act budget, SPEED_SCALE time-resampling, camera dropout 0.1, state noise/dropout, safety filter on expert demos [read] | ~2.8 GB planned [read] |
| Harrishayy (team "tomandethan") | [tomandethan](https://github.com/Harrishayy/tomandethan) (work), [rc-policy](https://github.com/Harrishayy/rc-policy) (submit) | HF_ORG/rc-policy (placeholder) | 28 Nov 11:52 | starter linear example so far [read] | - | Clean two-repo setup: private-ish work repo, snapshot script to public submit repo, weights release script that re-downloads and self-tests [read] | - |
| AhmedZekry04 (team) | [Zero-Shot-Reality-Check-Hack](https://github.com/AhmedZekry04/Zero-Shot-Reality-Check-Hack) | none | created 11:38, empty | name suggests zero-shot (VLM/scripted) [inference] | - | - | - |
| AshuMaths1729 (team) | [RealityCheck](https://github.com/AshuMaths1729/RealityCheck) | none | created 11:37, empty at sweep | - | - | - | - |
| DanielBryars (team) | [reality-check-robotics](https://github.com/DanielBryars/reality-check-robotics) | none | 25 Nov | install TODO only [read] | - | - | - |
| desmondzee (team?) | [fork of whistlerobotics pack](https://github.com/desmondzee/ai-engine-hackathon-2026) | none | 28 Nov 10:33 | fork of the real-arm runner (Rust policy-runner, UR12e URDF) [read]; interest in the real-arm stage [inference] | - | - | - |
| Zakee47 (team?) | [fork of contestant pack](https://github.com/Zakee47/reality-check-contestants) | none | 27 Nov 21:28 | unchanged fork [read] | - | - | - |

Organiser accounts (exclude from rankings, useful as references): w3joe (see above), lucasucal / lucaslim (pack, `rc-policy-image`, `reality-check-organizer-pi05-test`,
mock policies `rc-mock-smolvla`, `rc-mock-flux3`, `policy-a/b/c`, `rc-smolvla-example`), shashankdurgad (`rc-e2e-starter`,
`rc-e2e-openvla` "team OpenVLA" E2E test, `rc-e2e-fail`), whistlerobotics (real-arm runner) [read].
Not related despite the name: theGcmd/reality-check (time-series audits), FHL-08 reality_check_brain is related.

## Pitfalls from the organisers' repos and rivals' notes

- Pack issues: only one issue so far, #1 "Clarify gated model submission guidance" (closed, organiser) [read]. The
  model repo must be public and NOT gated [read: w3joe README].
- KNOWN-ISSUES (remote pack 28 Nov 09:59, our local copy is at least as new): earlier sim data is wrong; the sim is now
  the real cell (pedestal 0.187 m, fixture square, real side cameras, 61.1 deg wrist camera, `ee_pos` in base frame);
  our local copy adds the wrist/bracket/gripper turned 157.5 deg on the tool axis [read]. Any team training on
  pre-Saturday sim data (FHL-08/azarath, king1atilade) will be off [inference].
- KNOWN-ISSUES (local copy): torchvision ResNet checkpoints in the image cache must be included in our own `/weights`
  [read].
- A `.cache/` folder in the weights root fails the runner's weights check (strip it after `hf download`) [read: w3joe].
- Judged plan per w3joe: 2 public + 4 hidden tasks x 4 reps = 24 episodes, 1200-step cap (60 s at 20 Hz), cumulative
  `/act` budget now 90 s per rep (was 60 s), one judged run ~43 min wall time, so a submission's result comes back
  well inside the hour [read, their claim].
- lukaschudy's notes: eval GPU "RTX PRO 6000 96 GB", HF repo max 107.4 GB, failed runs still burn the 60-min team
  cooldown, pinned image `rc-policy-v13` [read, their claim, unverified against the pack].
- Judged image versions per Harrishayy README: torch 2.14.1, transformers 5.22.2, lerobot 0.7.0, sdpa attention only
  (no flash-attn), write only to `/scratch` [read, their reading of the pack].
- Real-arm final (whistlerobotics issue #4, PR #7, lucasucal/ai-engine-hackathon-2026 PR #1): the top three run their
  UNCHANGED sim policy once per public task over the same `/act` contract; three 640x360 views (wrist Gemini 335Lg,
  left/right Gemini 336), `goal` a 640x480 photo of the finished real scene; out-of-limit deltas and gripper values
  are CLAMPED, not rejected; a stale frame retries the step [read]. Real-arm camera mounts are being matched to the
  sim poses [read].
- The `/readyz` `capabilities.chunking` flag is ignored by the runner: one action per call [read: w3joe].

## What this means for us [inference]

- The bar is a scripted/IK + perception policy that already finishes most public and some hidden tasks. A learned
  VLA alone is unlikely to beat it today; the winning margin is in hidden_2 / hidden_4-type tasks (what failed for
  w3joe) and in speed (the log2 time term), on top of a scripted base.
- Goal-image parsing with a VLM (Qwen3-VL-8B) to produce the plan is the pattern two stacks use (w3joe, FHL-08 brain).

## Refresh: 55.47 (Sat 28 Nov, 13:55-14:05 UTC)

Leaderboard maths [read: our sub-04 and vikkash27 run #33]: score = (sum of 2 public task means + 1.5 x sum of 4
hidden task means) / 8. So 55.47 needs about 444 weighted points: roughly both public tasks near 100 AND hidden tasks
averaging ~45-50. Only a scripted/IK + perception stack that handles nuts, washers and ordering can do that today.
Timing: #1 was 31.02 at 13:05 UTC, we took 31.06 at 13:44 UTC, 55.47 appeared after that; with ~40-45 min per judged
run, the 55.47 entry was submitted around 13:00-13:15 UTC [inference].

### Who is 55.47 (ranked by likelihood)

1. **tng4480, now renamed `tng4480/kestrel-loop` (GitHub and HF)** [read]. At 13:46 UTC, minutes after the 55.47
   appeared, they renamed both repos from `reality-check-submission` to `kestrel-loop`, squashed GitHub and HF history to
   one commit each, and scrubbed every "Reality Check" mention and teammate name ("Tejas") from comments and README
   [read: tree diff cdc328c -> 894d3fa, only README/comment text changed]. That is de-identification after a result,
   the strongest behavioural signal of any rival [inference]. Code is functionally the same as their 11:35
   "Submission 1" (which may have been the earlier 31.02 [inference]); they also have a private dev repo (commit message
   cites dev 41cc0e8; code mentions `tools/build_teacher_submission.py`, "Ian's" planner) [read], so the 55.47 SHA may
   be one they have since force-pushed away [inference, not checkable]. Stack: w3joe classical vision (Apache-2.0,
   vendored) + their own YOLO11s-pose part detector (20 MB) + a ~1,200-line scripted teacher + goal planner.
2. **FHL-08 `reality_check_brain`** (same team as `reality_check_learn`, azarath-faisal, king1atilade) [read]. Commit at
   13:07 UTC "benchmark report and submission snapshot", self-test ALL PASS, entry
   `submission/policy/reality_check_policy.py:RealityCheckPolicy` [read]. Own `rc_engine` numbers: bolt_to_tray 6/6,
   mean 107.05; bolt_and_nut 1/6, mean 18.88 [read, their claim]. Weak bolt+nut makes 55.47 less likely unless hidden
   tasks favour their washer/tray skills [inference].
3. Not plausible for 55.47: Kazybekkh + vikkash27 (team "Dexterous", VisionIK bolt-to-tray only): their run #33 scored
   **6.40** (tray 50.27, fixture 0, hidden 0/0.62/0/0) [read: vikkash27 TASK_BOARD 13:42 UTC]. All SmolVLA/pi0.5/FLUX
   entries (AshuMaths1729, CHANCHIPUI/Martin2115, nibagon, Stanleyhoo1, neomatrix369, cheongbowen07 empty, Harrishayy
   starter) are pipeline-level [read]. w3joe (organiser) is the most advanced stack (v3 branches, see below) but the HF
   model is still private, so it cannot have been submitted from there [read].

### Pipelines of the top 2 (8 lines each)

**tng4480 / kestrel-loop** [read unless marked]
- Perception: w3joe calibrated multi-view classical vision (colour/shape, triangulation, fixture fit) plus a learned
  YOLO11s-pose part detector (`perception/detector.pt`, AGPL, trained on sim renders [inference]) feeding one state.
- Size disambiguation: parts carry a `kit_id` (across-flats, diameter, width) from the detector/classifier; grasp check
  from proprio compares the finger gap to the kit width (gap reads ~10 mm under true width while squeezing).
- Goal reading: vendored rule planner turns the instruction + seen seats into goals, including "washer over bore",
  "washer on standing bolt", "bolt through washer", and keeps stated order; no VLM at judge time.
- Insertion: places the PART, not the gripper: in-hand part frame fixed at grasp from geometry, site pose solved from
  the desired seated part pose; nut flats aligned mod 60 deg in pockets; bolt released head-up with pads clear of block.
- Pose handling: skills per pose class (bolt lying / standing coaxial / leaning side grasp; nut on edge tipped flat by a
  push; washer across outer diameter), free-direction search so pushes do not hit neighbours.
- Speed: joint-space carry at 0.55 of step limits (0.45 with a heavy bolt), 2.5 rad/s free rotation.
- Recovery: re-plan from the live state after every attempt; `verify_look` + a deliberately loose seat test decide
  retries; trusts its own placement when the part is occluded.
- Runtime: act() memoised per (episode, step), resets on step 0, holds still with gripper open on any exception.

**FHL-08 reality_check_brain** [read, from their report snapshot]
- Perception: table-polygon masking from `cell.json`, adaptive CIE-Lab + wood-saturation background subtraction
  (robust to wood/steel/brass/aluminium), static goal-seat occupancy from tripod and wrist views; optional DepthAnythingV2.
- Size disambiguation: overhead wrist measurement (aspect, centre hole) scored against seat kinds; wrist-verified seat
  re-matching.
- Goal reading: offline Qwen3-VL-4B with Set-of-Mark [1]..[K] overlays for unseen/ordered tasks, cross-checked by
  geometric goal occupancy.
- Insertion: InsertBoltVertical (hex-head grasp, -90 deg wrist pitch, pinch z 0.258 m, Archimedean spiral search);
  LayNutFlatInPocket + "Tamp-Flush" closed-jaw tamp; WasherOnHole; PlaceInTray.
- Pose handling: LayFlatAndRegrasp for leaning/standing head-down bolts; on-edge nuts laid flat.
- Speed: tray in 117-161 steps (6-8 s) [their claim].
- Recovery: closed-loop post-release recovery; SVD singularity damping; a small learned "viability" net gates motions.
- Weak spot: bolt+nut seating quality (1/6, Q 0.06 mean) [their claim].

### Ideas we lack (ideas only, no code taken)

1. Place the part, not the tool: fix the in-hand part pose at grasp from geometry, then solve the wrist pose from the
   wanted seated part pose (tng4480). Directly targets our bolt_m16x50 / nut_m30 position-limited quality.
2. Planner grammar for stacking and order: washer over bore, washer on standing bolt, bolt through washer,
   "first/then" (tng4480, w3joe v3 `665c1ab`, `1e937af`). w3joe v3 commits tune M24 and M36 nuts and washer stacking,
   a strong hint at what the hidden tasks contain [inference].
3. Nut seating by depth: sweep yaw over the 60 deg hex period in 7.5 deg steps, accept when the nut drops to pocket
   depth (depth proves flats aligned), then XY ring probe (w3joe v3 `ea1b445`/size-parametric commit); FHL tamp-flush.
4. Pose-class skills: on-edge nut tip-flat push, leaning/standing bolt lay-flat-and-regrasp, coaxial grasp for
   standing bolts (tng4480, FHL, krishnanefx).
5. Verify-and-retry loop: look after release with a loose seat test, re-plan from live state, plus a proprio grasp
   check on finger gap vs part width (tng4480). Also a learned 20 MB keypoint detector as a second perception source.

### Ranking of rival teams by substance (code, policy, perception, skills, eval, data, velocity)

1. **tng4480 / kestrel-loop**: ~10k lines public (scripted teacher, planner, w3joe perception, own YOLO-pose
   detector) + a private dev repo; most complete submitted camera-only skill stack; likely 55.47.
2. **FHL-08 (brain + learn; azarath-faisal, king1atilade)**: two tracks: generalised skill stack with VLM goal
   reading and spiral/tamp seating, plus pi0.5 and FLUX 3 Action (LoRA, 1,267 own Isaac episodes); high velocity.
3. **krishnanefx**: privileged MuJoCo expert (claims 93/96 tray, 74/96 bolt+nut), demo datasets on the Hub, pi0.5
   adapter, real-camera perception check (PR #2), and open PRs at 13:48-13:55 for 40 hand-labelled real frames, a
   watchdog with /act budget accounting, and **32 blind hidden-style tasks + red-team benchmark** [read: PR titles].
   No submitted policy seen yet.
4. **vikkash27 + Kazybekkh (team Dexterous)**: biggest process/eval tooling (playground, seed banks, FLUX fit, replay
   journals), but official 6.40 with VisionIK bolt-to-tray only.
5. **Shawn404**: classical random-forest pixel masks + known goal-camera pose (HF only, code private); maturity
   unknown since 12:22.
Not ranked: w3joe (organiser reference; v3 branches pushed up to 13:37 UTC: real-cell PnP extrinsics, +157.5 deg wrist
bracket, size-parametric nuts, washer stacking; v2 judged 46-67 points, 16/24). Everyone else is SmolVLA/pi0.5
pipeline checks or scaffolding.

Watcher note: tng4480 repos now live at `tng4480/kestrel-loop` on GitHub and HF (old names redirect). New HF names
since 13:30: Kazybek/dexterous-visionik-v1, EddieSemenov/rc-picker (README only), Stanleyhoo1/rc-smolvla,
cheongbowen07/pi05-rc-stock (empty), JobSeekers/mhagog/jimmytyt28/Krishnan231 (starter-size safetensors).
