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

## GitHub and Hugging Face table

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
