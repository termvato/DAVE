# Synthetic data track: what to generate, FLUX, RL (research pass, Sat 28 Nov 2026)

For Vato (Track B). There were four parallel reading passes: demo generation, generative augmentation, FLUX/BFL, and RL. I also checked the key facts myself in our engine copy and in the local LeRobot code.

Tags:
- [read]: read on the primary page or in the code.
- [read by agent]: an agent read the primary source; I did not re-read it.
- [snippet]: search-result text only.
- [community report]: a forum or issue claim.
- [inference]: my reasoning, not checked.

Dates are arXiv or page dates.

## Bottom line

1. **Hidden tasks (75 %) are decided by coverage in the data, not by data volume.** Generate every part x seat x order combination as engine tasks, and keep the new combinations at a large share of the mix.
   - VLAs score about 0 % on part-target pairings they have not seen.
   - 10x more demos did not fix that.
2. **The goal images are the hidden-task channel.** The engine renders them from the same episode draw, and we can record them exactly.
   - Train with goal images and instruction together, with dropout on each.
   - FLUX is not needed for goal images.
3. **Randomise spatially, wider than the scorer.**
   - Camera pose, fixture pose, arm start pose: this is where VLAs break.
   - Lighting and texture matter much less.
   - Add crop/shift augmentation on the tripod cameras. LeRobot's augmentation is OFF by default.
4. **Use sample-and-filter for the hard skills, not RL.** Hard skills: washers, leaning or side-lying bolts, nut flats.
   - Scripted primitive, randomised parameters, keep only successes.
   - Action noise on, with clean labels.
   - RL is at most a capped side bet.
5. **FLUX:**
   - FLUX 3 Action is not our main policy. It has no goal-image input. Its judge-GPU memory and latency are unmeasured, and there is an open OOM report on exactly that GPU and backend.
   - Fine-tuning it is feasible only as a gated parallel bet.
   - Use the FLUX image models only to make static background and texture images for randomisation. Do not use them to edit robot frames.

## Facts checked in our engine copy (read by me, `reality-check-contestant-pack/reality-check-practice/engine/rc_engine/`)

**Goal images**
- They are the same episode's draw: same fixture pose, clutter, lighting and colours, with every goal part seated and the arm parked at `GOAL_ARM_Q` [read, `tasks/tabletop.py` `_capture_episode_goal`, lines ~2101-2117].
- So our recorded goals (`observation.images.goal_{wrist,left,right}` in `tracks/B_data/recorder.py`) match the judged ones exactly.
- The wrist goal view is taken from the parked arm pose, not from the episode's current pose.

**Tasks**
- Tasks are JSON files (`assets/tasks/*.json`, packs via `packs.py`), with part list, goals, instruction pool with conditions (`"when": ["nearest:..."]`) and clutter.
- `_check_fit` rejects mismatched part/seat pairs. So a generator can author every valid pairing as an engine task, and the engine's own success check scores it [read].

**Variation profile**
- The engine accepts a wider "eval" profile, bounded at fixture ±6 cm / ±35°, camera ±5 cm, clutter 0-4 [read, `tasks/variation.py`].
- Our `tracks/B_data/wide_profile.py` already uses: fixture 6 cm / 30°, camera 4 cm / 4°, light 3800-7800 K, clutter 4 touching.

**Rooms**
- The rooms are OBJ meshes plus PNG base-colour textures [read, `assets/rooms/VENDORED.md`, `tasks/rooms.py`].
- `real_cell` is a LiDAR scan textured from the real side cameras' own frames and a panorama [read, `assets/rooms/real_cell/VENDORED.md`]. Part of the sim-to-real visual gap is already covered by the scorer's own room.
- In a generation copy we can swap the room and table PNGs for other images (FLUX or a texture set) [inference].

**Physics and rendering**
- Fixture colliders are exact boxes and convex prisms (holes, pockets and tray are real cavities). Nuts collide as hex prisms or convex hulls [read, `tasks/fixture.py` header, `tasks/tabletop.py` ~930-951].
  - So insertion physics is real, and the convex-decomposition trap reported for other sims does not apply.
- MuJoCo 4.0.1 in our .venv has `Renderer.enable_segmentation_rendering` [read, checked].
  - So per-pixel masks for background compositing are available at render time.

**Real dataset**
- The local copy reports 90 episodes and 22,410 frames at 20 fps (`data/reality-check-dataset/meta/info.json`). RULES.md says 93 [read].

## Ranked actions for the synthetic-data track

Costs are rough. Measure generation throughput with `tracks/B_data/modal_engine.py bench` before scaling.

| # | action | expected gain | cost | risk | evidence |
|---|---|---|---|---|---|
| 1 | **Combinatorial task set.** Engine JSON tasks for every valid part x seat (each bolt to its hole, each nut to its pocket, any part to tray, washer then nut, nut-only, two-part tasks in both orders), with public start-pose modes (lying, head-down, leaning, nut on a flat) and same-type clutter as decoys. Balance so public tasks are not more than about a third of episodes | Largest: without it, expect near 0 on unseen pairings | 2-4 h code (share the generator with the skills teammate, `tracks/BRIEF_skills.md`), then CPU generation | Expert must cover each skill (row 6) | "Robust Skills, Brittle Grounding" 2602.24143: SmolVLA 44 % on seen pairings, 0 % on held-out; more data 10k->100k no fix [read by agent via alphaxiv summary]. LangGap 2603.00592: pi0.5 0/260 on "change target"; targeted data fixed one task (3.75->90 %) but diluted in multi-task mixes 28->4 % [read by agent] |
| 2 | **Goal images in every episode** (engine render, all 3 views) + instruction. Goal dropout about 20 % and instruction dropout about 10-20 % at train time [inference on rates] | High for hidden tasks: the goal shows which seats end up filled | Already recorded; dropout is a training flag or 20 lines | Low | GR-MG 2408.14368, CALVIN ABC->D avg length: text+goal 4.04, text 3.42, goal 3.46 [read by agent]. Engine goal = same draw [read, code] |
| 3 | **Spatial randomisation wider than the scorer.** Tripod camera pose (wide profile 4 cm / 4°, engine max 5 cm), fixture pose (6 cm / 30°), arm start joints (new: small random offsets from home), part pose modes. Lighting, tint and rooms stay on, at lower priority | High on "act on what you see" repetitions; protects against wider judged variation | Already in wide_profile; arm-start jitter about 1 h | Low | 2603.22876 (v2 29 Jun 2026, OpenVLA-OFT, real): clean 2.7 / 5.4 / 0 / 26.2 / 1.5, camera pose 23.5 / 17.5 / 4.6 / 42.3 / 16.2, table height 36.9 / 24.8 / 6.5 / 49.6 / 15.4, lighting 12.3 / 8.6 / 4.6 / 31.5 / 7.3 [read by agent]. LIBERO-Plus 2510.13626: pi0 94.2 -> 15.8 under camera, 6.6 under robot initial state, 79.6 under light [read by agent]. Xie 2307.03659: camera pose hardest (91.7 -> 45.8), wider range roughly doubles the gap [read by agent] |
| 4 | **Train-time image augmentation, switched on.** Photometric on all cameras; random crop (about 95 %) + small rotation on left/right only; no geometric augmentation on the wrist. Frame-wise variation here covers what per-episode scene jitter cannot | Medium | Config only (tell Track A) | Low | LeRobot `transforms.py`: `enable: bool = False` by default [read by agent, local file]. openpi `model.py`: crop/rotate on non-wrist only, ColorJitter on all [read by agent]. Frame-wise beat episode-wise for camera pose by +2.7 to +8.4 points (2603.22876) [read by agent] |
| 5 | **Action noise during generation, clean labels.** Plus 15-20 % recovery starts (recorder already has them) | Medium-high | Small (expert noise knob) | Low; lowers yield | MimicGen Table N.1 (image agents): Square D0 90.7 with noise vs 72.0 without; Threading 98.0 vs 59.3 [read by agent]. Zhang 2507.09061: noisy execution + clean labels matched DAgger/DART [read by agent] |
| 6 | **Hard skills by sample-and-filter.** For each skill: randomise the scripted primitive's parameters, keep successes, use CEM if yield is under about 10 %.<br>- Washer flat: approach yaw, offset, pre-tilt, slide to fixture edge.<br>- Leaning or side bolt: topple or push to a canonical pose, then pick.<br>- Bolt upright in hole: tilt then straighten plus a small spiral.<br>- Nut flats: yaw dither within ±30° (the 60° symmetry), light press, accept on z drop. | High (unlocks hidden pairings with these start modes) | 1-3 h per skill, CPU only | Low; failure shows within an hour as low yield | MimicGen: Gear Assembly D1 had 8.2 % generation success but the policy reached 76 %; "generation rate and policy success are not necessarily correlated" [read by agent]. So 15/64 washer yield is usable once filtered [inference] |
| 7 | **~1000 successes per task variant, then spend on variety, not repeats** | Medium | Generation compute (measure) | Low | MimicGen: big jump 200->1000, little 1000->5000 [read by agent, figure]. Lin 2410.18647: the power law is in the number of environments and objects; demos per environment saturate [read by agent, abstract]. Maddukuri 2503.24361: 1k->100 sim demos 95->75 % [read by agent] |
| 8 | **One DAgger round**: roll out the first good checkpoint in the engine, and have the privileged expert relabel the visited states, mainly near contact. Only if failures cluster | Medium | About 2-3 h once a checkpoint exists | Medium (needs the expert to act from any state) | RaC 2509.07953, CR-DAgger 2506.16685 [snippet]; Zhang 2507.09061: noise injection can match DAgger, so do row 5 first [read by agent] |
| 9 | **Background compositing for the real final** (GreenAug-Rand style). Use MuJoCo segmentation masks, and paste a high-entropy texture set plus about 200-500 FLUX stills behind the robot, parts and fixture on some training frames. Or swap room and table PNGs in a generation copy. Optionally add real-cell plates (median of the 93 episodes' tripod frames) for the tripod views only | Small for the sim score, plausible for the real final | 2-3 h; FLUX roughly 5-25 dollars at community prices, or free with FLUX.2-klein-4B (Apache-2.0) on Modal | Low (masks are exact) | GreenAug 2407.07868 (ACT, Franka + Robotiq 2F-140, 3 cameras, real): no aug 55 %, CV aug 70 %, generative aug 75 %, GreenAug-Rand 91 % [read by agent]. RoboEngine 2503.18738: random textures 48.4 % vs generated backgrounds 43.0 % vs none 15.6 % [read by agent]. Lips & wyffels 2411.10164: diffusion textures "on par" with random textures [read by agent] |
| 10 | **Real tele-op share at most 10 %, ideally 1-5 %, only for the real-arm final** | Small sim effect; helps the real final | None | Low | Maddukuri 2503.24361: default 90/10 sim/real, best 99 % sim, 50/50 worse, 99.5-99.9 % sim fell 95 -> 60 % [read by agent]. This revises PLAN.md's "10-30 % of frames" |

### High-upside bets (one parallel slot each, only if someone is free)

- **A. FLUX 3 Action LoRA from the DROID package.** Gated by a 1-2 h inference check. See the verdict below.
- **B. Capped RL residual on the nut-seat phase only.** Start only if the scripted yaw-dither seat (row 6) falls short AND the engine runs at 20k or more steps/s in total on Modal.
  - Hard stop at about 6 h.
  - The agent's estimate is about 25 % odds of +10-20 points of seat success on that one skill [inference].

## Verdict on FLUX 3 Action

**Use as our policy? No, not as the main policy.**
- It is a possible gated bet. It has three blockers: no goal images, unmeasured cost on the judge GPU, and unclear licence wording for prize use.

**What it is**
- A 7B "world action model": a DiT trunk (13.97 GB), a video VAE that needs NATTEN (2.51 GB), and a Qwen3-VL-4B text encoder [read by agent, HF card and API, 28 Nov].
- It denoises an action chunk together with future video frames.

**For us**
- The DROID package's camera contract is exactly ours: wrist, left, right at 360x640, laid out with `camera_layout="droid"` [read, local `configuration_flux3.py` lines 66-73 and 319-323, which require (360, 640)].
- DROID outputs absolute joint commands for 7 joints + gripper, 32 actions at 15 Hz [read by agent, DROID card].
  - Our setup: 6 joints, 20 Hz, deltas of at most 0.05 rad, at most 16 per /act.
  - So we would pad one joint, convert targets to clamped deltas in the server, and resample [inference].

**Against**
1. **No goal-image input** [read by agent, card, blog, config; local config has no goal field (grep, read)].
   - Hidden tasks with ambiguous instructions lose their main cue.
   - Adding goal views as extra cameras means the untrained `grid` layout ("no checkpoint was trained on it") [read, local config line 71].
2. **Judge GPU risk.** flux-action issue #14 (opened 16 Nov 2026, open): LoRA on an RTX PRO 6000 Blackwell with NATTEN 0.21.7 fell back to `flex-fna` and tried to allocate about 882 GiB building the VAE's block mask [read by agent].
   - That was training on a 42-frame clip.
   - The organisers' KSI-030 says the SO-101 checkpoint produced a finite action at inference with flex [read].
   - Nobody has measured the DROID 544x736 canvas under flex.
   - Our local LeRobot lets us force the judge backend with `F3_NATTEN_BACKEND=flex-fna` [read, `f3/video_vae.py`].
3. **Fine-tuning is unvalidated.** LeRobot's DROID LoRA path is "experimental ... not yet validated" [read, local `docs/source/flux3.mdx` line 132].
   - LeRobot recipe: rank/alpha 32 on the trunk, heads trained in full, about 2,500 updates on 1 GPU [read by agent, `flux3.mdx`].
   - A new embodiment officially goes through the standalone repo. That route is a full fine-tune: for example 7 H200 for about 5 h for 2,000 updates at batch 126 [read by agent, docs.bfl.ai flux3_action_finetuning].
   - No UR or Robotiq example exists.
4. **Speed.** BFL reports 246 / 136 / 41 ms per chunk for base / guidance-distilled / 1-step in BF16, GPU not labelled per row [read by agent, bfl.ai blog].
   - Our budget is 90 s per 1,200 steps: 75 calls at 16 actions, so about 1.2 s per call.
   - It probably fits, but nobody has measured it on the judge GPU [inference].
5. **Evidence it is better.**
   - RoboLab leaderboard: 42.9 % (tied 6th) vs pi0.5 28.0 % [read by agent]. The submitter is not shown.
   - BFL-commissioned real trials: 28/30 vs pi0.5 13/30 [read by agent].
   - The Batch (9 Oct 2026) notes limited independent verification [read by agent].
   - There is no SmolVLA comparison and no insertion evidence.

**Licence**
- FLUX Kommunity License v1.0 (LICENSE.md readable without login) allows creating and distributing Derivatives for Non-Commercial Purposes. Distribution requires the licence copy, the attribution notice and a "modified" statement. Nothing requires gating [read by agent, licence text].
- So a public, ungated derivative repo looks compliant [inference].
- Doubts:
  - "Non-commercial" excludes "any direct or indirect payment", and prize money may count [inference, ambiguous].
  - §4.b forbids using FLUX outputs to improve another model with a similar function. Do not distil FLUX 3 Action rollouts into SmolVLA or pi0.5 [read by agent].
- The rules invite FLUX ("FLUX models ... are good places to start") [read, RULES.md], so the organisers likely accept it. Ask anyway.

**Fine-tune feasibility in our time**

| step | time | GPUs |
|---|---|---|
| inference check | 1-2 h | 1 H100 |
| LoRA from DROID on our sim demos (full video recorded) | about 5-8 h | 4-8 H100 |
| packaging | 2-3 h | |

- Total is about 10-13 h of one person, with three unknowns (flex memory, H100 step time, 6-joint transfer) [inference].
- It fits only if started by about 16:00 Saturday and only if someone is otherwise idle.

**Go/no-go check (1-2 h, one Modal H100)**
- Load `flux-3-action-droid` `variants/gd` with `F3_NATTEN_BACKEND=flex-fna` and SDPA.
- Feed three 360x640 frames. Measure cold and warm latency and peak memory.
- Go only if a warm call takes under about 0.5 s and peak memory stays under about 80 GB.
- [ACTION] for Vato: the repo is gated (auto), so someone must accept the gate in a browser. Agents do not.

**Other BFL tools**

| tool | use? | why |
|---|---|---|
| FLUX 3 Image / FLUX.2 API, or FLUX.2-klein-4B (Apache-2.0, open) | **Yes**, for static textures and backdrops (row 9) | API: about 24 concurrent requests, async polling, results expire after 10 min [read by agent, docs.bfl.ml]. Prices did not render on the docs page; community trackers say about 0.04 dollars per 1K image for FLUX 3 Image and about 0.009 for Klein [community report] |
| Kontext-style or FLUX 3 Image editing of robot frames | **No** | 1,200 steps x 3 cameras = 3,600 frames per episode. Per-frame edits flicker and can move small parts or the gripper. GreenAug saw generative pipelines paint the gripper as background [read by agent] |
| FLUX Video Edit (API) | **No** | Clips of 15 s or less, no mask, cannot protect robot or parts [read by agent, docs] |
| Goal images | **No** | The engine renders them exactly [read, code] |

- No open BFL world or video model besides FLUX 3 Action. FLUX 3 Video is API-only [read by agent].
- Not read: the BFL API terms on output use. Klein-4B under Apache-2.0 avoids that question.

## What to skip

- **Per-frame generative re-texturing of demos** (Cosmos-Transfer, ROSIE/GenAug-style, Kontext edits).
  - No paper shows a gain when the test renderer is the training simulator. Head-to-heads put plain random textures level or ahead (RoboEngine, GreenAug, Lips & wyffels) [read by agent].
  - Cosmos-Transfer2 2B takes about 12-14.5 min per 5 s single-view clip on an H100 [read by agent, model card].
- **Test-time masking or un-randomising.** GreenAug-Mask was the worst variant, 58 % [read by agent]. RCAN needs a trained translator and adds latency.
- **RL from scratch for any full skill.**
  - ManiSkill3's authors say PegInsertionSide is hard for PPO.
  - MuJoCo Playground's about 20 min peg insertion is a JAX re-build with primitive shapes [read by agent, 2502.08844, 2410.00425].
  - Porting our scene to MJX or MuJoCo Warp is the real cost: float32, manual `nconmax`/`njmax`, no automatic reset [read by agent, MJWarp docs].
  - The RL gain also shrinks on distillation: ResiP's 98 % state teacher gave an image student of about 78-80 %, and 10k -> 100k distilled trajectories added +2 [read by agent, 2407.16677].
- **More than about 1000 repeats of the same variant.**
- **A real-data share above 10 % in the sim-scored model.**

## Corrections to the pre-event notes and PLAN.md

- MimicGen "threading 22-51 %, gear 7-47 %" are generation rates. Policies trained on that data reached 38-98 % (threading) and 57-99 % (gear) [read by agent, MimicGen tables]. This strengthens sample-and-filter.
- Real tele-op share: change "10-30 % of frames" to at most 10 %, best 1-5 % (Maddukuri 2503.24361).
- Randomisation priority:
  - Table height and arm start pose rank with camera pose. Table height beat camera pose in 2603.22876, and pi0 dropped to 6.6 % under robot initial-state shift in LIBERO-Plus.
  - "Lighting smallest" still holds.

## Open checks

- [CHECK] Generation throughput per container and the cost per 1000 episodes (`modal_engine.py bench`), before scaling rows 1, 6 and 7.
- [CHECK] Whether the engine has a table-height knob. I saw none in `variation.py` fields.
  - If it has none, skip it: the scorer will not vary it either, and the real table is fixed [inference].
- [CHECK] Arm-start jitter must stay out of the home keep-out (`home_keepout` in `tabletop.py`). The real final starts at home.
- [DECISION] Ask organisers or BFL reps whether a public FLUX 3 Action derivative is fine for a prize-eligible entry. Only needed if bet A goes ahead.
- Not verified: Lin et al.'s per-environment demo number; RaC, CR-DAgger and VISTA numbers beyond abstracts; FLUX API prices; MJWarp vs MJX on contact-rich scenes; any direct test of real data hurting a sim benchmark.

## Sources (accessed 28 Nov 2026)

Local, read by me:
- `reality-check-contestant-pack/reality-check-practice/engine/rc_engine/tasks/{tabletop,variation,fixture,rooms}.py`
- `.../assets/rooms/{VENDORED.md,real_cell/VENDORED.md}`, `.../assets/variation/public.json`
- `contestants/RULES.md`, `contestants/KNOWN-ISSUES.md` (KSI-030)
- `~/VatoLabs/lerobot` (commit d3793b7e3, 23 Oct 2026): `docs/source/flux3.mdx`, `src/lerobot/policies/flux3/configuration_flux3.py`, `f3/video_vae.py`

Papers:
- MimicGen 2310.17596 https://ar5iv.labs.arxiv.org/html/2310.17596
- SkillMimicGen 2410.18907 https://arxiv.org/pdf/2410.18907
- Lin et al. 2410.18647 (v4 Jun 2026) https://arxiv.org/abs/2410.18647
- Sim-to-real VLA factors 2603.22876 (v2 29 Jun 2026) https://arxiv.org/html/2603.22876
- Xie et al. 2307.03659 https://arxiv.org/html/2307.03659v1
- LIBERO-Plus 2510.13626 (v3 Dec 2025) https://arxiv.org/html/2510.13626v3
- RoboTwin 2.0 2506.18088 https://arxiv.org/html/2506.18088v2
- Sim-and-real co-training 2503.24361 https://arxiv.org/html/2503.24361v2
- Chunking + noise injection 2507.09061 (v5 Nov 2025) https://arxiv.org/html/2507.09061v5
- RaC 2509.07953 https://arxiv.org/abs/2509.07953
- CR-DAgger 2506.16685 https://arxiv.org/html/2506.16685v5
- ExpertGen 2603.15956 https://arxiv.org/html/2603.15956v2
- LangGap 2603.00592 https://arxiv.org/html/2603.00592
- Robust Skills, Brittle Grounding 2602.24143 https://www.alphaxiv.org/abs/2602.24143
- GR-MG 2408.14368 https://arxiv.org/html/2408.14368v2
- VISTA 2602.10983 https://arxiv.org/html/2602.10983
- GreenAug 2407.07868 https://arxiv.org/html/2407.07868v2
- RoboEngine 2503.18738 https://arxiv.org/html/2503.18738v2
- EMMA 2509.22407 https://arxiv.org/html/2509.22407v1
- RoboVIP 2601.05241 https://arxiv.org/html/2601.05241v1
- Lips & wyffels 2411.10164 https://arxiv.org/abs/2411.10164
- RCAN (CVPR 2019) https://openaccess.thecvf.com/content_CVPR_2019/papers/James_Sim-To-Real_via_Sim-To-Sim_Data-Efficient_Robotic_Grasping_via_Randomized-To-Canonical_Adaptation_Networks_CVPR_2019_paper.pdf
- MuJoCo Playground 2502.08844 https://arxiv.org/html/2502.08844v1
- ManiSkill3 2410.00425 https://arxiv.org/html/2410.00425v2
- ResiP 2407.16677 https://arxiv.org/html/2407.16677v4
- ResFiT 2509.19301 https://arxiv.org/html/2509.19301v2
- AutoMate 2407.08028 https://arxiv.org/html/2407.08028v2
- DART 1703.09327 https://arxiv.org/abs/1703.09327
- Blind Precise Assembly 2610.23849 https://arxiv.org/abs/2610.23849

Docs and pages:
- Cosmos-Transfer2.5 https://research.nvidia.com/labs/cosmos-lab/cosmos-transfer2.5
- Cosmos-Transfer2 model card https://build.nvidia.com/nvidia/cosmos-transfer2_5-2b/modelcard
- MuJoCo Warp https://mujoco.readthedocs.io/en/latest/mjwarp/
- openpi augmentation https://raw.githubusercontent.com/Physical-Intelligence/openpi/main/src/openpi/models/model.py

FLUX / BFL:
- https://huggingface.co/black-forest-labs/flux-3-action-base (card + LICENSE.md)
- https://huggingface.co/black-forest-labs/flux-3-action-droid
- https://huggingface.co/black-forest-labs/flux-3-action-so101
- https://github.com/black-forest-labs/flux-action (docs/setup.md, docs/embodiments.md, docs/droid-finetune.md, issue #14)
- https://docs.bfl.ai/flux_3/flux3_action_finetuning
- https://docs.bfl.ml/flux_3/flux3_image_klein.md
- https://docs.bfl.ml/flux_tools/flux_video_edit.md
- https://bfl.ai/blog/flux-3-action (Sep 2026)
- https://research.nvidia.com/labs/srl/projects/robolab/leaderboard.html
- https://www.deeplearning.ai/the-batch/video-models-steer-robots (9 Oct 2026)
- Price trackers [community report]: https://www.layer3labs.io/guides/flux-3-image-pricing, https://openrouter.ai/black-forest-labs/flux-3-image
