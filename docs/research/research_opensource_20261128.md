# Open-source data and pretrained models that can raise our score (research pass, Sat 28 Nov 2026, afternoon)

Question: which open-source data and pretrained models can raise the judged score in the ~18 hours left?
Method: five parallel reading agents (perception, 6D pose, VLMs, datasets + checkpoints, skill code), about 12
minutes each, plus my own checks. All pages accessed 28 Nov 2026. Read-only, nothing downloaded but small text.

Tags: **[read]** = opened by me or an agent this pass (HF API record, licence file, README, paper HTML).
**[me]** = I re-checked it myself (HF API or our code). **[community report]** = forum or rival claim, a lead.
**[inference]** = reasoning, not checked. **[unverified]** = memory or search snippet only.

## Bottom line

1. **The size problem is a geometry problem, and everything needed to fix it is already in the image.** No
   pretrained detector or pose model I found tells same-shape parts apart by size, and none of the learned 6D pose
   models is both install-free and cleanly licensed. The fix is our own code: measure each part against each
   candidate CAD and assign sizes jointly (items 1 and 2 below). [inference, built on [me] reading of
   `rcpolicy/perception.py` and the 6D pose survey]
2. **Three pretrained pieces are worth adding, all Apache-2.0, ungated, native `transformers` classes:** SAM 2.1 for
   crisp masks, Qwen3-VL-8B as a goal/instruction cross-check for hidden tasks, and the official VLA bases for the
   background path. [me]
3. **The organisers' reference policy is public and Apache-2.0** and has the seating skills we are missing (hex
   wiggle, contact-guided bolt insertion, leaning-bolt approach). [read]
4. **No public robot dataset or UR checkpoint is worth our time.** Nothing matches UR12e + 2F-140 + three cameras
   + joint actions at 20 Hz, and there is no direct evidence that out-of-domain data helps a one-day fine-tune.
5. Limits: latency was not measured for any model in the judged image, the combined memory limit is still not
   published, and local class checks ran on transformers 5.5.4, not the image's 5.22.2.

## Why sizing fails today [me]

`relabel_bolts` / `relabel_nuts` back-project the mask onto ONE fixed plane (table + 10 or 15 mm), take
`cv2.minAreaRect`, and cut at fixed thresholds. The measured bands leave almost no margin:
bolt short side M24 42-47 mm vs M30 49-59 mm (cut at 48); nut M24 39-44 vs M30 47-51 (cut at 46).
True across-flats are 36 / 46 / 55 mm, so the reading is inflated by parallax (a part's top face sits 21 to 31 mm
above the table, the plane is at 10 mm) and by mask bleed, and both change with view angle, room and grey tint.
Judged episodes vary more than the public ranges, so fixed thresholds break there.

## Ranked top 8: use this now

Gain, hours and risk are my estimates [inference]. "Licence OK" = may sit in our public ungated HF repo or public
code repo.

| # | What | Gain | Hours | Risk | Licence OK |
|---|---|---|---|---|---|
| 1 | Size by joint assignment + per-candidate plane height (own code, no weights) | High: unblocks fixture seating on public task 2 and every hidden task | 1-2 | Low | y (ours) |
| 2 | CAD silhouette render-and-compare in MuJoCo over candidate sizes, wrist close-up + both tripods | High: size, pose and hex yaw from the exact meshes | 3-4 | Medium (render speed unmeasured) | y (assets CC-BY-4.0, already vendored) |
| 3 | SAM 2.1 (`facebook/sam2.1-hiera-small` or `-large`) as mask refiner, prompted by our U-Net boxes/points | Medium: sharper edges for 1 and 2, holds up under new rooms and the real arm | 1-2 | Low-medium (latency unmeasured) | y (Apache-2.0) |
| 4 | Seating skills from `w3joe/rc-qwen-visionik-policy` (hex wiggle, contact-guided insertion, per-pose grasps) | High on seating once sizes are right | 2-3 | Medium (its own v2 bolt path regressed M24) | y (Apache-2.0, keep NOTICE) |
| 5 | Qwen3-VL-8B-Instruct once per episode as a cross-check of (part kind, seat) goals; never for size | Medium on hidden tasks where the rule parser or goal reading is unsure | 2-3 | Medium (latency, memory limit unknown) | y (Apache-2.0) |
| 6 | Pure-Python joint-space trapezoid, synchronised on the slowest joint, 0.05 rad/step | +10 points x precision per halving of time on every finished repetition | 1-2 | Low | y (ours; `mink` Apache-2.0 is in the image) |
| 7 | VLA background path: official bases only, about 90 % sim / 10 % real sampling, thousands of sim demos per task | Low-medium, background only | 0 (config) | Low | y (SmolVLA Apache-2.0; pi0.5 Gemma with notice) |
| 8 | YOLO26 seg/pose (ultralytics, in the image) trained on our renders, hex corners as keypoints | Medium, only if the U-Net stays the bottleneck after 1-3 | 2-3 | Medium (AGPL-3.0 reaches our whole code repo) | y, with AGPL condition |

### 1. Joint size assignment with per-candidate height [inference]
- For each candidate size k, back-project the mask onto the plane at that candidate's own top-face height
  (nut m = 21.5 / 25.6 / 31 mm; bolt lying = shank or head radius), measure across-flats, and score
  |measured - true_k|. Only the right candidate is self-consistent, so parallax stops inflating the reading.
- Then assign sizes jointly, not per part: the instruction and the goal-view seats already say which sizes must be
  present ("the seat fixes the part size", `task_parse.py`). Use `scipy.optimize.linear_sum_assignment` between
  observed parts and required sizes. Relative order ("the smaller bolt") is far more robust than absolute cuts.
- Scale check [inference]: wrist camera, 61.1 deg vertical FOV, 360 px, at 0.36 m gives about 1.2 mm per pixel,
  so the 10 mm step between nut sizes is about 8 px at the refine height and more if the refine view goes lower.
- Part dimensions: `engine/rc_engine/assets/fasteners/VENDORED.md` [me].

### 2. Render-and-compare against the exact CAD [inference, from the 6D pose survey]
- Render each candidate mesh in MuJoCo (EGL, in the image) at the hypothesised pose in the calibrated wrist view,
  score silhouette IoU or chamfer distance (`cv2.distanceTransform`), optimise x, y, yaw with scipy. Pick the
  size with the best score. We already do exactly this for the fixture (`fit_fixture`).
- Add the two tripod views after refining their extrinsics on the cyan fixture (they jitter by 1.5 cm / 1.5 deg,
  `docs/api.md` [me]). Summing over views removes the size/distance ambiguity of a single view.
- Hex yaw for pockets comes out of the same fit (modulo 60 deg).
- `cv2.rapid` is NOT in our local opencv-contrib 4.13 build [me], so no ready edge tracker; check the image before
  assuming otherwise.

### 3. SAM 2.1 [me]
- `facebook/sam2.1-hiera-small` 46 M params, 0.37 GB; `-large` 224 M, 2.7 GB. Apache-2.0, ungated, created
  2024-09-24. https://huggingface.co/facebook/sam2.1-hiera-small
- Native: `Sam2Model` / `Sam2Processor` exist in our local transformers 5.5.4 [me], so should exist in 5.22.2
  [inference]. Point and box prompts only: prompt with each U-Net instance box or centroid.
- Latency in the judged image: not found anywhere, time it. Budget is fine: our `/act` p50 is 3 ms, so about 80 s
  of the 90 s per repetition is free.

### 4. Organiser reference policy [read, by agent: README, NOTICE, docstrings; code bodies not read]
- https://github.com/w3joe/rc-qwen-visionik-policy, Apache-2.0, pushed 28 Nov 13:13Z. `rivals.md` already
  identifies w3joe as an organiser and tng4480 as a team that vendors its perception code.
- Reusable: `vlm_local/classical/planner.py` grasp modes (washer top-down with gripper 0.82 open and pad tip
  1.5 mm above the table; standing bolt; leaning bolt approached along the fixture wall's inward normal; lying
  bolt pinched across the shank), `closest_hex_yaw`, "hex nut seating with contact wiggle", "contact-guided bolt
  insertion", grasp check from proprioception, post-release re-observation (`finisher.py`, `skills_v2.py`).
- Its own numbers [community report]: 16/24 episodes, every failure a 1,200-step timeout, v2 bolt path off by
  default because it regressed M24. So take the skills, add a time-boxed retry, tune per size.
- [CHECK] RULES.md allows public code and data; it says nothing against reusing another entrant's public code.
  If in doubt ask an organiser. Keep the LICENSE and NOTICE if any code is copied.
- The HF model repo of the same name did not resolve on the public API today [me]; the GitHub repo is the source.

### 5. VLM as a goal cross-check [me for licence, size, class; agent for benchmarks]
| Model | Licence, gated | Size | Native class | Note |
|---|---|---|---|---|
| `Qwen/Qwen3-VL-8B-Instruct` | Apache-2.0, no | 8.77 B, 17.5 GB | `Qwen3VLForConditionalGeneration` (local 5.5.4: yes) | Same model as the organiser stack; plain attention, sdpa is fine; boxes/points in 0-1000 normalised coordinates [read, arXiv 2511.21631] |
| `Qwen/Qwen3-VL-4B-Instruct` | Apache-2.0, no | 4.44 B, 8.9 GB | same | Smaller fallback if memory limit is tight |
| `Qwen/Qwen3.5-9B` | Apache-2.0, no | 9.65 B, 19.3 GB | `Qwen3_5ForConditionalGeneration` (local: yes) | Authors' own: ERQA 55.5, EmbSpatial 83.0, RefSpatial 58.5. Needs `causal_conv1d` / `fla` for speed; without them it "silently falls back to slower" ops [read, transformers docs]. Thinks by default |
| `Qwen/Qwen3.6-27B` | Apache-2.0, no | 27.8 B, 55.6 GB | same | Authors' own: ERQA 62.5, RefSpatial 70.0. Fits 96 GB but download and memory limit make it a gamble |
| `google/gemma-4-12B-it` | Apache-2.0, no | 12.0 B | `Gemma4UnifiedForConditionalGeneration` is NOT in local 5.5.4 [me] | Unconfirmed in 5.22.2: skip unless tested |
- Evidence on size judgement: no benchmark found for "which of two near-identical objects is larger" or "match
  part to same-size hole". Snippets only [unverified]: RocketScience (arXiv 2509.02175) has most open VLMs at
  chance on contrastive spatial relations. All spatial numbers above are the vendors' own.
- So: the VLM reads the instruction and goal images into (kind, relative size word, seat type) and votes when
  our parser and goal-seat reading disagree. Size and seat matching stay with geometry.
- One community latency lead [community report, unverified]: Qwen3-VL-4B about 16 s per call on an RTX 5090,
  blamed on the Conv3d patch embedding, not attention. Time the vision tower in the image before relying on it.
- [CHECK] before use: offline load in an image with transformers 5.22.2, one six-image call timed, peak memory
  against the limit once the dashboard publishes it, `enable_thinking=False` for Qwen3.5.

### 6. Speed [inference]
- Ruckig and toppra are MIT but compiled, and nothing is installed at judging (KSI-019): not usable online.
- With a 1 rad/s joint clamp, the joint limit rather than the 1.5 m/s TCP cap probably binds for most moves
  [inference, not checked]. A hand-written trapezoid synchronised on the slowest joint is enough.
- ManiSkill motion-planning solutions (Apache-2.0,
  https://github.com/haosulab/ManiSkill/tree/main/mani_skill/examples/motionplanning/panda/solutions) have
  `lift_peg_upright.py` and `peg_insertion_side.py` as structure for lying-bolt-to-upright [read: file list only].

### 7. VLA background path
- Start from `lerobot/smolvla_base` (Apache-2.0, ungated) and `lerobot/pi05_base` (licence "gemma", ungated repo)
  [me]. Gemma terms section 3.1 allow redistributing derivatives if we pass on the use restrictions, include the
  terms and a notice, and mark modified files [read, by agent, gemma.ai/resources/terms]. Tag our repo "gemma",
  not Apache.
- Mix: Maddukuri et al., arXiv 2503.24361 [read, by agent; authors' own, real-arm success]: real only 45.3 %,
  real + task-matched sim 81.1 %; default sampling 90 % sim / 10 % real, 99 % still fine on one task, 99.5 % and
  above dropped to about 60 %; 10k to 500 sim demos per task dropped 67 % to 53 %; camera misalignment between sim
  and real cost 11 to 25 points. Not a 24 h result, and for diffusion / GR00T-style policies.
- A sobering lead [community report]: rival `azarath-faisal/reality-check-ur12e-pi05` reports pi0.5 on 1,267
  matched Isaac episodes at 3.5k to 8.5k steps finishing 1 of 8 and 0 of 8 tasks on its own benchmark. Matches
  `rivals.md`. A VLA alone is not close to the scripted path today.

### 8. YOLO26 seg/pose [read, by agent, docs.ultralytics.com]
- In the image (ultralytics 8.4.216), closed-set, must be trained on our own renders. T4 TensorRT at 640: seg 2.1
  to 16.4 ms. Hex corners as keypoints would give size and yaw by PnP [inference].
- AGPL-3.0: weights may be re-uploaded with the licence, but Ultralytics states that models trained with it and
  the whole project must be AGPL-3.0. Our public code repo would have to carry AGPL. One rival
  (`tng4480/reality-check-submission`) already does this [read].
- Only worth it if items 1 to 3 leave segmentation as the bottleneck.

## Perception models checked: licence and install status

Licence, gating, size and dates from the HF API [me]; classes checked in local transformers 5.5.4 [me].

| Model | HF id | Licence, gated | Redistributable | Install-free | Size | Verdict |
|---|---|---|---|---|---|---|
| SAM 2.1 | `facebook/sam2.1-hiera-{small,large}` | Apache-2.0, no | y | y `Sam2Model` | 46 M / 224 M | Use (item 3) |
| SAM 3 | `facebook/sam3` | "SAM License", gated manual | y under the same licence with a copy; needs Vato to accept the gate | y `Sam3Model` (text + exemplar prompts) | 860 M, 10.3 GB | Optional upgrade, licence friction |
| Grounding DINO | `IDEA-Research/grounding-dino-{tiny,base}` | Apache-2.0, no | y | y `GroundingDinoForObjectDetection` | 172 M / 233 M | Skip: cannot size |
| MM Grounding DINO / LLMDet | `openmmlab-community/mm_grounding_dino_*`, `iSEE-Laboratory/llmdet_*` | Apache-2.0, no | y | y `MMGroundingDinoForObjectDetection` | 173 M / 344 M | Skip |
| OWLv2 | `google/owlv2-{base-patch16,large-patch14}-ensemble` | Apache-2.0, no | y | y `Owlv2ForObjectDetection` | 155 M / 438 M | Skip |
| Florence-2 | `florence-community/Florence-2-{base,large}`, `microsoft/Florence-2-*` | MIT, no | y | y `Florence2ForConditionalGeneration` | 232 M / 777 M | Skip |
| YOLOE / YOLO-World | Ultralytics assets | AGPL-3.0 / GPL-3.0 | y under copyleft | Text prompts pip-install CLIP and download 254 MB at first `set_classes()`: fails offline [read] | 35-65 M | Skip |
| DINOv2 | `facebook/dinov2-{small,base,large}` | Apache-2.0, no | y | y | 22-304 M | Skip: near scale-invariant features [inference] |
| DINOv3 | `facebook/dinov3-vitb16-pretrain-lvd1689m` | DINOv3 licence, gated manual | y with notice "Built with DINOv3" | y `DINOv3ViTModel` | 86 M | Skip |
| Depth Anything V2 | `depth-anything/Depth-Anything-V2-Small-hf` (Apache-2.0); Base / Large CC-BY-NC-4.0; Metric-Indoor has no licence field | no | Small y | y `DepthAnythingForDepthEstimation` | 25 M | Skip: relative depth, and three calibrated cameras plus the table plane already give metric size |
| Depth Pro | `apple/DepthPro-hf` | apple-amlr, no | probably, terms not fully read | y | 952 M | Skip |
| Depth Anything 3, MapAnything, VGGT, MoGe-2, UniDepth, Metric3D, DUSt3R / MASt3R | various | Apache to CC-BY-NC(-SA) | mixed | n: each needs its own package | 0.1-1.4 B | Skip |

6D pose with CAD [read, by agent; several rows from README only]:

| Method | Licence | Blocker |
|---|---|---|
| FoundationPose | NVIDIA Source Code License, research only | nvdiffrast + pytorch3d + C++ build; RGB-D by design [unverified] |
| MegaPose | code Apache-2.0, weights licence not stated | panda3d renderer not in the image; half a day to port |
| SAM-6D | no licence | needs depth |
| GigaPose, FoundPose, GoTrack, NIDS-Net, CNOS | MIT or CC-BY-NC | conda envs, bop_toolkit, detectron2, or a MegaPose refiner |
| Co-op (best RGB-only on BOP: AR 0.682, T-LESS 0.682, ITODD 0.506) | no code release found | n/a |
| M3T / ICG / SRT3D | MIT | C++ with GLEW/GLFW, needs an initial pose |

BOP RGB-only unseen-object numbers (https://bop.felk.cvut.cz/leaderboards/pose-estimation-unseen-bop23/core-datasets/,
[read, by agent]) sit at 0.35 to 0.68 AR on textureless industrial sets at 1.7 to 20 s per image. AR thresholds are
lenient; this is not evidence of the few-mm accuracy seating needs.

## Datasets and checkpoints checked [read, by agent, HF API and cards]

| Item | Licence | What | Verdict |
|---|---|---|---|
| `lerobot/berkeley_autolab_ur5` | CC-BY-4.0 | 1,000 eps, 5 Hz, UR5, 7-D EE action, 2 cameras | Skip |
| `indojin/ur5e-multitask-5obj-275ep-1009` | Apache-2.0 | 275 eps, 30 Hz, UR5e, joint + gripper, no wrist camera | Skip |
| `wenyixu101/ur10e-robotiq-2f85` | CC-BY-4.0 | 55 eps, 6 Hz, one camera | Skip |
| `bag100/ur10e-multitask`, `GVLA/UR5_robotiq_85_parallel_real` | Apache-2.0 | 335 / 107 eps | Skip |
| `lerobot/fmb`, `robot-lev/reassemble`, FurnitureBench ports | Apache-2.0 / CC-BY-4.0 | Franka assembly | Skip |
| `azarath-faisal/reality-check-ur12e-fasteners-4img` (rival) | Apache-2.0 | 1,267 Isaac episodes, UR12e + 2F-140, 4 images, custom tar | Skip: different simulator from the scorer, its authors' policy does not finish tasks, and we generate matched MuJoCo demos without limit |
| Community UR checkpoints (`castanetnicolas/diffusion_UR5e_*`, `NNDam/Gr00t-*-UR10E-CUP`, `frazier-z/*ur12e*`, `lucaslim/ur12e-lift-act`) | Apache-2.0, MIT or none | single task, no evaluation | Skip |
| openpi official checkpoints | Gemma | DROID, ALOHA, LIBERO; no UR checkpoint (UR5 is only an example README) | Skip beyond `pi05_base` |
| `nvidia/GR00T-N1.7-3B` | NVIDIA Open Model License (text not read) | 3 B | Skip: no time for a third model family |
| `black-forest-labs/flux-3-action-*` | FLUX Kommunity licence, gated auto [me] | 25-63 GB | Skip: licence text not readable without login, redistribution not verified |

Not found: any direct comparison of "in-domain only" against "in-domain + out-of-domain real UR data" for a
fine-tune of under a day. The prior (it mostly costs time) is neither confirmed nor refuted. DROID = Franka was
not re-checked this pass [unverified].

## Skip list

- Open-vocabulary detectors (Grounding DINO, OWLv2, Florence-2, YOLO-World, YOLOE) for sizing: no evidence any
  of them separates same-shape parts by metric size, and the parts are trivially segmentable already.
- Learned 6D pose (FoundationPose, MegaPose, SAM-6D, GigaPose, FoundPose): compiled dependencies, research-only or
  missing licences, and seconds per image. Our own render-and-compare covers the need.
- Monocular depth and multi-view foundation models (Depth Anything, Depth Pro, VGGT, MapAnything, DUSt3R): we
  have calibrated cameras and a known table plane.
- Asking a VLM which part is larger or which hole matches.
- Out-of-domain robot datasets and community UR checkpoints.
- Rival datasets and rival pi0.5 weights.
- FLUX 3 Action and GR00T as new model families at this stage.
- Gemma 3 / PaliGemma 2 / Cosmos-Reason2 / RoboBrain2.5 / Perception-LM / Moondream 3 as the planner: gated or
  non-Apache, and Qwen3-VL-8B is Apache and ungated.
- Ruckig / toppra online (compiled).

## Disagreements and open checks

- Organiser docs name Gemma and PaliGemma as models that "often restrict redistribution" (SUBMIT.md line 107
  [me]); the Gemma terms as read allow it with conditions, and `lerobot/pi05_base` is itself ungated. Both can be
  true. [CHECK] ask an organiser before a pi0.5 submission.
- One rival tagged a pi0.5 fine-tune Apache-2.0; the base licence is Gemma. Do not copy that.
- [CHECK] class availability in transformers 5.22.2 (checked only in 5.5.4): `Sam2Model`,
  `Qwen3VLForConditionalGeneration`, `Qwen3_5ForConditionalGeneration`.
- [CHECK] latency of SAM 2.1 and Qwen3-VL-8B in the judged image, and peak memory against the unpublished limit.
- [CHECK] a 30-episode size self-test on our own renders for items 1 and 2 before the next submission.
- Not read: BOP-Industrial boards, MegaPose weights licence, FLUX licence text, Reddit / GitHub threads on
  co-training, code bodies of the reference policy.

## Sources (accessed 28 Nov 2026)

- HF API records, `https://huggingface.co/api/models/<id>`, for every model id above [me].
- Our code: `~/VatoLabs/rc-trackC/tracks/C_code_policy/rcpolicy/perception.py`, `task_parse.py`; pack docs
  `contestants/RULES.md`, `KNOWN-ISSUES.md`, `SUBMIT.md`, `docs/api.md`, `assets/fasteners/VENDORED.md` [me].
- https://github.com/w3joe/rc-qwen-visionik-policy (pushed 2026-11-28);
  https://github.com/lucasucal/reality-check-contestants (robotiq_2f140/VENDORED.md).
- https://huggingface.co/facebook/sam3/blob/main/LICENSE; https://ai.meta.com/resources/models-and-libraries/dinov3-license
- https://docs.ultralytics.com/models/yoloe/, /yolo26/, /yolo-world/
- https://huggingface.co/docs/transformers/main/en/model_doc/florence2 and the qwen3_5 docs page
- https://arxiv.org/html/2511.21631 (Qwen3-VL); cards of `Qwen/Qwen3.5-9B`, `Qwen/Qwen3.6-27B`, `google/gemma-4-12B-it`
- https://gemma.ai/resources/terms/
- https://github.com/NVlabs/FoundationPose, https://github.com/megapose6d/megapose6d,
  https://github.com/JiehongLin/SAM-6D, https://github.com/nv-nguyen/gigapose, https://github.com/nv-nguyen/cnos,
  https://github.com/facebookresearch/foundpose, https://github.com/DLR-RM/3DObjectTracking
- https://bop.felk.cvut.cz/leaderboards/pose-estimation-unseen-bop23/core-datasets/
- https://arxiv.org/html/2503.24361 (sim-and-real co-training), https://arxiv.org/html/2506.01844 (SmolVLA)
- https://github.com/Physical-Intelligence/openpi (checkpoint list)
- https://huggingface.co/datasets/azarath-faisal/reality-check-ur12e-fasteners-4img,
  https://huggingface.co/azarath-faisal/reality-check-ur12e-pi05
- https://github.com/haosulab/ManiSkill, https://github.com/google-deepmind/mujoco_menagerie (robotiq_2f85),
  https://github.com/o2ac/o2ac-ur (MIT), https://github.com/pantor/ruckig (MIT), https://github.com/kevinzakka/mink
