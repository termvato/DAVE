# 03 - Models and benchmarks: the strongest open policy besides SmolVLA / pi0 / pi0.5 for one H100 in ~24 h

Research date: 27 Nov 2026. Question: besides SmolVLA and pi0/pi0.5, which open VLA or visuomotor policy is the
strongest choice for fine-tuning plus inference on one H100 within ~24 h, and what do current benchmarks say, and
who measured them?

Evidence tags:
- **[read]**: I read the primary page, code or paper myself.
- **[read\*]**: a research sub-agent I ran read the primary page. It quoted the numbers and URLs, but I did not reopen the page.
- **[snippet]**: search snippet or secondary summary only.
- **[community report]**: forum, issue or blog claim. Treat it as a lead, not a fact.
- **[inference]**: my own reasoning.

"Authors" means the numbers were measured by the people who made the model. "Indep." means a third party measured them.

---

## 0. TL;DR

1. **Best pick besides pi0.5: NVIDIA GR00T N1.7-3B, through LeRobot `--policy.type=groot`.** It is the only candidate that meets all of these at once:
   - about 3B parameters;
   - native support in our LeRobot 0.6.2 checkout;
   - a licence that lets us publish fine-tuned weights publicly (NVIDIA Open Model License);
   - a joint-space "new_embodiment" path with any number of cameras;
   - measured H100 latency of 49-86 ms per 16-action chunk;
   - a fine-tune of 20k steps at batch 64 takes a few H100-hours with the backbone frozen.

   Independent robustness results put it mid-pack, not top:
   - LIBERO-Plus: camera 64.4, lighting 94.9, background 93.7, but robot-init 38.4.
   - LIBERO-Pro2.0: static average 60.0.

   Its one serious operational trap: the processor downloads its tokenizer from the gated repo `nvidia/Cosmos-Reason2-2B` at load time. This breaks offline scoring unless we bundle those files (section 6).
2. **Cheap second run: X-VLA-0.9B** (Apache-2.0, LeRobot `xvla`).
   - Independent LIBERO-Pro2.0 static average 61.2, which matches GR00T. It is the only model with real "Execution" robustness: 71.7 vs about 0 for almost everyone else.
   - Authors' LIBERO 98.1; an independent reproduction got 97.4.
   - Cheap enough to fully fine-tune several times in 24 h.
   - Weakness: trained on clean data only, it collapsed to 20.9% on randomised RoboTwin. Our training data must already be randomised.
3. **Dark horse for robustness: MolmoAct2 (Ai2, Apache-2.0, LeRobot `molmoact2`).**
   - Best independent LIBERO-Pro2.0 static average of 17 policies: 71.2. Observation/camera column 65.1.
   - Heavier: about 5B, and 55 GiB peak training memory on one GB200.
   - Little evidence on single-H100 fine-tuning time.
4. **FLUX 3 Action (Black Forest Labs, the sponsor) is real.**
   - What it is: a 7B "world action model" (video + action diffusion transformer). Released 23 Sep 2026 and natively in our LeRobot (`flux3`).
   - RoboLab-120 score is 42.9% on NVIDIA's leaderboard [read]. That is far above pi0.5 (28.0) and GR00T N1.6 (7.2), and it is the strongest evidence of any open model in an Isaac-Sim, Robotiq-gripper, randomised setting.
   - The brief's "first place at 42.6%" is wrong on both counts: it is **tied 6th** now, and the number is 42.9 / 42.92.
   - Why it is high-risk for 24 h:
     - LeRobot only supports LoRA task adaptation of its SO-101 and DROID packages. A new embodiment needs the separate `flux-action` repo.
     - The base model is gated, and the weights licence ("FLUX Kommunity License") is unverified [snippet].
     - It needs a NATTEN wheel.
     - LeRobot's own doc says "this exact revision still needs GPU and robot validation".
5. **If pi0.5 is allowed, it is still the most robust open VLA in independent tests.** Evidence:
   - LIBERO-Plus robust average 85.3 vs GR00T N1.7 75.1.
   - Best VLA among the established baselines on RoboLab (28.0 vs GR00T N1.6 7.2).
   - #2 on RoboArena's official view.

   None of the newer candidates beats it on independent robustness except Cosmos Policy (non-commercial licence, about 0.6 s latency, 64-H100 training) and MolmoAct2 (on LIBERO-Pro2.0 only).
6. **No candidate supports goal-image conditioning natively.**
   - Grepping `goal_image` across LeRobot policies returns nothing [read].
   - GR00T's cards don't mention it [read\*].
   - The practical route is to feed the goal image as an extra "camera". All shortlisted models take a variable number of views.
   - A published alternative is GIFT (Sep 2026): zero-initialised goal injection, +4.7 on LIBERO [read abstract].
7. **Benchmarks that did not hold up:**
   - LIBERO is saturated. Six systems score 96.5-98.1 in an independent harness, yet spread 14.6 points on LIBERO-Plus.
   - **Camera pose, not lighting, is the dominant failure.** Modern VLAs score 91-99% under lighting changes but 40-73% under camera changes. Wrist-camera displacement was the top failure factor in RoboLab.
   - Undocumented evaluation details swing LIBERO results by up to 55 points.
   - GR00T N1.6 reproduced 8 points below its published SimplerEnv score.

---

## 1. What our local LeRobot 0.6.2 already ships (primary source)

[read] `~/VatoLabs/lerobot` (HEAD d3793b7, 23 Oct 2026, version 0.6.2) has these policy types. The date is when the policy was added, from `git log`.

| Policy type | Model | Added | Size | Licence (weights) | Notes |
|---|---|---|---|---|---|
| `groot` | GR00T N1.7 | 3 Jul 2026 (N1.5 support removed) | 3B | NVIDIA Open Model License | Cosmos-Reason2-2B (Qwen3-VL) backbone. LIBERO in LeRobot: 95 / 100 / 98 / 93 = 96.5% avg (NVIDIA checkpoints, ≥50 episodes per suite) [read docs/source/groot.mdx] |
| `xvla` | X-VLA | 3 Dec 2025 | 0.9B | Apache-2.0 | Florence2 encoder, bart-large tokenizer, flow matching, soft prompts. `action_mode=auto`, `num_image_views`, `empty_cameras` [read xvla.mdx] |
| `multi_task_dit` | TRI-style CLIP + DiT | 27 Mar 2026 | ~450M | Apache code, CLIP MIT | LIBERO 87.0 / 98.2 / 93.8 / 83.2 = 90.6 (LeRobot run, 100k steps, batch 320) [read] |
| `eo1` | EO-1 | 7 May 2026 | 3B (Qwen2.5-VL-3B) | Apache integration; check card | |
| `molmoact2` | MolmoAct2 | 27 May 2026 | ~5B | Apache-2.0 + Ai2 responsible-use | LIBERO in LeRobot 98.25 (original) / 97.20 (port) [read]. 55.15 GiB peak on 1×GB200 |
| `vla_jepa` | VLA-JEPA | 4 Jun 2026 | Qwen3-VL-2B + DiT-B | Apache-2.0 | LIBERO 95 / 100 / 98 / 93 [read] |
| `fastwam` | FastWAM | 1 Jul 2026 | Wan2.2-5B based | – | LIBERO 97.6 / 99.0 / 95.0 / 94.0 [read] |
| `evo1` | EVO1 | 3 Jul 2026 | InternVL3-1B | – | LIBERO 97.0 / 99.2 / 96.6 / 93.8, measured on 2×H100 [read] |
| `lingbot_va` | LingBot-VA | 3 Jul 2026 | ~5B DiT + ~20 GB frozen encoders | – | EEF-pose actions. Full FT needs LoRA/offload on 24-32 GB [read] |
| `lawam` | LaWAM | 17 Sep 2026 | Qwen3-VL based | – | LIBERO 98.4 / 99.6 / 98.0 / 98.0, MuJoCo 3.3.2 only. One task went 18/50 → 47/50 by downgrading MuJoCo [read] |
| `flux3` | FLUX 3 Action | 23 Sep 2026 | 7B | FLUX Kommunity (unverified), gated | LoRA task adaptation only (section 3.4) |
| `dm05` | DM0.5 (Dexmal) | 6 Oct 2026 | 6B | Gemma | LeRobot check: 197/200 LIBERO [read] |
| `fineart_vla` | pi0.5 + language head | 6 Oct 2026 | ~3.6B | Apache (+ Gemma terms) | |
| `wall_oss_05` | Wall-OSS-0.5 (X Square) | 22 Oct 2026 | 4B | Apache-2.0 | Base checkpoint only; no sim numbers |
| `lingbot_vla_v2` | LingBot-VLA 2.0 (Robbyant) | 23 Oct 2026 | ~6B (Qwen3-VL-4B + MoE expert) | Apache-2.0 | Full FT >80 GB ("shard when one GPU too small") [read] |

- Also present: act, diffusion, pi0, pi05, pi0_fast, smolvla, wall_x, vqbet, tdmpc, plus `rtc` (real-time chunking).
- **None declares a goal-image input** [read: grep over `src/`].

---

## 2. Candidate-by-candidate

### 2.1 NVIDIA GR00T N1.5 / N1.6 / N1.7 / GR00T 2

**Versions and status**

| Version | Status | Source |
|---|---|---|
| N1.5 | Weights under the NVIDIA One-Way **Noncommercial** License. Removed from LeRobot. | [read\*] HF card; [read] groot.mdx |
| N1.6 | Dec 2025. Same noncommercial licence. | [read\*] HF card / research.nvidia.com/labs/gear/gr00t-n1_6 |
| **N1.7-3B** | GA (HF card last modified 10 Nov 2026). **NVIDIA Open Model License.** Cosmos-Reason2-2B / Qwen3-VL backbone, 16-layer flow-matching DiT, 4 denoising steps. | [read] https://huggingface.co/nvidia/GR00T-N1.7-3B |
| GR00T 2 | Launched at CoRL on 9 Nov 2026 as a "world action model". "Code available in December." No weights on HF. **Not usable now.** | [read\*] therobotreport.com, research.nvidia.com/labs/gear/gr00t-2 |

**Licence of N1.7: confirmed that fine-tuned weights may be published.** [read\*] NVIDIA Open Model License text:
- "You may reproduce and distribute copies of the Model or Derivative Models"
- "You are and will be the owner of Your Derivative Models"

Obligations when publishing:
- Include the licence and a NOTICE file saying "Licensed by NVIDIA Corporation under the NVIDIA Open Model License".
- Write "Built on NVIDIA Cosmos" in the README.
- Do not bypass guardrails.

**Latency on H100.** NVIDIA, HF card, 1 camera, 4 steps, 16-action chunk [read]:
- PyTorch eager: 85.8 ms
- `torch.compile`: 48.6 ms
- TensorRT full pipeline: 27.9 ms

Independent figure [read]: 74.9 ms eager on an H100 NVL, 12 ms per denoise step eager and 5.1 ms compiled (Chalmers, arXiv 2611.06710, 4 Nov 2026).

With 3-4 views the backbone cost grows [inference], but at 20 Hz a 16-step chunk lasts 0.8 s, so there is plenty of headroom.

**Fine-tune cost** [read\*] (Isaac-GR00T README):
- H100, frozen backbones: ≈193 samples/s.
- So 20k steps × batch 64 ≈ 2 h of compute, plus data loading [inference].
- Run-to-run variance is 5-6%.

LeRobot recipe [read groot.mdx]: batch 64, 20k steps, `use_relative_actions=true`, gripper excluded from the relative transform, ColorJitter augmentation.

LeRobot default tuning flags [read configuration_groot.py]:
- trained: `tune_projector`, `tune_diffusion_model`, `tune_vlln`
- frozen: `tune_llm=False`, `tune_visual=False`
- `tune_top_llm_layers` can partially unfreeze the LLM.

**Benchmarks**

| Benchmark | Result | Who | Tag |
|---|---|---|---|
| LIBERO avg | 96.5% via LeRobot (NVIDIA ckpts) | NVIDIA | [read] |
| LIBERO | ≈97 (N1.7 numbers identical to N1.6, likely carried over) | NVIDIA | [read\*] |
| LIBERO clean | 97.88 | Indep. (IndustrialVLA-Bench, 8 Oct 2026) | [read] |
| SimplerEnv Fractal / Bridge | 72.5 / 62.3 | NVIDIA | [read\*] |
| RoboCasa (24 tasks) | 70.8 | NVIDIA | [read\*] |
| **LIBERO-Plus**, by dimension | camera 64.4, robot 38.4, language 83.9, light 94.9, background 93.7, noise 84.4, layout 74.9; robust avg 75.1 (pi0.5: 85.3) | Indep., protocol-faithful (arXiv 2609.25562) | [read] |
| **LIBERO-Pro2.0** | static 60.0 (observation 48.5), runtime 63.9, base 90.4 | Indep. (arXiv 2610.24587, 17 Oct 2026) | [read] |
| **RoboLab-120** (N1.6) | 7.2%, rank 15 of 17 (N1.7 not listed) | NVIDIA SRL leaderboard | [read] |
| RoboArena | no N1.6/N1.7 row found | – | [read\*] |

**Reproducibility problems**
- SimplerEnv reproduced 8 points below the published score.
- One harness scored 0% until it supplied an end-effector field that exists only in an internal fork (vla-eval, arXiv 2603.13966) [read\*].
- Isaac-GR00T issue #747 (Aug 2026): 0% on the N1.7 LIBERO-10 checkpoint [community report].
- Issue #785 (Oct 2026): jitter and no error recovery [community report].
- Issue #200 (2025): a UR5 run stopped about 5 cm short of targets [community report].

**Inputs**
- A variable number of camera frames [read card].
- Joint-space `NON_EEF` actions for new embodiments: arm relative, gripper absolute [read\*].
- Built-in background-noise / colour-tint augmentation (`--extra-augmentation-config`) [read\*].
- No native goal image [read\*].

### 2.2 X-VLA-0.9B (Tsinghua AIR et al., ICLR 2026)

**Setup**
- Apache-2.0. LeRobot `xvla`. 0.9B parameters.
- Florence2 encoder, soft prompts per domain, flow matching with 10 steps, chunk 32 [read xvla.mdx].

**Authors' results** (arXiv 2510.10274 Table 2) [read]:

| Benchmark | X-VLA | Comparisons |
|---|---|---|
| LIBERO (Spatial / Object / Goal / Long / avg) | 98.2 / 98.6 / 97.8 / 97.6 / 98.1 | pi0 94.1, GR00T-N1 93.9, OpenVLA-OFT 97.1 |
| Simpler (Google VM / VA / WidowX) | 80.4 / 75.7 / 95.8 | |
| CALVIN ABC→D | 4.43 | |
| RoboTwin 2.0 (Easy / Hard) | 70.0 / 39.0 | |

**Independent results**
- vla-eval reproduced LIBERO 97.4, Simpler WidowX 94.8 and CALVIN 4.30, close to the published numbers. But the score moves 97.8 → 42% depending on which state source is used [read\*].
- LIBERO-Pro2.0 [read]:
  - static 61.2, with Execution 71.7 (best of 17 except LingBot-VA's 86.7);
  - observation 49.3;
  - runtime 66.0;
  - base 95.0.
- RoboTwin 2.0, trained on clean data and tested randomised: **20.9%**, vs pi0.5 46.0 (collated in PerturBot, arXiv 2610.04616) [read\*].
- VLA-Retain (arXiv 2610.27698, 20 Oct 2026) [read abstract]: tuning X-VLA on camera-view data gave **+69.4 points on the camera target** but −4.6 points elsewhere. So its camera fragility is fixable with diverse-view training data.

**Community sim fine-tune** (`wsagi/X-VLA-PickOrange`; LeIsaac/Isaac Sim, SO-101, 50 demos, 10k steps, about 18 min on an RTX 4090) [read, community]:
- 30-44% success.
- **`n_action_steps=8` (the LeRobot default) gave 0/18; 32 gave 6/18.**
- The default LeRobot augmentation hurt by 11 points with 50 demos.
- Offline action MSE did not predict closed-loop success.

**Latency:** no published H100 number found. Expect it to be fast given 0.9B [inference].

### 2.3 MolmoAct2 (Ai2, arXiv 2605.02881, May 2026)

- Apache-2.0 with Ai2 responsible-use guidelines [read molmoact2.mdx].
- About 5.4B [snippet presenc.ai].
- MolmoER VLM with a flow-matching action expert and OpenFAST.

**Results**
- LIBERO in LeRobot: 98.25 [read].
- **Independent LIBERO-Pro2.0: best static average of 17 policies (71.2)**, observation 65.1, runtime 76.9 [read].

**Costs and gaps**
- Peak memory of the LeRobot port on one GB200: 55.15 GiB [read], so it should fit on an 80 GB H100 [inference].
- No independent H100 latency figure. The paper only says "a fraction of prior latency" [read abstract].
- Fewer community reports than GR00T or X-VLA.

### 2.4 FLUX 3 Action (Black Forest Labs, sponsor)

**What it is**
- A 7B "world action model". A frozen video VAE and a Qwen3-VL text encoder feed a DiT that jointly denoises the next 32 frames and 32 actions; only the actions are returned at inference.
- Packages: `flux-3-action-base`, `-so101`, `-droid`.
- The DROID package uses **3 cameras, 8 absolute joint-position channels, 15 Hz**.
- Variants: base (4 steps with guidance), guidance-distilled (4 steps), step-distilled (1 step); BF16 and FP8 [read flux3.mdx; read github.com/black-forest-labs/flux-action].
- Released 23 Sep 2026 [read: LeRobot commit date; snippet press].

**Benchmarks**
- RoboLab-120: 42.9%, tied 6th of 17 [read NVIDIA leaderboard, 27 Nov 2026]. BFL reports 42.92% (515/1200), 42.2% for the guidance-distilled checkpoint and 38.3% for the 1-step checkpoint [read\* / snippet alphasignal].
- Real Franka, Positronic Robotics, BFL-commissioned: 28/30, vs pi0.5 13/30 and Cosmos3-Nano 27/30 [snippet]. Not independent.
- No LIBERO-Plus or other robustness study of it found [read\*].

**Practicality for us**
- LeRobot supports LoRA adaptation of the SO-101/DROID packages only. A new embodiment needs the standalone `flux-action` repo, where you define action/conditioning heads, camera layout and normalisation. "Equal dimensions alone do not make another robot's heads reusable." [read flux3.mdx]
- The LeRobot DROID-LoRA path is marked "Experimental … not yet validated" [read].
- Dependencies: NATTEN wheel, gated base, Qwen3-VL text encoder about 8.3 GiB [read].
- Speed: "1.45-1.66× faster than pi0.5 per second of robot motion" (BFL claim) [snippet]. No H100 ms figure.

**Licence**
- Code: Apache-2.0 [read\*].
- Weights: "FLUX Kommunity License v1.0", gated [snippet]. Terms on redistributing fine-tunes are **unverified**. The HF page returned 401 to us.

### 2.5 Other candidates (shorter)

| Model | Params | Licence | Fit for us | Key numbers (who) |
|---|---|---|---|---|
| **LingBot-VLA 2.0** (Robbyant, Jul 2026) | ~6B | Apache-2.0 | In LeRobot; full FT >80 GB; 120-180 ms per chunk with CUDA graphs (RTX PRO 6000) | RoboTwin 2.0 clean 93.52 / randomised **92.80** vs pi0.5 82.74 / 76.76 (authors' upstream) [read lingbot_vla_v2.mdx] |
| **DM0.5** (Dexmal, 9 Jul 2026) | 6B | Gemma (derivatives redistributable with Gemma terms) | In LeRobot; 8 GPUs recommended for training. A UR5 checkpoint exists (`DM05-Table30v2-UR5`, EEF-relative) | Authors: LIBERO 99.0; RoboTwin rand 93.3; VLA-Arena L2 44.1 vs pi0.5 24.5; RoboDojo-Sim SR 19.3 vs GR00T-N1.7 1.3 [read opendm README; read HF cards] |
| **Wall-OSS-0.5** (X Square, 28 May 2026) | 4B | Apache-2.0 | In LeRobot, base only | Authors: real 15-task progress +17.5 points over pi0.5 [snippet]; no sim benchmarks |
| **LingBot-VA** | ~5B + encoders | – | EEF-pose output | LIBERO-Pro2.0 static 68.7, runtime 81.8 (best) [read] |
| **Cosmos Policy** (NVIDIA, Jan 2026) | 2B | NVIDIA **noncommercial** | 48 h on 64 H100 for LIBERO; 0.61 s per chunk on H100 | Authors: LIBERO 98.5, RoboCasa 67.1. Indep.: LIBERO-Plus camera 72.7 (best), LIBERO-Pro2.0 70.8 [read / read\*] |
| **Cosmos3-Edge-Policy-DROID** (NVIDIA, Jul/Aug 2026) | 4B | OpenMDW-1.1 (permissive) | ~1.3 s per 32-action chunk on H100 [read\*]; 1.53 s on Thor [read]; post-training 17k GB200-hours | RoboLab 22.9 [read leaderboard]. Nano (16B) 36.8 |
| **OpenVLA-OFT** | 7.5B | MIT + Llama-2 community terms | Not in LeRobot; ≥25 GB to fine-tune | Authors LIBERO 97.1. Indep. LIBERO-Plus camera 59.7, robot 37.2 [read\*]; LIBERO-Pro2.0 58.9 [read]; 42.4 ms eager H100 [read] |
| **VLA-Adapter(-Pro)** | 0.5B | MIT | Not in LeRobot; "~8 h on a consumer GPU" | Authors: LIBERO 97.3 / 98.5, 36.5 ms. No robustness data [read\*] |
| **EVO1** | ~1B | – | In LeRobot | LIBERO 96.6, LeRobot-measured [read] |
| **InternVLA-A1** (Jan 2026) | 2B / 3B | **CC BY-NC-SA 4.0** | Not in LeRobot | Authors: RoboTwin +2.6 over pi0.5 [snippet] |
| **InternVLA-M1** | ~4B | MIT (per tracker) | Not in LeRobot | Authors: LIBERO 95.9 [snippet] |
| **RDT-2** (Sep 2025 / Feb 2026) | 7B | open (check) | UMI-specific end effector; 16 GB inference | Zero-shot claims; no sim benchmarks [snippet] |
| **GO-1** (AgiBot, Sep 2025) | InternVL2.5-2B + experts | **CC BY-NC-SA 4.0** | Not in LeRobot. GO-2 closed [snippet] | – |
| **Gemini Robotics On-Device (2)** | – | **Closed**, trusted testers only | Cannot go in a public HF repo | [snippet: deepmind model card, 30 Jul 2026] |
| **SpatialVLA / DexVLA** | 4B / ~3B | MIT + Gemma / head CC-BY-NC | Stale (repos dormant since 2025) | SpatialVLA LIBERO 78.1 [read\*] |
| **GR00T 2** | Turbo 2B | not released | Code "in December" | – |

---

## 3. Benchmarks: what they say and who measured them

### 3.1 LIBERO is saturated and fragile as an evaluation

- **Saturation:**
  - An independent harness (IndustrialVLA-Bench, 2609.25562, 8 Oct 2026) puts six open systems at 96.52-98.10 clean [read]: pi0.5 96.5, GR00T-N1.7 97.9, Cosmos Policy 97.6, Xiaomi-R0 98.1, UnifoLM 97.9, FastWAM 96.6.
  - Nearly every LeRobot policy doc reports 95-99 [read].
- **Evaluation details swing results.** vla-eval (2603.13966, Mar 2026, indep.) [read\*]:
  - X-VLA's state source: 97.8 → 42.
  - OFT quaternion normalisation: Long suite 95 → 56.
  - LaWAM's doc shows a MuJoCo-version effect: one task 18/50 → 47/50 [read].
- **Train/test overlap:** under LIBERO-PRO's generalised setting, models above 90% fall to about 0% [snippet].

### 3.2 Robustness suites (the most relevant evidence, since our cameras, lighting and materials are randomised)

**LIBERO-Plus, independent, protocol-faithful rows** (2609.25562) [read], success %:

| Model | Camera | Robot init | Language | Light | Background | Noise | Layout | Robust avg |
|---|---|---|---|---|---|---|---|---|
| pi0.5 | 70.6 | 75.1 | 86.0 | 96.8 | 95.8 | 87.1 | 86.5 | **85.3** |
| GR00T N1.7 | 64.4 | **38.4** | 83.9 | 94.9 | 93.7 | 84.4 | 74.9 | 75.1 |
| FastWAM | 44.7 | 72.0 | 67.0 | 94.2 | 66.6 | 67.2 | 79.5 | 70.7 |
| Cosmos Policy (pending verification) | **72.7** | 52.6 | 89.1 | 98.5 | 84.9 | 90.2 | 84.0 | 80.5 |

**LIBERO-Plus, authors' own runs** (2510.13626 v3) [read\*]:
- OpenVLA camera 1.1.
- pi0 camera 15.8.
- OpenVLA-OFT camera 59.7, or 16.8 without the wrist camera.
- OFT mixed-SFT on perturbed data: camera 92.8.

**LIBERO-Pro2.0** (2610.24587, 17 Oct 2026, 17 policies on official checkpoints, independent of the model makers) [read]:

| Policy | Base | Static avg | Observation | Execution | Robot | Runtime avg |
|---|---|---|---|---|---|---|
| MolmoAct2 | 97.2 | **71.2** | 65.1 | 0.0 | 85.0 | 76.9 |
| Cosmos Policy | 97.5 | 70.8 | **70.8** | 4.2 | 82.5 | 72.2 |
| LingBot-VA | 98.5 | 68.7 | 35.7 | **86.7** | 98.3 | **81.8** |
| pi0.5 | 93.3 | 66.7 | 43.3 | 0.8 | 85.0 | 73.8 |
| X-VLA | 95.0 | 61.2 | 49.3 | 71.7 | 61.7 | 66.0 |
| GR00T N1.7 | 90.4 | 60.0 | 48.5 | 0.0 | 77.9 | 63.9 |
| OpenVLA-OFT | 97.1 | 58.9 | 46.3 | 0.0 | 66.5 | 64.6 |
| FastWAM | 97.8 | 55.9 | **5.2** | 2.8 | 87.5 | 70.1 |
| pi0 | 63.8 | 38.6 | 60.0 | 5.0 | 19.2 | 35.3 |

- Rankings differ between suites. pi0.5 is best on LIBERO-Plus camera but mid on the LIBERO-Pro2.0 observation column. [inference] Robustness is perturbation-specific, so nothing replaces evaluating on our own randomisation.

**"Is Success All You Need?"** (2610.01351, 1 Oct 2026, indep.) [read\*]:
- Lighting is 91-99% for all models.
- Camera shift degrades success and also trajectory quality (longer, jerkier paths). That matters for our time and precision terms.

**VLA-Retain** (2610.27698) [read abstract]:
- Tuning the vision module for one perturbation hurts the others in 8 of 10 configurations.
- **Train on all randomisations at once, not one at a time.**

### 3.3 RoboLab-120: the closest public analogue to our setting

**What it is**
- NVIDIA SRL; RSS 2026; arXiv 2604.09860.
- Built on **Isaac Sim / Isaac Lab**.
- A DROID Franka with a **Robotiq gripper**, external and wrist cameras.
- 120 tasks, with lighting, camera, background and texture perturbations.
- Policies are trained on real DROID data and evaluated zero-shot in sim [read\*].

**Leaderboard** (read 27 Nov 2026, submissions paused) [read]:

| Rank | Policy | Type | Success |
|---|---|---|---|
| 1 | AMP1 | agentic | 86.0 |
| 2 | SenseNova-RoboRSI | agentic | 57.1 |
| 3 | Lakeside | LWM | 51.0 |
| 4 | BiMind v0.5 | VLA | 49.2 |
| 5 | Praxis-1 | WAM | 46.2 |
| 6= | **FLUX 3 Action** | WAM | **42.9** |
| 6= | Cosmic | – | 42.3 |
| 8 | Cosmos3-Nano-Policy | – | 36.8 |
| 11= | **pi0.5** | VLA | **28.0** |
| 12 | DreamZero | – | 25.7 |
| 13 | Cosmos3-Edge-Policy | – | 22.9 |
| 14 | pi0-FAST | – | 15.5 |
| 15 | **GR00T N1.6** | VLA | **7.2** |
| 16 | pi0 | – | 5.0 |

**Perturbation study** (authors, Table II) [read\*]:
- pi0.5 holds 85-100% under lighting and texture changes.
- External camera shift: 85%. **Wrist camera shift: 60%**.
- pi0 falls to 0-7% under shadows or overexposure.
- Wrist-camera displacement was the dominant failure factor.

### 3.4 Other leaderboards

- **RoboArena** (real DROID, pairwise ranking, official view as of 1 Nov 2026, distributed evaluators) [read\*, secondary mirror]:
  - DreamZero 1735; pi0.5-DROID 1608; pi0-FAST 1582; pi0 1461.
  - No GR00T, MolmoAct2 or FLUX 3 rows found.
  - About 58% of evaluations come from one organisation.
- **RoboTwin 2.0**:
  - Paper baselines, clean / randomised [read\*]: pi0 46.4 / 16.3; DP3 55.2 / 5.0; DP 28.0 / 0.6; ACT 29.7 / 1.7.
  - 2026 authors' claims: LingBot-VLA-2 92.8 randomised; DM0.5 93.3 randomised.
  - Trained clean, tested randomised: X-VLA 20.9, pi0.5 46.0 [read\*].
- **RoboCasa365** (Mar 2026, authors of the benchmark) [read\*]: GR00T N1.5 20.0, pi0.5 16.9, pi0 15.0, DP 6.1.
- **BEHAVIOR-1K 2025:** 1st and 2nd places were both pi0.5-based (Q 0.26 / 0.25) [read\*]. 2026 results not yet found.
- **New in 2026:**
  - RoboDojo (DM0.5 first, SR 19.3) [read opendm].
  - VLA-Arena; RoboColiseum; RoboChallenge Table30 (UR5 among its arms) [read opendm, snippet].
  - IndustrialVLA-Bench [read]; LIBERO-Pro2.0 [read].
  - Isaac Lab-Arena (evaluation framework, no public board) [snippet].

### 3.5 Non-VLA baselines (Diffusion Policy, ACT, DiT from scratch)

From the sub-agent report; key papers [read\*]:

- **Clean, in-distribution, lots of data: from-scratch policies roughly match VLAs.**
  - TRI LBM study (2507.05331): a fine-tuned pretrained DiT beat single-task from-scratch training on only 3 of 16 sim tasks in clean conditions, but on 10 of 16 under distribution shift.
  - LeRobot `multi_task_dit` reaches LIBERO 90.6, vs SmolVLA 87.3 and pi0 94.2 [read].
  - An SO-101 study (2610.37170, Oct 2026): ACT led from 100 demos onward [read\* abstract].
- **Under randomisation they collapse unless trained on randomised data.** RoboTwin 2.0 Hard: DP 0.6, ACT 1.7, DP3 5.0, vs pi0 16.3.
- **Precise insertion: BC plateaus whatever the policy.**
  - ResiP (FurnitureBench): DP 12% → 94% with residual RL; BC is about 56% even with 10k demos.
  - A 0.75 mm peg-in-hole test: pi0.5 24/50 for the insert alone, 0/50 end-to-end.
  - Intrinsic's AI for Industry Challenge (UR5e insertion, Sep 2026): 90% of top teams used learned pose estimation plus rule-based, force-guarded insertion [read\* blog; community forum].

**Verdict on the brief's question** [inference]: "Do non-VLAs beat VLAs on narrow sim tasks with lots of data?"
- Roughly tie when the data covers the test distribution.
- Lose under unseen shift.
- Neither solves sub-millimetre seating alone.
- With hidden tasks at 1.5× weight and per-run randomisation, a pretrained VLA is the safer core. A from-scratch DiT is a worthwhile cheap parallel baseline.

---

## 4. Key numbers table (one row per candidate)

| Model | Params | In our LeRobot | Fine-tuned weights public OK? | H100 latency (who) | Clean LIBERO (who) | Indep. robustness |
|---|---|---|---|---|---|---|
| GR00T N1.7 | 3B | yes | **Yes** (OML; NOTICE + "Built on NVIDIA Cosmos") | 85.8 eager / 48.6 compile / 27.9 TRT (NVIDIA); 74.9 eager (Chalmers) | 96.5 (NVIDIA via LeRobot); 97.9 (indep.) | L+ camera 64.4, robust 75.1; LP2 60.0 |
| X-VLA | 0.9B | yes | Yes (Apache) | n/a (small) | 98.1 (authors); 97.4 (indep.) | LP2 61.2; RoboTwin clean→rand 20.9 |
| MolmoAct2 | ~5B | yes | Yes (Apache) | n/a | 98.25 (LeRobot) | LP2 **71.2** (best) |
| FLUX 3 Action | 7B | LoRA on SO-101/DROID only | Unverified (FLUX Kommunity, gated) | n/a; BFL claims 1.45-1.66× pi0.5 | – | RoboLab 42.9 (leaderboard; BFL-submitted) |
| LingBot-VLA 2.0 | ~6B | yes | Yes (Apache) | 120-756 ms (RTX PRO 6000, LeRobot) | – | (authors) RoboTwin rand 92.8 |
| DM0.5 | 6B | yes | Yes with Gemma terms | n/a | 99.0 (authors); 98.5 / 200 eps (LeRobot) | (authors only) |
| Wall-OSS-0.5 | 4B | yes | Yes (Apache) | n/a | – | – |
| Cosmos Policy | 2B | no | **No** (noncommercial) | 610 ms (authors) | 98.5 (authors); 97.6 (indep.) | L+ camera 72.7; LP2 70.8 |
| OpenVLA-OFT | 7.5B | no | Yes (MIT + Llama-2 terms) | 42.4 eager (Chalmers) | 97.1 (authors) | L+ camera 59.7; LP2 58.9 |
| VLA-Adapter | 0.5B | no | Yes (MIT) | 36.5 ms (authors) | 97.3-98.5 (authors) | – |
| multi_task_dit (scratch) | 0.45B | yes | Yes | ~10 DDIM steps → tens of ms [inference] | 90.6 (LeRobot) | – |
| *ref:* pi0.5 | 3.6B | yes | Yes with Gemma terms | 111.6 eager / 34 compiled (Chalmers) | 96.5 (indep.) | L+ robust **85.3**; LP2 66.7; RoboLab 28.0 |
| *ref:* SmolVLA | 0.45B | yes | Yes | 208 ms eager per 50-action chunk (Chalmers) | 87.3 (authors); 40-76 user repro | – |

L+ = LIBERO-Plus (IndustrialVLA-Bench, independent). LP2 = LIBERO-Pro2.0 static average (independent).

---

## 5. Claims tested

| Claim (from brief / common belief) | Verdict | Why |
|---|---|---|
| FLUX 3 Action "places first on RoboLab-120 at 42.6%" (LeRobot `flux3/README.md` says this) | **Contradicted (partly)** | Leaderboard shows 42.9%, **tied 6th** [read]. It was first only around launch (Sep 2026) [read\*]. Number sources give 42.2 / 42.92; nothing gives 42.6. Still the best of the open-weights DROID policies we could verify. |
| GR00T N1.5/N1.6/N1.7 supported in LeRobot | **Partly** | N1.7 only. N1.5 removed (pin lerobot 0.5.1) [read groot.mdx]. |
| NVIDIA licence allows publishing GR00T fine-tunes | **Confirmed for N1.7**, **noncommercial for N1.5/N1.6** | OML text [read\*]; N1.5/N1.6 cards [read\*]. |
| Gemini Robotics On-Device is closed | **Confirmed** | Trusted testers only, including On-Device 2 (Jul 2026) [snippet]. |
| "~3B is the sweet spot" | **Unclear** | GR00T N1.7 (3B) and pi0.5 (3.6B) fit. But the independent robustness leaders are 2B (Cosmos Policy) and ~5B (MolmoAct2), and X-VLA at 0.9B ties GR00T on LIBERO-Pro2.0. Size does not predict robustness [inference]. |
| LIBERO is saturated | **Confirmed** | 96.5-98.1 spread of 1.6 points; up to 55-point swings from evaluation details [read / read\*]. |
| LIBERO-Plus shows fragility to camera **and lighting** | **Camera confirmed; lighting mostly contradicted for modern VLAs** | Lighting is 91-99% for pi0.5, GR00T N1.7 and Cosmos Policy [read]; only old models and pi0 collapse. Camera is 40-73% [read]. Wrist-camera shift is the worst [read\*]. |
| Non-VLAs beat VLAs on narrow sim tasks with lots of data | **Unclear: tie in distribution, lose under shift** | TRI LBM, RoboTwin Hard, LeRobot DiT 90.6 [read\* / read]. |
| Any model supports goal-image conditioning natively | **Contradicted** for all shortlisted models | No `goal_image` in LeRobot [read]. Octo (2024) did, but it is stale. GIFT (Sep 2026) is a recipe, not a model [read abstract]. |
| GR00T benchmark numbers hold up independently | **Mixed** | LIBERO clean reproduces (97.9). SimplerEnv −8 points. LIBERO-Plus robot-init 38.4. RoboLab N1.6 7.2% [read / read\*]. |
| X-VLA "near-pi0 with 1% params tuned" / strong generalist | **Mixed** | Clean LIBERO reproduces. Randomised RoboTwin collapses when trained clean (20.9) [read\*]. Fixable with diverse-view data (+69 points) [read abstract]. |

---

## 6. What this means for our plan (concrete settings)

**A. Model portfolio for the team of four** [inference]:

1. **Main track: pi0.5 (if we allow it) or GR00T N1.7.** Choosing among non-pi models, GR00T N1.7:

   ```
   lerobot-train --policy.type=groot --policy.base_model_path=nvidia/GR00T-N1.7-3B \
     --policy.embodiment_tag=new_embodiment --policy.use_relative_actions=true \
     --policy.relative_exclude_joints='["gripper"]' --policy.chunk_size=16 --policy.n_action_steps=8..16 \
     --policy.use_bf16=true --batch_size=64 --steps=20000 \
     --dataset.image_transforms.enable=true  (ColorJitter recipe from groot.mdx)
   ```

   - Try `--policy.tune_top_llm_layers=4` as an ablation. The visual tower is frozen by default; pi0.5 evidence says unfreezing or LoRA on the vision encoder fixes camera fragility (2512.02902: camera 48.5 → 90.8) [read\*].
   - Feed the goal image as a 4th visual key, e.g. `observation.images.goal`.
2. **Second track: X-VLA-0.9B, full fine-tune** (it is cheap):
   - `--policy.path=lerobot/xvla-base --policy.action_mode=auto --policy.dtype=bfloat16`
   - `--policy.num_image_views=4` (wrist, left, right, goal)
   - all components unfrozen (default 0.1× learning rate on the VLM)
   - **`n_action_steps` equal to `chunk_size` (32) at first, then sweep 16**
   - Test the default LeRobot image augmentation; it hurt in a 50-demo sim run.
3. **Third track: `multi_task_dit` from scratch** on the same randomised data, as a cheap control:
   - `num_inference_steps=10`, horizon 16-32 at 20 Hz.
   - Expect it to tie in distribution and lose on hidden tasks.
4. **Optional high-upside track: FLUX 3 Action, or MolmoAct2 if it is fast enough** (see section 7). Only if someone can de-risk the setup in under 3 hours.

**B. Data recipe (the biggest lever according to every robustness paper):**
- Generate demos with **all** randomisations on, especially camera pose (including wrist-camera mount jitter), and mix them in every batch. Do not train clean and hope.
- VLA-Retain: single-axis tuning hurts other axes.
- LIBERO-Plus: mixed perturbed-data SFT took OFT camera 56 → 93.

**C. Offline and public-repo packaging (scoring loads weights offline from one public HF repo):**
- **GR00T:** `processor_groot.py` calls `AutoTokenizer/Qwen2VLImageProcessor.from_pretrained("nvidia/Cosmos-Reason2-2B")` at build time [read code]. That repo is gated [read\*]. Bundle the processor and tokenizer files in our repo, point `model_name` / base path at the local copy, and test with `HF_HUB_OFFLINE=1` before the first submission.
- Add the OML licence file, a NOTICE file and the "Built on NVIDIA Cosmos" line.
- X-VLA needs the `facebook/bart-large` tokenizer bundled.
- FLUX 3 needs the VAE and the Qwen3-VL text encoder bundled. Their redistribution terms are unverified.

**D. Evaluation discipline:**
- At least 36 episodes per A/B comparison; 18 episodes gives ±15% confidence intervals [community report].
- Offline action-MSE does not predict closed-loop success [community report; GR00T issue #414].
- Always evaluate under the full randomisation, with held-out camera poses.

**E. Precision and seating:**
- Plan a scripted or compliant final seat, such as a spiral search with force checks, or a small residual policy.
- BC plateaus on sub-mm insertion regardless of backbone (section 3.5).

**F. Latency:** every shortlisted model except Cosmos Policy and Cosmos3 runs well within 20 Hz with chunking on an H100. Use `torch.compile` for GR00T: 48.6 vs 85.8 ms.

---

## 7. Surprises and high-upside ideas

1. **Our task is "DROID-shaped".** Three cameras (wrist plus two external), a Robotiq gripper, joint-position actions. Several of the strongest open checkpoints are DROID post-trains (FLUX-3-action-droid, pi0.5-DROID, Cosmos3-Edge/Nano-Policy-DROID), and RoboLab shows them transferring zero-shot into **Isaac Sim** with a Robotiq gripper.
   - Starting from a DROID checkpoint, and mapping UR12e joints into its state/action slots or re-heading, may give the best visual-robustness prior of anything available [inference].
   - Caveats: the UR has 6 joints vs Franka's 7, and FLUX says heads are not reusable just because dimensions match.
2. **FLUX 3 Action is the sponsor's model and few teams will get it running.**
   - Its RoboLab score is 1.5× pi0.5 and 6× GR00T N1.6 on an Isaac-Sim benchmark.
   - If BFL engineers are on site, a 2-3 hour de-risking attempt by one person (LoRA on the DROID package with our 3 cameras mapped, 15 Hz → 20 Hz resampling) is a legitimate moonshot.
   - Kill it fast if the licence forbids public fine-tuned weights or the new-embodiment heads take longer than an afternoon.
3. **MolmoAct2 is the most robust independently measured model on LIBERO-Pro2.0** and is Apache and already in LeRobot. Almost nobody will try it.
4. **LingBot-VLA 2.0** (Apache, in LeRobot since 23 Oct) claims 92.8% on *randomised* RoboTwin, 16 points above pi0.5. It is unverified and needs >80 GB for full fine-tuning, so LoRA or 2 GPUs would be needed.
5. **GR00T 2 code lands "in December"**, which is too late. Ignore it.
6. **X-VLA trap:** LeRobot's default `n_action_steps=8` gave 0% in an Isaac-Sim fine-tune; 32 gave 33%. Check this setting for every chunked policy.
7. **Camera robustness is cheap to buy.** Candidate techniques:
   - Mixed-camera SFT.
   - A cross-view action-consistency loss (2608.06965: LIBERO-Plus camera 87.2 vs 74.7 for naive mixed SFT) [read\*].
   - One-shot LoRA on the vision encoder.

   Domain randomisation of the camera pose in our own synthetic data is the single highest-value data decision.
8. **Goal image:** a zero-initialised goal branch (GIFT, Sep 2026) gave +4.7 on LIBERO and +6-13 on SIMPLER after one epoch. The simpler "goal as extra camera" approach needs no code change in GR00T or X-VLA.

---

## Sources (main)

**Local LeRobot docs and code**
- `~/VatoLabs/lerobot/docs/source/{groot,xvla,flux3,molmoact2,lingbot_vla_v2,dm05,wall_oss_05,evo1,fastwam,lawam,vla_jepa,multi_task_dit,libero_plus}.mdx`
- `src/lerobot/policies/groot/{groot_n1_7.py,processor_groot.py,configuration_groot.py}`
- `src/lerobot/policies/flux3/README.md`

**Models, licences and latency**
- https://huggingface.co/nvidia/GR00T-N1.7-3B (latency table, licence) [read]
- https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/ [read\*]
- https://arxiv.org/html/2611.06710 (Chalmers latency study, 4 Nov 2026) [read]
- https://arxiv.org/html/2510.10274 (X-VLA) [read]
- https://huggingface.co/wsagi/X-VLA-PickOrange [read]
- https://arxiv.org/abs/2610.27698 (VLA-Retain) [read]
- https://github.com/black-forest-labs/flux-action [read]
- https://alphasignal.ai/news/black-forest-labs-flux-3-action-beats-pi0-5-at-robot-control-by-1-66x [read]
- https://the-decoder.com/black-forest-labs-launches-flux-3-action-an-open-robotics-ai-model/ [read]
- https://developer.nvidia.com/blog/post-train-nvidia-cosmos-3-edge-for-on-device-robot-control/ [read]
- https://developer.nvidia.com/blog/beyond-vlas-how-world-action-models-reshape-robot-manipulation/ [read]
- https://raw.githubusercontent.com/dexmal/opendm/main/README.md, https://huggingface.co/Dexmal/DM05, https://huggingface.co/Dexmal/DM05-Table30v2-UR5 [read]
- https://arxiv.org/abs/2605.02881 (MolmoAct2) [read abstract]
- https://arxiv.org/abs/2609.07006 (GIFT) [read abstract]
- https://presenc.ai/research/best-open-weight-robotics-vla-models-2026 (Oct 2026) [read, secondary]
- Gemini Robotics On-Device 2 model card, deepmind.google (30 Jul 2026) [snippet]
- InternVLA-A1 HF card (CC BY-NC-SA) [snippet]; GO-1 HF card (CC BY-NC-SA) [snippet]; RDT2 README [snippet]; Wall-OSS-0.5 press [snippet]

**Benchmarks and leaderboards**
- https://research.nvidia.com/labs/srl/projects/robolab/leaderboard.html (read 27 Nov 2026) [read]
- https://arxiv.org/html/2609.25562 (IndustrialVLA-Bench) [read]
- https://arxiv.org/html/2610.24587 (LIBERO-Pro2.0) [read]
- Via sub-agents [read\*]: arXiv 2510.13626 (LIBERO-Plus), 2603.13966 (vla-eval), 2610.01351, 2604.09860 (RoboLab), 2506.18088 (RoboTwin 2.0), 2610.04616 (PerturBot), 2603.04356 (RoboCasa365), 2507.05331 (TRI LBM), 2407.16677 (ResiP), 2512.02902, 2608.06965, 2601.16163 (Cosmos Policy), 2502.19645 (OFT), 2509.09372 (VLA-Adapter), github.com/NVIDIA/Isaac-GR00T (README, issues #200 #414 #747 #785), BEHAVIOR 2025 leaderboard, aiwiki RoboArena mirror, Intrinsic AI for Industry Challenge blog
