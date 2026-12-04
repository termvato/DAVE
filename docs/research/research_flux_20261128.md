# FLUX 3 Action as a learned policy: results (Sat 28 Nov 2026)

Daniel's backup track. Tags: [measured] = we ran it, [read] = from a doc or model card, [inference] = our reading.
Code: branch `flux/track-f`, folder `tracks/F_flux/`. Curves: wandb.ai/bryars-bryars/dave-flux.

## Summary

- We fine-tuned Black Forest Labs' FLUX 3 Action (7B world-action model, DROID checkpoint + LoRA) on our UR12e data and
  ran it through Track D's evaluator in the judged image. The whole pipeline works end to end. [measured]
- It did not learn the task in the time we had. Every evaluator run scored 0 on the two public tasks. [measured]
- The best model (sim data, 4 GPUs, step 2,000) predicts the next 1.6 s of joint motion about 20 % better than "hold
  still", and no better over 0.4 s. A model that followed the expert would be several times better. [measured]
- Not a submission candidate. Stopped at 19:13 London on Saturday. Total cost roughly 100 dollars of Modal credit
  (estimate from GPU-hours; not checked against the dashboard).

## What we built

| piece | file | state |
|---|---|---|
| Training image: LeRobot 0.7.0, torch 2.13 + cu130, matching NATTEN wheel | `tracks/F_flux/modal_f.py` | works on H100 (compiled `hopper-fna` backend), 1 and 4 GPUs [measured] |
| Data adapter: our 7 channels shown as DROID's 8, at train time | `flux_data.py`, `train_flux.py` | works on real and sim sets [measured] |
| Relative, scaled joint actions | `flux_data.py` (`FLUX_REL_K`), `modal_f.py::rel_stats` | works [measured] |
| Policy wrapper for the contest API | `policy/dave_flux.py` | loads offline from `/weights`, runs in the judged image on RTX PRO 6000 [measured] |
| Open-loop check on recorded frames | `modal_f.py::infer_test` | joint error vs the recording and vs "hold still" |
| Packaging to the evaluator's volume | `modal_f.py::package` | 25.8 GB per build |
| W&B curves from Modal logs (LeRobot 0.7.0 has no wandb logger) | `wandb_forward.py` | works, runs on the laptop |
| Evaluator additions (branch only) | `tracks/D_eval/dave_eval.py`, `d_runner.py` | `DAVE_EVAL_GPU` override; `protective_stops` field naming the limit that ended a repetition |

Facts about running FLUX 3 Action in this contest [measured unless tagged]:
- Judged image (torch 2.14, NATTEN falls back to `flex-fna`): the reference video-VAE encode asks for thousands of GiB.
  Encoding the single frame directly (`encode_task`) runs and moves predicted joints by 0.005 rad on average (0.03-0.07
  max) against the reference path. Peak GPU memory 54 GiB of 95.
- Time per `/act` call on RTX PRO 6000, 16 actions returned: 955 ms with 2 sampler steps and guidance, 0.57-0.71 s with
  1 step and no guidance. Budget is 1,200 ms. The 1-step sampler also gave the lowest open-loop error.
- Model load from `/weights`: about 80 s. Weights: DROID trunk 13.9 GB, VAE 2.5 GB, Qwen3-VL-4B text encoder 8.9 GB,
  LoRA adapter + heads 0.47 GB.
- Training: 1.5 s per step at batch 2 on one H100, 36 GB; 2.9 s per step at batch 4 x 4 GPUs.
- No goal-image input. The model takes three cameras, joint state and the instruction only. [read]
- Weights are gated; the licence is non-commercial (FLUX Kommunity License v1.0). Whether a public derivative is fine for
  a prize-eligible entry was never asked. [read]

## Data

| set | episodes | frames | source |
|---|---|---|---|
| `DAVE-realityhack/rc-real-clean-v1` | 90 | 22,410 | organisers' real UR12e recordings, gripper rescaled, instructions reworded |
| `rc-real-all5` (merged on Modal) | 450 | 112,050 | the same 90 episodes five ways: clean, people removed, 3 lighting/camera variants |
| `rc_sim_d2_v2` | 972 | 243,389 | Track B expert, OLD engine (before the always-on safety box) |
| `rc_sim_d2_v3` | 463 | 134,132 | Track B expert (main), NEW engine: only 463 of 2,433 attempts survive |
| `rc_sim_d2_safe_v1` | 2,000 | 514,354 | Eren's safety-aware expert (`track/beta-datagen`), NEW engine: 2,000 of 2,029 |

Sim sets are on Modal volume `rc-sim-data` in workspace `danielbryars`. `rc_sim_d2_safe_v1` was made by copying
`tracks/B_data`, replacing `expert_lib.py`, `experts.py`, `skills.py` with the versions from `origin/track/beta-datagen`,
adding `skills.install()` in `recorder.py`, then `modal_engine.py::record_arm --arm D2 --episodes 2000`. Cost 1.68
dollars. [measured]

## Runs

| run | data | actions | GPUs, effective batch | reached | outcome |
|---|---|---|---|---|---|
| r1b | real clean | absolute joints (DROID default) | 1, 8 | 9,000 of 10,000 | baseline; stopped |
| r2-all5 | real x5 | absolute | 1, 8 | ~4,500 | stopped (same method as r1b) |
| r3-sim | sim v2 (old engine) | absolute | 1, 16 | ~2,100 | stopped (data breaks the new safety rules) |
| r4-sim3 | sim v3 | absolute | 1, 16 | ~1,400 | stopped (small set, old method) |
| r5-real-rel | real clean | relative scaled | 1, 8 | ~6,000 | stopped 19:13 |
| r6-sim-rel | sim safe v1 | relative scaled | 1, 16 | ~1,900 | stopped (superseded by r7) |
| r7-sim-rel-4gpu | sim safe v1 | relative scaled | 4, 64 | ~2,500 of 6,000 | best model; stopped 19:13 |
| r8b (action loss weight 2.0) | sim safe v1 | relative scaled | 4, 64 | ~100 | cancelled to free GPUs; untested |

All runs: LoRA rank 32 on the trunk, heads trained in full at 5x the learning rate, lr 1e-4, bf16, gradient
accumulation 4, EMA 0.999 (BFL's `lora.json` recipe). Steps are microsteps; optimizer updates = steps / 4.

## Results

### Open-loop: joint error against the recorded next actions (rad, mean over 6 joints) [measured, 12-16 frames each]

Real data (hold still: 0.002 at 1 step, 0.010 at 8, 0.018 at 16, 0.036 at 32):

| model | 1 step | 8 steps | 16 steps | 32 steps |
|---|---|---|---|---|
| untrained DROID checkpoint | 0.43 | 0.46 | 0.48 | 0.53 |
| r1b absolute, step 1,000, EMA weights | 0.27 | 0.29 | 0.31 | 0.36 |
| r1b absolute, step 1,000, raw weights | 0.025 | 0.027 | 0.031 | 0.042 |
| r1b absolute, step 4,000, raw | 0.018 | 0.026 | 0.033 | 0.045 |
| r5 relative, step 1,000, raw, 1-step sampler | 0.015 | 0.020 | 0.027 | 0.044 |

Sim data, chunk smoothed (hold still: 0.033 at 8 steps, 0.059 at 16, 0.119 at 32):

| model | 8 steps | 16 steps | 32 steps | gripper agreement |
|---|---|---|---|---|
| r6, 1 GPU, step 1,000 | 0.042 | 0.067 | 0.112 | 94 % |
| r7, 4 GPUs, step 1,000 | 0.033 | 0.055 | 0.100 | 93-97 % |
| r7, 4 GPUs, step 2,000 | 0.034 | 0.057 | 0.096 | 91-95 % |

Samples are small, so differences of a few thousandths are noise.

### Simulator: Track D evaluator, 2 public tasks x 4 repetitions, judged image [measured]

| build | successes | how episodes ended |
|---|---|---|
| untrained DROID (old engine) | 0 of 4 | full 1,200 steps; 31-63 speed clamps per episode |
| r1b absolute, step 1,000 (old engine) | 0 of 8 | full 1,200 steps, no clamps |
| r1b absolute, step 4,000 (new engine) | 0 of 8 | protective stop after 14-343 steps |
| r5 relative real, step 1,000 | 0 of 8 | 1 full run; 7 protective stops at 343-659 steps |
| r6 relative sim, 1 GPU, step 1,000 | 0 of 8 | 8 protective stops at 357-662 steps, ALL on `plane:right` |
| r7 relative sim, 4 GPUs, step 1,000 | 0 of 8 | 3 full runs; stops at 561-1,000 steps on `plane:right` (3), `joint:J3` (1), `plane:left` (1) |

## What we learned

1. **The standard LoRA recipe is for a new task on the same robot, not a new robot.** [read + measured] LeRobot's doc
   says a new embodiment needs a full fine-tune from the base model in BFL's own repo (their example: 7 H200 for about
   5 h at batch 126), and that "equal dimensions alone do not make another robot's heads reusable". We padded our 6
   joints to DROID's 7 and ran the task-LoRA recipe at an effective batch of 8 to 64. The 4-GPU run was clearly better
   than the 1-GPU run at the same step, so batch size mattered, but it flattened between steps 1,000 and 2,000.
2. **The model was repeating an average motion, not reading the scene.** [measured + inference] Averaging 4 sampler
   seeds halved the step-to-step jitter but did not change the error against the recording, so the mean prediction was
   wrong, not noisy. In the simulator the 1-GPU model drifted into the same wall of the safety box on all 8 episodes.
   The 4-GPU model varied, which fits the open-loop gain.
3. **Absolute joint targets through an identity normaliser are too coarse for these demos.** [measured] The sampler
   left about 0.011 rad of jitter per action against 0.002 rad of real motion per step, which alone broke the 0.6 m/s
   flange limit. Relative scaled actions plus smoothing the chunk in the wrapper removed the early stops (14-343 steps
   became 343-1,200).
4. **EMA weights lag badly early.** [measured] At 250 optimizer updates the EMA adapter was 10x worse than the raw
   weights (0.27 vs 0.025 rad). Score raw weights until late in a run.
5. **The always-on safety box broke Track B's expert as a data source.** [measured] On main it keeps 19 % of attempts;
   Eren's fork keeps 98.6 %. Cause per Eren's notes: flange speed 0.600-0.603 m/s and wrist 2 crossing the right plane.
6. **More copies of the same 90 real episodes is augmentation, not more data.** [inference] We stopped that run before
   it could be compared, so this is untested.

## If someone picks this up

- Full fine-tune from `flux-3-action-base` with proper UR12e heads in BFL's `flux-action` repo, on 8 GPUs, is the route
  the docs prescribe. Untried here.
- Cheap things left untested: action loss weight (r8b), higher LoRA rank, longer training of r7 (resume from
  `rc-flux:/runs/r7-sim-rel-4gpu/checkpoints/002000`), mixing a small share of real episodes into the sim set.
- A hybrid (scripted policy drives, learned model takes over where the script has no plan) needs a learned model that
  can do something first.
- Ask BFL or the organisers about the licence before any public upload of a derivative.

## Where things are

- Checkpoints and logs: Modal volume `rc-flux` (workspace `danielbryars`), `/runs/<run>/checkpoints/`, `/logs/`.
- Packaged builds: volume `rc-track-d`, `builds/flux-*` (26 GB each; safe to delete).
- Evaluator results: `tracks/D_eval/results/flux-*.json` in the `DAVE-flux` worktree (not committed).
- Earlier feasibility notes: `docs/research/research_synthetic_20261128.md` (verdict section) and `tracks/A_model/flux_check/`.
