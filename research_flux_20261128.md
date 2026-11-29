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
- Earlier feasibility notes: `research_synthetic_20261128.md` (verdict section) and `tracks/A_model/flux_check/`.

---

# Addendum, night of 28-29 Nov: full fine-tune, the wrong action column, first completions

The summary above (written 19:35 on 28 Nov) is superseded on one point: FLUX 3 Action CAN complete a task here.
Everything before 23:40 on 28 Nov was trained on the wrong label column of the sim data.

## Result that matters [measured]

Build `flux-g4-400`, Track D evaluator, dev seeds, 2 public tasks x 4 reps (3 public + 1 eval profile), normal mode,
judged image, one-step sampler. File `tracks/D_eval/results/flux-g4-400_dev_r4_005655.json`, frames on
`rc-track-d:frames/flux-g4-400_dev_r4_005655/`. Paired with the old-label checkpoint on the same seeds
(`flux-f4-400_dev_r4_234205.json`).

| task : seed | trained on `action.clean` | old labels (`action`) |
|---|---|---|
| bolt_to_tray : 1476758168 | success, 123 steps, Q 1.00, 107.86 pts | 1,200 steps, 0 |
| bolt_to_tray : 2095242017 | protective stop `plane:right` at 825, 0 | 1,200 steps, 0 |
| bolt_to_tray : 665433159 | success, 210 steps, Q 1.00, 100.15 pts | stop at 1,129, 0 |
| bolt_to_tray : 1013572404 (eval) | stop `plane:right` at 665, 1.88 | stop at 1,163, 0 |
| bolt_and_nut_to_fixture : 963237941 | stop `plane:right` at 857, 1.57 | 1,200 steps, 0 |
| bolt_and_nut_to_fixture : 1669202874 | 1,200 steps, 3.17 | 1,200 steps, 0 |
| bolt_and_nut_to_fixture : 917665697 | stop `plane:front` at 519, 0 | stop at 545, 0 |
| bolt_and_nut_to_fixture : 1190623003 (eval) | 1,200 steps, 1.56 | stop at 927, 0 |

Tray 2 of 4 (mean 52.5), bolt + nut 0 of 4 (mean 1.6). `/act` 0.59-0.64 s per call. The only difference between the
columns is 100 optimizer updates on the corrected labels. Not gated, 8 episodes, not a submission candidate: half the
episodes still end in the safety box, bolt + nut never finishes, hidden-style tasks untested, no goal-image input.

## The wrong action column [measured on rc_sim_d2_safe_v1, 514,354 frames]

- Track B's recorder follows the real data's convention: `action[t]` = the NEXT MEASURED state. Its gripper channel is
  the measured OPENING. The expert's commands are in `action.clean` (intended target + gripper command) and
  `action.target` (executed target).
- Gripper COMMAND (`action.clean`): 0 = squeeze in 64 % of frames. Gripper in `action`: between 0.2 and 0.5 in 76 % of
  frames (the width of the held part), minimum 0.067, never 0.
- A policy trained on `action` commands the part's own width, so it touches the part and never squeezes it. Every
  FLUX run before 23:40 (LoRA and full) had this fault on sim data. Vato's Track A trainer used `action.clean`.
- Fix: `FLUX_ACTION_KEY=action.clean` (`flux_data.py`), passed as `action_key` to the training functions, plus a
  rename map entry so the loader gives that column its 32-step window. Relative scale recomputed for the commanded
  column: `rel_k = 5.21,4.69,5.66,3.22,3.21,2.78`.
- Correction to earlier messages: the runner's `held` field counts arm commands the referee held back, not grasps;
  "held = {}" was never evidence about gripping (research-grounded, issue #39).

## Wrapper faults found the same night (`policy/dave_flux.py`)

1. Gripper thresholded to open/closed at 0.5 (inherited from the real-data SmolVLA wrapper). The sim expert pre-shapes
   the gripper to 0.3-0.5 before approaching, so the gripper shut at step 0. Now `grip_thresh = -1` (pass through) for
   sim-trained models.
2. A per-step joint-norm cap slowed the arm while the gripper followed the model's original timing, so it closed
   before the arm arrived. Replaced by `follow_path`: advance along the predicted chunk as far as a 0.40 m/s flange
   speed allows (DH forward kinematics), and take the gripper value at the progress actually reached.
3. Retry rule (open the gripper after it closes on nothing): implemented, never fired in these runs (a fully closed
   gripper reads 0.07, above the 0.03 trigger).

## Full fine-tune: how it runs [measured]

- LeRobot trains every weight when the config has no `peft` section. With fp32 master weights and bf16 compute (BFL's
  arrangement) one H200 runs out of memory at 140 GB.
- FSDP2 sharding (`torchrun`, `--parallelism.dp_shard=N`, `--accelerator.fsdp.wrap_modules=["ModeBlock","SingleStreamBlock"]`):
  2 H200 76 GB each at batch 4; 4 GPUs 64 GB at batch 16; 8 H100 54 GB at batch 16. About 10 s per update at batch 16
  per GPU. One B200 (183 GB) holds it unsharded at 153 GB, 7.3 s per batch of 16.
- Recipe used (from `flux-action` `configs/droid/train.json` and its trainer defaults): lr 1.92e-4 trunk, 5x heads,
  trunk frozen then warmed up (100 / 320 / 100 for a 1,600-step run), joint-token loss with action weight 50, one
  shared timestep, no conditioning noise, AdamW betas (0.9, 0.99), weight decay 0.05, clip 1.
- Open-loop on old labels, same 32 sim frames, better than hold-still over 0.4 / 0.8 / 1.6 s: best LoRA 0 / 6 / 20 %,
  full fine-tune step 200: 20 / 27 / 35 %, step 400: 38 / 41 / 44 %.
- Resume with optimizer state FAILS for a sharded full fine-tune ("Missing key in checkpoint state_dict:
  optimizer.state.dit.final_layer.video_cond.linear.weight.step": a head that never gets gradients has no optimizer
  entry). Start a new run from the saved weights instead (`init_path`).
- One sim video file is one frame short; a window that hit it killed an 8-GPU run after 58 minutes. `flux_data.py` now
  replaces a window that fails to decode.

## Operations lessons [measured]

- `modal run --detach` with `fn.remote()` in a local entrypoint ties the remote job to the laptop process: when it
  dies, Modal cancels the call ("Received a cancellation signal"). Lost runs at 19:13 and 22:47. Use the deployed app
  and `tracks/F_flux/spawn_job.py`.
- `modal app stop` without `-y` is silently refused when there is no terminal; two runs I reported as stopped kept
  running for 20 and 70 minutes. Always confirm in `modal app list` / `modal container list`.
- Queued calls of a deployed function cannot be cancelled; list their run names in `SUPERSEDED` (modal_f.py) and
  redeploy, and they return at once when picked up. `get_current_stats()` runner counts read 0 for containers started
  before a redeploy.
- On Saturday night 4- and 8-GPU H100/H200 nodes queued for 40 minutes or more; single B200s scheduled within minutes.

## What is where

- Corrected-label checkpoint (weights + optimizer state): volume `rc-flux`, `/runs/g4-cmd-warm-b200/checkpoints/000400`.
- Old-label full fine-tune checkpoints: `/runs/f4-full-sim-bfl-4gpu/checkpoints/000200` and `000400`.
- Packaged builds on `rc-track-d`: `builds/flux-g4-400` (the one that completes the tray task), `builds/flux-f4-400`.
- To continue training from the checkpoint (only if the lead and Dan decide to, issue #39): deploy
  `tracks/F_flux/modal_f.py`, then `spawn_job.py train_full_4` (or `train_full_b200x4`, `train_full_8`) with
  `init_path=/vol/runs/g4-cmd-warm-b200/checkpoints/000400/pretrained_model`, `action_key=action.clean`,
  `rel_k=5.21,4.69,5.66,3.22,3.21,2.78`, the recipe flags above with a short warmup. Remove the run name from
  `SUPERSEDED` first if it is reused.
- Decision thread: termvato/DAVE issue #39. No FLUX job is running or queued as of 01:04 London, 29 Nov.
