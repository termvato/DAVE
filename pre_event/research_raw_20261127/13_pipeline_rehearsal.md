# Training pipeline rehearsal on Modal (27 Nov 2026, evening)

Rehearsal only, on a public dataset. All trained weights are deleted (Modal volume `rc-rehearsal` deleted, local
checkpoints removed). Nothing was pushed to the Hub. Tags: [measured] by me tonight, [read] in code or on a page,
[inference] my reasoning.

## What works now (good news first)
1. **The whole pipe runs end to end on Modal** [measured]: download to a Volume (2.33 GB in 21 s) -> data check +
   stats preflight (CPU) -> dataloader benchmark (CPU) -> SmolVLA fine-tune on H100 with an added goal camera,
   n_action_steps 10, batch 64, LR schedule over the real step count, idle frames trimmed -> ACT from scratch ->
   package folder laid out as the HF repo -> load in a clean container with no HF cache, `HF_HUB_OFFLINE=1`, and
   (CPU variant) the network blocked -> one inference returns a 7-dim action.
2. **SmolVLA, H100 80GB, batch 64, 3 cameras + goal at 480x640: 0.45 s/step, 141 samples/s** [measured], GPU-bound
   (data wait 0.018 s/step, GPU util 84 %, peak 28.7 GB). 1500 steps took 12.8 min wall including ~1 min setup.
   So 20k steps ~2.5 h and 30k steps ~3.8 h on one H100 [inference from the measured rate]. Loss 1.38 (step 50) ->
   0.22 (step 1500). Batch 128: 0.83 s/step, 155 samples/s (+10 %), 54 GB.
3. **Offline load works after two config changes, and fails without them** [measured, both ways]:
   - SmolVLA: set `vlm_model_name` to the bundled backbone folder and `load_vlm_weights: false`, and bundle the
     SmolVLM2 config/processor/tokenizer files (5 MB, no weights). As shipped, the checkpoint fails offline with
     "We couldn't connect to 'https://huggingface.co'".
   - ACT: set `pretrained_backbone_weights: null`. As shipped, ACT fails offline with
     `URLError ... name resolution` (torchvision fetches ImageNet ResNet-18 weights at init even though
     model.safetensors overwrites them).
   - Patched SmolVLA on a clean H100: load 24 s, first chunk 885 ms (warm-up), then **188 ms per 50-action chunk**
     with 4 cameras, fp32, eager. On 8 CPU cores with the network blocked: load 36 s, 9.5 s per chunk.
4. **The data check catches real problems** [measured]: on the rehearsal set it found a black wrist camera at the
   end of the last episode, a never-moving 18-frame episode, a 0.99 rad single-step joint jump, two always-zero
   action dims, collapsed quantiles on two state dims (q01 = q99 on a dim spanning 76..558), 22 % idle frames, no
   success labels. On a second set it correctly identified absolute joint targets (action = next state, error 0).

## Dataset chosen and why
| candidate | format | cameras | action | size | verdict [measured unless noted] |
|---|---|---|---|---|---|
| **frazier-z/ur12e_combined** (chosen) | v3.0, no version tag | top, side, gripper (wrist), 480x640 AV1 | EE twist velocity + binary gripper | 2.33 GB, 149 ep, 15 fps | Same robot (UR12e) and same camera count/resolution as the event, so decode load is realistic. Not joint-space |
| frazier-z/ur12e_gaze_3cam | v3.0 | same | same | 0.49 GB | Broken: `meta/episodes/.../file-000.parquet` truncated (no parquet footer) + leftover `images/` of an unfinalised episode. LeRobot cannot load it |
| RoboSynapse/cap_ur7e-2f85_stack... | v3.0, tagged | top + wrist, 256x256 | `action` = EE delta; `action.joints` = absolute joints | 0.21 GB | Cleanest (UR7e + Robotiq 2F-85), but 2 small cameras: throughput would not transfer. Used to test the data check |
| bag100/ur10e-multitask | v2.1 | 2 ext + wrist, 180x320 images | 8-d `actions` | 14 GB | Too big, v2.1, non-standard keys |
| lerobot/berkeley_autolab_ur5 | v3.0 | 3 x 480x640 | 7-d | 15.5 GB, 5 fps | Too big, 5 fps |
| sk1700/Centria_CNR_UR10e_V2 | v2.1 | wrist + front | absolute joint targets | 3.6 GB | Good content, needs v2.1 -> v3 conversion |
| RubetekRobotics/...-v3, mhrddmmz/..., crane-1/... | not LeRobot (hdf5 / npz / raw) | | | | Not loadable by LeRobot 0.6.2 |

## Files written (project folder)
| file | what |
|---|---|
| `training_patches.py` | Runs `lerobot-train` with monkeypatches, no edit to ~/VatoLabs/lerobot. `--rc.*` flags: feature reset (dataset cameras in order, goal LAST, `empty_cameras` 0), goal-image wrapper (final frame 50 %, random later frame >= 1 s ahead 30 %, dropped 20 %: zero image + `observation.images.goal_padding_mask=False` for SmolVLA, or zero image for ACT; final frames cached per worker as uint8; goal stats copied from the source camera), idle trimmer (leading/trailing frames where no joint/gripper dim moves > 1e-3 per frame, margin 2, via a sampler subclass). `--selftest <root>` checks all three on CPU |
| `modal_train.py` | `download`, `check`, `loader_bench`, `train` (H100 pinned / A10G / L4), `package`, `ls`, `cleanup`. Volume `rc-rehearsal` |
| `modal_offline_check.py` | Clean-container load + inference from `/weights`: `--mode gpu` (offline env vars) or `--mode blocked` (CPU, `block_network=True`) |
| `data_check.py` | First look at a new dataset (14 checks, see `data_checklist.md`) |
| `data_checklist.md` | What to check the moment we get the event data, with commands and what to do for each finding |
| `preflight.py` (edited) | Added mode-independent spread checks (std ~ 0, q99-q01 ~ 0, quantiles collapsed vs min..max) and a hint about `training_patches.py` |

## Exact commands to rerun (from the project folder; prefix each with `env -u PYTHONPATH .venv/bin/`)
```bash
python training_patches.py --selftest data/<name> <repo_id>          # local CPU, ~5 s (needs the dataset locally)
modal run modal_train.py::download --repo <org/repo> --name event
modal run modal_train.py::check --name event
modal run modal_train.py::loader_bench --name event --workers 4,8,16    # add --no-goal / --no-local-copy to compare
modal run modal_train.py::train --name event --run smolvla_b1 --policy smolvla --steps 20000 --batch 64 --workers 12 --gpu H100
modal run modal_train.py::train --name event --run act_a1 --policy act --steps 20000 --batch 32 --workers 12 --gpu H100
modal run modal_train.py::package --run smolvla_b1 --out smolvla_b1
modal run modal_offline_check.py --package smolvla_b1 --mode blocked
modal run modal_offline_check.py --package smolvla_b1 --mode gpu --gpu H100
modal run modal_train.py::cleanup            # deletes runs/ and package/ (add --data-too for the dataset)
```
Event-day swap: `--repo`/`--name`, and the `GOAL_SOURCE` constant at the top of `modal_train.py` (which camera the
goal image comes from). SmolVLA flags baked into `train`: `--policy.path=lerobot/smolvla_base
--policy.n_action_steps=10 --policy.scheduler_decay_steps=<steps> --policy.scheduler_warmup_steps=max(50, steps/20)`,
`--rc.goal_drop_mode=mask`; extra lerobot flags go through `--extra "..."`.

## Measured numbers
| run | GPU | batch | workers | s/step | samples/s | data wait s/step | GPU util | peak mem | loss |
|---|---|---|---|---|---|---|---|---|---|
| SmolVLA 1500 steps | H100 80GB | 64 | 12 | 0.452-0.458 | 141 | 0.018 | 84 % | 28.7 GB | 1.38 -> 0.22 |
| SmolVLA 250 steps | H100 80GB | 128 | 14 | 0.83 | 155 | 0.011 | 68 % | 54 GB | 1.20 -> 0.38 |
| ACT scratch 3000 steps | A10G | 8 | 8 | 0.333 | 24 | 0.002 | 93 % | 9.5 GB | 16.0 -> 0.97 |
| ACT scratch | A10G | 32 | 8 | OOM | | | | 22 GB full | |
| ACT scratch 400 steps, fp32 | H100 80GB | 32 | 12 | 0.235 | 136 | 0.003 | 65 % | 35 GB | 14.4 -> 2.5 |
| ACT scratch 400 steps, bf16 AMP | H200 (asked "H100") | 32 | 12 | 0.191 | 168 | 0.003 | 59 % | 32 GB | 94.6 -> 94.2: NOT learning |

Dataloader alone (CPU container, 16 cores, batch 64, 1 obs frame + 50 actions, 480x640 AV1) [measured]:
| setup | 4 workers | 8 workers | 12 workers | 16 workers |
|---|---|---|---|---|
| 3 cameras + goal, local copy | 143 | 244 | | 216 |
| 3 cameras + goal, read from Volume | | 243 | 263 | |
| 3 cameras, no goal, local copy | | 299 | 339 | |
The goal image costs ~20 % of loader throughput (an extra seek + decode for "later" goals; final frames are cached).
Reading from the Volume is as fast as a local copy. 8-12 workers already exceed what one H100 consumes (141/s), so
SmolVLA is GPU-bound; ACT on an H100 needs ~136/s, also covered.

Patches on the rehearsal set [measured]: features reset `camera1..3 (smolvla_base) -> state, top, side, gripper,
goal`; idle trim cut 15,692 of 74,871 frames (2,505 leading, 13,187 trailing) in 148 of 149 episodes; goal split in
60 samples 39 final / 13 later / 8 dropped (later goals that land on the last frame count as final).

Package [measured]: SmolVLA folder 915 MB (`model.safetensors` 907 MB, two processor JSON + two normaliser
safetensors, `tokenizer/` (written by LeRobot itself), `smolvlm2/` with 11 config/tokenizer files, 5 MB). ACT 206 MB.

## What had to be bundled or changed for offline load
1. SmolVLA checkpoints inherit `load_vlm_weights: true` from `lerobot/smolvla_base` [measured in the saved
   config.json]. With it, `SmolVLMWithExpertModel.__init__` calls `AutoModelForImageTextToText.from_pretrained`
   (`smolvlm_with_expert.py:90-96`, [read]) and downloads the full 2 GB SmolVLM2 weights at every load, only to
   overwrite them with model.safetensors. Our local CPU run pulled `model.safetensors` (2.03 GB) into the HF cache
   [measured]. Fix in the package: `load_vlm_weights: false`.
2. Even then `AutoConfig.from_pretrained` and `AutoProcessor.from_pretrained(vlm_model_name)` run at init
   (`smolvlm_with_expert.py:97-99`, [read]). Fix: bundle SmolVLM2's `*.json`/`*.txt` (config, preprocessor,
   processor, tokenizer, vocab, merges, chat template) under `smolvlm2/` and set `vlm_model_name` to that folder.
   I used the absolute path `/weights/smolvlm2`, which only works if the scorer mounts the repo at `/weights`
   exactly [inference]. If our own server code loads the policy, setting `cfg.vlm_model_name` to
   `<weights_dir>/smolvlm2` at load time is more robust (no code change in LeRobot needed either way).
3. The language tokenizer of the preprocessor is already saved by LeRobot as `tokenizer/` with a relative path in
   `policy_preprocessor.json` and loads offline [measured].
4. ACT: `pretrained_backbone_weights: null` [measured fail/pass pair].
5. No LeRobot code change was needed. Tested with `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, empty `HF_HOME` and
   `TORCH_HOME`, and `block_network=True` (CPU) [measured].

## What broke and how I fixed it
1. Hub ids without a `v3.0` tag fail in LeRobot ("must be tagged with a codebase version"). Fix: always
   `snapshot_download(..., local_dir=...)` and pass `--dataset.root`. [measured]
2. First candidate dataset had a truncated episodes parquet. Fix: switched set; `data_check.py` now reads every
   parquet footer first and FAILs with the file name. [measured]
3. Swapping `dataset.__class__` fails on Python 3.12 ("object layout differs"). Fix: copy the instance dict into a
   subclass instance. [measured]
4. **LeRobot 0.6.2 DataLoader workers use the `spawn` context** (`configs/train.py:141`, [read]), so a class made at
   run time cannot be pickled: both first GPU runs died at the first batch. Fix: module-level
   `GoalLeRobotDataset`, and the script re-imports itself as `training_patches`. Lesson: local smoke tests must use
   `--num_workers=2`, not 0 (my CPU test with 0 workers had passed). Cost: one H100 and one A10G cold start.
5. `lerobot-train` refuses an existing output dir; my failed run had already written its summary there. Fix:
   `modal_train.py` adds a time suffix when the dir exists.
6. ACT at 480x640 with 4 cameras, batch 32, OOM on A10G 24 GB. Fix: batch 8 on A10G (slow) or H100.
7. ACT with `--accelerator.mixed_precision=bf16` did not learn (loss flat at ~94 for 400 steps vs 14 -> 2.5 in fp32).
   Not diagnosed; keep ACT in fp32. [measured, cause unknown]
8. `gpu="H100"` was served by an H200 once (Modal may upgrade). Fix: `gpu="H100!"` pins it, so timings compare.
9. L4 and A10G containers in the offline-check app never got scheduled (0 tasks for 5-15 min, three tries, with and
   without `block_network`), while A10G and H100 in the training app did. Cause unknown. Workaround: network-blocked
   test on CPU, GPU test on H100. At the event: do not rely on L4 being available; set a short timeout.
10. Step log lines were hidden from the live stream by my own filter (they share a line with the tqdm bar). Fixed.

## pi0.5 smoke run: skipped
The gated `google/paligemma-3b-pt-224` tokenizer returns 403 (GatedRepoError) for the local HF login [measured], so
no pi0.5 run. [ACTION] Vato: accept the PaliGemma licence on the account used by `hf auth login` (gate is manual
approval per research 02, so do it tonight), then rerun the gated check; pass the token to Modal as a secret.

## Cost
Estimate from app durations x list prices (upper bound; billing report lags a day):
H100 ~30 GPU-min ($2.0) + 16 vCPU alongside (~$0.4); A10G ~33 GPU-min ($0.6) + CPU (~$0.2); CPU-only apps
(download, checks, loader benchmarks, packaging, network-blocked loads) ~$0.3; H100 offline check ~4 min ($0.3).
L4/A10G apps that never got a container are not billed. **Total about $3.8, under the $15 cap.** Of this,
failed runs (pickle, existing dir, OOM) cost about $0.5.

## Still untested
- No closed-loop evaluation: the checkpoints were never run in a sim, so nothing here says the goal image,
  idle trim or n_action_steps 10 help success. Loss only.
- Inference with the goal DROPPED (`goal_padding_mask=False`) was trained but only the "goal present" path was run
  at load time.
- No patch yet to DROP state dims the scorer will not send (here: gaze x/y), to flip/rescale the gripper, or to
  resample fps (15 -> 20 Hz). `data_check.py` flags all three; the fixes are still manual.
- Multi-GPU (accelerate) SmolVLA/pi0.5 runs; SmolVLA with `train_expert_only=false`; fp32 expert patch; pi0.5.
- Whether the scorer mounts our repo at exactly `/weights` (absolute path in config.json depends on it).
- Image augmentation (`augment.py`) is not wired into `training_patches.py`; the goal image is not augmented.

## Recommendations for tomorrow [inference from the numbers above]
- SmolVLA B1 on one H100 at batch 64: budget ~2.5 h for 20k steps; 12 workers are enough. Batch 128 buys only 10 %.
- ACT is not "fast" at event resolution: on an A10G it is 6x slower per sample than SmolVLA on an H100. If ACT is a
  track, run it on an H100 in fp32 (136 samples/s), or downscale images first.
- Run `modal_offline_check.py --mode blocked` on every package before submitting; it takes ~1 min on CPU.
