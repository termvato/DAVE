# DLSJ (organiser's previous project), read 27 Nov 2026

Source: https://shashankdurgad.github.io/dlsj/ + github.com/shashankdurgad/dlsj (README, docs/OPEN_SOURCE.md,
docs/PLAYBOOK.md partly), HF model akoniti/dlsj-molmoact2-ft-8k, dataset akoniti/dlsj-posttrain-v3-1. Read by a
web-fetch agent; not yet re-read by me. Vato says one of the organisers won with this; the pages themselves state no
award.

## What it is
Intel Physical AI Challenge (Junction 2026, work dated 13-14 Nov 2026). SO-101 arm picks a Duplo brick, shows it to an
inspection camera, places it in one of three bowls by defect class. Policy runs on the real arm; Isaac Lab twin used
for RL and evaluation. Separate anomaly-detection ensemble (YOLO + PatchCore + classifier, 92 % on 129 images).

## Policy recipe (model card)
- Base `allenai/MolmoAct2-SO100_101` (~5.4-5.6B, Apache-2.0). LoRA rank 64 / alpha 16 on LLM and ViT; connector,
  action expert (578M) and final norm trained fully: ~781M trainable.
- lr 5e-5 (LoRA 10x), AdamW (0.9, 0.95), warmup 200, clip 1.0, random input noise, Ai2Augment image augmentation.
- Global batch 32 (4 GPUs x 8), bf16-mixed, 8k of 12k planned steps (~2.7 epochs over 95.7k frames). Trained on
  Modal ("4x B300").
- Chunk 30, execute 30, 10 flow steps; 6-D joint state/action, quantile normalisation.
- Cameras: wrist + top only (third camera unused); top cropped then resized to 378x378.
- Three prompt stages split at gripper close and at an operator mark (pick / bring to camera / place): subtask
  prompts, i.e. hierarchy in the data.
- Inference: OpenVINO INT8 + RTC (horizon 15, guidance 3) on an Intel Arc laptop GPU, 313 ms per chunk.

## Data
- Tele-op only, ~1.3 h: posttrain set = 651 episodes (441 current-calibration demos + 130 pick-only + 80 older demos
  kept only if two reviewers scored >= 4/5). Human review with an adjudicator on 10-frame contact sheets; 3 episodes
  dropped. Old-calibration episodes shifted into the new calibration by fixed joint offsets.
- Claimed (homepage only, unverified): a progress critic ranks episodes, weights chunks by value, removes idle time;
  "faster demonstrations towards the end of the schedule".
- Twin: calibrated camera pose, joint offsets, servo response, backlash; open-loop replay of human demos lifts 89 %
  of bricks. Residual RL (DICE-RL) on the frozen VLA in the twin: no success numbers published.

## Not published
Real-robot end-to-end success rate, policy ablations, RL gains.

## What it tells us (inference)
1. The organiser's own taste: large pretrained VLA, LoRA + full action expert, stage prompts, careful data curation,
   twin calibration, RTC. Expect the event to reward this kind of pipeline; the organisers know RTC and latency well.
2. Their data was ~1 h of tele-op with heavy human filtering; no synthetic demos. Synthetic coverage at scale is a
   lever they did not use.
3. Stage prompts = the hierarchy idea: confirmed as practice by someone who knows the event.
4. MolmoAct2 is in LeRobot 0.6.2 (molmoact2 policy) and had the best LIBERO-Pro2.0 score of 17 policies in our
   models report (03): worth a look as a model track, cost ~5B params.
