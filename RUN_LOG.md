# Run log and spending

Cap for Fri 27 Nov: 50 dollars of Vato's own money in total. Weekend cap: ask on Saturday.

Compute column (Vato, 27 Nov): device, GPU-hours and the work done, for every run, so we can plot progress against
compute and see where small models hit a ceiling. Rows before 21:00 were backfilled from the agents' reports.

| date | what | where | compute (device, GPU-h, work) | est. cost ($) | running total ($) | result |
|---|---|---|---|---|---|---|
| 27 Nov (earlier) | modal_hello.py smoke test | Modal T4 | T4, <0.01 GPU-h | 0.05 | 0.05 | ran |
| 27 Nov | modal_latency.py: SmolVLA + pi0.5 base inference timing, 4 images, H100 | Modal | H100 x2 ~4 min, ~0.13 GPU-h | ~1 (est.; billing report lags a day) | ~1.05 | done, see below |
| 27 Nov | other Modal app in the workspace, "accel-claims-a...", not this project, bills ~1.33/day every day since 20 Nov | Modal | n/a | 1.33 | ~2.40 | not touched; flagged to Vato |
| 27 Nov evening | LIBERO pre-tests, SmolVLA only (A10G x10) | Modal | A10G ~4.8 GPU-h (upper), ~1,100 sim episodes; 100-ep condition = ~25 container-min | ~6.4 (upper est.) | ~8.8 | done: 50 -> 71 % with 10 actions/chunk |
| 27 Nov evening | /act server + tester; Isaac stand-in | local | RTX 4070; stand-in ~7,000 3-cam episodes/h | 0 | ~8.8 | done |
| 27 Nov evening | training pipeline rehearsal: SmolVLA 1.5k steps H100, ACT short runs, offline-load checks | Modal | H100 ~0.5 GPU-h (SmolVLA 1.5k steps b64 = 12.8 min, 0.45 s/step) + A10G ~0.55 GPU-h | ~3.8 (est.) | ~12.6 | done; volume deleted, weights removed |
| 27 Nov night | pi0.5 LIBERO smoke #1; crashed: checkpoint ships compile_model=true | Modal | A10G ~0.2 GPU-h + image build | ~0.4 (est.) | ~13.0 | failed; fixed by compile off |
| 27 Nov night | pi0.5 LIBERO smoke #2 (1 task, 2 eps x 2 conditions) | Modal | A10G 3.2 container-min (load 128 s, ~15-20 s/episode) | ~0.1 | ~13.1 | 4/4 success |
| 27-28 Nov night | pi0.5 full-FT speed bench (fp32 weights + bf16 autocast, batch 32, 3 cams, UR12e data), 2 failed tries (dataset tag, gated tokenizer) + 1 good | Modal | H100 ~0.4 GPU-h total; good run: 300 steps, GC on 2.56 s/step 12.1 smp/s 71 GB peak; GC off = OOM on 80 GB | ~2.0 | ~19.6 | done; no checkpoint saved |
| 27 Nov night | pi0.5 LIBERO paired tests: LIBERO-10 x5 conditions + LIBERO-Goal x2 (700 episodes) | Modal | A10G 202 container-min = 3.4 GPU-h, 700 sim episodes | ~4.5 (3.7 GPU + CPU/mem) | ~17.6 | base 87 %, h10 95 %; see briefing |
| 28 Nov 00:36 | code-as-policy: wrist-camera perception net (ResNet-18, 74k labelled stand-in images, 20 epochs, fp32/TF32) + CPU image-build ping | Modal | H100 260 s container wall (load 36 s, train 210 s) = 0.07 GPU-h, 1.48M image-steps; volume rc-cap | ~0.35 (incl. CPU/mem) | ~19.95 (after the 19.6 row above) | held-out: part 0.8 mm / pocket 1.7 mm median xy; see 17_code_as_policy |
| 27-28 Nov night | data-mix rehearsal (16_datamix_prelim.md): Isaac stand-in generate + convert, eval bank, closed-loop evals | local | RTX 4070 laptop: generate 1,209 3-cam episodes in 26.8 min (~0.45 GPU-h); closed-loop eval ~5.3 min per 160 episodes, about 4,000 eval episodes in total (~2 GPU-h) | 0 | ~19.6 | loop works end to end |
| 27 Nov night | data-mix: ACT absolute joints, 5 arms x 20k steps b16 fp32, seed 1, in parallel | Modal | A10G x5, 5 x 32.5 container-min = 2.71 GPU-h, 320k samples per arm (0.090 s/step) | ~4.7 (3.0 GPU + CPU/mem) | ~24.3 | all arms 0 % success (recipe too imprecise) |
| 27 Nov night | data-mix: same, A1 + A2 seed 2 | Modal | A10G x2, 2 x 37.9 min = 1.26 GPU-h | ~2.2 (1.4 GPU) | ~26.5 | 0 % |
| 27 Nov night | data-mix: ACT relative joint actions, A2 (800 demos) 40k steps seed 1 | Modal | A10G 61.9 min = 1.03 GPU-h, 640k samples | ~1.8 (1.1 GPU) | ~28.3 | success 2/160; lifted 81/160 at 40k |
| 27 Nov night | data-mix: ACT relative, A1 (200 demos) 20k of 40k steps seed 1, local, stopped at 24.4k (laptop heat) | local | RTX 4070 laptop ~0.95 GPU-h (0.124 s/step alone) | 0 | ~28.3 | 2k-20k checkpoints kept and evaluated |
| 28 Nov night | data-mix: ACT relative, A1 40k steps seed 1 | Modal | A10G 62.4 min = 1.04 GPU-h | ~1.8 (1.1 GPU) | ~30.1 | see 16_datamix_prelim.md |
| 28 Nov night | data-mix: ACT relative, A1 + A2 seed 2, 20k steps | Modal | A10G x2, 2 x 35.6 min = 1.19 GPU-h | ~2.1 (1.3 GPU) | ~32.2 | see 16_datamix_prelim.md |
| 28 Nov 00:00-00:50 | Isaac stand-in on Modal (modal_isaac.py): image builds, GPU checks on 5 GPU types, physics-only runs 32-1024 envs, camera crash diagnosis, Isaac Sim 6.2 render smoke tests | Modal | L40S ~0.19 GPU-h (Modal billing $0.36) + A10G/L4/H100/A100 ~1 min each + CPU/mem for builds; no volume | ~0.65 (billing $0.55 at 00:44, last H100 run not yet in) | ~32.7 | physics-only works (96/96 ... 1024/1024); Isaac Sim 5.1 cameras crash on Modal's driver 620; see 18_isaac_on_modal.md |

Note 27 Nov: Vato closed the other Modal app ("accel-claims-a...") himself.

## Latency, 27 Nov, Modal H100 80GB, batch 1, 480x640 images, one call = one 50-step chunk
| model | precision | denoise steps | 3 cams (ms) | 4 cams (ms) | peak mem |
|---|---|---|---|---|---|
| SmolVLA base | fp32 | 10 | 160.5 | 161.7 | 1.0 GB |
| SmolVLA base | fp32 | 5 | 92.6 | 96.0 | |
| pi0.5 base | bf16 | 10 | 202.9 | 192.1 | 10.3 GB |
| pi0.5 base | bf16 | 5 | 111.3 | 110.9 | |
Eager mode, no torch.compile. A 4th (goal) image adds almost nothing. A 50-step chunk lasts 2.5 s at 20 Hz, so both
models fit easily if /act returns chunks; replanning every 10 steps (0.5 s) also fits. pi0.5 offline load of weights
worked without the gated tokenizer (dummy tokens used; the real tokenizer is still needed at the event).
