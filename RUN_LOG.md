# Run log and spending

Cap for Fri 27 Nov: 50 dollars of Vato's own money in total. Weekend cap: ask on Saturday.

| date | what | where | est. cost ($) | running total ($) | result |
|---|---|---|---|---|---|
| 27 Nov (earlier) | modal_hello.py smoke test | Modal T4 | 0.05 | 0.05 | ran |
| 27 Nov | modal_latency.py: SmolVLA + pi0.5 base inference timing, 4 images, H100 | Modal H100 x2, ~4 min | ~1 (est.; billing report lags a day) | ~1.05 | done, see below |
| 27 Nov | other Modal app in the workspace, "accel-claims-a...", not this project, bills ~1.33/day every day since 20 Nov | Modal | 1.33 | ~2.40 | not touched; flagged to Vato |
| 27 Nov evening | LIBERO pre-tests, SmolVLA only (A10G x10) | Modal | ~6.4 (upper est.) | ~8.8 | done: 50 -> 71 % with 10 actions/chunk |
| 27 Nov evening | /act server + tester; Isaac stand-in | local | 0 | ~8.8 | done |
| 27 Nov evening | training pipeline rehearsal: SmolVLA 1.5k steps H100, ACT short runs, offline-load checks | Modal | ~3.8 (est.) | ~12.6 | done; volume deleted, weights removed |
| 27 Nov night | pi0.5 LIBERO smoke #1 (A10G ~12 min + image build); crashed: checkpoint ships compile_model=true | Modal | ~0.4 (est.) | ~13.0 | failed; fixed by compile off |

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
