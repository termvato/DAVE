# 16: Preliminary data-mix rehearsal on the Isaac stand-in (27 Nov 2026, night)

Owner: data-mix agent. Rehearsal only: stand-in task, public/synthetic data, all trained weights deleted at the end,
nothing pushed. Tags: [measured] = run by me tonight; [inference] = my reasoning, not tested.

## 0. Bottom line

Good news first:
- **The closed-loop "small policy scores a data mix" loop works end to end and is timed** [measured]: Isaac generates
  demos with 3 cameras -> streaming conversion to ONE LeRobot dataset -> arms as episode lists -> ACT per arm trained in
  parallel on Modal -> every checkpoint driven closed loop in Isaac on the SAME 160 logged initial states (110 in range,
  50 out of range; 0 pairing mismatches) -> success, failure type, time to success, Wilson intervals, exact McNemar,
  Holm, learning curves vs GPU-hours. On Saturday only the scene, the expert and the data source change (section 5).
- **Stage times** (section 3): 1,209 demos generated + converted in 26.8 min on the laptop; 20k ACT steps = 0.53 A10G
  GPU-h (31.5 min, 178 samples/s) or 41 min on the 4070; one checkpoint on 160 states = 5.3 min locally (1.8 to 3.5k
  eval episodes per hour, dense / sparse render).
- **The eval caught a recipe failure that training loss hid** [measured]: ACT on ABSOLUTE joint targets (LeRobot
  default for this data) scored **0/160 on every arm** at 20k steps, while its loss fell from 14 to 0.07. Its targets
  are off by 0.03 to 0.08 rad on single joints. Switching to **RELATIVE joint actions** (target minus measured joints)
  made the same A1 data lift the part in 40/160 vs 7/160 episodes and reach the fixture in 11/160 vs 0/160 (paired, same
  states; p = 1e-6 and 0.001).

Limits:
- **Success stays at 0 to 2 / 160 for every run, including 40k-step relative ACT** [measured]. The failures moved from
  grasping to inserting (A2 at 40k: 81/160 lifted, 51/160 reached the fixture, 49 insert failures). So the mix question
  can only be read on the secondary metrics "lifted" and "reached fixture".
- **Mix reading: no information** [measured, rule 15_data_mix 7.4 rule 5]. Pooled over 2 seeds at 20k, A2 (800 demos)
  vs A1 (200): reached fixture 43/320 vs 23/320 (+6 pts, p = 0.008), lifted 78 vs 80 (no difference). But the seed
  spread inside one arm is as large: A2 seed 1 vs seed 2 at 20k differs by 12 pts on both metrics (p = 0.002 to 0.007),
  A1 seed 1 vs 2 at 10k by 28 pts on lifted. Single checkpoints also jump by 20 to 30 pts between neighbours (constant
  learning rate 1e-5, no decay). A3 (emulated tele-op), A4 (recovery starts) and A5 (20 % tele-op) were only run with the
  absolute recipe, where everything is 0, so they are untested.
- **Learning curves: both relative arms are still rising at 40k** on lifted and reached (+14 to +21 pts from 30k to
  40k, p < 0.001), success flat at about 1 %. No ceiling is visible yet; at 1 GPU-h per arm we stopped on the clock and
  budget, not on a plateau. Plot: `16_datamix_curve.png`.
- Stand-in task (30 mm box, 3 mm clearance), emulated tele-op, ACT not a VLA: see section 4.
- Modal spend for this task: about 7.9 dollars GPU-only, about 12.6 with the billed CPU and RAM (estimate from
  measured container time; billing report still empty). Under the 15 cap. All weights deleted (section 6).

## 1. Results

### 1.1 Arms as run (one LeRobot dataset, 1,209 episodes; arms differ only in the episode list)

| Arm | Episodes | Frames | What |
|---|---|---|---|
| A1 | 200 | 39,219 | clean scripted expert (random 200 of 896) |
| A2 | 800 | 157,722 | clean, A1 + 600 more |
| A3 | 200 | 63,536 | EMULATED tele-op: same expert at 0.6x speed, 2x joint noise, random hold pauses; label = executed action |
| A4 | 200 | 39,174 | 170 of A1 + 30 recovery starts (15 %): arm displaced +-0.15 rad, half with the part lying beside the fixture |
| A5 | 400 | 88,599 | 320 clean (A1 + 120) + 80 emulated tele-op (20 %) |

Eval bank: 160 logged initial states (seed 777, 32 envs x 5 batches): 110 inside the training ranges, 50 outside
(25 part 1 to 7 cm beyond the x range, 25 fixture yaw 50 to 65 deg and 1 to 5 cm beyond the y range). The scripted
expert solves 160/160 of them, out-of-range ones included [measured]. Pairing check: every policy saw identical
initial states (0 fingerprint mismatches > 1 mm over 160 states) [measured].

### 1.2 First pass: ACT on ABSOLUTE joint targets (the LeRobot default for this data): every arm 0 % [measured]

Same config for every arm: ACT (ResNet-18 ImageNet, chunk 50, execute 10, batch 16, lr 1e-5, fp32), 20k steps.

| Policy (20k steps) | States | Success | Wilson 95 % | Lifted the part at least once | Main failure |
|---|---|---|---|---|---|
| A1 seed 1 | 160 | 0 | 0 to 2 % | 7/160 (2 to 9 %) | grasp_fail 153 |
| A1 seed 2 | 32 | 0 | 0 to 11 % | 0/32 (0 to 11 %) | grasp_fail 32 |
| A2 seed 1 | 32 | 0 | 0 to 11 % | 9/32 (16 to 45 %) | grasp_fail 23, still holding 7 |
| A2 seed 2 | 32 | 0 | 0 to 11 % | 0/32 (0 to 11 %) | grasp_fail 32 |
| A3 seed 1 | 32 | 0 | 0 to 11 % | 0/32 | grasp_fail 32 |
| A4 seed 1 | 32 | 0 | 0 to 11 % | 4/32 (5 to 28 %) | grasp_fail 28 |
| A5 seed 1 | 32 | 0 | 0 to 11 % | 6/32 (9 to 35 %) | grasp_fail 26 |

Re-planning every step (`--exec_n 1`) instead of every 10 did not help (A1 seed 1: 0/32) [measured].

Why it fails [measured offline on its own training frames]: the 20k A1 model's first predicted target is off by 0.03
to 0.08 rad on single joints, also on frames where the label is "hold still", and its mean error over a 50-step chunk
is 0.019 rad. The arm then never settles over the part: the gripper closes 1 to 15 cm away (closest TCP-to-part
distance per episode), and finger_joint was seen above 3 rad (limit 0.785) when the hand hit the table. Normalised
with mean/std over absolute joints (std 0.28 rad shoulder pan, 0.61 rad wrist 3), an L1 of about 0.07 in normalised
units is 0.02 to 0.04 rad. [inference] At about 0.8 m reach that is 1.5 to 3 cm at the gripper, against a grasp
tolerance of about 1 cm and an insert clearance of 3 mm. The model does use the images: swapping in another episode's
images triples the chunk error (0.054 vs 0.019 rad; a mean trajectory scores 0.101) [measured].

What this pass does say [inference]: with 0 successes everywhere, the arms cannot be ranked on success; the only
signal is the "lifted" rate, and there the two seeds of A2 differ by 9/32 vs 0/32, as large as any arm gap. Seed noise
dominates at this training length. It does NOT say anything about which mix is better.

### 1.3 Second pass: same ACT, RELATIVE joint actions (arm = target minus current joints), 40k steps

Change against 1.2: only the action space (arm = target minus the joints measured at that frame; gripper absolute) and
the length (40k steps for seed 1, 20k for seed 2). Data: the same 1,209 episodes, `make_relative.py` (arm action std
0.006 to 0.022 rad instead of 0.016 to 0.61). Eval executes each chunk element relative to the joints measured when it
is executed (`--action_mode delta`), re-planning every 10 steps. Only A1 and A2 were run (cut per the coordinator: keep
A1 and A2, keep the curve). Full tables: `16_datamix_tables_relative.md`.

Learning curves [measured; n = 64 for the 2k and 5k points (first two bank batches), 160 otherwise; GPU-h = A10G
trainer wall time scaled by step; Wilson 95 % in brackets]:

| Run | Step | GPU-h | Success | Lifted | Reached fixture | Median time to success |
|---|---|---|---|---|---|---|
| A1R seed 1 | 2k / 5k | 0.05 / 0.13 | 0 / 0 | 1/64 / 0/64 | 0 / 0 | |
| A1R seed 1 | 10k | 0.26 | 0/160 | 69 (36 to 51 %) | 9 (3 to 10 %) | |
| A1R seed 1 | 20k | 0.52 | 0/160 | 40 (19 to 32 %) | 11 (4 to 12 %) | |
| A1R seed 1 | 30k | 0.78 | 0/160 | 31 (14 to 26 %) | 12 (4 to 13 %) | |
| A1R seed 1 | 40k | 1.03 | 1/160 (0 to 3 %) | 64 (33 to 48 %) | 35 (16 to 29 %) | 8.7 s |
| A1R seed 2 | 5k / 10k / 20k | 0.15 / 0.30 / 0.59 | 0 / 0 / 0 | 0/64 / 24 / 40 | 0 / 7 / 12 | |
| A2R seed 1 | 2k / 5k | 0.05 / 0.13 | 0 / 0 | 2/64 / 11/64 | 0 / 1 | |
| A2R seed 1 | 10k | 0.26 | 2/160 (0 to 4 %) | 58 (29 to 44 %) | 12 (4 to 13 %) | 8.0 s |
| A2R seed 1 | 20k | 0.51 | 1/160 | 29 (13 to 25 %) | 12 (4 to 13 %) | 9.4 s |
| A2R seed 1 | 30k | 0.77 | 2/160 | 54 (27 to 41 %) | 27 (12 to 23 %) | 8.2 s |
| A2R seed 1 | 40k | 1.03 | 2/160 (0 to 4 %) | 81 (43 to 58 %) | 51 (25 to 39 %) | 7.4 s |
| A2R seed 2 | 5k / 10k / 20k | 0.14 / 0.28 / 0.56 | 0 / 0 / 0 | 9/64 / 48 / 49 | 0 / 10 / 31 | |
| A1RL seed 1 (local 4070, stopped at 24.4k for laptop heat) | 2k / 5k / 10k / 20k | 0.08 / 0.20 / 0.40 / 0.79 (4070 h) | 0 / 0 / 0 / 1 | 0/64 / 3/64 / 28 / 38 | 0 / 0 / 6 / 11 | |

Trend at the end [measured, paired exact McNemar between the last two checkpoints]: A1R seed 1 and A2R seed 1 are
**still rising** from 30k to 40k on lifted (+21 and +17 pts) and reached (+14 and +15 pts), p < 0.001; success is flat at
0 to 2. Interval half-widths are 6 to 8 pts at n = 160, so the 20 to 30 pt drops between neighbouring checkpoints (A1R
10k to 30k, A2R 10k to 20k) are real checkpoint-to-checkpoint swings, not eval noise. Re-evaluating the same checkpoint
(A2R seed 1 at 40k, dense vs sparse render) gave lifted 81 vs 80 and reached 51 vs 44 (p = 1 and 0.31), so eval rerun
noise is a few points. [inference] ACT's constant learning rate (1e-5, no decay) is the likely cause of the swings;
averaging the last checkpoints (15_data_mix 4.2) or an LR decay would steady them.

A2 (800 demos) vs A1 (200), paired on the same states [measured]:

| Step | Metric | Seed 1 (A1 vs A2) | Seed 2 (A1 vs A2) | Pooled 2 seeds | Reading |
|---|---|---|---|---|---|
| 10k | lifted | 69 vs 58 | 24 vs 48 (p = 0.002) | 93 vs 106 / 320, p = 0.25 | no information |
| 10k | reached | 9 vs 12 | 7 vs 10 | 16 vs 22 / 320, p = 0.39 | no information |
| 20k | lifted | 40 vs 29 | 40 vs 49 | 80 vs 78 / 320, p = 0.92 | no information |
| 20k | reached | 11 vs 12 | 12 vs 31 (p = 0.002) | 23 vs 43 / 320, +6 pts, p = 0.008 | significant but < 15 pts, and smaller than the seed spread |
| 30k / 40k (seed 1 only) | lifted | 31 vs 54 / 64 vs 81 | | | significant, < 15 pts (p = 0.002 / 0.016) |
| 30k / 40k (seed 1 only) | reached | 12 vs 27 / 35 vs 51 | | | significant, < 15 pts (p = 0.011 / 0.029) |

Seed spread inside one arm [measured]: A1R seed 1 vs 2 at 10k, lifted 69 vs 24 (p = 6e-8); A2R seed 1 vs 2 at 20k,
lifted 29 vs 49 and reached 12 vs 31 (p = 0.007 and 0.002). The seed effect is as large as the A2-vs-A1 effect, so by
15_data_mix 7.4 rule 5 this is **no information** on data volume. The direction (more demos -> more parts reach the
fixture, in all 4 comparisons from 20k on (2 seeds at 20k, seed 1 at 30k and 40k)) is a lead worth re-testing on the event sim, not a result.

Out-of-range states [measured]: 7 of the 9 successes in this pass came from in-range states. At 40k (seed 1), reached
fixture in range vs out of range: A1R 29/110 (26 %) vs 6/50 (12 %), A2R 42/110 (38 %) vs 9/50 (18 %); lifted A1R 51/110
vs 13/50, A2R 62/110 vs 19/50. Both arms lose about half their rate out of range; n = 50 is too small to say whether
more demos (A2) narrow that gap.

Local vs Modal (same config and seed, 4070 vs A10G) [measured]: A1RL vs A1R seed 1 at 10k, lifted 28 vs 69 (not the
same run numerically; another seed-like spread), at 20k 38 vs 40.

## 2. Timing per stage [measured, this laptop: RTX 4070 laptop 8 GB, 32 cores; Modal A10G]

| Stage | Setup | Work | Wall time | Device / compute | Rate |
|---|---|---|---|---|---|
| Eval bank + expert ceiling | 32 envs x 5 batches, no cameras | 160 logged states, expert 160/160 (OOD 50/50) | 39.6 s | 4070 | |
| Generate, clean expert | 3 cams 224 px, 32 envs, 4 batches per Isaac launch | 128 episodes per launch, 9.9 s mean episode | 117 to 150 s per launch (incl. about 15 s Isaac start) | 4070, about 4.8 GB | about 3,300 to 3,900 eps/h per launch; about 4,000 eps/h sim-only |
| Generate, emulated tele-op | same | 128 per launch, 15.8 s mean episode, 249/256 succeeded | 244 to 279 s per launch | 4070 | about 1,750 eps/h |
| Convert npz to LeRobot (AV1) | 8 processes in parallel, overlapping the next Isaac launch | 128 episodes | 73 to 90 s | 8 CPU cores | about 5,500 eps/h aggregate; one process alone about 1,440 eps/h |
| Whole generate + convert | 10 launches | 1,209 episodes, 267,939 frames, 1.4 GB | 26.8 min | 4070 + CPU | |
| Aggregate 80 shards into one dataset | `datamix_build.py` | 1,209 episodes | 100 s | CPU | |
| Upload dataset to Modal volume | `modal volume put` | 1.4 GB | 43 s | network | |
| Train ACT, 224 px x 3 cams, batch 16, fp32 | local | 20k steps | 41 min (0.124 s/step) | 4070 laptop, 2.4 GB, 98 % util | 128 samples/s |
| Train ACT, same | Modal, 5 arms in parallel | 20k steps each | 31.5 min trainer wall per arm, 32.5 min per container incl. start and data copy | A10G, 0.53 GPU-h per arm | 178 samples/s (0.090 s/step) |
| Closed-loop eval, dense render | 32 envs, up to 500 steps (25 s), re-plan every 10 steps | 160 states | 5.3 min per checkpoint when nothing succeeds (61 to 64 s per 32-state batch); successes end a batch early | 4070, about 6.5 GB with the server | about 1,800 eval episodes/h |
| Closed-loop eval, sparse render (`--sparse_render 3`) | same | 64 states | 32 s per 32-state batch | 4070 | about 3,500 eval episodes/h; validated once on A2R 40k (160 states): lifted 80 vs 81, reached 44 vs 51, success 1 vs 2 against dense (p = 1, 0.31, 1). No significant shift, but a 7-pt drop on reached is not excluded; the curves above use dense |
| Policy server | 32 envs per request, 3 x 224 px images | one batched chunk | 83 ms per request (HTTP + decode + ACT) | 4070 | |

## 3. What was built (all in `isaac_standin/`)

| File | What |
|---|---|
| `standin_gen.py` (extended) | `--style teleop` (EMULATED tele-op: speed x0.6, 2x joint noise, random 4 to 12 step hold pauses with 3 %/step chance; train on the executed actions), `--recovery_frac` (arm displaced +-0.15 rad from home; half of them also with the part lying 10 to 14 cm from the fixture, as after a missed insert), `--ood_frac` (part 1 to 7 cm outside the training x range, or fixture yaw 50 to 65 deg and 1 to 5 cm outside the y range), `--bank_out/--bank_in` (logged initial states per batch: start joints, part and fixture poses, lights; camera jitter is fixed per env slot by the bank's seed), and **eval mode** `--policy_url` (closed loop on the bank, per-episode success, failure type, time to success, initial-state fingerprint). `--sparse_render N` renders only the last N steps before each policy query |
| `policy_batch_server.py` | Project-.venv HTTP server that loads several LeRobot checkpoints and answers one request per batch of envs (N x 3 images + state -> N x 50 x 7 absolute joint targets + gripper). Isaac's python cannot import LeRobot |
| `npz_to_lerobot.py` (extended) | `--label action|action_exec`, `--minimal` (no goal image, no `action_*` extras: LeRobot treats every key starting with `action` as a policy output), `--shard i/n`, `--delete_src`, manifest. Fixed a 7x slowdown (indexing a lazy NpzFile re-read the whole array every frame) |
| `datamix_gen.sh` | Generate + convert, streaming: 8 converter processes per launch run while the next Isaac launch generates; raw npz deleted after conversion (disk peak about 25 GB instead of about 120 GB) |
| `datamix_build.py` | Aggregates the shards into ONE LeRobot dataset (same normalisation stats for every arm) and writes `arms.json` (episode lists; arms differ only in `--dataset.episodes`) |
| `modal_datamix_train.py` | One ACT per arm on Modal A10G, all arms in parallel, fp32; saves every 1000 steps and keeps the `--keep` steps (learning curve); `--data agg_rel --tag R` for the relative dataset; returns trainer wall time |
| `datamix_eval.sh` | Starts the server with N checkpoints, runs the Isaac eval on the bank (20 min timeout per launch), stops the server by PID. `AMODE=delta` for relative actions, `SPARSE=3` for sparse rendering |
| `datamix_eval_queue.sh` | One checkpoint per Isaac launch (about 5 min each), waits for GPU memory to drain between launches, pauses when the GPU reaches 85 C until it is below 75 C (laptop rule) |
| `make_relative.py` | Relative-action copy of the dataset (videos hard-linked); reproduces tonight's `agg_rel` stats exactly |
| `local_train_arm.sh` | One arm on the local GPU with curve checkpoints (used once; the owner then moved all training to Modal) |
| `datamix_analyze.py` | For success, lifted and reached fixture: Wilson 95 %, exact McNemar vs a baseline run with Holm, learning curves vs steps and GPU-hours with an end-of-run trend test, plot; plus failure types, median time to success, event-score proxy, pairing check from fingerprints |

Results kept in `research_raw_20261127/`: `16_datamix_tables_relative.md` and `16_datamix_tables_absolute.md` (full
analyzer output), `16_datamix_curve.png` (lifted, reached, success vs GPU-hours, all relative runs), and
`16_datamix_data/` (every per-episode eval JSON, both banks, arms.json, the episode manifest, trainer summaries,
generation stats and the stage timing log). Analyzer reruns from those files alone.

### Commands to rerun (project root; `PY="env -u PYTHONPATH .venv/bin/python"`)
```bash
# 1. eval bank: 160 logged initial states (32 envs x 5 batches, 30 % out of range); also the expert's ceiling
PYTHONUNBUFFERED=1 ~/IsaacLab/isaaclab.sh -p isaac_standin/standin_gen.py --headless --num_envs 32 --num_batches 5 \
    --seed 777 --ood_frac 0.3 --max_steps 500 --bank_out data/datamix/bank_eval160.json
# 2. generate + convert all sources (edit SPECS inside for counts/styles)
bash isaac_standin/datamix_gen.sh
# 3. aggregate + arm lists
$PY isaac_standin/datamix_build.py
# 4. relative actions (the recipe that moves; absolute was 0/160)
$PY isaac_standin/make_relative.py data/datamix/agg data/datamix/agg_rel
# 5. train arms in parallel on Modal (A10G, fp32)
env -u PYTHONPATH .venv/bin/modal volume put rc-datamix data/datamix/agg_rel /data/agg_rel
env -u PYTHONPATH .venv/bin/modal run isaac_standin/modal_datamix_train.py --arms A1,A2 --steps 40000 --seed 1 \
    --data agg_rel --tag R --keep 2000,5000,10000,20000,30000,40000
# 6. closed-loop eval, one checkpoint per launch, same bank for all (64-state subset for early points)
AMODE=delta bash isaac_standin/datamix_eval_queue.sh data/datamix/eval_rel_A1.json \
    "data/datamix/bank_eval160.json A1R_s1@40000=data/datamix/ckpt/A1R_s1/040000" \
    "data/datamix/bank_eval64.json A1R_s1@2000=data/datamix/ckpt/A1R_s1/002000"
# 7. tables + curve plot
$PY isaac_standin/datamix_analyze.py data/datamix/eval_rel_*.json --baseline A1R_s1 \
    --train_summaries data/datamix/logs/modal_trainR_s*.json --plot research_raw_20261127/16_datamix_curve.png
# 8. clean up weights
env -u PYTHONPATH .venv/bin/modal volume delete rc-datamix --yes; rm -rf data/datamix/ckpt data/datamix/runs
```

## 4. What this does and does not tell us

Does tell us [measured unless tagged]:
- The loop works end to end and is timed: generate (Isaac, 3 cameras) -> convert -> one dataset -> N arms trained in
  parallel -> closed-loop eval of every checkpoint on the same 160 logged states -> paired statistics. On Saturday only
  the scene, the expert and the data source change.
- The default LeRobot ACT recipe on ABSOLUTE joint targets is far too imprecise for a 30 mm part at UR reach after
  20k steps x batch 16: 0/160. This is a recipe problem, not a data-mix finding, and it would have been invisible in
  training loss (loss 14 -> 0.07 and falling) and in offline action error without the closed-loop eval.
- Relative joint actions beat absolute ones by a large, paired margin on the same data (lifted 40 vs 7 of 160, reached
  11 vs 0). [inference] This is in the action labels, so per 15_data_mix it should carry over to other chunked policies,
  and openpi configs may already use relative-style actions for pi0/pi0.5 (unverified); check what our VLA recipe uses.
- Seed-to-seed spread is as large as the A2-vs-A1 gap, and checkpoints swing 20 to 30 pts between neighbours.
  15_data_mix section 7.4 rule 5 applies: "no information" on mixes from tonight. To resolve a 6 to 10 pt volume effect
  we would need either a recipe that reaches real success rates, or several seeds x last-3-checkpoint averages.
- With weak policies, "lifted" and "reached fixture" give a usable signal long before success does; record them on
  Saturday too.
- Throughput numbers for planning (section 3).

Does NOT tell us:
- Anything about the event task: our part is a 30 mm box with 3 mm clearance, not their nuts/bolts/washers; their
  physics, cameras, gripper drive and action contract may differ.
- Anything about real tele-op data: A3 and the tele-op share of A5 are an EMULATION (slowed, noisier, paused scripted
  demos). Real human data has different failure modes (inconsistent strategies, multimodality).
- How a VLA (pi0.5, SmolVLA) ranks these mixes: ACT from an ImageNet ResNet is a small proxy. 15_data_mix section 3:
  only large effects transfer.
- Goal-image conditioning: not used (one task, the goal image would add nothing here).

## 5. Saturday checklist: repeat this on the event sim

1. Swap the scene (14_isaac_standin section 5): their UR12e + 2F-140 asset, physics settings, cameras (names, poses,
   resolution), parts and fixture; re-run `probe_robot.py`; keep `seated()` as a fallback to their success predicate.
2. Write the bank FIRST: `standin_gen.py --bank_out` with their reset distribution, 160 states, 30 % beyond the
   training ranges (or their hidden-task variants if known). Run the expert on it to get the ceiling. Keep num_envs
   fixed (camera jitter is per env slot).
3. Decide the action space before training anything: train on RELATIVE arm actions (target minus measured joints),
   gripper absolute (`make_relative.py`; eval with `AMODE=delta`). Check offline on training frames that a "hold"
   frame predicts about 0 (the absolute model predicted 0.03 to 0.08 rad).
4. Generate with `datamix_gen.sh` (edit SPECS); provided tele-op data replaces the emulated A3 source: convert it to
   the same features (wrist/left/right, state = 6 joints + gripper 0..1, action) and merge it in the same aggregate.
5. `datamix_build.py` -> one dataset, arms as episode lists. Recompute action quantiles yourself for pi0.5
   (15_data_mix 8); ACT uses mean/std.
6. Train arms in parallel (Modal A10G: 0.53 GPU-h per 20k steps at batch 16; or the 4070 at 0.69 h). Keep curve
   checkpoints (2k, 5k, 10k, 20k, ...).
7. Before trusting any arm comparison: one checkpoint must clear about 30 % success; otherwise fix the recipe first.
   Tonight's ACT never did (best 2/160 at 1 A10G-hour). [inference] Next things to try for the small proxy, in order:
   LR decay (cosine) to stop the checkpoint swings, more steps (still rising at 40k), a slower or two-stage insert in
   the labels, larger wrist-camera resolution for the 3 mm insert.
8. Eval every checkpoint with `datamix_eval_queue.sh` on the same bank (5.3 min per 160 states when everything fails,
   less when episodes finish). `SPARSE=3` is 1.7x faster and showed no significant shift once; validate again on a
   checkpoint with real successes before using it for decisions. Score a run by the mean of its last 2 to 3 checkpoints.
9. `datamix_analyze.py` with `--train_summaries` and `--plot`; apply 15_data_mix 7.4 (Holm, 15-point rule, seed spread).
10. Delete weights: `modal volume delete rc-datamix --yes`, `rm -rf data/datamix/ckpt data/datamix/runs`.

## 6. Problems hit, spend, cleanup

- Absolute-action ACT 0/160 (1.2): found by the closed-loop eval, diagnosed offline, fixed by relative actions.
- Converter 7x slow (lazy NpzFile indexing): fixed.
- Isaac launch failures, twice, each right after the previous Isaac process exited: once "CUDA error: illegal memory
  access" in omni.physx.fabric, once "vkAllocateMemory failed". Both hung instead of exiting. Fixed by a 20 min timeout
  per launch and waiting for GPU memory to drain before the next launch; both checkpoints were re-run.
- I rewrote `datamix_eval_queue.sh` in place while one queue was running; bash reads scripts incrementally, so that
  queue died with a syntax error after its last job (nothing lost). Lesson: never edit a running shell script in place.
- Local training (A1 relative, RTX 4070 at 99 % and 83 C) was stopped by PID at step 24.4k on the owner's request.
  Checkpoints 2k, 5k, 10k and 20k were complete and are used (as "A1RL"); the partial 24k checkpoint and the dangling
  `last` link were deleted. All later training ran on Modal.
- Modal (A10G only, cpu 8, 32 GB per container), measured container time: absolute 5 arms 2.71 GPU-h, absolute seed 2
  1.26, relative A2 40k 1.03, relative A1 40k 1.04, relative seed 2 x2 20k 1.19; total 7.2 A10G-h = about 7.9 dollars
  GPU-only, about 12.6 with CPU and RAM at list price (estimate; `modal billing report` was still empty). Rows in
  RUN_LOG.md.
- Cleanup: Modal volume `rc-datamix` deleted; local checkpoints, training runs and the stand-in datasets deleted.
  Kept: eval JSONs, bank files, arms.json, manifest, logs, tables and the plot. Nothing was pushed anywhere.
