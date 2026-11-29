Pairing check: 160 states, 0 fingerprint mismatches (> 1 mm) across 7 policies.

| policy | n | success k (Wilson 95%) | lifted k (Wilson) | reached fixture k (Wilson) | nominal success | out-of-range success | never_started | grasp_fail | drop | insert_fail | timeout_holding | median t_success (s) | score proxy |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1_s1@20000 | 160 | 0 (0 to 2%) | 7 (2 to 9%) | 0 (0 to 2%) | 0/110 | 0/50 | 0 | 153 | 1 | 0 | 6 | - | 0.0 |
| A1_s2@20000 | 32 | 0 (0 to 11%) | 0 (0 to 11%) | 0 (0 to 11%) | 0/22 | 0/10 | 0 | 32 | 0 | 0 | 0 | - | 0.0 |
| A2_s1@20000 | 32 | 0 (0 to 11%) | 9 (16 to 45%) | 0 (0 to 11%) | 0/22 | 0/10 | 0 | 23 | 2 | 0 | 7 | - | 0.0 |
| A2_s2@20000 | 32 | 0 (0 to 11%) | 0 (0 to 11%) | 0 (0 to 11%) | 0/22 | 0/10 | 0 | 32 | 0 | 0 | 0 | - | 0.0 |
| A3_s1@20000 | 32 | 0 (0 to 11%) | 0 (0 to 11%) | 0 (0 to 11%) | 0/22 | 0/10 | 0 | 32 | 0 | 0 | 0 | - | 0.0 |
| A4_s1@20000 | 32 | 0 (0 to 11%) | 4 (5 to 28%) | 0 (0 to 11%) | 0/22 | 0/10 | 0 | 28 | 2 | 0 | 2 | - | 0.0 |
| A5_s1@20000 | 32 | 0 (0 to 11%) | 6 (9 to 35%) | 0 (0 to 11%) | 0/22 | 0/10 | 0 | 26 | 3 | 0 | 3 | - | 0.0 |

Paired vs A1_s1 at the same step (same logged states). b = baseline-only, c = arm-only; exact McNemar; Holm across arms within each step and metric. Reading per 15_data_mix 7.4: 'large effect' needs Holm p < 0.05 and >= 15 points.

| arm | step | metric | n | baseline k | arm k | diff (pts) | b | c | p | p Holm | reading |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A1_s2 | 20000 | success | 32 | 0 | 0 | +0 | 0 | 0 | 1 | 1 | no information |
| A2_s1 | 20000 | success | 32 | 0 | 0 | +0 | 0 | 0 | 1 | 1 | no information |
| A2_s2 | 20000 | success | 32 | 0 | 0 | +0 | 0 | 0 | 1 | 1 | no information |
| A3_s1 | 20000 | success | 32 | 0 | 0 | +0 | 0 | 0 | 1 | 1 | no information |
| A4_s1 | 20000 | success | 32 | 0 | 0 | +0 | 0 | 0 | 1 | 1 | no information |
| A5_s1 | 20000 | success | 32 | 0 | 0 | +0 | 0 | 0 | 1 | 1 | no information |
| A1_s2 | 20000 | lifted | 32 | 0 | 0 | +0 | 0 | 0 | 1 | 1 | no information |
| A2_s1 | 20000 | lifted | 32 | 0 | 9 | +28 | 0 | 9 | 0.00391 | 0.0234 | large effect (better) |
| A2_s2 | 20000 | lifted | 32 | 0 | 0 | +0 | 0 | 0 | 1 | 1 | no information |
| A3_s1 | 20000 | lifted | 32 | 0 | 0 | +0 | 0 | 0 | 1 | 1 | no information |
| A4_s1 | 20000 | lifted | 32 | 0 | 4 | +12 | 0 | 4 | 0.125 | 0.5 | no information |
| A5_s1 | 20000 | lifted | 32 | 0 | 6 | +19 | 0 | 6 | 0.0312 | 0.156 | no information |
| A1_s2 | 20000 | reached | 32 | 0 | 0 | +0 | 0 | 0 | 1 | 1 | no information |
| A2_s1 | 20000 | reached | 32 | 0 | 0 | +0 | 0 | 0 | 1 | 1 | no information |
| A2_s2 | 20000 | reached | 32 | 0 | 0 | +0 | 0 | 0 | 1 | 1 | no information |
| A3_s1 | 20000 | reached | 32 | 0 | 0 | +0 | 0 | 0 | 1 | 1 | no information |
| A4_s1 | 20000 | reached | 32 | 0 | 0 | +0 | 0 | 0 | 1 | 1 | no information |
| A5_s1 | 20000 | reached | 32 | 0 | 0 | +0 | 0 | 0 | 1 | 1 | no information |

Learning curves: every checkpoint closed loop on the same bank (n = 64 for early points = the first two bank batches, 160 otherwise). GPU-h = trainer wall time x step / total steps (excludes container start and data copy). Trend = paired exact McNemar between the last two checkpoints on their common states.

| run | step | GPU | GPU-h | n | success | lifted (Wilson) | half-width lifted (pts) | reached (Wilson) | median t_success (s) |
|---|---|---|---|---|---|---|---|---|---|
| A1_s1 | 20000 | ? | ? | 160 | 0 | 7 (2 to 9%) | 3 | 0 (0 to 2%) | - |
| A1_s2 | 20000 | ? | ? | 32 | 0 | 0 (0 to 11%) | 5 | 0 (0 to 11%) | - |
| A2_s1 | 20000 | ? | ? | 32 | 0 | 9 (16 to 45%) | 15 | 0 (0 to 11%) | - |
| A2_s2 | 20000 | ? | ? | 32 | 0 | 0 (0 to 11%) | 5 | 0 (0 to 11%) | - |
| A3_s1 | 20000 | ? | ? | 32 | 0 | 0 (0 to 11%) | 5 | 0 (0 to 11%) | - |
| A4_s1 | 20000 | ? | ? | 32 | 0 | 4 (5 to 28%) | 12 | 0 (0 to 11%) | - |
| A5_s1 | 20000 | ? | ? | 32 | 0 | 6 (9 to 35%) | 13 | 0 (0 to 11%) | - |

Trend at the end of each run (last two checkpoints):

- A1_s1: one point
- A1_s2: one point
- A2_s1: one point
- A2_s2: one point
- A3_s1: one point
- A4_s1: one point
- A5_s1: one point
