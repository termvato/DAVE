# M30 bolt into its hole: where the precision loss comes from

Investigator for ione, 29 Nov 01:20 London. Diagnosis only, nothing implemented, landed or posted.

Tags: [measured] = truth tap in the engine process of the real episode (scenes and seeds given), [read] =
file:line, [inference] = not checked directly.

Run: plain sub-22 (weights of exp-ione22a), judged pipeline on Modal, GPU reported "NVIDIA A10", 16 episodes:
g_b30_hole_d16 and syn_bolt_nut_big, 6 public + 2 eval seeds each, 16 of 16 finish. The 8 g_b30_hole_d16 episodes
reproduce the baseline file exp-ione22a_dev_r8_pinA exactly (steps and Q), so the taps change nothing. [measured]

## 1. Answer

There is no single bias like the washer's. Three things of similar size, and one of them is a timing effect:

1. The bolt is let go 22 to 26 mm above its seat and falls. The episode's hold starts on the third step after the
   fingers open, and Q is the worst of the hold's 6 samples. In 3 of 8 g_b30_hole_d16 episodes that first sample
   catches the bolt still 1.0 to 2.9 mm above its rest, tilted 0.6 to 0.7 degrees and up to 1.9 mm off axis; one
   step later it is seated. That alone takes Q from 0.83 to 0.60 on the 6 public seeds. [measured]
2. Where the bolt comes to rest: 0.98 mm off the hole axis on average (full marks up to 0.75 mm, zero at 3 mm).
   Before the fingers open its midpoint is already 0.6 mm off: believed hole axis 0.47 mm wrong, bolt in the hand
   0.50 mm from where the twin has it. [measured, 6 public seeds]
3. The fall itself moves the bolt: 0.7 mm on average, up to 2.0 mm. Part is systematic (about -0.1, -0.4 mm, the
   twin predicts it and `_retarget` cancels it when it is kept), part is the bolt straightening from its lean in
   the hand (up to 1 degree), part is scatter. [measured]

Arm tracking is 0.00 mm.

## 2. How the engine scores a bolt in a hole [read]

Engine tabletop.py:1538-1549 (`_bolt_in_hole_measures`), constants at 127, 150, 153-154; score.py:45, 68.

| measure | what | tolerance | full marks up to |
|---|---|---|---|
| position | the larger of tip and bearing face off the hole axis (1546) | max(3 mm, clearance + 0.5 mm) = 3 mm for M30 in the 35 mm bore | 0.75 mm |
| height | bearing face off its rest; for the M30 the rest is the block's top face (`head_sink` = 0, 1429-1432) | 3 mm | 0.75 mm |
| tilt | axis off vertical | 10 degrees | 2.5 degrees |

Q = lowest measure, 1 inside the band, linear to 0 at the tolerance: position 1.42 mm is Q 0.70, 2.17 mm is 0.37.
The goal counts as met when the pose passes, no robot geom touches the bolt and its speed is at most 0.08 m/s
(tabletop.py:118, 1653-1661). The hold then runs 6 steps and Q is the minimum over them (2178-2183). Nothing after
that can change it.

## 3. Numbers

### 3.1 g_b30_hole_d16: before the fingers open, in the hold, after settling [measured]

Offsets from the TRUE hole axis in mm. "before" = the last step before the open command.

| seed | start pose | Q | limit | before: tip / face / height / tilt | hold, worst sample: position / height | settled: position / height / tilt | Q if judged settled |
|---|---|---|---|---|---|---|---|
| 924028960 | standing | 1.000 | | 0.26 / 0.25 / 22.4 / 0.00 | 0.29 / 0.07 | 0.29 / 0.01 / 0.00 | 1.00 |
| 2043233515 | leaning | 0.702 | position | 1.29 / 0.86 / 22.8 / 0.28 | 1.42 / 0.08 | 1.33 / 0.01 / 0.00 | 0.74 |
| 1422929245 | lying | 1.000 | | 1.09 / 0.28 / 23.3 / 0.65 | 0.58 / 0.04 | 0.58 / 0.00 / 0.00 | 1.00 |
| 1672814817 | lying | 0.476 | position | 1.38 / 0.44 / 24.8 / 0.98 | 1.93 / 1.92 | 1.16 / 0.01 / 0.00 | 0.82 |
| 1701310461 | lying | 0.061 | height | 0.30 / 0.59 / 23.8 / 0.16 | 1.52 / 2.86 | 0.50 / 0.01 / 0.00 | 1.00 |
| 1474638766 | standing | 0.369 | position | 0.40 / 1.13 / 23.3 / 0.63 | 2.17 / 0.07 | 2.02 / 0.01 / 0.08 | 0.44 |
| 1858667889 (eval) | lying | 0.881 | height | 0.91 / 0.97 / 24.0 / 0.16 | 0.90 / 1.02 | 0.55 / 0.01 / 0.00 | 1.00 |
| 347252587 (eval) | leaning | 0.558 | position | 0.08 / 0.79 / 25.6 / 0.49 | 1.74 / 0.11 | 1.43 / 0.01 / 0.00 | 0.70 |
| mean, 6 public | | 0.601 | | 0.79 / 0.59 / 23.4 / 0.45 | | 0.98 | 0.83 |

The fall, seed 1701310461, steps after the open command: +1 height 23.3 mm, fingers still touching; +2 6.6 mm,
free, 0.33 m/s; +3 2.86 mm, tilt 0.74 degrees, 1.52 mm off axis, slow enough to count as at rest, hold starts;
+4 seated at -0.02 mm, 0.54 mm off. In seed 924028960 the +3 sample is already seated. [measured]

syn_bolt_nut_big does not show the timing effect: the hold starts only when the nut is done too, 110 to 494 steps
later, so the bolt is judged settled (Q 0.86, judged settled 0.90, the rest is the nut). [measured]

### 3.2 Decomposition just before the fingers open [measured]

midpoint offset = twin's own offset + seat error + tool shift + in-hand error. Norms in mm.

| seed | twin's own | (a) seat error, believed - true hole | tool shift (retarget) | (b) in-hand, midpoint / tip / axis | midpoint before | (c) fall: face / tip moved | settled |
|---|---|---|---|---|---|---|---|
| 924028960 | 0.03 | 0.09 | 0.00 (dropped) | 0.21 / 0.25 / 0.0 deg | 0.25 | 0.49 / 0.48 | 0.29 |
| 2043233515 | 0.06 | 0.77 (-0.71, 0.30) | 0.35 (kept) | 0.96 / 1.14 / 0.2 | 1.07 | 0.53 / 0.21 | 1.33 |
| 1422929245 | 0.21 | 0.27 | 0.56 (kept) | 0.09 / 0.66 / 0.7 | 0.55 | 0.41 / 1.55 | 0.58 |
| 1672814817 | 0.39 | 0.38 | 0.64 (kept) | 1.18 / 2.02 / 1.0 | 0.56 | 1.54 / 0.41 | 1.16 |
| 1701310461 | 0.03 | 0.68 (-0.61, 0.29) | 0.00 (none) | 0.23 / 0.48 / 0.3 | 0.44 | 0.39 / 0.28 | 0.50 |
| 1474638766 | 0.15 | 0.65 (0.47, 0.45) | 0.61 (kept) | 0.32 / 0.88 / 0.6 | 0.64 | 0.81 / 2.02 | 2.02 |
| 1858667889 | 0.31 | 0.74 | 0.00 (dropped) | 0.49 / 0.84 / 0.4 | 0.93 | 0.77 / 0.56 | 0.55 |
| 347252587 | 0.09 | 0.85 (-0.84, 0.10) | 0.34 (kept) | 0.57 / 1.05 / 0.6 | 0.36 | 0.64 / 1.51 | 1.43 |
| mean, 6 public | 0.15 | 0.47 | 0.36 | 0.50 / 0.91 / 0.46 | 0.58 | 0.69 / 0.83 | 0.98 |
| mean, all 16 | 0.22 | 0.55 | 0.27 | 0.52 / 1.12 / 0.76 | 0.73 | 1.03 / 1.16 | 0.96 |

(d) Arm tracking: the tool shift equals minus the twin residual in the retarget log line where it was kept and is
0.00 where it was not, so tracking is 0.00 mm. [measured]

### 3.3 Systematic or scatter [measured, 16 episodes unless said]

- (a) Seat error: the y component is positive in 15 of 16, mean +0.30 mm. The x component scatters from -0.84 to
  +0.71. Fixture pose error behind it: x -0.85 to +0.70 mm, y mean +0.17 mm, yaw -0.40 to +0.26 degrees (0.4
  degrees is 0.6 mm at the M30 bore, 82.5 mm from the fixture origin).
- (b) In hand: scatter. Mean vector (-0.08, -0.28), no common sign. The part that matters is the lean of the bolt
  in the grip against the twin's: 0.76 degrees on average, 1.1 mm at the tip, mostly across the finger axis
  (the bolt pitches in the pads). One eval episode of syn_bolt_nut_big leaned 5 degrees and still seated.
- (c) Fall: the bearing face moves by (-0.25, -0.75) on average; the twin's own end offset is (-0.10, -0.35) on
  average, y negative in 14 of 16 plans, so about half is systematic and predicted. The face moves against the lean (correlation -0.83
  in y, -0.55 in x): the bolt straightens as it drops and ends vertical (final tilt 0.00 to 0.08). The midpoint
  moves with no relation to the lean. Outliers of 1.0 to 1.5 mm in 3 of 8 g episodes.
- Twin's own offset before opening 0.22 mm: small.

### 3.4 What explains each of the 6 public episodes [measured]

| seed | Q | explanation |
|---|---|---|
| 924028960 | 1.00 | every term under 0.3 mm |
| 2043233515 | 0.70 | off before opening: seat error 0.77 and in-hand 0.96 with the same sign in x; fall adds little |
| 1422929245 | 1.00 | tip 1.1 mm off from a 0.65 degree lean, straightened by the fall |
| 1672814817 | 0.48 | in-hand lean 1.0 degree (tip 2.0 mm from the twin's); settled 1.16 would be Q 0.82; the hold caught it 1.9 mm up and 1.9 mm off |
| 1701310461 | 0.06 | placement fine (settled 0.50 mm, Q 1.00); the hold caught it 2.86 mm above its rest. Timing only |
| 1474638766 | 0.37 | seat error (+0.45 y) and retarget shift (+0.56 y) and lean put the head 1.1 mm off, the fall took it to 2.0 mm, near the bore wall (clearance 2.5 mm) |

Q on the 6 public seeds: 0.601 as scored, 0.833 if judged after settling, 0.860 if the bolt stayed where it was
held (larger of tip and face), 0.976 if only the held midpoint counted. [measured vectors, Q computed]

## 4. What would remove each term (not implemented)

| term | what a move or estimator would have to do | where | whose |
|---|---|---|---|
| Hold catches the falling bolt | bring the bolt to rest on its seat while a pad still touches it, or make the fall a few mm instead of 23. The slow opening exists but is off (SK_RELN default 0); the depth is set by the pads holding the shank under the head with 4 mm clearance to the top face | B_data/skills.py:280-291 (`soft_release`), 409-411 (release, hold 2), 338-352 (SK_AUTODEPTH, SK_HANDCLR), 47-66 (`bolt_corner`, `bolt_tip_depth`) | expert, ours |
| Same, the pre-lower | it lowers 1.5 mm before opening, 23 mm are left | rcpolicy/c2plan.py:215-289 (`install_centre`, RCP_PRELOWER_MM at 263) | policy layer file, lead |
| (a) Seat error | remove the +0.3 mm y bias and the 0.7 mm x scatter of the believed hole: a bias term, or measure the bore mouth itself in a close look instead of deriving it from the fixture pose | rcpolicy/perception.py:1320-1340 (`refine_fixture`), 92 (`fit_fixture`); rcpolicy/twin.py:152-162 (seat from the believed fixture, RCP_SEATBIAS hook at 155, off while RCP_RETARGET=1) | policy layer, lead |
| (b) Lean in the hand | measure the held bolt's axis, not only a centroid. The expert's straighten and plumb steps read the twin's bolt, so they cannot see the real lean | rcpolicy/agent.py:356-404 (`_inhand_offset`, off, position only); B_data/skills.py:357-380 (straighten); rcpolicy/c2plan.py:233-250 (plumb) | policy layer, lead; the steps are expert code |
| (c) Systematic fall shift | already handled when the retarget is kept (5 of 8 g episodes; dropped in 2, below the 0.3 mm threshold in 1) | rcpolicy/agent.py:508-555, thresholds at 509 and 527 | policy layer, lead |

The first row is the cheapest and largest on a single-goal bolt task: +0.23 Q on these 6 seeds, no perception
needed. [inference: the size assumes the settled pose stays as measured]

## 5. Not done

- Nothing was changed or tested; the Q values under other judging moments are computed from the measured poses.
- Why the hold's first sample catches the bolt in 3 of 8 and not in the others was not traced beyond the three
  trajectories in 3.1.
- No --safety run, no other task with an M30 bolt.

## 6. Files and cost

- Tools: branch ione/washer-precision, tracks/D_eval/washer_diag/analyse_bolt.py (new), truth_tap.py and wdiag.py
  (now also record the seats).
- Data: scratchpad/wdiag_runs/m30base (per-step truth, policy records, close-look images).
- Modal, billed so far for this run: 0.21 dollars (app ap-J8vjK4, stopped). Total with the washer runs 0.52.
