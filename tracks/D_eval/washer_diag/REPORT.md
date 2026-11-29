# Washer onto a standing bolt: why the camera policy scores Q 0.6

Investigator for ione, 29 Nov 00:50 London. Diagnosis only. Fix work was stopped on ione's instruction; one trial
of a fix had already run before the stop and is reported in section 6 as evidence for the cause, not as a proposal.
Nothing was landed, posted or pushed to main or submit.

Tags: [measured] = from the truth tap or the saved close looks (scenes and seeds given), [read] = file:line,
[inference] = not checked directly.

## 1. The cause

The washer ends 1.35 mm off the bolt axis on average (pass tolerance 2.5 mm, full marks only up to 0.625 mm).
1.27 mm of that is the policy's belief of where the bolt axis is. Everything else is small: washer offset in the
hand 0.25 mm, shift at release 0.15 mm, the twin's own placement residual 0.13 mm, arm tracking 0.00 mm. The bolt
does not move. [measured: plain sub-22, 16 episodes = g_w33_on_b30 and hd_w33_on_b30, 6 public + 2 eval seeds
each, judged pipeline on Modal, GPU "NVIDIA A10G", 16 of 16 finish]

The belief is wrong for three reasons that add up in the same direction:

1. Half a pixel. `mask_points` uses the pixel index as the pixel's coordinate; the renderer's pixel centre is
   index + 0.5 (r2c.render already uses that). From 0.36 m this is 0.49 mm at the bolt's half-height plane.
   [read: perception.py:209] [measured: recomputing the 32 bolt looks with + 0.5 cuts the mean error from 1.08 to
   0.55 mm; the washer's heuristic estimate shows the same bias, +0.66 / +0.59 mm, harmless there because the
   washer goes through render-and-compare]
2. Perspective. The close look is taken the moment the arm arrives, with no settle, so the camera is 5 to 27 mm
   off the bolt axis. The 119 mm tall bolt's outline is then lopsided, and its centroid on the half-height plane
   is pulled toward the point under the camera: 0.11 to 1.70 mm, mean 0.95 mm, positive in 32 of 32 looks.
   [read: perception.py:1388-1389, 301-306] [measured: 32 looks]
3. The second look does not correct it. It is taken one control step after the first (16 of 16 episodes), with
   the camera still 7 to 17 mm off axis: error 1.27 mm at the second look against 0.89 mm at the first.
   [measured]

Render-and-compare, which reads the washer to 0.17 mm, is skipped for this bolt because its pose is forced.
[read: perception.py:1491-1494]

## 2. How it was measured

The evaluator's own pipeline (judged image, organisers' engine and runner with --judged, policy served by
rc_runtime, weights from build exp-ione22a) with two read-only taps: the engine writes the true pose of every part
at every control step; the policy writes its estimates, its close-look images and the twin's own trajectory. Truth
is therefore read in the engine process of the real episode, not in a re-simulation.

| run | build | episodes | GPU reported | finishes |
|---|---|---|---|---|
| base | plain sub-22 | 16 (2 tasks x (6 public + 2 eval)) | NVIDIA A10G | 16 of 16 |
| fit1 | trial fix on (section 6) | same 16 | NVIDIA A10 | 15 of 16 |

Check against the baseline file exp-ione22a_dev_r8_pinA: the 8 g_w33_on_b30 episodes have the same step counts;
Q agrees within 0.001 on 7 of 8 (seed 1154908543: 0.816 "position" here, 0.783 "height" there). The baseline file
ran on "NVIDIA A10", this run on "NVIDIA A10G", both requested as A10G. [measured]

Limit: Modal gave two different GPU models for the same A10G request (my function asks 8 CPU / 32 GB, the
evaluator's batch function 24 CPU / 98 GB), so base and fit1 are not identical episode by episode outside the
change. The effect in section 6 is far larger than the GPU difference seen here (Q 0.001 to 0.03).

## 3. Numbers

Vectors are world xy in mm. offset = washer centre minus the bolt's bearing-face centre, which is what the engine's
"washer position" measures. At the release step: offset = twin's offset + bolt error + in-hand error + tracking
error, then the release shift is added.

### 3.1 g_w33_on_b30, the 6 public seeds, plain sub-22 [measured]

| seed | steps | Q | final offset | bolt axis error (believed - true) | in-hand error | tracking | release shift | twin's own final |
|---|---|---|---|---|---|---|---|---|
| 514118374 | 211 | 0.564 | 1.44 | 1.25 (0.62, 1.08) | 0.24 | 0.00 | 0.07 | 0.13 |
| 1101479248 | 211 | 0.327 | 1.88 | 1.72 (1.14, 1.29) | 0.25 | 0.01 | 0.15 | 0.11 |
| 2090651941 | 248 | 0.672 | 1.23 | 1.19 (0.56, 1.05) | 0.11 | 0.00 | 0.08 | 0.12 |
| 1154908543 | 220 | 0.816 | 0.93 | 0.90 (0.62, 0.65) | 0.13 | 0.00 | 0.16 | 0.11 |
| 632640046 | 222 | 0.619 | 1.34 | 1.44 (0.91, 1.12) | 0.06 | 0.00 | 0.11 | 0.12 |
| 1175140501 | 193 | 0.374 | 1.79 | 1.71 (1.02, 1.37) | 0.40 | 0.00 | 0.12 | 0.14 |
| mean | 217.5 | 0.562 | 1.43 | 1.37 | 0.20 | 0.00 | 0.12 | 0.12 |

### 3.2 All 16 episodes, plain sub-22 [measured]

| | mean | max |
|---|---|---|
| final offset | 1.35 | 1.88 |
| bolt axis error at release | 1.27 | 1.72 |
| in-hand error | 0.25 | 0.46 |
| arm tracking (real tool - twin tool) | 0.00 | 0.01 |
| release shift | 0.15 | 0.23 |
| twin's own final offset | 0.13 | 0.15 |
| Q | 0.609 | |
| steps | 234.8 | |

### 3.3 Item 1a: believed bolt axis against the true axis [measured, 32 looks]

| | first look | second look | all |
|---|---|---|---|
| error, mean | 0.89 | 1.27 | 1.08 |
| camera off the bolt axis | 5 to 27 mm | 7 to 17 mm | |
| component toward the point under the camera, mean | | | +0.95 (0.11 to 1.70) |
| mean error vector | (+0.68, +0.41) | (+0.70, +1.04) | (+0.69, +0.72) |

The error points along the viewing direction, as a perspective bias would. The camera is always on the washer's
side of the bolt (+x, +y) because the arm comes from the washer's close look and has not arrived.

For comparison the washer's own estimate: 0.17 mm mean, 0.31 max [measured, 16 looks].

### 3.4 Item 1b: washer offset in the hand against the twin [measured, at the release step, 16 episodes]

- Along the pads (tool x): -0.38 to +0.42 mm. This is the washer's position error (0.17 mm mean) plus up to 0.2 mm
  from the grasp.
- Along the closing direction (tool y): 0.00 to 0.04 mm. The gripper centres it.
- Along the tool axis: the real washer sits 0.0, about 1.6 or about 2.8 mm lower in the pads than the twin's
  (three clusters). With the tool tilted about 3.6 degrees at release this adds up to 0.24 mm in world y.
  [inference: the twin's washer has yaw 0 and the collider is a 16-sided ring, so the pads meet it differently]
- Total: 0.25 mm mean, 0.46 max. Not the cause.

### 3.5 Items 1c and 1d: before and after release, and the bolt [measured, 16 episodes]

- Bolt moved from episode start to release: at most 0.03 mm. From release to the end: at most 0.03 mm. Final tilt
  0.00 degrees. ON_BASE_DRIFT plays no part.
- The washer touched the shank before release in 6 of 16 episodes (first contact 8 to 9 steps before the release)
  without moving the bolt.
- Release shift 0.15 mm mean; the twin predicts most of it (x -0.07 to -0.18 in both; y differs by up to 0.2).
- Real washer height above the bearing face at release: 3.4 to 6.9 mm (twin 6.4 to 6.7).
- 1d: the bolt axis estimate explains the eccentricity. Example, seed 1101479248: bolt error (1.14, 1.29) +
  in-hand (-0.15, 0.20) + release (-0.08, 0.13) + twin (0.11, -0.03) = (1.02, 1.59); measured final (1.01, 1.58).

## 4. What a better axis estimate looks like [measured offline on the 32 saved looks, no simulator]

| estimator | mean error | max | mean vector |
|---|---|---|---|
| as shipped (mask centroid on the half-height plane) | 1.08 | 1.72 | (+0.69, +0.72) |
| same, pixel centres at index + 0.5 | 0.55 | 1.07 | (+0.20, +0.23) |
| existing render-and-compare, "standing" mode, raw mask | 0.48 | 1.21 | (-0.44, +0.01) |
| the same after dropping mask pixels darker than half the blob's median | 0.24 | 0.53 | (+0.01, +0.04) |
| the same, mean of the two looks | 0.16 | 0.29 | (+0.01, +0.04) |

Why the raw silhouette fit is biased: the segmenter labels up to 50 pixels of the bolt's shadow as bolt (of about
1,650), always on the shadow side. Those pixels are mostly shadowed table, brightness 35 to 70 (median 46 to 64); true bolt pixels
are above 84 at the 1st percentile. [measured]

## 5. Ceiling: Q if the bolt axis were exact

- Computed: final offset minus the bolt error leaves 0.28 mm mean, 0.47 mm max, so Q 1.00 in 16 of 16; for the 6
  public g seeds the residuals are 0.27, 0.32, 0.04, 0.12, 0.11, 0.43 mm. [inference from measured vectors; assumes
  the release behaves the same]
- Observed in the trial (bolt error 0.17 mm instead of 1.27): section 6. At 220 steps Q 1.0 is 99.5 points
  against 86.8.

## 6. Trial that had already run before the stop (not landed, not A/B'd on the full sets)

Change, behind RCP_STANDFIT, default off: the standing bolt's outline is fitted in both close looks (existing
r2c "standing" mode on the shadow-cleaned mask) and the two fits are averaged. No extra steps. Files touched:
rcpolicy/perception.py (one new function, two lines in `_refine`) and rcpolicy/agent.py (the "on" branch of
twin_script). Both are policy layer, the lead's. Diff: reports/washer_precision.diff. It is there for WASH if
useful.

Same 16 episodes, flag on [measured]:

| | plain sub-22 | trial |
|---|---|---|
| finishes | 16 of 16 | 15 of 16 |
| Q, finished episodes | 0.609 | 0.985 |
| final offset, mean / max | 1.35 / 1.88 | 0.32 / 0.66 |
| bolt axis error at release, mean / max | 1.27 / 1.72 | 0.17 / 0.38 |
| steps | 234.8 (16 episodes) | 231.9 (15 finished; per episode the same as plain, one +1) |
| peak TCP force, finished episodes | 0.8 to 1.5 N | 0.8 to 1.5 N |
| g_w33_on_b30, 6 public seeds: Q | 0.562 | 0.971 (1.000 x5, 0.829) |
| g_w33_on_b30, 6 public seeds: points | 86.6 | 98.8 |

Of the 15 finished: Q 1.000 in 12; 0.978 (position 0.66 mm); 0.961 and 0.829 limited by "height", the washer
still settling inside the 6-step hold.

The lost episode (hd_w33_on_b30, seed 1046562780, 1,200 steps, peak 62.9 N) is not a precision failure. It is the
hazard in section 7, and it means a bolt-axis fix alone is not safe to ship.

## 7. Second finding: the plan can knock the bolt over when it leaves the bolt's look pose

This may be the lost repetition on hidden task 3. [inference]

- At the bolt's close look the open fingertips hang at about the height of the bolt's top, a few cm to its side
  (tool at 0.256 m above the table, tilted 22.5 degrees). [measured, seed 1046562780; geometry partly inference]
- The plan starts there and goes straight to the washer, closing the gripper from 1.00 to 0.65 on the way. In
  seed 1046562780 the gripper touched the bolt at episode steps 103 to 108 (plan steps 6 to 11). The twin showed
  the same touch: its bolt tipped to 25 degrees and rocked back, so the twin said success (force 11 N). The real
  bolt went past 29 degrees and fell. [measured]
- `approach_from_above` passes the new gripper opening to `ctl.goto`, whose collision check uses the gripper
  joints as they are at planning time (open, tips about 15 mm higher). [read: B_data/experts.py:122-136,
  expert_lib.py:136, 185, 375] [inference: that mismatch is why the check passed]
- Plain sub-22 meets the same situation often and survives it by luck of the twin: in 7 of 16 episodes the direct
  twin plan fails (97 to 112 N in 5, a protective stop on the right safety plane in 2) and the policy falls back
  to "plan from HOME". That costs 41 steps each time (176 against 135). [measured; that those 7 are the same bolt
  hit is inference, only seed 1046562780 was traced]
- In the trial the believed bolt moved 1 mm, the twin's hit became survivable, the direct plan was accepted, and
  the real bolt fell. So the hazard is in the plan, and any change of the bolt estimate can flip it either way.

Both places are expert code (bexpert, our side): do not close the gripper during the collision-checked move, and
fail the plan when the robot touches the base bolt in the twin. Not implemented.

## 8. Step cost of the two bolt looks [measured, plain sub-22, 16 episodes]

- Washer look at step 51 to 77. First bolt look 13 to 28 steps later (mean 20.9). Second bolt look 1 step later.
  The plan starts at step 70 to 102.
- The plan then travels back to the washer: "approach washer" is 24 to 26 steps from the bolt's look pose (14 in
  one episode).
- With the shipped estimator the second look is worse than the first (section 3.3). With a silhouette fit one look
  gives 0.21 to 0.27 mm and both averaged 0.16 mm; the second look costs 1 step. [measured offline]
- Dropping both looks was not tested: no survey images were saved.
- Looking at the bolt first and the washer last would start the plan above the washer: it removes the trip back
  and the sweep over the bolt in section 7. [inference, not tested; policy layer]

## 9. Code path [read]

Commented source, commit 505a37c: tracks/C_code_policy/rcpolicy and tracks/B_data.

- agent.py:1153-1165: an "on" goal refines the base bolt twice with force="standing" and keeps the second result.
- perception.py:301-306: forced standing = mask points back-projected to z = table + half the bolt's height, mean.
- perception.py:204-210: `mask_points`, pixel index used as coordinate.
- perception.py:1388-1389: the look is taken right after the joint move, no settle.
- perception.py:1491-1494: in R2C "refine" mode a forced pose keeps the heuristic estimate.
- twin.py:116-124, 172-176: the twin's bolt and washer are placed at the believed poses.
- B_data/experts.py:1010-1016: washer centre aimed 6 mm above the believed bearing face, `place_washer` with
  guide_top. skills.py:598-644: `place_washer` reads the in-hand pose twice (experts.py:177-182, true pose in the
  twin), then a guarded line down at 0.08 m/s, settle, release, retreat.
- agent.py:1229-1263: the plan is replayed open loop. The in-hand check exists but is off (twin.py:217,
  RCP_INHAND default 0). `_retarget` skips goals without a fixture seat (agent.py:466), so "on" goals get no
  correction.
- Engine: tabletop.py:1515-1531, tolerance = 0.5 x (34 - 30) + 0.5 = 2.5 mm; score.py:45, 68, full marks up to
  25 % of it, linear to 0. tabletop.py:113, the episode ends 6 steps after the goal first holds, so nothing after
  the release can correct the washer.

Why the true-state expert gets Q 1.00: it has the true axis and the true in-hand pose. In the twin the same expert
is exact for the believed scene, and the bolt belief error goes one to one into the real washer.

## 10. Not done

- No fix landed, no dev or hard set run, no --safety run. The trial is one run of 16 episodes.
- Base and trial ran on different GPU models (section 2).
- The step-cost options in section 8 and the hazard fixes in section 7 are untested.
- Hidden task names and contents were not looked at. No rival code was read.

## 11. Files and cost

- Tools, branch ione/washer-precision: tracks/D_eval/washer_diag/ (truth_tap.py, wdiag.py, policy_wd.py,
  diag_modal.py, analyse.py, offline_fit.py).
- Data: scratchpad/wdiag_runs/base and fit1 (per-step truth, policy records, 48 + 66 close-look images).
- Trial code: scratchpad/builds/sub22_washer; diff in scratchpad/reports/washer_precision.diff.
- Modal, billed so far: 0.32 dollars (apps ap-INcN5T 0.007, ap-BUwPlO 0.133, ap-Y5waer 0.176). All three stopped.
