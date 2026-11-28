# False parts on the real table: benchmark and a real-arm-only filter (Dan, Sat 28 Nov 2026)

PLAN_EXEC item 8, second half ("real-frame test: 1-3 parts per frame"). Everything here is [measured] on the
organisers' real recordings with the policy's own perception code (`submit` at sub-10, weights `sub-10`) and the real
wrist camera (`dataset_check/WRIST_CAMERA.md`), unless marked otherwise.

## Result (corrected 19:20 UK: compared against the filter Track C already ships)
Track C's own real-frame blob filter (`rcpolicy/plausible.py`, geometry only) has been in the build since sub-11.
My first version of this page compared against a pipeline without it. Measured again on the sub-12 code:

Colour-robust segmenter (the colour gate picks it in 86 of 90 real home frames):
| | false detections per frame | real part found (within 6 cm) | frames with 1 to 3 detections |
|---|---|---|---|
| no filter | 6.9 | 116 / 123 | 25 / 270 |
| `plausible.py` (sub-12 as is) | 0.9 | 110 / 123 | 236 / 270 |
| `plausible.py` + `real_arm_keep` (PR #4) | 0.3 | 109 / 123 | 229 / 270 |

Plain segmenter:
| | false detections per frame | real part found | frames with 1 to 3 detections |
|---|---|---|---|
| no filter | 17.3 | 115 / 123 | 2 / 270 |
| `plausible.py` (sub-12 as is) | 3.1 | 100 / 123 | 142 / 270 |
| `plausible.py` + `real_arm_keep` (PR #4) | 1.3 | 99 / 123 | 226 / 270 |

- The shipped filter already does most of the work. PR #4 removes about two thirds of what is left, for one lost
  real detection in 123. A modest gain.
- Separate observation: on the plain segmenter `plausible.py` drops 15 real parts the segmenter had found
  (115 -> 100 of 123); on the robust segmenter 6.
- Fixture at home with the real camera, full pipeline: within 10 mm in 78-79 of 90 frames.

PR #4 (`dan/real-part-filter`, based on `submit` at sub-12): one function, `real_arm_keep`, called in both survey
loops only when `robot.real_cam` is set. The simulator path is unchanged. Not merged.

## How it was measured
- Frames: for each of the 90 real episodes, the wrist frame at step 0 (home) and at 50 % and 80 % of the way to the
  first gripper close: 270 frames.
- Ground truth: where the real part is = the palm position when the gripper first closes, from the recorded joints.
  Used only where the gripper is within about 14 degrees of vertical and the point is in view: 123 frames.
- Pipeline: segmenter -> `part_instances` -> `relabel_bolts` / `relabel_nuts` -> `estimate_part` -> the reachable
  area check, as in `Perceiver.initial`.
- Code: `tracks/E_real_video/modal_real.py::realparts` (Modal), scores with `real_parts/score_vs_plausible.py`
  (and `real_parts/score.py` for the first version).

## What the false detections are (from the overlays)
Hazard tape on the table, glare from the ceiling lights on the varnished wood, the gripper's own fingers at the
bottom of the image, a tripod handle, and edges of the fixture.

![episode 30, on the way to the pick: green = segmenter "part" pixels, white circle = kept, red = dropped, yellow cross = where the arm later picked](real_parts/overlay_ep030_mid.jpg)

## The filter
A detection is kept on the real arm only if all of these hold:
| check | value | removes |
|---|---|---|
| mean saturation | below 70 | tape, wood |
| mean brightness | between 115 and 220 | dark tape and shadows, glare |
| area on the table | at least 3.5 cm2 (smallest target part is about 10 cm2) | specks |
| image position | not centred below row 240 outside the gap between the fingers, not touching the bottom edge | the gripper |

## Limits
- Thresholds were set on these recordings (one room, Saturday morning light) and scored on the same frames: the
  numbers are not held out. The final is in the same room on Sunday afternoon; the brightness band is the most
  likely to need widening.
- 4 percentage points of real parts are lost. Most losses are parts seen small or dim from high up.
- The real parts here are grey PLA. A tinted part on the real arm would be dropped by the saturation check; the
  rules say the real parts are grey prints.
- Size classes are still mixed up on real frames (an M30 bolt is often labelled M16): not addressed.
- Not tested: a full simulator run of the patched build, and the real arm.

## Update 18:10 UK: Track C already has a filter; what this one adds on top [measured, sub-12 code, sub-10 weights]
Track C's planning agent added its own geometric blob filter (`rcpolicy/plausible.py`, in sub-11 and sub-12; it
also runs in the simulator). Same 270 real frames, same ground truth (`real_parts/score_vs_track_c.py`):
| colour-robust segmenter (used in 86 of 90 real frames) | false per frame | real part found | frames with 1-3 |
|---|---|---|---|
| no filter | 6.9 | 116 / 123 (94 %) | 25 / 270 |
| Track C's filter | 0.9 | 110 / 123 (89 %) | 236 / 270 |
| this filter alone | 0.3 | 111 / 123 (90 %) | 238 / 270 |
| both (what the branch gives on sub-12) | 0.3 | 109 / 123 (89 %) | 229 / 270 |

| plain segmenter | false per frame | real part found | frames with 1-3 |
|---|---|---|---|
| no filter | 17.3 | 115 / 123 (93 %) | 2 / 270 |
| Track C's filter | 3.1 | 100 / 123 (81 %) | 142 / 270 |
| this filter alone | 2.0 | 111 / 123 (90 %) | 166 / 270 |
| both | 1.3 | 99 / 123 (80 %) | 226 / 270 |

Reading: on the path the real arm will most likely take (robust segmenter), Track C's filter already does most of
the work; adding this one cuts the remaining false detections from 0.9 to 0.3 per frame and loses one more real
part in 123. With the plain segmenter Track C's filter drops 15 real parts in 123 (81 % found); worth a look by
Track C if the colour gate can pick the plain net on the real arm (it did in 4 of 90 real home frames).
The branch `dan/real-part-filter` is rebased on sub-12 and keeps Track C's filter; this one runs after it, on the
real arm only.
