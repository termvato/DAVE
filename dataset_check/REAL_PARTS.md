# False parts on the real table: benchmark and a real-arm-only filter (Dan, Sat 28 Nov 2026)

PLAN_EXEC item 8, second half ("real-frame test: 1-3 parts per frame"). Everything here is [measured] on the
organisers' real recordings with the policy's own perception code (`submit` at sub-10, weights `sub-10`) and the real
wrist camera (`dataset_check/WRIST_CAMERA.md`), unless marked otherwise.

## Result
| on real frames, colour-robust segmenter (the one the colour gate picks in 86 of 90 real home frames) | as built | with the filter |
|---|---|---|
| detections per frame (median) | 7 | 1 |
| false detections per frame | 6.8 | 0.3 |
| frames with 1 to 3 detections | 25 / 270 | 238 / 270 |
| the real part is found (within 6 cm) | 116 / 123 (94 %) | 111 / 123 (90 %) |

Plain segmenter: false per frame 17.3 -> 2.0, frames with 1 to 3 detections 2 -> 166 of 270, real part found
115 -> 111 of 123. Fixture at home with the real camera, full pipeline: within 10 mm in 78-79 of 90 frames.

The filter is on branch `dan/real-part-filter` (based on `submit` at sub-10): one function, `real_arm_keep`, called
in both survey loops only when `robot.real_cam` is set. The simulator path is unchanged. Not merged.

## How it was measured
- Frames: for each of the 90 real episodes, the wrist frame at step 0 (home) and at 50 % and 80 % of the way to the
  first gripper close: 270 frames.
- Ground truth: where the real part is = the palm position when the gripper first closes, from the recorded joints.
  Used only where the gripper is within about 14 degrees of vertical and the point is in view: 123 frames.
- Pipeline: segmenter -> `part_instances` -> `relabel_bolts` / `relabel_nuts` -> `estimate_part` -> the reachable
  area check, as in `Perceiver.initial`.
- Code: `tracks/E_real_video/modal_real.py::realparts` (Modal), scores with `real_parts/score.py`.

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
