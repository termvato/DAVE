# Real frames: part kind is read correctly, the real M30 nut is read as M36 half the time (Dan, Sat 28 Nov 2026)

Follows `REAL_PARTS.md`, which left "size classes are still mixed up on real frames" open. Everything is [measured]
on the organisers' real recordings (`w3joe/reality-check-dataset@v3.0`) with the policy's own first-survey perception
(sub-12 code, sub-10 weights, real wrist camera), unless marked otherwise.

## Result
123 real wrist frames where the part the arm later picks is in view and the gripper is vertical.

| | plain segmenter | colour-robust segmenter (chosen in 86 of 90 real home frames) |
|---|---|---|
| real part detected | 115 / 123 | 116 / 123 |
| kind right (bolt / nut / washer) | 107 / 115 | 110 / 116 |
| real M30 nut labelled M30 | 7 / 21 | 11 / 23 |
| real M30 nut labelled M36 | 7 / 21 | 12 / 23 |
| real M30 nut labelled M24 or a bolt | 7 / 21 | 0 / 23 |

- Kind is fine. Size is a coin flip: the nut that the demonstrators seat in the M30 pocket is called M36 in 12 of 23
  frames by the segmenter the policy uses on real frames. Taken at face value the policy would then carry it to the
  M36 pocket.
- Why: `relabel_nuts` sizes a nut by the short side of its outline on the table. Its cuts come from the simulator
  ("flat short side M30 47-51 mm"; M30 / M36 cut at 56.5 mm for this segmenter). On real frames the same nut
  measures 57 mm (53 to 64), right on the cut; long side 62 mm.
- The M33 washer (60 mm across, 5 mm thick) measures 60 to 62 mm on the same frames, so the camera scale is right.
  The extra 8 mm shows only on the tall part. [inference, not checked on images] shadow or side wall counted as part.
- Bolts: the real bolt is labelled M30x100 in 44 of 66 frames and M16x50 in 17. Its true size is known for only 3
  episodes, so this is not scored. Outline 130 to 138 mm long, 57 to 59 mm wide.

## What may already cover it [not tested on real frames]
`Perceiver` overrides a part's size from the goal picture when the goal view shows a part in a seat
(`table[n].part_id = G.SEAT_PART[s_]`). If the real-arm final supplies goal pictures as the simulator does, a nut
shown in the M30 pocket would be relabelled M30 whatever the survey said. The real dataset has no goal pictures, so
this could not be checked here.

## Options, cheapest first
1. Check that the goal-view override fires for a single nut with a wrong survey size (simulator test: force the
   survey label to M36 and see where the nut goes). If it does, nothing else is needed for one-nut tasks.
2. Real camera only (`robot.real_cam`): scale the nut cuts by the measured real/sim ratio for M30 (57 / 49 = 1.16),
   which moves the M30 / M36 cut from 56.5 to about 65 mm (above every real M30 measurement here, 53 to 64).
   Only M30 nuts appear in the real data, so the M24 and M36 cuts would be extrapolated, not measured.
3. Measure the real M24 and M36 nuts under the wrist camera before the final, if the organisers allow a look.

## How it was measured
- Frames: per episode, the wrist frame at step 0 and at 50 % and 80 % of the way to the first gripper close.
- The real part = the detection nearest the palm position at the first gripper close, within 6 cm.
- Kind truth: the dataset's own annotation. Size truth: fixture episodes only, the seat nearest the palm at release
  (fixture at its nominal pose, per the cell scan), kept when the gripper is vertical and within 3 cm of that seat
  along the row: 14 nut episodes, all at the M30 pocket (release 13 mm short to 19 mm past it; the next pocket is
  80 mm away). The public fixture task also uses the M30 nut.
- Code: `tracks/E_real_video/real_sizes.py` (`modal run ... --out DIR`, then `--score DIR`).

## Limits
- First survey only. Later steps (close-up view, identity lock, goal views) can change a label; not run here.
- Size truth assumes the demonstrator used the matching pocket and that the real fixture has the simulator's layout.
- One room, Saturday morning light, one nut size. No held-out frames.
- A first run of this check used the plain segmenter's cuts for both segmenters and reported 18 of 23; corrected
  here by setting `SEG_ACTIVE` per segmenter, as the policy does.
