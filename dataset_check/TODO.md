# Real-arm readiness: open items (Dan's real-video session; updated Sat 28 Nov 21:45 UK)

Everything here concerns the real-arm final (top 3 run their submission unchanged) or the real recordings. Items are
marked with who can act. "Measured" numbers are on the organisers' 270 real wrist frames unless said otherwise.

## Waiting on the lead / Vato
| # | item | state |
|---|---|---|
| 1 | `origin/submit` = 234b8f2 = sub-14 + PR #4 (real-arm blob filter), PR #5 (rule parser), PR #11 (real wrist camera v2), merged by hand. Pull in the packaging worktree (fast-forward from sub-14), carry `normalise.py`, `perception.py`, `robot.py` into Track C's tree, gate, then tag | not tagged, not gated. Self-test ALL PASS on CPU. Only PR #5 changes simulator behaviour |
| 2 | Reset the Discord bot token after the event (it was posted in `#general` and seen in agent contexts) | open |

## Could be built (real arm only, simulator path unchanged)
| # | item | why | size |
|---|---|---|---|
| 3 | Always use the colour-robust segmenter on the real arm (`seg.active = "robust"` when `robot.real_cam`) | the colour gate falls to the plain net in 4 of 90 real home frames; there `plausible.py` loses 22 of 140 real parts against 4 of 141 on the robust net (issue #6) | a few lines |
| 4 | Widen the brightness band of `real_arm_keep` (115 to 220) or re-tune it on Sunday light | set on Saturday morning recordings; the final is Sunday afternoon in the same room | one constant, needs new real frames to check |

## Not understood
| # | item | what is known |
|---|---|---|
| 5 | The fixture's silhouette fit reads about 20 mm near on real frames with the correct camera | release points put the fixture at nominal (4 to 6 mm); PR #11 sidesteps it by using the nominal pose on the real arm. Possible cause, not checked: the fixture's reflection on the varnished table joins its cyan mask |
| 6 | Parts seen vs where the arm picked them: bias is gone (under 2 mm) but the median distance is still 14 mm and the 90th percentile 40 mm | part of it is the reference (a grasp is not at the blob's centre); the rest is detections that are not the picked part |

## With another session
| # | item | who |
|---|---|---|
| 7 | Size classes on real frames (the real M30 nut is read as M36 in about half the frames) | session dave-55, PR #8, `dataset_check/REAL_SIZES.md` |

## Done, for reference
- Real wrist camera: `dataset_check/WRIST_CAMERA.md` (v1 in sub-08..14 read parts 16 mm off; v2 = PR #11).
- False parts on the real table: `dataset_check/REAL_PARTS.md` (PR #4 on top of Track C's `plausible.py`).
- Issue #6 (plausible.py losing real parts): answered, no rule is too strict; `real_parts/issue6_reasons.py`.
- Cleaned real datasets: 5 private repos in the Hugging Face org `DAVE-realityhack`, `dataset_check/PLAN_real_video.md`.
- Not built and not planned: background swaps for the real video, filling in the gripper hidden under hands.

## Tools
- `modal run tracks/E_real_video/modal_real.py::v2` (any policy checkout via `RC_POLICY_CHECKOUT`, its own real camera,
  both segmenters, records `plausible` / `plaus_why` / `keep` per detection); `::cameras` (three camera models);
  `::runselftest` (the policy repo's self-test on CPU, checkout via `RC_SELFTEST_CHECKOUT`). CPU only, about 10 min.
