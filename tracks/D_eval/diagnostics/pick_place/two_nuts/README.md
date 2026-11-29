# Two-nut camera replay

Each video plays at the simulator's 20 Hz. Frame 0 shows the reset. Frame 74 shows the observation after 74 applied actions. A policy call at frame 74 produces commands for later frames. The video overlays the last completed call's wall duration. The accompanying trace records the raw applied command, joint positions and velocities, gripper reading, tool pose, score, and decision events. The named motion phases come from the selected plan. Actual execution is visible in the command and sensor rows.

| Run | First substantial planning call | Time in that call | Steps to success | Score |
| --- | --- | ---: | ---: | ---: |
| [Both goals](both_goals/video.mp4), seed 1604906820 | Frame 74, 3.70 s sim | 9.939 s | 295 | 95.24 |
| [Only the M36 goal](one_goal/video.mp4), same seed | Frame 59, 2.95 s sim | 5.180 s | 143 | 105.69 |
| [Both goals](second_seed/video.mp4), seed 880008393 | Frame 72, 3.60 s sim | 12.122 s | 295 | 95.24 |

Both nuts are present in all three videos. The one-goal control changes the instruction and the corresponding goal images. Its opening three-camera frame matches the same seed's two-goal run pixel for pixel. All three runs completed with full precision. The matched pair gives one timing comparison under these settings.

At frame 74, the policy finished close inspection of the M30 after 0.06 s of wall time. The twin reported its two-goal plan at 1.51 s and its three robustness checks at 3.18 s. At 8.89 s the policy reported shortening the plan from 236 to 221 steps. It returned the action chunk at 9.94 s after refining the target. The simulator produced its next step after that call. The longest run of near-zero joint commands was 11 frames at the second grasp (249–259, threshold 0.00002 rad on each joint). During those frames the measured gripper opening fell from 0.567 to 0.357. After the first release the gripper travelled to the upright M30, tipped it onto its side, and picked it up. The wrist images show that sequence between the first release and the second grasp.

## Retiming comparison

On the first two-goal seed, setting `RCP_RETIME=0` shortened the frame 74 call from 9.939 to 6.552 wall seconds and total policy-request time from 11.191 to 7.807 seconds. It took 310 control steps instead of 295, adding 0.75 s of simulated motion. The score fell from 95.2425 to 94.5269 and both runs retained full precision. This single-seed comparison used separate A10G instances. The trace confirms the override on every scored call. [Decision logs and paired scores](retime_comparison.json)

## Reproduction

The experiment uses public sub-29, the team's practice pack `hd_two_nuts`, its hard-set wire ID `2`, and an A10G instance. The published weights revision was `d4930d3ae0ba8c452779846079ec851642443f2b`. The capture verifies SHA-256 of each of the three weight files on the team's existing `rc-track-d` volume. Each run's metadata records the revisions and the engine score. Wall timings depend on load, hardware, and diagnostic overhead.

From the DAVE repository with the release and kit commits available, use a fresh directory for the inputs and output.

```sh
export DAVE_CAPTURE_WORK="$(mktemp -d)"
mkdir -p "$DAVE_CAPTURE_WORK/policy" "$DAVE_CAPTURE_WORK/kit"
git archive b029e8700837d2ba0c1515e8c855fafaf4749e9c | tar -x -C "$DAVE_CAPTURE_WORK/policy"
git archive 388469b0c5a4af1a3a5caa9e201ac03e5b634feb \
    reality-check-contestant-pack/reality-check-practice/engine \
    reality-check-contestant-pack/reality-check-practice/runner \
    reality-check-contestant-pack/reality-check-practice/checks \
    tracks/D_eval/packs_hard/packs/hd_two_nuts.json | tar -x -C "$DAVE_CAPTURE_WORK/kit"
cd tracks/D_eval/diagnostics/pick_place/two_nuts
modal run record.py --seed 1604906820 --output "$DAVE_CAPTURE_WORK/raw"
python annotate.py "$DAVE_CAPTURE_WORK/raw" "$DAVE_CAPTURE_WORK/annotated"
```

Add `--single-goal` to the recorder for the one-goal control, or `--no-retime` for the retiming comparison. The rendering step uses OpenCV, NumPy and FFmpeg with libx264. The raw JSON clock on frame 0 is timestamped when its stored camera images are written alongside frame 1. Subsequent frame timestamps are taken on receipt of the engine step. Use `decision_events[].seconds_from_call_start` for the computation timeline.
