# Pick-and-place video review

We recorded the public sub-29 camera policy at `b029e870` with its published weights at `d4930d3a`. These are simulator reproductions on an A10G. Vato’s original clip, build and seed were unavailable when we recorded them.

## The gripper returns to a seated bolt

On the public fixture task, seed 0, the M16 bolt met the placement conditions at frame 236. After the fingers opened, the gripper closed empty, moved back over the bolt and pressed it at frames 310–312. All 64 commands in the press phase (253–316, 3.20 simulator seconds) belonged to the existing plan. The next phase approached the nut. [Press excerpt](end_motion/bolt_and_nut_to_fixture-seed0-A10G/bolt-press.mp4) · [Contact sheet](end_motion/bolt_and_nut_to_fixture-seed0-A10G/press-sequence.jpg) · [Full video](end_motion/bolt_and_nut_to_fixture-seed0-A10G/episode.mp4)

Replaying the applied commands reproduced the recorded joints. Bolt precision was 0.531 immediately before the fingertips touched, reached 1.000 on frame 311, and stayed at 1.000 from frame 313 through completion. Disabling the press on this seed saved 50 steps (401 to 351) but reduced the score from 90.81 to 83.02. Both runs finished. Timing changes also affected the approach, so the direct contact measurement is the best evidence for what the press itself did. [Commands and observations](end_motion/bolt_and_nut_to_fixture-seed0-A10G/actions.jsonl) · [Press disabled](end_motion/bolt_and_nut_to_fixture-seed0-A10G-press-off/episode.mp4)

Fresh camera-policy runs on public sub-31 (`bdd24eb`) tested shortening the horizontal approach above the bolt. Raising its linear and angular speed settings by one third produced identical steps, precision and scores on three starts in normal and enforced modes. Widening the spacing between planned points by one third gained 0.07 points on seed 0, lost 0.57 on seed `1403236111` (bolt position) and lost 3.25 on seed `1190623003` (nut position). All finished. Each pair ran on the same NVIDIA A10. These results favor keeping the stock approach. [Paired scores](press_travel_pairs.csv)

On seed 0 the wider spacing shortened level travel from 41 to 31 frames, but the whole episode finished only two frames earlier. The speed trace records the engine’s applied tool-speed command after clamping and the measured velocity of the gripper frame sampled at each physics substep. The frame ranges identify the horizontal portion from the commanded tool trajectory and exclude mixed lift or descent frames on seed 0. All 12 traced runs had zero tool-speed, elbow-speed and joint clamps. Five traced pairs reproduced the first scores exactly. The enforced rerun of seed `1190623003` used an A10G and lost 3.81 points. [Frame ranges, speeds and clamp counts](press_travel_speed.csv)

The public tray task, also seed 0, showed a different ending. The robot opened the gripper, commanded a retreat, and sent zero joint increments on frames 111–114 while the tool settled. The bolt stayed in the tray through the six-step scoring hold. [Tray replay](end_motion/bolt_to_tray-seed0-A10G/episode.mp4) · [Frames 99–114](end_motion/bolt_to_tray-seed0-A10G/release-frames.jpg)

## The pause before the first nut

On the team’s two-nut practice scene (hard-pack ID 2), the longest policy call began at frame 74, 3.70 s into the primary episode. It took 9.94 s of wall time to check the parts, simulate both placements, test robustness, shorten the plan, refine the targets and return the next action. The simulator waited on that frame throughout the call. The excerpt holds the captured frame for the measured duration and displays the policy logs as they arrived. The full replay advances at 20 control steps per second. [Decision-time excerpt](two_nuts/decision-at-frame-74.mp4) · [Full two-nut replay](two_nuts/both_goals/video.mp4) · [Frame-indexed trace](two_nuts/both_goals/trace.jsonl)

A second seed spent 12.12 s on its long call. When both nuts were visible on the original seed and only the M36 needed placing, the longest call took 5.18 s. Both full two-goal runs finished at full precision. The longest nearly stationary command sequence on the primary run lasted 0.55 s while the fingers closed on the M30. [Second seed](two_nuts/second_seed/video.mp4) · [One-goal control](two_nuts/one_goal/video.mp4) · [Timings and reproduction](two_nuts/README.md)

On the original two-goal seed, disabling trajectory retiming reduced the frame-74 call from 9.94 to 6.55 s. It added 15 motion steps and reduced the score from 95.24 to 94.53 at the same full precision. I would keep retiming for this build and profile the individual simulation checks if live response time matters. [Retiming comparison](two_nuts/retime_comparison.json)

The referee requires six consecutive qualifying frames to finish. The final holds were frames 109–114 on the tray, 396–401 on the bolt-and-nut fixture, and 290–295 on the two-nut scene. The videos end on the terminal frame.

## Recording another run

In the run viewer, select the build, task and seed, enable **record decisions and actions**, and run the episode. Pause and use **−1 frame** or **+1 frame** to inspect it. **Download trace** exports JSONL after the run. Frame 0 is the reset. Frame N shows the result of the command at step N−1. A decision using frame N can supply up to 16 subsequent actions. Each decision records the policy log and wall time. Each control frame records the command sent to the engine, resulting joint and gripper targets, measured joints and tool pose. [Run viewer](../../../../tools/run_viewer.py) · [Trace recorder](../../../../tools/trace_practice.py)
