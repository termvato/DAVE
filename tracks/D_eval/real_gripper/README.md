# Real gripper: port checks and timing (ione)

- `pub_runs.py LABEL=GLOB ...`: table of `dave_eval` runs on the two public tasks with what the policy logged
  (real-arm switch list, grasp-check lines of the gripper patch, divergences, error lines).
- `real_grip_steps.py DIR`, `real_grip_timing.py DIR`: the real gripper's step responses in the organisers' public
  recordings (`hf download w3joe/reality-check-dataset --repo-type dataset --revision v3.0 --local-dir DIR --include
  "meta/**" "data/**"`; run with `uv run --no-project --with pandas --with pyarrow --with numpy python -I ...`).

## What the recordings say [measured, 29 Nov 05:09, 90 episodes, 20 Hz]
| | closing steps (9) | opening steps (10) |
|---|---|---|
| fastest change of the reading per frame | median 0.0396, max 0.0485 | median 0.0396, max 0.0438 |
| frames before the reading first moves, from standstill | 2 to 3 (episode 52: 0.28, 0.28, 0.28, 0.30, 0.33, 0.37) | 2 to 3 |

So the real fingers cover the full range in about 25 frames (1.25 s) and start 2 to 3 frames late. The simulator's
fingers cross the pre-open margin in about 2 frames.

## What follows for a grasp [read, published sub-26 tree]
The plan closes for `close_steps = 7` frames and then lifts; the grasp check is 8 frames after the close command, after
one lift step (12.5 mm for bolts at `v_near`; about 26 mm for nuts and washers, which lift at `v_free` and are
limited by the 0.52 m/s flange cap). The pre-open is
the part width + 20 to 25 mm in the simulator's gap table, which is 37 to 42 mm on the real gripper (gap = 149.4 mm x
reading), so the real fingers arrive 8.6 to 10.1 frames after the command. For a lying bolt the pad's lower edge is
planned 4 mm above the table (`bolt_grasp_pose`), so one lift step puts it above the widest point of the shank.
Switches `RCP_REALCLOSE` / `RCP_REALOPEN` (candidate c29, real-arm list only) make the close and open holds at least
12 and 8 frames, which puts the grasp check inside the hold.
