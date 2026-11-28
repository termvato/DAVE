# Real dataset: checks and clean-up (Dan)

| file | what |
|---|---|
| this page | real recordings vs simulator: sanity check, Sat 28 Nov 2026 (done) |
| `PLAN_real_video.md` | plan for cleaning the real recordings, removing people and making variations (draft) |
| `check_*.py` | the scripts behind the numbers on this page |

## Real dataset vs simulator: sanity check

Question: are there simple mistakes (units, extents, joint order, arm positions) between the organisers' real-arm
dataset and the MuJoCo simulator in the contestant pack?

Checked: `w3joe/reality-check-dataset@v3.0`, LeRobot part (90 episodes, 22,410 frames; tabular data only, videos not
opened) against the engine code and robot model in `reality-check-contestant-pack/reality-check-practice/engine`.
Positions come from running the simulator's own arm model (palm site `gripperframe`, robot base frame) over every
real frame. Everything below was computed by the scripts in this folder.

## Short answer
No unit or frame mistakes. Four real differences matter for training; the biggest is where the parts sit.

## What matches
| check | result |
|---|---|
| Joint units | radians in both (largest real value 3.2, so not degrees) |
| Joint order | same six names, same order (pan, lift, elbow, wrist 1-3), then gripper |
| Joint limits | every real state and action is inside the sim limits (+-2 pi, elbow +-160 deg) |
| Rate | exactly 20 Hz (dt 0.0500 s, no gaps) |
| Episode length | 99 to 400 frames (median 240); sim cap is 1,200 |
| Velocity | rad/s; matches frame-to-frame joint change (slope 0.99 to 1.00, corr > 0.99) |
| Home pose | mean real start is within 0.03 rad of the sim `HOME_Q` on every joint |
| Table height | lowest real palm is 10.5 cm above the sim table top (table z = -0.187 m in base) |
| Fixture position | real release points line up with the sim seats to 2-4 cm (table below): no mirrored or rotated frame |
| Cameras | wrist, left, right at 640x360 in both |
| stats.json | min, max, mean equal the recomputed values; q01/q99 present |

Release points (palm xy in base frame, metres) against sim seats at the nominal fixture pose:
| real task | real release, mean (sd) | sim seat |
|---|---|---|
| to tray (47 eps) | 0.630, 0.093 (0.055, 0.039) | tray 0.594, 0.083 |
| nut to fixture (25) | 0.696, -0.068 (0.043, 0.027) | hex_m30 0.672, -0.068 (hex_m36 0.589, hex_m24 0.512, same y) |
| bolt to fixture (17) | 0.634, -0.020 (0.084, 0.043) | bores at y 0.002: m24 0.680, m16 0.598, m30 0.512 |

## What differs
1. **Parts are picked from a different area.** Sim spawns: `bolt_to_tray` bolt/washer at (0.72, -0.22) +-0.06;
   `bolt_and_nut_to_fixture` small bolt (0.70, -0.15), large bolt (0.70, -0.34), nut (0.87, -0.07). Real picks (palm
   xy when the gripper first closes): 61 of 89 at y >= +0.05, 22 between -0.10 and +0.05, only 6 at y < -0.10.
   Inside the sim spawn box plus a 3 cm margin: tray bolt 1 of 89, small bolt 0, large bolt 0, nut 10.
   So the real data almost never shows a reach to where the sim puts bolts and washers.
2. **Gripper scale.** Real "open" reads 0.80 at the start of every episode, and the command never exceeds 0.80; sim
   open is 1.0. Real grasps command 0 while the fingers stall at 0.2 to 0.4 on the part (command more than 0.1 below
   the reading in 31 % of frames). Track A already rescales (`GRIP_IN_SCALE = 0.8` in
   `tracks/A_model/policy/dave_smolvla.py`); any new training or data script needs the same.
3. **Instructions differ.** Dataset: three fixed sentences ("Move the object from the table into the tray.", "Pick
   the hex nut and seat it in the matching hexagonal pocket on the fixture.", "Pick the bolt and insert it into the
   matching round hole on the fixture."). Sim: a pool per task that names parts by kind, size or position. The
   dataset has no goal images; the sim sends three every step.
4. **"action" is the next measured position, not a command.** For the six joints `action[t] == state[t+1]` exactly.
   Fine for absolute-target training, but 1.4 % of frames move a joint more than 0.05 rad in one step (wrist 1 and
   wrist 3, max 0.081), which the sim clamps.

## Smaller things
- Ten episodes do not start at home (59, 60, 61, 69, 71, 76, 78, 79, 80, 87): off by 0.1 to 0.58 rad. Sim always
  starts at home.
- 90 episodes in the LeRobot part, not 93 as RULES.md says.
- The dataset manifest says wrist 3 got a +2 pi correction in the earliest recordings. The LeRobot part shows no
  jump (wrist 3 spans -0.67 to 2.63 rad).
- The annotations describe the demos as human hand-guided, so a person is probably visible in the side cameras
  (inference: videos not opened).
- 8.8 % of frames are idle (no joint or gripper change).

## Not checked
Camera poses and fields of view (real images vs sim renders); the raw JSON and MCAP episodes (RULES.md says their
`ee_pos` / `ee_quat` use an older palm convention).

## Re-run
```sh
hf download w3joe/reality-check-dataset --repo-type dataset --revision v3.0 --local-dir /tmp/rcdata \
  --include "meta/*" "meta/**" "data/**" "annotations/*" "manifest.json"
ENGINE=reality-check-contestant-pack/reality-check-practice/engine
uv run --no-project --with pandas --with pyarrow --with numpy python dataset_check/check_units_ranges.py /tmp/rcdata
uv run --no-project --python 3.12 --with mujoco==4.0.1 --with numpy --with pandas --with pyarrow --with pillow \
  python dataset_check/check_positions.py /tmp/rcdata $ENGINE
uv run --no-project --python 3.12 --with mujoco==4.0.1 --with numpy --with pandas --with pyarrow --with pillow \
  python dataset_check/check_pick_areas.py /tmp/rcdata $ENGINE
```
`check_positions.py` ends with an error line after printing the sim seats (a leftover lookup of spawn points);
`check_pick_areas.py` prints the spawn points correctly.
