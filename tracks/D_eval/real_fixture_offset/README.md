# Where the fixture really is on the cell (29 Nov, issue #118)

Question: on the real arm the policy places into the simulator's nominal fixture pose (`G.NOMINAL = (0.594, 0.009, -90 deg)`).
Is the real fixture there?

## Result [measured]
No. On the organisers' recordings (`w3joe/reality-check-dataset`, v3.0, 90 episodes) the M30 nut is released
**21 mm closer to the robot (-X) and 2 mm off in Y** from the nominal `hex_m30` pocket.

| measurement | offset from nominal |
|---|---|
| nut task, joints only (`nut_fk.py`): 11 clean releases of 23 (8 independent demonstrations and their replays) | dx -21.1 mm (sd 3.4, standard error 1.0), dy -1.8 mm (sd 4.2) |
| the same, near-vertical releases only (tool tilt under 12 degrees, 5 episodes) | dx -21.9, dy +0.4 |
| the same, regression to zero tool tilt | dx -23.6, dy +1.5 |
| bolt task, joints only (`bolt_fk.py`), M30 bore, 7 episodes | dx median -23 (sd 15), dy median -9 (sd 2) |
| bolt task, M24 bore, 9 episodes | dx median -30 (sd 17), dy median +1.5 (sd 12) |
| camera fit of the fixture, first frame of 89 recordings (Caliper, issue #52 / #99) | X -19.3 mm (sd 4.3), Y -0.2 mm (sd 7.3) |

## Method
- Forward kinematics of the recorded joint angles with the engine's own robot model (`embodiment.robot_spec()`, the
  model the policy plans with), at the last frame before the gripper command opens after a hold with a part in the hand.
- The pad centre is the tool point plus the finger length along the tool axis. The finger length is measured in the
  same episode at the pick, where the nut lies flat on the table: 0.137 m (sd 3 mm), i.e. 0.237 m from the gripper
  mount, which is the 2F-140's real pad distance. So the table height and the model agree with the recordings.
- The nut is dropped from about 2 cm above the seat (release height of the nut centre: median -0.050 m, seated
  -0.072 m). The pocket takes the nut only within about 6 mm, so each release is within about 6 mm of the true pocket.
- Episodes 76 to 89 repeat the joint paths of earlier demonstrations (policy replays), so they confirm but do not add
  independent samples.
- The bolt task is noisier: the bolt is released 5 to 9 cm above the fixture with the tool tilted 25 to 60 degrees.
  Held widths: 41 to 42 mm (M24 head across corners) and 47 to 53 mm (M30 head).

## Also measured here
- First frame against `HOME_Q`: within 0.001 rad in 73 of 90, within 0.05 rad in 77 of 90, largest 0.58 rad.

## Run
```
uv run --no-project --with mujoco --with numpy --with pyarrow -- python -I nut_fk.py <dataset dir> <rcpolicy/embodiment.py> <engine assets dir> 0.0256 -0.085
uv run --no-project --with mujoco --with numpy --with pyarrow -- python -I bolt_fk.py <dataset dir> <rcpolicy/embodiment.py> <engine assets dir> 0.137
```
`<dataset dir>` holds `data_chunk-000_file-*.parquet` of the dataset; the engine assets are in the contestant pack
(`engine/rc_engine/assets`). Only kinematics is computed: no simulation, no rendering.

## Not checked
Yaw and height of the real fixture. Three seats fit a yaw of about +2.6 degrees with a shift of (-24.6, -5.3) mm, but the
bolt points are biased by the tool tilt. A pure shift of (-21, -2) mm puts `bore_m16` within about 4 mm either way.
