# Sim vs real audit of the Reality Check cell (28 Nov 2026)

Organisers' MuJoCo cell (`rc_engine`, `cell.json`) against the real cell: the organisers' real-arm dataset
(`capture/rc_dataset`, 90 episodes, 20 Hz, left/right/wrist 640x360), our venue video and our iPhone LiDAR scan.
Every number below comes from a measurement run in `photoreal/audit/` (scripts listed per item) or an image in
`tmp/audit/`. Anything not measured is marked "(inference, not checked)". Proposed values: `photoreal/corrections.json`.

## Short version

- Good news first: the robot kinematics, the gripper opening scale, the wrist lens (no distortion) and the
  side lenses (no distortion) all hold. The fixture barely moves between episodes (about 2 mm, 1 deg).
- Biggest gaps: (1) the scene around the robot (fixture, cameras, table) is probably placed about 4 to 8 %
  too far from the robot, because the organisers' scan is oversized; the fixture may be about 46 mm closer to
  the robot than `cell.json` says, but forward kinematics disagrees, so this needs a tape measure at the venue;
  (2) the side cameras are off by 40 mm / 1.6 deg (left) and 61 mm / 0.9 deg (right), more than the sim's own
  jitter (15 mm, 1.5 deg); (3) 59 of 90 real episodes are hand-guided, with human hands and arms on the robot in
  every camera; (4) the real gripper never opens past 0.802, while the sim starts at 1.0; (5) the colours are off:
  the real fixture is much paler, and the real table is lighter and glossier.
- [CHECK] At the venue, measure with a tape: robot base centre to fixture centre (cell.json 0.594 m, images
  suggest 0.548 m), table height (cell.json 0.802 m, our LiDAR 0.740 m), table size (2.547 x 1.064 m vs
  2.33 x 1.00 m). These three numbers settle the main open conflict in a few minutes.

## Ranked table

| # | Discrepancy | Evidence and how measured | Size | Impact on policy training | Fix |
|---|---|---|---|---|---|
| 1 | Fixture position relative to the robot (and scene scale) | Wrist fit with the organisers' wrist mount, fixture free (fit_fixture.py, home pose, 30 clean episodes): x 0.5455 +- 0.0019 m, y 0.0033 +- 0.0023, yaw -88.6 +- 0.9 deg; cyan IoU 0.61 -> 0.92. Side cameras calibrated on the robot alone put the cell.json fixture 12 to 20 px off and fit a fixture at x 0.548 better (release_overlay.png; right camera joint fit robot IoU 0.355 vs 0.325 at the same fixture IoU). The organisers' own scan measures the fixture footprint at 272 x 250 mm against a 250 x 230 mm CAD (+9 %) and the ChArUco squares at 36.5 mm against 35 mm (+4 %). Against it: joint states while the nut is being seated put the pad midpoint at x 0.651 to 0.659 m, between the cell.json pocket (0.6715) and the shifted pocket (0.6255) | 0 to 46 mm along x (toward the robot); the image evidence says about 46 mm, forward kinematics says 13 to 21 mm at most | High: seat positions are what every insertion targets; a policy trained on sim images with the fixture 46 mm off learns the wrong pixel-to-action map for the real arm | Tape-measure it (see [CHECK]). Until then, train with fixture x randomised over 0.54 to 0.60 m (the public variation gives 0.554 to 0.634), centre 0.57 |
| 2 | Side camera extrinsics | calib_side.py: Nelder-Mead on 6 pose parameters, robot silhouette (moving foreground vs MuJoCo segmentation) on policy-rollout episodes 59-89, 87 training and 87 held-out frames, joint states lagged 1 frame | Left: 1.6 deg, 39.6 mm (world shift -39, -5, -1 mm). Right: 0.9 deg, 60.7 mm (world shift -60, +10, +6 mm). Held-out soft IoU 0.184 -> 0.294 (left), 0.169 -> 0.399 (right). Lag-0 refit agrees within 0.6 deg and 5 mm | High for side views: both corrections exceed the sim's tripod jitter (15 mm, 1.5 deg), and both cameras move toward the robot, as an oversized scan predicts | Use the refined poses (corrections.json `side_cameras`) as the nominal, keep the jitter. The fit is weakly sensitive to fovy (free fovy: 56.1 and 52.6 deg, no score gain), so keep 54.9 |
| 3 | Human hands and people in the real frames | Images (lowest.png, release_frames.png): 59 of 90 episodes are hand-guided demonstrations (dataset README counts; episodes 0-58 by ordering, spot-checked on 6 episodes with hands and 3 policy episodes without); hands and forearms hold the gripper in all three views during the motion. People stand in the left camera background in most episodes | Large occluders, often covering the gripper | High for training on real data: the policy at test time never sees hands; real frames teach it to expect them | Prefer episodes 59-89 (policy rollouts, no hands) for real-image fine-tuning, or mask hands; the sim has no people, so add distractor people in the left-camera background if the real arm round matters |
| 4 | Gripper open value | Dataset: observation.state gripper max 0.802 (a few first frames 1.0), action max 0.800; sim resets to 1.0 (grip_open_q) | 20 % of the range | Medium: a policy trained in sim sees 1.0 at start, the real arm reports 0.80; a state-conditioned policy gets an out-of-distribution input from frame 0 | Clamp the sim's open command and observation to 0.80, or normalise both sides to [0, 0.8]. Finger positions at matched openings agree in the wrist view within about 10 to 20 px (fingers.png), so the opening scale itself is right |
| 5 | Image vs joint-state timing | lag_test.py: robot-silhouette IoU against a joint-state lag on the fastest quarter of frames (0.74 rad/s median) | Peak at +1 frame: images about 50 ms older than the states (left 0.172 -> 0.180, right 0.288 -> 0.306) | Medium: at 0.74 rad/s, 50 ms is about 2 deg of joint motion, 1 to 3 cm at the gripper | When building sim training data, render each image from the state 50 ms earlier, or randomise a 0 to 100 ms image delay |
| 6 | Fixture colour | colour_stats.py: medians over eroded masks, 11 frames per camera, real vs organisers' MuJoCo render | Real (123,197,218) left, (178,249,246) right; sim (67,184,221), (83,222,255): the real red channel is 56 to 95 levels higher, so the real fixture is far less saturated (pale cyan) | Medium: colour is the main fixture cue; the cyan thresholds of anyone's pipeline shift | Lighten and desaturate the fixture albedo toward (125,200,220) under the sim's light, and randomise saturation |
| 7 | Fixture text colour | Real frames: "REALITY CHECK" engraved in the body cyan; organisers' sim: white text (real_vs_organiser_sim.png) | Visible on the side faces in the left view | Low to medium: a high-contrast feature that does not exist in reality | Render the inlay in the body colour (already done in photoreal) |
| 8 | Table appearance | colour_stats.py; images | Real table lighter and glossy, with strong ceiling-light highlights: right (95,92,88) vs sim (69,65,55); wrist (105,105,115) vs (73,69,58); hazard tape on the real table, absent in sim (measured layout in table_tape.json) | Medium: large image area, reflections move with the viewpoint | Add the tape, raise specular/clearcoat, randomise highlights |
| 9 | Robot appearance | colour_stats.py; venue video; images | Real arm links lighter grey (125,117,107) vs sim (75,73,72) in the left view; purple wraps on upper arm and forearm; black cables along the arm; a red-button teach handle on the wrist (right view) | Medium for the side views, low for wrist | Lighter grey links, purple wraps, cables (photoreal has the wraps) |
| 10 | Gripper finger shape | fingers_home.png: real fingers are thin black plates seen edge-on; sim 2F-140 pads are wide grey blocks with broad black links. Sim fingertips appear about 33 px higher in the wrist image than the real ones at the home pose | 33 px at the bottom of the wrist image | Medium for the wrist view (fingers are always in it) | Replace the pad visual with black plates; check the real finger length on site [CHECK] |
| 11 | Wrist camera mount | calib_wrist.py with the fixture fixed: at cell.json pose it needs 2.3 deg + 49 mm (IoU 0.55 -> 0.76); at the shifted pose it needs 4.4 deg + 43 mm (IoU 0.71 -> 0.74). Table front edge at home: real row 281.2, organisers' mount 274, the two refits 288 and 265 | 7 px at the table edge with the organisers' mount | Low to medium | Keep the organisers' mount: the refits are not identified (translation trades against rotation). Note: with the organisers' mount, the fixture at x 0.548 already reaches IoU 0.71 without any camera change, the nominal fixture only 0.55 |
| 12 | Table height and size | Our LiDAR (metric ARKit): 0.740 m high, 2.33 x 1.00 m; cell.json 0.802, 2.547 x 1.064 (ratios 1.084, 1.093, 1.060). FK bound: fingertips never below 7.3 mm above the sim table in 90 episodes | 62 mm in height above the floor; table top relative to the base: within +7 mm of cell.json if any fingertip touched (unverified that one did) | Low for height above floor (floor barely in view, bottom of wrist image); medium for the table top relative to the base | [CHECK] tape. If confirmed, table 2.349 x 0.981 m, 0.740 m high (cell.json scaled by 1/1.0842 about the base) |
| 13 | Tape position vs our LiDAR (coordinator question) | tape_check.py: real tape back-projected through the robot-calibrated right camera lands at cross strips y = +0.494 and -0.595, far strip x = 1.036. LiDAR (as registered, scaled 1.0842): +0.45, -0.74, 1.13 | Strip spacing 1.089 m (camera) vs 1.19 m (LiDAR): ratio 1.093, the LiDAR scale factor. LiDAR descaled about the base: far strip 1.042 (camera 1.036); cross strips then sit about 80 to 90 mm toward -y of the camera's | Low (tape is decoration) but it bears on #1: the robot-calibrated camera agrees with the unscaled, metric LiDAR | Do not calibrate the cameras to the LiDAR tape: the LiDAR registration carries the 1.0842 scale and a y offset of about 85 mm. Use metric LiDAR coordinates about the base minus about 0.085 m in y (inference, not checked against a third source) |
| 14 | Wrist exposure and white balance vary | 30 episodes, frames 0 and middle: wrist mean R/B 0.79 to 1.00 (5-95 %), level 111 to 128; side cameras 0.90 to 1.02 and 0.95 to 1.01 | Wrist far more variable (part of it is scene content) | Medium for the wrist | Randomise wrist white balance and exposure more than the side cameras |
| 15 | Pedestal | static_overlay_lag0.png | Left view matches; right view: sim column a few px wider on its left side | Low | None |
| 16 | Parts | Image measurement (rough, small blobs): real grey PLA parts look light bluish grey, about (170,177,184) in the wrist view; sim (156,153,152). Sizes not measured | About 15 to 30 levels, bluish | Low to medium | Lighten parts slightly, randomise tint |
| 17 | Lens distortion | edge_curvature.py: the straight table edge 101 px below the wrist image centre bows 0.11 px (median of 15 episodes); side-camera tape lines bow under 0.4 px | Under 1 px | None: the pinhole model is right for all three cameras | None |
| 18 | Fixture between episodes | Wrist home-pose fits, same camera bias for all: std 1.9 mm (x), 2.3 mm (y), 0.9 deg (yaw), 30 clean episodes; a few lower-confidence fits up to 20 mm in y | Small | The real fixture is close to fixed; the sim's +-4 cm, +-15 deg variation is wider than reality, which is fine for robustness | Keep, but centre it on the measured pose (#1) |
| 19 | Tooling bug (ours, fixed) | photoreal/replay_real.py set only the gripper driver joint; the 2F-140 couplers and followers stayed at reset, so replayed fingers did not follow the real opening (fingers.png before/after) | Fingers stuck open in every replay | Affected our sim-vs-real overlays only | Fixed: replay_real.py settles the linkage with physics into a lookup table |

## Details

### 1. Fixture position and scene scale (the open conflict)

What each source says about the fixture centre x in the robot base frame (cell.json 0.594):

- Organisers' scan (cell.json source): 0.594, but the same scan measures the fixture footprint 9 % over its CAD,
  the ChArUco squares 4 % over 35 mm (affine fit of the 24 corners, 2.4 mm rms), and the table 6 to 9 % over our
  metric LiDAR. If the whole scan is about 8.4 % large about the robot base, the fixture is at 0.548.
- Wrist camera, organisers' mount, home pose: 0.5455 +- 0.0019 (30 episodes, IoU 0.92). With camera heights from
  0.33 to 0.69 m (pick_wrist_frames.py) the free fit gives 0.549 to 0.556, and a free fovy settles at 62.3 deg,
  close to 61.1.
- Side cameras calibrated on the robot only: the cell.json fixture lands 12 px (right) to 20 px (left) toward the
  camera from the real one; a fixture at 0.548 fits (release_overlay.png, magenta vs green outlines).
- Forward kinematics while the nut is pushed into the M30 pocket (gripper at 0.32 to 0.40 opening, fingertips at
  126 to 139 mm, just above the 115 mm block top): pad midpoint x 0.651 to 0.659, y -0.066 to -0.070. The
  cell.json pocket is at (0.6715, -0.068), the shifted one at (0.6255, -0.068). The fingertip edge can sit off
  the nut centre by up to about 10 mm with the 10 deg tool tilt seen at release, so FK puts the fixture at about
  0.57 to 0.59. The later release frames (42 episodes) match the cell.json seats to -1.6 / -0.9 mm median, but
  those frames are taken after the gripper rises and tilts, so they are weaker.
- A joint-offset check (shoulder lift, elbow, wrist 1 fitted with the camera) does not find a consistent FK error:
  right camera -0.6 / -1.5 / +3.2 deg, left +2.0 / -2.4 / -0.1 deg, with small score gains. So FK is not
  shown to be wrong, and the conflict stays open.

Best estimate: the real fixture centre is 0.55 to 0.59 m from the base (most image evidence at 0.548, FK at
0.57 to 0.59). A tape measure settles it. In the meantime, centre the training distribution at 0.57 with
+-3 cm.

### 2. Side cameras

`photoreal/audit/calib_side.py`. Real foreground: |frame - episode median| > 28 after a 5 px blur, opened and
closed, on frames where the arm moved more than 0.25 rad from its median pose; pixels where the sim robot sits
in more than 35 % of an episode's frames are ignored (the median keeps the arm there). Score: soft IoU of the sim
robot mask and the real foreground (both blurred, sigma 2 px) at 320x180. The absolute IoU is low because the
dark arm against the dark table and floor leaves holes in the real foreground; the held-out gain is what counts.
Overlays: `tmp/audit/robot_overlay_refined.png` (red cell.json, green refined), `tmp/audit/static_overlay_lag0.png`.
In the refined right view the table far edge and the robot base land on the real ones.

### 3. Timing

`photoreal/audit/lag_test.py`. The dataset README says camera frames are sampled as the latest frame before each
20 Hz tick, so 0 to 50 ms of image delay is expected; the measured optimum at +1 frame (50 ms) fits that. A
finer sweep (0.5 frame steps) was not run.

### 4. Gripper

Real opening histogram: about 10,700 of 22,410 states sit at 0.80 (open); closed-on-part values cluster at 0.20 to 0.25.
In the wrist view, sim fingers at the same opening sit within about 10 to 20 px of the real ones (fingers.png,
after the linkage fix), so the 0-1 scale maps right; only the open end differs.

### 5. Colours

`tmp/audit/colour_stats.json`, `tmp/audit/real_vs_organiser_sim.png`. The organisers' MuJoCo render is darker
everywhere and its fixture is saturated (their albedo is the photo colour (69,202,241)). The real wrist camera
sees a cool, bright table (strong ceiling reflections), the side cameras a warmer one.

### 6. Things checked and found right

Lens distortion (all three cameras), gripper opening scale, robot kinematics (no consistent joint offset), fixture
stability between episodes, pedestal in the left view, table far edge in the right view.

### 7. Not measured

Part dimensions (only colour, roughly), cable routing in detail, lighting direction, the floor in the wrist view,
the real finger length, the board solve itself.

## Files

- Report: `docs/research/research_sim_vs_real_20261128.md` (this file). Corrections: `photoreal/corrections.json`.
- Scripts (`photoreal/audit/`, run from `photoreal/` with `uv run --with opencv-python python audit/<x>.py`):
  `common.py`, `calib_side.py`, `calib_side_joint.py`, `calib_wrist.py`, `fit_fixture.py`, `fixture_masks.py`,
  `pick_wrist_frames.py`, `release_points.py`, `release_overlay.py`, `release_points_img.py`, `lag_test.py`,
  `colour_stats.py`, `edge_curvature.py`, `fk_lowest.py`, `fingers_sheet.py`, `static_overlay.py`, `tape_check.py`,
  `wrist_edge_check.py`, `lidar_robot.py`, `write_corrections.py`.
- Fixed tool: `photoreal/replay_real.py` (gripper linkage).
- Images and raw fits: `tmp/audit/` (calib_*.json, joint_*.json, lag_*.json, fixture_wrist*.log, *.png).
