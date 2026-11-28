# Real wrist camera differs from the simulator's model: cause of the 48 mm fixture error (Dan, Sat 28 Nov 2026)

> **CORRECTION, 19:45 UK Sat 28 Nov.** The correction on this page (in the policy since sub-08) is right for the
> fixture but puts PARTS about 16 mm too far from the robot. Aymeric's independent wrist-camera fit
> (`photoreal/measured/cameras.json`) is the better camera for parts. See "Three cameras compared" below before
> relying on anything else here.

## Fix built: PR #11 [measured, 20:40 UK]
Branch `dan/real-camera-v2` on `sub-14`: Aymeric's camera pose in tool0 for the real arm, the fixture taken at
`G.NOMINAL` on the real arm, and the "not the real cell" check loosened to 60 mm (position only). Not merged.

| robust segmenter, 270 real frames | part seen vs pick point (dx / dy) | median distance | within 10 / 15 / 25 mm |
|---|---|---|---|
| shipped correction (sub-08..14) | +16.1 / +8.0 mm | 25.4 mm | 12 / 30 / 82 of 167 |
| PR #11 | -0.6 / +1.5 mm | 13.7 mm | 58 / 94 / 132 of 167 |

Plain segmenter: +15.6 / +3.6 mm (34 of 173 within 15 mm) -> -0.4 / +1.4 mm (81 of 171). With the new camera the
fixture's silhouette fit at home reads -27 to +12 mm in x (median -20.0), so the 60 mm check trips in 0 of 90 home
frames. Scores: `wrist_camera/score_v2.py`; rerun with
`RC_POLICY_CHECKOUT=<checkout folder> modal run tracks/E_real_video/modal_real.py::v2`.

## Three cameras compared [measured, 19:45 UK]
Same 270 real wrist frames, sub-12 code, colour-robust segmenter, three wrist-camera models. Two references, both
from the arm's own joints: where the gripper first closed on the part (pick point, vertical grasps), and the
fixture's nominal pose (release points over the M30 hex pocket sit 4 to 6 mm from nominal, for hand-guided demos
and for policy rollouts alike).

| camera | fixture at home, read vs nominal (dx / dy) | within 10 mm | part read vs pick point (dx / dy) | median distance | within 15 mm |
|---|---|---|---|---|---|
| simulator's model | -47.9 / -6.7 mm | 0 / 70 | -23.6 / +0.6 mm | 30.9 mm | 10 / 168 |
| Aymeric's fit | -19.6 / -2.0 mm | 4 / 70 | -0.6 / +1.5 mm | 13.7 mm | 94 / 167 |
| this page's correction (shipped) | +1.4 / -0.4 mm | 60 / 70 | +16.1 / +8.0 mm | 25.4 mm | 30 / 167 |

- The part bias with the shipped correction is the same for hand-guided demos (+16.3 mm) and policy rollouts
  (+16.1 mm), and at high and low camera heights (+13.8, +15.2 mm), so it is a constant offset, not noise.
- The two fits differ by 28 mm and 2.1 degrees (`wrist_camera/compare_camera_poses.py`). Aymeric's used the gripper
  outlines and scene features; mine used only the fixture's cyan silhouette with the fixture assumed at nominal.
- [inference] The fixture silhouette fit itself reads about 20 mm near on real frames (with the better camera the
  fixture reads -19.6 mm although the release points put it at nominal). My fit absorbed that bias into the camera.
  Likely cause, not checked: the fixture's reflection on the varnished table joins its cyan mask.
- Recommended for the real arm [inference, not built or tested]: use Aymeric's camera pose, and take the fixture at
  its nominal pose instead of fitting it (the rules fix it there for the final). The "not the real cell" check in
  `Perceiver.initial` (fixture within 30 mm of nominal) would need widening, since the better camera reads -20 mm.
- Scores: `wrist_camera/score_three_cameras.py` on the output of `modal run tracks/E_real_video/modal_real.py::cameras`.


PLAN_EXEC item 8 ("real-frame test: fixture within 10 mm"). All numbers below are [measured] on the organisers' real
recordings (`w3joe/reality-check-dataset@v3.0`) unless marked otherwise.

## Result
- The real fixture stands at its nominal pose. The policy sees it 48 mm nearer the robot because the REAL wrist camera
  is not where the simulator's camera model puts it.
- A fixed correction to the camera pose removes the error: fixture within 10 mm in 75 of 80 home-pose frames
  (median error 3.0 mm in x, 2.1 mm in y), against 0 of 80 with the model camera (median -48.1 mm in x).
- The correction is in `tracks/E_real_video/wrist_camera_real.json`. It must be applied on the real arm ONLY: in the
  simulator the model camera is exact.

![home pose, episode 12: A = model camera, C = corrected camera; red = where the nominal fixture should appear](wrist_camera/overlay_home_ep012.jpg)

## Evidence
1. **The arm's own motion says the fixture is at nominal.** Where the gripper let go with the gripper vertical
   (palm position from the recorded joints, `wrist_camera/release_points.py`):
   | skill | releases | measured (x, y) | nominal seat | if the fixture were 49 mm nearer |
   |---|---|---|---|---|
   | nut -> hex pocket | 14 of 16 in one cluster | x 0.658-0.691 (median 0.677), y -0.073 to -0.058 | M30 pocket (0.672, -0.068) | (0.623, -0.068) |
   | bolt -> hole | 3 | (0.515 to 0.527, -0.012 to 0.023) | M30 hole (0.512, 0.002) | (0.463, 0.002) |
   | part -> tray | 33 of 36 in one cluster | x 0.58-0.66, y 0.07-0.11 | tray centre (0.594, 0.083) | (0.545, 0.083) |
2. **Camera fit on many viewpoints** (`tracks/E_real_video/wrist_calib.py`): the fixture's cyan mask in 864 wrist
   frames from all 90 episodes (arm slow, fixture fully in view, camera 0.13 to 0.70 m above the table), fitted on the
   even episodes and scored on the odd ones by silhouette overlap (IoU):
   | hypothesis | held-out IoU |
   |---|---|
   | A model camera, nominal fixture | 0.440 |
   | B model camera, fixture moved (fits dx -49.0 mm, dy -0.6 mm) | 0.621 |
   | C camera corrected, nominal fixture | 0.625 |
   | C2 camera shifted only (3 numbers), nominal fixture | 0.619 |
   The images alone cannot tell B from C (same overlap). Point 1 can: it rules out B.
3. **Per episode at home** (`wrist_camera/per_episode_error.py`), fixture fitted freely in each frame:
   | camera | dx median | dy median | within 10 mm on both axes |
   |---|---|---|---|
   | model | -48.1 mm | -4.8 mm | 0 / 80 |
   | corrected (C) | +2.2 mm | +1.8 mm | 75 / 80 |
   | shifted only (C2) | -1.5 mm | +7.2 mm | 66 / 80 |
   The model-camera row reproduces the 48 mm in `tracks/D_eval/results/realframe/summary.json`.

## The correction (C)
MuJoCo camera frame (x right, y up, looks along -z), `cam_pos`, `cam_R` as returned by `Robot.wrist_cam(q)`:
```python
cam_pos = cam_pos + cam_R @ shift        # shift = (-0.0288, +0.0313, +0.0162) m
cam_R   = cam_R @ Rz(rz) @ Ry(ry) @ Rx(rx)  # rx, ry, rz = +1.62, -2.05, -0.43 degrees
fy      = fy * 1.006
```
Exact values: `tracks/E_real_video/wrist_camera_real.json`.

## How the policy can tell it is on the real arm [inference, not built]
The simulator moves the fixture by at most 4 cm. With the model camera, the real fixture reads about 48 mm nearer in
x, with y and yaw near zero. So a first survey that finds dx below about -42 mm with |dy| < 15 mm and |yaw| < 3 deg
cannot be a simulator scene: switch to the corrected camera and survey again. The real-arm final also fixes the
fixture at nominal (RULES.md), which gives a second check.

## Limits
- The seven numbers are not individually trustworthy as a physical description of the mount (a turn and a shift trade
  off against each other; a fit with the fixture also free lands elsewhere). Use them as a set.
- Fitted and checked on views of the fixture. Accuracy for parts far from the fixture is not measured.
- Camera frames and joints are not hardware-synchronised; only frames with joint speed below 0.15 rad/s were used.
- Lens distortion is not modelled.
- This fixes the fixture offset only. The second failure in the real-frame test (about 36 false parts per frame from
  the segmenter on the real table) is not addressed here.

## Re-run
```sh
modal run tracks/E_real_video/modal_real.py::wristdata --out /tmp/wristcal
uv run --no-project --python 3.12 --with mujoco==4.0.1 --with numpy --with scipy --with opencv-python-headless \
    python tracks/E_real_video/wrist_calib.py /tmp/wristcal
```

## Patch for the policy (branch `dan/real-wrist-camera`, based on `submit` at sub-07) [measured]
53 lines in `rcpolicy/robot.py`, `agent.py`, `perception.py`, `views.py`. Not merged: for Track C / Vato to review.
- `Robot.set_real_camera(True)` switches `wrist_cam()` and `K_wrist` to the corrected camera.
- The switch is decided once per episode from the first observation: the real gripper reads about 0.80 when open at
  step 0 (all 90 real episodes, including the 31 recorded through the policy runner); the simulator reads 0.9968
  (66 resets, both public tasks: none below 0.90). So the simulator path is unchanged.
- Safety net: if the corrected camera does not see the fixture within 30 mm and 6 degrees of nominal at the first
  survey, it goes back to the model camera.
- Tested with the policy's own `fit_fixture` on real frames (`wrist_camera/test_policy_patch.py`):
  | frames | model camera | real camera |
  |---|---|---|
  | home pose, 15 episodes | dx median -49.6 mm, 0/15 within 10 mm | dx median -0.2 mm, 11/15 within 10 mm |
  | mid-episode, 29 frames (hands in view, arm moving) | dx median -37.0 mm, 0/29 | dx median -1.4 mm, 4/29 |
- NOT tested: a full simulator run of the patched build (needs the weights and the gate; in the simulator the only
  change is one comparison that is always false), and the real arm itself.
- Risk: if the organisers' runner opens the gripper fully before step 0 at the final, the switch does not fire and
  the build behaves exactly as today.
