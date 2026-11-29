# 14: Stand-in scripted-expert data generator on local Isaac Lab (rehearsal, 27 Nov 2026)

Owner: Isaac agent, local RTX 4070 laptop (8 GB). Modal spend: $0 (nothing run on Modal).
Code: `isaac_standin/` (nothing in `~/IsaacLab` was modified). All numbers below are [measured] on this machine
unless tagged otherwise.

## 1. Bottom line

- **All 5 steps work end to end.** UR10e + Robotiq 2F-140 picks a 30x30x50 mm square "nut-like" prism off the table
  and seats it in a square pocket (3 mm clearance per side). The driver is a vectorised torch state machine with
  joint-space actions clipped to 0.05 rad per 50 ms step, at a 20 Hz policy rate.
  - Default settings: **96/96 full success** (96/96 grasps, all on the first attempt, none needed recovery).
  - Precision: mean final xy error 1.9 mm, mean yaw error 0.15 deg.
  - Episodes: 9.5 s mean, 10.6 s at the 90th percentile.
  - Recording: three 224x224 TiledCameras (wrist plus 2 side), joint state, gripper, absolute and delta actions at
    20 Hz. Written to a LeRobot v3 dataset via `LeRobotDataset.create/add_frame/save_episode`. The goal image is the
    last frame (part seated, arm home) and is also stored as the last image key `observation.images.goal`.
- **Throughput** [measured, episodes per hour, warm start; launching Isaac costs about 7 to 12 s]:

  | Setup | Episodes/hour | Peak GPU memory |
  |---|---|---|
  | No cameras, 32 envs | 15,000 to 15,900 | not tracked |
  | No cameras, 64 envs | 27,400 | not tracked |
  | 3 cameras at 224, 16 envs, writing npz | 2,970 | 4.3 GB |
  | 3 cameras at 224, 32 envs, recording in RAM | 4,660 | 4.8 GB |
  | 3 cameras at 224, 64 envs, recording in RAM | 7,060 | 5.6 GB |
  | npz to LeRobot (AV1, CPU, one process) | about 480 | n/a |

  The LeRobot conversion is now the bottleneck: run several converter processes in parallel (32 cores here).
- **The physics that mattered** (each found and fixed tonight; details in section 4):
  1. **Free-swinging 2F-140 inner fingers make the part tilt about 20 deg in the hand.**
     - Cause: with the asset defaults (inner finger stiffness 0.2) the pads rotate.
     - Fix: the GearAssembly override (inner finger stiffness 10, damping 0.05). Tilt then drops to 0.4 deg mean.
       Pad-joint stiffness 5 works equally well.
  2. **Low solver iterations combined with a low physics rate is catastrophic.**
     - 60 Hz with 4 iterations: 0/96 (123 drops, 21 empty closes).
     - 120 Hz with 4 iterations: 94/96.
     - 60 Hz with 16 iterations: 96/96.
  3. **The asset's soft arm gains make the TCP swing sideways during straight moves.**
     - With asset gains: 31/96, mostly timeouts.
     - Uniform stiff gains: 96/96.
  4. **On a thin 20 mm part the fingertips hit the table when the 2F-140 closes.** The fingertips sweep downward along
     an arc as the fingers close.
     - 38/96 to start.
     - 69/96 after pre-shaping the gripper to finger_joint 0.5 before descending.
     - 96/96 after also keeping the fingertip ends at least 8 mm above the support.
- **What did not work, honestly:**
  - Per-episode camera-pose jitter at runtime. `set_world_poses_from_view` on a TiledCamera never reached the
    renderer (verified with a top-down test pose).
  - Workaround: each env gets its own fixed, jittered camera pose, authored in USD before `sim.reset()`. Poses vary
    across envs and seeds, not across episodes within one env.
  - Lighting randomisation does reach the renderer (verified: intensity 0 gives dark frames). At the 800 to 2500
    intensity range the image mean barely moves (about 2 grey levels), probably because of auto-exposure.
    [inference] Widen the range or randomise colour and HDRI instead.

## 2. Files and exact commands

| File | What |
|---|---|
| `isaac_standin/standin_gen.py` | Scene, physics settings, state machine, recording, stats (one script, about 750 lines) |
| `isaac_standin/npz_to_lerobot.py` | Project .venv converter npz to LeRobot v3 (Isaac's python cannot import lerobot) |
| `isaac_standin/contact_sheet.py` | PNG of one npz episode: first frame of every phase, all 3 cameras |
| `isaac_standin/probe_robot.py` | Joint/body names, finger_joint range, gripper geometry probe |
| `isaac_standin/run_variants.sh`, `run_variants2.sh` | The physics/gripper sweeps in section 4 |
| `isaac_standin/results/*.json, *.log` | Stats of every measured run; `results/dev_logs/` holds the debugging runs |
| `isaac_standin/out/lerobot_standin_2ep/` | 2 kept episodes (368 frames, 2.5 MB) for inspection |
| `isaac_standin/out/sheet_ep0.png` | Contact sheet of one successful episode |
| `isaac_standin/assets/fixture_*.usda` | Generated fixture (base plate + 4 walls, kinematic) |

Run from the project root:

```bash
# state-only success/throughput measurement (96 episodes)
PYTHONUNBUFFERED=1 ~/IsaacLab/isaaclab.sh -p isaac_standin/standin_gen.py --headless --num_envs 32 --num_batches 3 \
    --stats_json isaac_standin/results/A_default.json
# with cameras, dump successful episodes as npz (about 90 MB per episode uncompressed)
PYTHONUNBUFFERED=1 ~/IsaacLab/isaaclab.sh -p isaac_standin/standin_gen.py --headless --cameras --num_envs 16 \
    --num_batches 3 --save_dir isaac_standin/out/raw --stats_json isaac_standin/results/G.json
# convert to LeRobot v3 (project venv)
env -u PYTHONPATH .venv/bin/python isaac_standin/npz_to_lerobot.py --raw isaac_standin/out/raw \
    --root isaac_standin/out/lerobot_standin
# debugging: per-step trace of env 0, also dump failures
... standin_gen.py --headless --num_envs 4 --num_batches 1 --debug_env 0 --cameras --save_dir X --save_failures
# physics sweep inside ONE launch (gripper joint stiffness per env group, set at runtime)
... standin_gen.py --headless --num_envs 32 --sweep "inner=0.2,pad=0;inner=10,pad=0;inner=0.2,pad=5"
```

Useful flags:
- Physics: `--physics_hz`, `--part_iters`, `--robot_iters`, `--friction`, `--gripper_profile asset|gear`,
  `--pad_stiffness`, `--finger_effort`, `--finger_vel`, `--arm_gains asset|stiff`.
- Part and fixture: `--part square|cylinder`, `--part_half`, `--part_height`, `--clearance`, `--wall_h`.
- Grasp: `--preshape`, `--tip_clear`.
- Noise: `--noise`, `--noise_fine`.
- Cameras: `--img`.

Gotcha: `app.close()` hangs for many minutes on this machine. The script ends with `os._exit(0)` after flushing.
Always set `PYTHONUNBUFFERED=1`: otherwise prints are lost to buffering at the hard exit.

## 3. What was built

**Scene** (`InteractiveScene`, not a ManagerBasedRLEnv, for direct control):
- Robot: `UR10e_ROBOTIQ_GRIPPER_CFG` (Nucleus `ur10e.usd`, variant `Robotiq_2f_140`), gravity off on the robot as in
  the asset.
- Table: 1.4 m box, top at z = 0.
- Part: square prism 30x30x50 mm, 50 g, friction 1.0 ("max" combine).
- Fixture: kinematic body with a 10 mm base plate and 4 walls (15 mm thick, 14 mm high). The square pocket is
  36x36 mm (3 mm clearance per side).
- Lights: a dome light and a distant light.
- Envs: 2.5 m spacing, `replicate_physics=False`.

**Physics (defaults)**:
- 120 Hz, decimation 6, so the policy runs at exactly 20 Hz.
- PhysX TGS (`solver_type=1`), `bounce_threshold_velocity=0.2`, `friction_offset_threshold=0.01`,
  `friction_correlation_distance=0.00625` (Factory values).
- Part: 16 position / 1 velocity solver iterations, `max_depenetration_velocity=1.0`, contact offset 4 mm, rest
  offset 0.
- Robot: 16 iterations.
- Only `finger_joint` is commanded. All other gripper joints keep their passive drives.

**Expert** (vectorised torch state machine, privileged poses):
- Phases: APPROACH above part, LOOK (8 steps = 0.4 s pause with the wrist camera over the part), DESCEND (fast, then
  slow in the last 3 cm), CLOSE (wait at least 8 steps and until the finger velocity is about 0), VERIFY, LIFT,
  TRANSIT above the pocket, PAUSE, INSERT (slow in the last 2.4 cm), RELEASE, RETREAT, HOME, DONE.
- **Verify the grasp from the finger joint:**
  - finger_joint above 0.755 rad means nothing is between the pads: re-open, rise, re-approach.
  - The part must also be lifted and within 4 cm of the TCP after LIFT.
  - Dropping the part in transit triggers a retry.
- **Recovery:** if the privileged seated check fails after RETREAT, the expert re-grasps the part from wherever it
  lies. Up to 2 retries in total.
- **Grasp:**
  - Yaw is snapped to the part face closest to the home yaw (90 deg symmetry).
  - The TCP is 21 mm below the part top, clamped so that the fingertip ends stay at least 8 mm above the support.
  - The gripper is pre-shaped to finger_joint 0.5 rad while approaching and descending.
- **Place:**
  - The target is the part's bottom centre over the pocket centre. The in-hand offset (xy, z and yaw) is re-measured
    every step.
  - The yaw is snapped to the pocket's 90 deg symmetry.
  - Release happens with the part bottom 4 mm above the floor.
  - INSERT watches for the part being pushed up in the hand (blocked on the rim) and releases early if so.
- **Control:**
  - Each step re-plans from the current measured state.
  - The Cartesian target is rate-limited from the current TCP: vertical at the phase speed, horizontal at least
    0.15 m/s, rotation at 1.5 rad/s.
  - One damped-least-squares IK step on wrist_3_link (lambda 0.05) gives the joint change.
  - The arm delta is clipped to +-0.05 rad per joint. Target = measured q + clipped delta.
  - Gripper: absolute `finger_joint` target in [0, 0.785] rad, recorded as [0, 1].
- **Noise (DART-like):**
  - Gaussian on the arm joint delta: std 0.003 rad in free space and 0.0005 rad in precision phases (look, descend,
    lift, pause, insert). The result is re-clipped to 0.05.
  - The executed noisy action is stored as `action_exec`. The clean expert label is stored as `action`.
- **Randomisation per episode:**
  - Part: x 22 cm, y 20 cm, any yaw.
  - Fixture: x 22 cm, y 20 cm, yaw +-45 deg.
  - Start joints: +-0.03 rad.
  - Lights: dome intensity and tint, sun intensity.
- **Randomisation per env (fixed):** side cameras +-3 cm eye and +-2 cm target; wrist camera +-5 mm.

**Recording / dataset** (LeRobot v3.0, 20 fps, AV1 video, `robot_type=ur10e_2f140_sim_standin`):
- `observation.images.{wrist,left,right}`: 224x224 video.
- `observation.images.goal`: last image key, constant per episode. It equals the final left-camera frame, verified
  by a pixel diff of 0.0.
- `observation.state`: 6 joints [rad] + gripper [0..1].
- `action`: absolute joint targets + gripper command.
- `action_delta`: `action` minus the current state for the arm; the gripper part is the change of the gripper
  command.
- `action_exec`: what was actually executed.
- `phase`: the state machine phase id. Use it for phase-aware speed-up and to drop the LOOK pause if not wanted.
- Episodes are recorded from step 0 to the first DONE frame, i.e. arm home with the part seated. That last frame is
  the goal image.
- Checked: `LeRobotDataset(...)` reloads, there are 4 camera keys in the order wrist, left, right, goal, and max
  |arm delta| = 0.05 exactly.
- 48 episodes (9,276 frames) were 58 MB as LeRobot data, against about 4 GB as raw npz.

## 4. Success rates, failure modes and the physics settings that fixed them

All rows: 96 episodes (32 envs x 3 batches), no cameras, recovery on, unless noted.

| Run | Setting changed (rest = default) | Full success | Grasp | Notes |
|---|---|---|---|---|
| A_default | 120 Hz, 16 iters, gear inner finger, stiff arm, 3 mm clearance | **96/96** | 96/96 first try | xy 1.9 mm, yaw 0.15 deg, 9.5 s |
| A2 | + pre-shape 0.5 rad | **96/96** | 96 | 9.8 s, 15.9k eps/h |
| C | clearance 1.5 mm per side | **96/96** | 96 | xy 1.1 mm |
| B | asset 2F-140 inner finger (stiffness 0.2) | 89/96 | 96 | part tilts 20.7 deg mean (max 103 deg) in hand; every insert hit the rim, release then dropped it in; 8 re-grasps |
| D | 60 Hz, 4 iters (part and robot) | **0/96** | (95 lifted at some point) | 123 drops, 21 empty closes, tilt up to 120 deg: slipping and penetration |
| D2 | 120 Hz, 4 iters | 94/96 | 96 | 2 drops |
| D3 | 60 Hz, 16 iters | 96/96 | 96 | 25k eps/h |
| F | asset arm gains (UR10e_CFG) | 31/96 | 96 | slow, uneven joint tracking; 59 re-grasps; mostly 20 s timeouts |
| E | thin part 30x30x20 mm, pocket 6 mm deep, no pre-shape, fingertips 4 mm above table | 38/96 | 38 | fingers jam on the table while closing (finger_joint stalls at 0.26 to 0.47 rad) |
| E2 | E + pre-shape 0.5 rad | 69/96 | 69 | |
| E3 | E + pre-shape 0.6 rad | 92/96 | 92 | |
| E4 | E + fingertips at least 8 mm above the support (pre-shape 0.5) | **96/96** | 96 | 8.5 s; now the default |

The failure modes in order of discovery, and what fixed them:
1. **TCP swinging sideways during straight moves.**
   - Cause: with the asset gains the wrist joints track about 2.5 times slower than the shoulder (time constants
     0.136 s and 0.055 s). Under re-planned, clipped joint deltas the gripper tilts and the TCP 0.2 m below swings
     by up to 8 cm.
   - Fix: uniform joint time constant D/K = 0.03 s (shoulder 10000/300, elbow 6000/180, wrist 2500/75).
   - [inference] If the event robot tracks like the asset gains, the expert must slow down or command smaller deltas.
2. **Part tilting about 20 deg in the hand.**
   - Cause: the 2F-140 asset's inner finger joints are nearly free (stiffness 0.2). The part pivots during the close,
     still on the table, as soon as one pad touches first.
   - Fix: inner finger stiffness 10 / damping 0.05, i.e. NVIDIA's own GearAssembly 2F-140 override. Pad-joint
     stiffness 5 works the same.
   - Measured in one launch with per-env-group stiffness: tilt 19.5 deg (asset) against 0.4 to 0.7 deg (either fix).
3. **Lateral drift during the slow insert descent** (about 10 mm, so the part lands on the rim).
   - Cause: a single 3D rate limit meant the lateral error was corrected only in proportion to its share of the
     vertical step.
   - Fix: limit vertical and horizontal motion separately, with horizontal at least 0.15 m/s.
   - Effect: 10/32 to 32/32.
4. **Precision-phase noise.** 0.003 rad of joint noise moves the TCP by about 3 mm per step at the UR10e's reach,
   the same size as the clearance. Noise is now 6 times lower in precision phases.
5. **Thin parts** (fingertip arc, table contact). Pre-shape the gripper, and keep the fingertip ends at least 8 mm
   above the support.
6. **Solver iterations x rate.** Keep 120 Hz or more AND 16 or more part iterations. The worst case,
   60 Hz with 4 iterations, is what a default Isaac Lab env gives. If the organisers' sim runs that, both our data
   and their evaluation will show slipping and drops.

Not seen at the default settings: penetration of the part through the pads, explosions, or empty closes. Seen only at
60 Hz with 4 iterations.

**Geometry facts** [measured], needed tomorrow:
- `finger_joint` ranges over 0 to 0.785 rad. It closes on a 30 mm part at about 0.65 to 0.67 rad.
- The 2F-140 opens to an inner gap of 144 mm.
- The fingertip pads span 145 to 211 mm from the wrist_3_link origin along its +z axis. The TCP used is 200 mm.
- The closing direction is wrist_3_link +x.
- Gripper bodies live under `Robot/ee_link/...`. Their `body_pos_w` sit near the flange and are not the pad
  locations, so do not use them as TCP.
- The default UR10e joint pose already points the tool down.

## 5. What to change for the event scene

1. **Swap the robot.** Point the scene at the organisers' UR12e + 2F-140 asset, then re-run `probe_robot.py` to
   read joint names, the finger_joint range and closed values, and the pad offset. `TCP_OFFSET` and the closed
   threshold of 0.755 rad must come from that probe.
   - Check which arm gains they use. If they are soft like the asset gains, keep our IK but lower the speeds, or
     their teleop data will look different.
2. **Copy their physics exactly:** dt, decimation, solver iterations, gripper drives (inner finger/pad stiffness),
   friction. Our sweep shows the outcome flips from 96/96 to 0/96 on these alone.
   - If their 2F-140 has the free inner fingers, the expert's place logic (bottom-centre alignment and
     release-on-block) still gave 89/96.
3. **Parts:** replace the prism with their nut, bolt and washer USDs (Factory `factory_nut_m16.usd` and similar,
   convex decomposition or SDF).
   - Per part type: grasp height and the clamp, pre-shape width, and the yaw symmetry (60 deg for a hex nut; none for
     a washer or bolt).
   - Release gap and pocket depth: the fingertips must clear the fixture walls.
4. **Fixture:** read the slot poses from their scene instead of our generated USD. Keep the success predicate
   theirs, with our `seated()` as a fallback.
5. **Action convention:** confirm absolute vs delta, whether the clip is relative to the measured joints (our
   assumption) or to the last command, and the gripper units. Both forms are already recorded.
6. **Cameras:**
   - Match their camera names, poses, resolution and `rendering_mode` (see 08, issue #9033).
   - Camera jitter: either author per-env poses in USD before `sim.reset()` (what works here), or find why
     `set_world_poses` does not reach the renderer. [inference] It may work in their Isaac Lab version or with Fabric
     off.
7. **Goal image:** confirm which view they use and whether the arm is visible. Ours is the left camera with the arm
   at home.
8. **Scale:**
   - The camera path is render-bound: 7k eps/h at 64 envs on a laptop 4070, 5.6 GB.
   - The converter runs at about 480 eps/h per process, so run one converter per 8 to 16 cores, or write LeRobot
     directly from a worker process.
   - Raw npz is about 90 MB per episode. Stream to the converter instead of keeping thousands on disk.
9. **DAgger relabelling:** `expert()` re-plans from the current state every step, but it is stateful (phase, grasp z,
   insert reference).
   - To relabel policy rollouts, run it in shadow mode alongside the policy. The phase transitions are all
     state-triggered, so this should work.
   - Untested tonight.

## 6. Still untested / caveats

- No real nut, bolt or washer meshes. The parts were boxes, and the cylinder option was not run.
- No hex symmetry and no threaded insertion.
- No per-episode camera jitter (per-env only). Material and colour randomisation was not done.
- The light randomisation range is probably too narrow to matter visually.
- The goal image always shows the arm at home from the left camera; [inference] their goal image may differ.
- The 20 Hz recording includes the 0.4 s LOOK pause and gripper dwell steps. Drop or compress them as the policy
  plan prefers (`phase` is stored).
- Throughput was measured with warm shader and asset caches. The very first launch took several minutes (asset
  download and shader compile).
- Data deleted as asked. Only `isaac_standin/out/lerobot_standin_2ep` (2 episodes, 2.5 MB) and one contact sheet
  are kept. No weights were trained. Nothing was pushed anywhere.
