# Photoreal renderer of the Reality Check cell

MuJoCo (the organisers' scene from `reality-check-contestant-pack`) stays the source of truth for geometry
and poses. This folder draws it photorealistically in the browser with WebGPU (three.js r187), and the same
page runs headless for batch rendering.

## Quick start

```
uv sync && (cd web && npm install && npx playwright install chromium)
MUJOCO_GL=cgl uv run python export_scene.py web/assets/scene          # scene.json, meshes.bin, textures, demo states
uv run python project_table.py ../capture/rc_dataset web/assets/scene    # tape layout from the real right camera
node web/serve.mjs                                                       # viewer: http://127.0.0.1:8765/
```

Viewer: orbit or the three policy cameras (`left`, `right`, `wrist`, 640x360), every variation knob, a
`randomize` button. URL parameters set any knob, e.g. `?camera=wrist&hour=17&lamps=3&cloud=0.2`.

## Batch and sim-vs-real

```
uv run python replay_real.py ../capture/rc_dataset web/assets/scene/states_real.json web/out/real --frames 0:0,20:60
(cd web && node render.mjs out/cmp --states states_real.json --frames 0,1 --random 4)
uv run python compare.py web/out/real web/out/cmp ../tmp/cmp.jpg --frames 0,1 --overlay   # sheet + colour gap
uv run python fixture_iou.py web/out/real web/out/cmp                                     # calibration score
```

`replay_real.py` poses the robot with real joint states from the organisers' real-arm dataset
(`w3joe/reality-check-dataset`, downloaded to `capture/rc_dataset`, gitignored) and extracts the matching
real frames, so sim and real can be compared pixel for pixel.

## What the render has

- Organisers' robot, gripper, wrist mount, fixture, parts, table and their two LiDAR scans of the venue.
- Physically based materials; purple wraps on the arm (venue video); fixture text engraved in the body cyan
  (real frames; the organisers' sim shows it white); grey PLA parts; varnished table (clearcoat).
- Hazard tape measured by back-projecting 90 real right-camera frames onto the table (`table_tape.json`).
- Lights: ceiling LED strips (rect area lights), a shadowed key light, the sun on a London late-November
  arc with cloud and rain, random extra lamps; reflections from a cube capture of the scanned room.
- Screen-space global illumination (SSGI, ray marched), temporal anti-aliasing, soft shadows.
- Sensor model: exposure, white balance, vignette, signal-dependent noise. Defaults matched to real frames.

## Checks done (28 Nov)

- Wrist calibration: sweeping a wrist_3 offset from -90 to +90 deg, fixture-mask overlap with real frames
  peaks at 0 (IoU 0.56, 0.51 at +-10 deg): the organisers' wrist kinematics and camera mount agree.
- Colour gap after calibration (mean RGB sim minus real, 12 frames): right camera within 4 levels, left
  -13, wrist up to -27 in blue (wrist still too warm and dark).

## Known gaps

- Room scans carry baked lighting; time-of-day changes their brightness and window glow, not their shadows.
- No people, hands, tripods, cables or masking-tape marks yet (all visible in real frames).
- Robot offset (`robotDx`, `robotDy`, `robotYaw`) moves the robot visually only; physics must get the same offset.

## Whole-room model and LiDAR score (28 Nov, afternoon)

- `web/src/venue.js`: the whole room modelled by hand (`background=1`), every object with its source noted.
  Layout from `floorplan.py` (top-down ray casts of the organisers' room scans), pixel picks (`pick.py`) and
  triangulation in the LiDAR capture frames.
- Score, kept at all times: `lidar_score.py` casts every confident LiDAR depth ray of the capture into the
  model's static geometry (`web/export_static.mjs`) and reports the per-ray distance error in %, per object
  hit, with a top-down error map. History: `measured/lidar_score_history.jsonl`.

```
(cd web && node export_static.mjs ../../capture/model/venue_static --set background=1)
(cd lidar && uv run python ../lidar_score.py ../../capture/lidar/fe57344849 ../../capture/lidar/out/scan_cameras_world.json ../../capture/model/venue_static ../../tmp/score --every 5)
```

Limits of the score: the capture covers the cell and the floor by the window wall only; thin parts (tripod
legs, chair legs) are below the depth resolution; the LiDAR registration carries a 1.0842 scale and a y offset
(audit item 12), which the model inherits wherever it was placed from LiDAR.
