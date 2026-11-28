# Brief for the photoreal venue agents (28 Nov 2026)

Goal from the user, verbatim in spirit: renders of the robot cell and the whole room that are
**indistinguishable from the real camera videos**, because they will train a vision-language-action policy. Real
geometry (from LiDAR), real materials and textures (from the real videos), real lighting (full ray tracing),
photoreal view outside the windows. MuJoCo stays the physics; this renderer only draws. Efficiency matters: keep
it fast enough for batch data generation.

## Where things are
- Renderer: `photoreal/web` (three.js r187 WebGPU, TSL). `src/sim.js` core (scene from MuJoCo, lights,
  post-processing, cameras), `src/venue.js` assembles `src/venue/<module>.js`, `src/robot_look.js` robot and parts
  materials. World frame = MuJoCo: z up, metres, table top z = 0, robot base at (0, 0, 0.187), floor z = -0.738.
- Viewer: http://127.0.0.1:8765/?background=1 (server `node web/serve.mjs`, already running). Params via URL.
- Headless renders: `cd photoreal/web && node render.mjs out/<you>/x --states states_real.json --frames 0,6 --cameras left,right,wrist --set background=1`
  then `cd photoreal && uv run python compare.py web/out/real web/out/<you>/x ../tmp/<you>_cmp.jpg --frames 0,6`
  (real policy frames are in `web/out/real/real_<k>_<cam>.png`, from the organisers' real-arm dataset; more with
  `replay_real.py`).
- Same-pose comparison with the LiDAR captures' own colour frames (strongest visual check):
  `cd photoreal/web && node capture_compare.mjs <cameras json> out/<you>/cap --frames 0,300,600 --scale 0.4 --set background=1`
  then `cd photoreal && uv run python capture_sheet.py <capture dir> web/out/<you>/cap ../tmp/<you>_cap.jpg --frames 0,300,600`.
- LiDAR captures (Stray Scanner: rgb.mp4 1920x1440, depth/ 256x192 mm, confidence/, per-frame poses), both
  registered in the metric world frame:
  - capture 1 (cell close-up): `capture/lidar/fe57344849`, cameras `capture/lidar/out_metric/scan_cameras_world.json`,
    fused mesh `capture/lidar/out_metric/venue_scan_world.glb`, people masks `capture/lidar/out_metric/people_masks.npz`.
  - capture 2 (wide, most of the room, up to the ceiling): `capture/lidar/cap2/257f4ff57c`, cameras
    `capture/lidar/cap2/out_metric/scan_cameras_world.json`, mesh `capture/lidar/cap2/out_metric/venue_scan_world.glb`,
    people masks `capture/lidar/cap2/out_metric/people_masks.npz` (being computed; frames every 2).
  - Organisers' room scan (whole room, 8 % oversized: multiply positions by ORG = 1/1.0842):
    `web/assets/scene/scene.json` + `meshes.bin` geoms `room_real_cell_*`; floor plan tool `photoreal/floorplan.py`.
- Venue video (walk-around, phone): `capture/video/robotics_hackathon.mp4` (autorotates to 1080x1920).
- Tools: `pick.py` (pixel of a real policy frame -> 3D point on scans), `elevation.py`, `residual_maps.py`,
  `residual_clusters.py`, `fit_poses.py`, `bake_plane.py` (real textures from capture frames), `floorplan.py`.
  Python: `cd photoreal && uv run python ...` (mujoco, numpy, pillow, pandas, scipy) or
  `cd photoreal/lidar && uv run python ...` (open3d, trimesh, opencv). Measurements of record: `photoreal/measured/`.

## The score, kept at all times
Per LiDAR ray: distance error in % between the real LiDAR depth and the same ray (same camera pose and pixel)
cast into the model's static geometry.
```
cd photoreal/web && node export_static.mjs ../../tmp/<you>/model --set background=1
cd ../lidar && uv run python ../lidar_score.py ../../capture/lidar/cap2/257f4ff57c ../../capture/lidar/cap2/out_metric/scan_cameras_world.json ../../tmp/<you>/model ../../tmp/<you>/score --every 6 --confidence 1 --note "<what you changed>"
```
(capture 1: `../../capture/lidar/fe57344849 ../../capture/lidar/out_metric/scan_cameras_world.json`). Output JSON
has per-object errors (labels `<module>/<name>#k`); `_missing.npy` / `_extra.npy` residuals. Use YOUR OWN output
prefix under `tmp/<you>/` (several agents run at once). Baseline (capture 2, every 6th frame): median 2.57 %,
mean 14.8 %, 59.8 % of rays within 5 %. Do not blame people for errors: the captures were nearly empty.
History of record: `photoreal/measured/lidar_score_history.jsonl` (the script appends).

## Rules
- Materials (user, 28 Nov): every material uses either real colours sampled from the videos or real textures
  captured from the clearest views of the object (sharp, frontal, well lit, unoccluded frames of the LiDAR captures,
  the venue video or the dataset policy frames; project onto the surface or rectify and crop). Save them under
  `web/assets/venue/real/<area>/` with the source frame noted. No generic library textures or invented colours
  unless no real view exists, and then say so.
- Own only the files your brief names. `src/venue.js` (the assembler) and `src/sim.js` belong to the main session
  unless your brief says otherwise; ask in your final report for changes there.
- Every number in the code says where it came from (LiDAR capture 1/2, frame k, organisers' scan, video).
- Measure, then model; verify by rendering at the same pose as a real frame and by the score. Report before/after.
- Visual verification by eye at real camera poses is required, not optional; the user will judge renders.
- No try/except fallbacks; raise errors. No em dashes in anything you write. Do not commit (main session does).
- Re-creating lights or render targets per frame loses the WebGPU device: create once, then toggle.
- Batch renders use Playwright's full `chromium` channel (already set in render.mjs).
- Keep render time reasonable: report ms per 640x360 frame before/after your change.
