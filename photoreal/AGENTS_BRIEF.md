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

## Remote LiDAR jobs (Modal, CPU, working)
From `photoreal/lidar`, same args and output paths as locally; outputs and history lines come back:
```
uv run ../remote.py score ../../tmp/<you>/model --capture both --every 6 --note "..."   # people masks on; writes model_cap1.json / model_cap2.json + maps, residuals
uv run ../remote.py run <script.py or ../../tmp/<you>/x.py> <args>    # any analysis script; files it writes come back
uv run ../remote.py bake <bake_plane.py args>     # 32 cores
uv run ../remote.py fit <fit_poses.py args>
```
Options: --cores N, --dry. About $0.05 per two-capture score. Model export stays local (`node export_static.mjs`).
Baseline with people masks (every 6): capture 2 median 2.17 %, mean 15.1 %, 64.5 % within 5 %; capture 1 0.70 / 3.12 / 91.5 %.

## Renders on Modal GPU (working; use them instead of the Mac for batches and judge sheets)
From photoreal/web, outputs land locally, cost printed; real NVIDIA WebGPU (L4/A10/T4), same image as the Mac:
```
uv run ../remote.py render render.mjs ../../tmp/<you>/r --states states_real.json --frames 0,6 --cameras left,right,wrist --set background=1
uv run ../remote.py render capture_compare.mjs ../../tmp/<you>/c ../../capture/lidar/cap2/out_metric/scan_cameras_world.json --frames 0,300,600 --scale 0.4
uv run ../remote.py render export_static.mjs ../../tmp/<you>/m --set background=1
```
Path tracer about 1-1.6 s per image on A10; about 1 min container start, so batch many frames per call. Each call
snapshots photoreal/web at launch. Score default is now `--capture all` (captures 1, 2 and the night capture 3).
Capture 3 (16:41, dark outside, cell rearranged: checkerboard on the table) lives in capture/lidar/cap3/; its
first registration was wrong and was replaced at about 17:10 (out_metric/): discard capture-3 renders made before.

## Renderer default changed (user)
The defaults are now background=1 and renderer=1 (path tracer, about 3-4.5 s per 640x360 image). For quick
iterations pass `--set renderer=0` (raster, about 0.3 s); use renderer=1 for judge rounds and final images.

## Score definition changed (28 Nov evening)
lidar_score / remote.py score / scoreboard now drop rays longer than 5 m (beyond the iPhone LiDAR's range the
depth is estimated; rays through the windows were scoring the exterior at about 100 % error) and add
`mean_error_pct_with_misses` (missed rays count 100 %, so deleting geometry cannot fake a gain). History lines with
`max_range_m = 5.0` are the new definition; numbers before it are not comparable: re-score your "before" model.
The scoreboard also gives a signed median distance per object (cm; + = model surface behind the LiDAR) and its
colour table removes each image's exposure/white-balance gain first ("dE"; "dE raw" is the old number).
Also: rays whose model hit is an exterior/* object (through the windows; the phone's depth through glass is not the
exterior's distance) are counted as `unscored_through_glass` and left out. Re-score both sides of any before/after.

## Shared sim-vs-real evaluation split (with the ultisim session)
`capture/eval_frames/manifest.json` (format_version 1, README.md beside it): 270 dataset frames x 3 cameras, split by
episode (225 train, 45 held-out; episodes 59..89 always train because the side cameras were fitted on them), each
with video path, timestamp and joint state. Fit anything (camera model, lighting, colours) on train frames only and
report held-out numbers.

## Shared scoreboard and judge tools (infra agent, ready)
```
cd photoreal/lidar && uv run python ../scoreboard.py --out ../../tmp/<you>/sb --quick --visual --note "..."
```
One command: export + renders on the Mac, LiDAR/raycast/metrics on Modal (about $0.006 per quick run). Per-capture,
per-module and per-object geometry tables with error share; visual metrics per camera (SSIM, colour deltas,
luminance and gradient ratios); per-object real-vs-sim colour table; sheets. Drop --quick for the full run.
Judge protocol for every area (blind A|B pairs, real/sim shuffled, key hidden):
```
cd photoreal && uv run python judge_pack.py ../tmp/<you>/judge_r1 --policy web/out/<you>/x --frames 0,6 --capture cap1 web/out/<you>/cap --cframes 0,300 --crop 0.3,0.2,1,1 --area "<your area>"
```
Give the fresh judge agent the text of ../tmp/<you>/judge_r1/judge_prompt.txt; score its guesses with
`uv run python judge_pack.py ../tmp/<you>/judge_r1 --score A,B,...` (50 % found = indistinguishable).

## Independent judge loop (user, 28 Nov, required for every agent)
Verify your work with an independent judge, in a loop: spawn a fresh agent (Agent tool, general-purpose) that has
not seen your reasoning. Give it only images: real frames and your renders at the SAME pose (capture frames via
capture_compare.mjs + capture_sheet.py, policy frames via render.mjs + compare.py), unlabelled or with real/sim
shuffled, plus the area to judge. Ask it to rate realism of your area out of 10 (10 = indistinguishable from real)
and to list the concrete defects it sees, most visible first. Fix the defects, re-render at the same poses, and ask
a NEW judge (fresh agent each round). Stop when a judge gives 8/10 or more, or after 7 rounds. Report every
round's grade and defects list in your final report.

## Rules
- CPU budget (user, 28 Nov, strict): NO LiDAR or point-cloud processing on the Mac at all (no lidar_score,
  bake_plane, fit_poses, residual tools, elevation, trimesh/open3d analysis of the captures). Run them on Modal with
  `photoreal/remote.py` (score, bake, fit, and `run <script> args` for any analysis script; outputs come back
  under tmp/<you>/). Until it is announced, write the code and wait. Local work = editing code and small browser
  renders (few frames, 640x360) only.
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
