# Real cell scan vs the simulator's cell (Sat 28 Nov, about 14:15 to 15:00)

Source: Vato's iPhone Stray Scanner capture `data/cell_scan/scan/fe57344849/` (24 s, 726 frames, RGB 1920x1440,
LiDAR depth 256x192). Tags: [measured] = read off the scan by the scripts here; [inference] = reasoned, not measured.

## Bottom line
- [measured] The sim's nominal cell matches the real one where it matters. Fixture centre in the robot base frame:
  **x = 0.589 m, y = +0.007 m** (sim nominal 0.594, 0.009). Difference -5 mm / -2 mm, my uncertainty about
  +-25 mm in x and +-10 mm in y. Nothing here says the sim pose is wrong.
- [measured] Base mounting plane above the table: **0.197 m** (sim 0.187). +10 mm, uncertainty +-12 mm. Not a
  proven difference, but if the real arm seats high or low by about 1 cm this is the first suspect.
- [measured] Fixture is square to the table edge within 0.4 deg (+-0.7), tray to the robot's left, block size fits
  the CAD (250 x 230 footprint, 115 mm block). Table edge on the robot side is 0.500 m from the fixture centre
  and 0.089 m in front of the base centre (sim: 0.089).
- [measured] Two things in the sim's cell are about 6 to 8 % too big: table width 1.005 m (sim 1.064) and table
  height above the floor 0.738 m (sim 0.802). Neither moves the fixture or the arm; they change what the side
  cameras see at the table edges and floor.
- [measured] Colour risk for an HSV cyan threshold: the lit top of the real fixture is pale (S about 75 to 140),
  and the glossy table shows a blue window sheen at H 103 to 108. See "Colours".

## How it was measured
1. `fuse.py`: every depth frame back-projected with the app's odometry (confidence >= 1 and >= 2), 4 mm voxels;
   Open3D TSDF mesh over a 2.4 m cube (UniformTSDFVolume; ScalableTSDFVolume returns an empty volume in this
   install). Result is usable for the room and table, but the 24 s sweep smears small things by 3 to 5 cm
   (odometry drift), so nothing below is taken from the fused cloud except table height and tilt.
2. `fixture_track.py` then `fixture_on_plane.py`: the fixture itself is the ruler. One hand-picked PnP on frame
   351, carried to other frames with the odometry and refined by matching the CAD silhouette to the cyan mask.
   Second pass: camera tilt and height come from that frame's LiDAR table plane (rms 2 mm), and only the fixture's
   x, y, yaw on the plane, a scale and the block height are fitted. 74 frames kept (IoU > 0.95).
   - [measured] Scale: CAD footprint / LiDAR metres = 1.013 (IQR 1.003 to 1.022). So the scan's metres are right
     to about 1 to 2 % (the 1.3 % is mostly mask blur). All lengths below are LiDAR metres; divide by 1.013 for
     "CAD units" (0.589 becomes 0.581).
   - [measured] Block height fitted free: 115 mm (IQR 114 to 117). The raw LiDAR depth reads the block top about
     10 mm low (100 to 106 mm); that is the phone's depth smoothing, not the print.
3. `fixture_frame.py mosaic`: all 74 frames orthorectified onto the table plane in the fixture frame and
   median-combined, 1 mm/px (`mosaic_table_plane_fixture_frame.jpg`). Table edges and tape lines read from it.
4. `base_fit.py`: robot base from three frames (175, 367, 479). Points picked by eye on two circles that sit on
   the UR mounting plane (adapter disc top rim, silver flange bottom edge); centre, height and radii fitted.
   Fit rms 4 px; leave-one-frame-out moves x by -27..+23 mm, y by -3..+13 mm, height by -12..+12 mm. All three
   cameras stood on the same side of the table, which is why x (distance from the base) is the weak direction.

## Numbers against the simulator
Robot frame assumed as in `cell.json`: x perpendicular to the table edge, pointing over the table; y to the left.
The scan cannot see the base's yaw (the base is round), so that assumption is not checked.

| Quantity | Scan | Sim (`cell.json` / PRACTICE.md) | Difference | Uncertainty |
|---|---|---|---|---|
| Fixture centre x from base | 0.589 m [measured] | 0.594 | -5 mm | +-25 mm |
| Fixture centre y from base | +0.007 m [measured] | +0.009 | -2 mm | +-10 mm |
| Fixture yaw vs table edge | 0.4 deg off square [measured] | 0 nominal, 0.73 in their scan | under 1 deg | +-0.7 deg, sign not compared |
| Tray side | robot's left [measured] | robot's left | none | certain |
| Base plane above table | 0.197 m [measured] | 0.187 | +10 mm | +-12 mm |
| Table edge in front of base centre | 0.089 m [measured] | 0.089 | 0 | +-25 mm (same weak direction) |
| Fixture centre to robot-side table edge | 0.500 m [measured] | 0.505 | -5 mm | +-8 mm |
| Fixture footprint, block height | fits 250 x 230, 115 [measured] | 250 x 230, 115 | none | +-4 mm |
| Table width | 1.005 m [measured] | 1.064 | -59 mm | +-15 mm |
| Table top above floor | 0.738 m [measured] | 0.802 | -64 mm | +-15 mm |
| Table tilt vs gravity | 0.3 deg [measured] | 0.49 in their scan | - | +-0.3 deg |
| Pedestal column width | about 0.15 m [measured, by eye] | 0.152 | none | +-10 mm |
| Adapter disc under the base | radius 0.122 m, black [measured] | not modelled as such | - | +-5 mm |
| Base flange radius | 0.104 m [measured] | - | - | +-5 mm |
| Left camera (mini tripod on the table) | about x 1.03, y 0.30 [measured, rough] | 1.026, 0.303 | none seen | +-50 mm |

[inference] The organisers' own scan lists the fixture footprint as 272.5 x 249.9 mm, 9 % over the CAD. Their
scan-derived sizes (table width and height) are over by a similar factor, while their base-to-fixture and
base-to-table-edge distances agree with this scan. So the layout round the fixture looks calibrated and only
the room-scale items look inflated.

## What the scan cannot resolve
- Hole and pocket positions: LiDAR is far too coarse (256x192, smoothed). The photos show the layout as in
  `fixture_v3.json` (bores in the row next to the tray, hex pockets in the far row, large bore and small hex at
  the robot end) [measured, by eye]; no mm values. The CAD silhouette fit says the print is to size.
- Robot base yaw, and anything about the arm's joint zero.
- Right camera (tall tripod on the floor at the front edge): visible in the frames, pose not measured.
- Fixture position better than about +-25 mm along the robot's x. A gripper touch-off on the real arm is the only
  way to do better; the organisers say they will do one.
- Whether the +10 mm base height is real. It rests on reading the flange's bottom edge in three frames.

## Colours (OpenCV HSV: H 0 to 179, S and V 0 to 255), iPhone frames
| Surface | H | S | V | Median RGB |
|---|---|---|---|---|
| Fixture, lit top and tray floor | 89 to 91 | 75 to 140 | 238 to 244 | 158, 240, 240 |
| Fixture, side faces | 95 to 98 | 145 to 208 | 230 to 245 | 58, 202, 242 |
| Fixture, all pixels in 30 frames (core) | 90 to 108, median 102 | 115 to 200 | 170 to 254 | - |
| Sim fixture (`cell.json` rgba) | 97 | 182 | 241 | 69, 202, 241 |
| Table wood | 10 to 12 | 91 to 127 | 94 to 128 | 110, 79, 62 |
| Table, window sheen | 103 to 108 | 87 to 151 | 149 to 213 | 91, 150, 206 |
| Parts, grey PLA (lit) | 12 to 40 | 5 to 24 | 154 to 233 | 211, 205, 194 |
| Hazard tape yellow | 25 to 30 | 126 to 193 | up to 248 | 241, 241, 87 |

- [measured] The sim colour equals the real side faces. The real top face is washed out by the overhead light:
  same hue band, half the saturation. A threshold tuned on the sim with S above about 140 loses the top face.
- [measured] The table is glossy. It shows (a) a blue sheen from the windows that overlaps a wide "cyan" hue band
  and reaches S 150, and (b) a mirror image of the fixture's side faces next to its base, which makes a cyan blob
  bigger than the fixture and shifts its centroid.
- [measured] The parts are near-white warm grey, not mid grey, and there is black and yellow hazard tape on the
  table about 0.47 to 0.68 m either side of the fixture and along the front edge.
- [inference] Suggested mask for the real cell: H 84 to 101, S >= 60, V >= 95, largest blob, then a size or
  shape check. That is the mask the silhouette fit used here (median IoU 0.97 against the CAD). The side cameras
  are Gemini 336s, not an iPhone, so treat the exact numbers as a starting point and widen rather than narrow.
- I could not find Track C's threshold in this folder, so it is not compared line by line.

## Files
In git (`tracks/D_eval/cell_scan/`):
- `frames/real_XXXX.jpg`: 30 sharp frames, upright 960x1280, spread over the sweep. Bystanders' faces blurred.
- `mosaic_table_plane_fixture_frame.jpg`: table-level map, 1 mm/px, ticks in fixture metres (robot at the top).
- `ortho_table_plane_f0200/0360/0495/0600.jpg`, `zoom_*_fx.jpg`: single-frame orthophotos on the LiDAR plane.
- `fixture_model_overlay.jpg`: CAD wireframe on eight frames. `base_zoom_f*.jpg`: the frames the base was picked on.
- `view_top_fused.png`, `view_top_closeup_rgb_height.jpg`, `view_robot_*_elevation.png`: fused-cloud renders.
- `cell_cloud_20mm.ply`: 87k points, Z up, odometry frame (1.3 MB).
- Scripts: `fuse.py`, `ortho.py`, `fixture_track.py`, `fixture_on_plane.py`, `fixture_frame.py`, `base_fit.py`, `export.py`.

Not in git (`data/cell_scan/out/`): full clouds, `mesh.ply` (TSDF, 6 mm), fixture poses, fixture-frame cloud.
