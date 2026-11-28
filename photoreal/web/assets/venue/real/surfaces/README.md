# Real surface textures (from the LiDAR captures' colour frames)

Made by `photoreal/bake_plane.py` (`bake`, then `finish`), run on Modal with `photoreal/remote.py bake ...`.
World frame = MuJoCo (z up, metres, table top z = 0, floor z = -0.738). Image columns run along the plane's u
axis, rows along -v (the top image row is the plane's far v edge). Room extents are read from
`web/src/venue/common.js` (ROOM), so a re-bake follows the shell.

| file | plane | origin (x, y, z) | u axis, size | v axis, size | m per texel | source frames |
|---|---|---|---|---|---|---|
| `table_top.jpg` | table top z 0 | (0.07, -1.04, 0) | +x, 1.00 m | +y, 2.33 m | 0.001 | capture 1 frames 610 and 276 (clearest close views: sharp, nearly frontal, even light) |
| `floor.jpg` | floor z -0.738 | (ROOM.wallX, ROOM.y0, -0.738) | +x, max(x2, x3) - wallX | +y, y1 - y0 | 0.005 | boards: the cleanest seen floor squares of the two-capture best-view bake (dominant frames listed by `best_frame` in the raw bake); hazard tape: where captures 1 and 2 saw it |
| `window_wall_bake.png` (RGBA, 2238 x 565) | window wall face x = -1.63 (baked before the shell's -1.62) | (-1.63, 6.973, -0.738) | -y, 13.43 m (to y -6.457) | +z, 3.39 m | 0.006 | best-view bake of both captures (664 frames); alpha = seen (52 %) |

## How each was made
- **Best-view bake** (all planes): every texel is a world point; a frame's sample is kept when the LiDAR depth
  agrees (objects on the surface fail it), no person is masked there and the view is within 70 degrees of the
  normal. Samples are blended with weight footprint^8 x frame sharpness^4 after each frame's exposure is matched
  to the per-texel median, so in effect the closest, most frontal, least motion-blurred view wins per texel. The
  raw `.npz` keeps `best_frame` (capture index x 100000 + frame) for every texel.
- **Table top**: single clear views (frames 610 and 276 of capture 1) rectified onto the plane; objects (fixture
  cyan, washers, paper, glints) and tape removed; de-lit (variations over 30 cm divided out); the clean stretch
  between the two cross tapes is repeated seamlessly along the boards (they run the full length), holes inside it
  take the same column's wood just beside them. No library texture.
- **Floor**: boards are copied board-wide strip by strip, at the real joint phase (pitch 0.22 m measured), from the
  flattest-lit fully clean squares of the seen floor, each strip shifted along its board (the wrap reads as an end
  joint); de-lit (variations over 25 cm divided out) around the oak's median colour; mild unsharp mask. The seen
  hazard tape stays where it was seen. No library texture.
- **Walls**: the bake as is (alpha = seen). Plants, screens and light glow in front of the wall are in it where the
  depth test could not separate them; the shell uses flat measured colours instead. Offered for reference.

## Lighting
The bakes hold the phone's exposure and the capture's light. Table and floor are de-lit (large-scale light and
reflections divided out), and the materials scale them per channel (`TOP_GAIN` in cellTable.js, `FLOOR_GAIN` in
floor.js) so that under the renderer's default lights they match the dataset policy frames (table) and capture 2
frame 100 (floor). If the default lights change colour or strength, those gains must be re-fitted (they compensate
the current lights' warmth); random light variations then act on them like on any albedo. The walls are not de-lit.
