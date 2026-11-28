Real textures of the plants (used by src/venue/plants.js). Captures: capture 1 = capture/lidar/fe57344849, capture 2 =
capture/lidar/cap2/257f4ff57c; frames are rgb.mp4 indices, pixels in the upright (rotated clockwise) 1440x1920 frame.
Cut-out tool: tmp/plants/scripts/cutout.py (alpha = foliage mask against the wall and windows, base->tip axis
rotated upright, base at the bottom centre). Tree tool: tmp/plants/scripts/tree_tex.py.

- bop_blade_a.png: bird of paradise blade, capture 2 frame 216, box (950,90)-(1120,390), base (1090,380), tip (965,100).
- bop_blade_b.png: bird of paradise blade, capture 2 frame 216, box (1235,55)-(1440,335), base (1280,330), tip (1430,70).
- kentia_pot.jpg: kentia pot face, capture 1 frame 630, rows 570-670, columns 770-830 (also used for the bird of
  paradise planter, same family, partly hidden in every view).
- kentia_soil.jpg: kentia soil surface, capture 1 frame 630, rows 522-546, columns 760-840.
- tree_1137.png, tree_1137_lights.jpg: Christmas tree, capture 2 frame 1137, upright crop (190,370)-(860,1250);
  alpha = tree mask inside the tree outline, small holes (baubles, lights) filled; rows below 1018 and one head
  (people in front) replaced by quilted patches of the same frame's clean lower foliage (505,860)-(720,1010).
  lights = pixels brighter than 215 with saturation under 0.4 inside the mask. Projected onto the tree envelope
  through the frame's camera (tree_views.json: intrinsics and cam_to_world of the frame).

Colours without a texture (medians of the named pixels): kentia leaflets 0x506035 / 0x7d8c61 (capture 1 frame 615
median / p85), 0x5c6d3b / 0x889766 (capture 2 frame 216 median / p85); kentia stems 0x465215 (capture 2 frame 216);
bird of paradise petioles 0x424a35 (capture 2 frame 216); tree core 0x202a11 (capture 2 frame 1122 needle p15);
gift box 0x82442b (capture 2 frame 528 p85); wreath 0x323b2e / 0x44534b (capture 2 frame 582); wreath berries
0xa42928 (capture 2 frame 528 red bauble, no clear view of the berries alone).
