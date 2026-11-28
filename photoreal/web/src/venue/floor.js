import * as THREE from 'three/webgpu';
import { ROOM } from './common.js';

// Floor (owned by the surfaces and textures work): the real oak boards and bow-tie inserts, baked
// from the LiDAR captures' colour frames (bake_plane.py plane "floor", which reads the same ROOM extents: window wall
// to the farthest east wall, ROOM.y0..y1, 5 mm per texel; boards everywhere synthesised from the cleanest seen
// boards; the hazard tape is geometry in cellProps.js). Sources: assets/venue/real/surfaces/README.md.
// The bake holds the capture's lighting; FLOOR_GAIN turns it into an albedo that, under the default lights,
// gives back the colour the policy cameras see (calibrated by render.mjs + compare.py against the dataset frames).
// Capture 2 frame 100, floor median sRGB real 196, 157, 119 vs render 246, 194, 162 at gain 1 and 246, 187, 152 at
// gain 0.6, 0.6, 0.55 (raster, red clipped); with the path tracer (renderer=1, the default since 28 Nov evening) and
// gain 0.32, 0.4, 0.32: 110, 91, 69. Gain = previous x (real / sim) ^ 2.2 per channel. Then the lighting agent's
// region measure (tmp/lighting/tod/regions.py, capture 2 frames 200..1200, hour 14.7, linear colour relative to
// the wall): real floor 1.09, 0.57, 0.26 vs render 0.84, 0.48, 0.17 at gain 1.1, 1.3, 1.05; gain x real / render.
// Judge round 4 and the dataset frames: still too orange and bright where the policy cameras see it (wrist frame 0
// floor strip real 145, 137, 134 vs render 220, 158, 109; capture 2 frame 100: 203, 163, 122 vs 239, 184, 136):
// red x 0.7, green x 0.77, blue x 0.9.
// Judge round 5: pale grey-beige where the right camera sees it (real warm tan) at 1.0, 1.2, 1.45; round 6:
// over-saturated orange at 1.15, 1.3, 1.45 in capture 2 frame 100. Between the two.
const FLOOR_GAIN = [1.07, 1.25, 1.45];

export async function build({ group, load }) {
  const PLANE = { x0: ROOM.wallX, y0: ROOM.y0, w: Math.max(ROOM.x2, ROOM.x3) - ROOM.wallX, h: ROOM.y1 - ROOM.y0 };
  const map = await load('real/surfaces/floor.jpg', true, [1, 1]);
  map.wrapS = map.wrapT = THREE.ClampToEdgeWrapping;
  map.anisotropy = 16;
  // Satin lacquer: window reflections streak along the boards in capture 2 frames 100 and 500.
  const mat = new THREE.MeshPhysicalNodeMaterial({ map, color: new THREE.Color(...FLOOR_GAIN), roughness: 0.4,
    clearcoat: 0.8, clearcoatRoughness: 0.2 });  // judge round 5: no window sheen at clearcoat 0.5
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(PLANE.w, PLANE.h), mat);
  floor.position.set(PLANE.x0 + PLANE.w / 2, PLANE.y0 + PLANE.h / 2, ROOM.floor);
  floor.receiveShadow = true;
  floor.name = 'floor';
  group.add(floor);
  return {};
}
