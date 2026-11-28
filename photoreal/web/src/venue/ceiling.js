import * as THREE from 'three/webgpu';
import { ROOM, box } from './common.js';
import { kelvin } from '../sim.js';

// Exposed services under the black slab (slab itself: shell.js). Sources, all in the metric world frame:
// - capture 2 LiDAR: rays whose end point is above 1.9 m were fitted with analytic primitives (cylinders for the
//   ducts, boxes for the beams; tmp/ceiling/fit1.py, coordinate descent on the per-ray distance error);
// - capture 2 colour frames 700..800 and 1100..1140 (looking up) and the venue video (4..6 s, 9..13 s) for what
//   each object is and how it looks; colours are medians of capture 2 points classified per object (frames 0..1277);
// - organisers' scan cast upwards (tmp/ceiling/ceilplan.py) for the bays the LiDAR did not reach. Its raw x, y
//   agree with capture 2 on the two beams it sees (raw y -3.75 and -0.75; LiDAR -3.756 and -0.666), so its raw
//   coordinates are used here, NOT scaled by ORG.
// Layout: green steel beams across the room (along x) every 3.00 m in y, under the window piers; pairs of cream
// insulated ducts along y; big black round diffusers in the bays; a galvanised wire tray along y; black lighting
// tracks along y carrying the linear LED pendants (the room's main light) and black spot lamps.

const srgb = (r, g, b) => new THREE.Color().setRGB(r / 255, g / 255, b / 255, THREE.SRGBColorSpace);
const SLAB = ROOM.ceiling;

// Beams: capture 2 ray fit y -3.756 (bottom 2.00) and -0.666 (bottom 2.05, width 0.20); the others by the 3.00 m
// window period (shell: reveals every 3.00 m), confirmed at raw y 2.25 by the organisers' scan (bottom 2.08).
const BEAM_Y = [-6.666, -3.741, -0.666, 2.334, 5.334];  // full-model ray fit (tmp/ceiling/fit2.py): -3.741, -0.666
const BEAM = { w: 0.20, bottom: 2.03 };
// Ducts (cylinders along y): [x, z centre, radius, y from, y to]. A and B: capture 2 ray fit (A's cream points stop
// at y 0.05, where it ends in a cap); C: ray fit, starts at y -0.9 (no duct there in the scan's southern bay);
// D and E: organisers' scan (undersides at 2.17..2.2 in both bays), radius as C (inference).
const DUCTS = [
  [-0.35, 2.44, 0.19, ROOM.y0, 0.05],
  [0.347, 2.358, 0.188, ROOM.y0, ROOM.y1],
  [2.60, 2.413, 0.22, -0.9, ROOM.y1],
  [3.20, 2.40, 0.20, ROOM.y0, ROOM.y1],
  [5.10, 2.38, 0.20, ROOM.y0, ROOM.y1],
];
// Round diffusers: capture 2 missing-geometry discs at (1.2, -2.25) and (1.15, 1.0), undersides z 1.95..2.1;
// organisers' scan low discs at raw (4.25, -2.3) and (4.3, 0.9). Video 12..13 s: black drum, perforated face.
// Full-model ray fit: the two capture 2 sees are at (0.97, -2.16) and (0.91, 1.0), radius 0.44, underside ~1.88.
const DIFFUSERS = [[0.97, -2.16], [0.91, 1.0], [4.25, -2.3], [4.3, 0.9]];
const DIFF = { r: 0.44, bottom: 1.88, h: 0.30 };
// Wire tray beside duct B (frame 745, LiDAR residual band x 0.6..0.75, z 2.4..2.5).
const TRAY = { x: 0.97, z: 2.405, w: 0.40, h: 0.06 };  // full-model ray fit: x 0.97, z 2.405, width 0.43
// Lighting tracks along y and their LED pendants. Rows at x: 0.5 (capture 2 bright cluster x 0.40..0.64,
// y 0.04..0.95, z 1.94), 1.6 (bright blobs x 1.3..1.9, y -0.77..0, z 1.86), 2.45 (blobs x 2.1..2.7, y -0.76..0.45);
// -0.9 and 3.6, 4.6 continue the ~1 m pitch (video 13 s: a track with a pendant near the window wall); inference.
const TRACK_X = [-1.37, 0.52, 1.6, 2.5, 3.6, 4.6];  // full-model ray fit: x -1.37 (window-wall track), 0.52
const TRACK_Z = 2.35;           // track underside (inference: between the duct undersides 2.17..2.25 and the slab)
const LED = { len: 1.2, w: 0.06, h: 0.06, bottom: 1.94 };  // capture 2: emitter undersides z 1.86..1.99
// Two fittings per bay, centred 0.75 m either side of the bay centre (frames 760..770: dashes with gaps).
const BAYS = [-5.211, -2.211, 0.834, 3.834, 6.834];
// Spot lamps: [x, y, aim x, aim y, aim z]. Wall washers: far wall pools at y 0.85 (partition x 5.95) and y -2.6
// (deeper wall x 7.04), centred ~1.1 m above the table (frame 768 rectified on the wall); window wall: pools above
// the piers (video 4..6 s, capture 2 frames 352..452). Others by the same period (inference).
const SPOTS = [
  ...[-6.666, -3.741, -0.666, 2.334, 5.334].map((y) => [-1.37, y, ROOM.wallX, y, 1.2]),
  [4.6, 0.85, ROOM.x1, 0.85, 1.1], [4.6, 3.85, ROOM.x1, 3.85, 1.1],
  [4.6, -2.6, ROOM.x2, -2.6, 1.1], [4.6, -5.6, ROOM.x2, -5.6, 1.1],
];
const SPOT = { cone: 0.42, penumbra: 0.7, kelvin: 3000 };  // pools ~1.6 m wide at ~1.5 m throw; warm (frame 768)

export async function build({ group }) {
  const mats = {
    beam: new THREE.MeshStandardNodeMaterial({ color: srgb(59, 65, 57), roughness: 0.6, metalness: 0.2 }),   // capture 2 green points
    duct: new THREE.MeshStandardNodeMaterial({ color: srgb(194, 164, 132), roughness: 0.95 }),             // capture 2 cream points
    black: new THREE.MeshStandardNodeMaterial({ color: srgb(30, 30, 30), roughness: 0.55, metalness: 0.3 }), // capture 2 darkest class
    tray: new THREE.MeshStandardNodeMaterial({ color: srgb(150, 152, 150), roughness: 0.4, metalness: 0.8 }), // frame 745 (estimate)
    housing: new THREE.MeshStandardNodeMaterial({ color: srgb(200, 200, 198), roughness: 0.4, metalness: 0.4 }), // frames 760..770 (estimate)
    wire: new THREE.MeshStandardNodeMaterial({ color: srgb(120, 120, 120), roughness: 0.5, metalness: 0.8 }),
  };
  const emitter = new THREE.MeshStandardNodeMaterial({ color: 0x000000, emissive: 0xffffff, emissiveIntensity: 6 });
  const lensMat = new THREE.MeshStandardNodeMaterial({ color: 0x000000, emissive: kelvin(SPOT.kelvin), emissiveIntensity: 20 });
  const add = (m, name) => { m.name = name; m.castShadow = m.receiveShadow = true; group.add(m); return m; };

  for (const y of BEAM_Y) {
    const x1 = y < ROOM.partition[0] ? ROOM.x2 : ROOM.x1;
    add(box(x1 - ROOM.wallX, BEAM.w, SLAB - BEAM.bottom, mats.beam, (x1 + ROOM.wallX) / 2, y, (SLAB + BEAM.bottom) / 2), 'beam');
  }
  for (const [x, z, r, a, b] of DUCTS) {
    const g = new THREE.Group();
    const body = new THREE.Mesh(new THREE.CylinderGeometry(r, r, b - a, 32), mats.duct);  // cylinder axis = y
    body.position.set(x, (a + b) / 2, z);
    g.add(body);
    if (b < ROOM.y1 - 0.1) {
      const cap = new THREE.Mesh(new THREE.SphereGeometry(r, 32, 16, 0, Math.PI * 2, 0, Math.PI / 2), mats.duct);
      cap.position.set(x, b, z);
      g.add(cap);
    }
    g.traverse((m) => { if (m.isMesh) m.castShadow = m.receiveShadow = true; });
    add(g, 'duct');
  }
  for (const [x, y] of DIFFUSERS) {
    const g = new THREE.Group();
    const drum = new THREE.Mesh(new THREE.CylinderGeometry(DIFF.r, DIFF.r, DIFF.h, 48), mats.black);
    drum.rotation.x = Math.PI / 2;
    drum.position.set(x, y, DIFF.bottom + DIFF.h / 2);
    const neck = new THREE.Mesh(new THREE.CylinderGeometry(0.2, 0.2, SLAB - DIFF.bottom - DIFF.h, 24), mats.black);
    neck.rotation.x = Math.PI / 2;
    neck.position.set(x, y, (SLAB + DIFF.bottom + DIFF.h) / 2);
    g.add(drum, neck);
    add(g, 'diffuser');
  }
  add(box(TRAY.w, ROOM.y1 - ROOM.y0, TRAY.h, mats.tray, TRAY.x, (ROOM.y0 + ROOM.y1) / 2, TRAY.z), 'tray');

  const fittings = [];
  for (const x of TRACK_X) {
    add(box(0.035, ROOM.y1 - ROOM.y0, 0.035, mats.black, x, (ROOM.y0 + ROOM.y1) / 2, TRACK_Z + 0.0175), 'track');
    for (const c of BAYS) for (const y of [c - 0.75, c + 0.75]) {
      if (y - LED.len / 2 < ROOM.y0 || y + LED.len / 2 > ROOM.y1) continue;
      const g = new THREE.Group();
      g.add(box(LED.w, LED.len, LED.h, mats.housing, x, y, LED.bottom + LED.h / 2, 'ledHousing'));
      const face = new THREE.Mesh(new THREE.PlaneGeometry(LED.w - 0.012, LED.len - 0.01), emitter);
      face.rotation.x = Math.PI;  // faces down
      face.position.set(x, y, LED.bottom - 0.001);
      g.add(face);
      for (const s of [-0.45, 0.45]) {
        const w = new THREE.Mesh(new THREE.CylinderGeometry(0.0015, 0.0015, TRACK_Z - LED.bottom - LED.h, 4), mats.wire);
        w.rotation.x = Math.PI / 2;
        w.position.set(x, y + s * LED.len, (TRACK_Z + LED.bottom + LED.h) / 2);
        g.add(w);
      }
      add(g, 'ledFitting');
      fittings.push([x, y]);
    }
  }
  const rects = fittings.map(([x, y]) => {
    const l = new THREE.RectAreaLight(0xffffff, 10, LED.w, LED.len);
    l.position.set(x, y, LED.bottom - 0.002);
    // three.js area lights emit along their local -z, which in the venue's z-up frame is straight down
    group.add(l);
    return l;
  });

  const spots = SPOTS.map(([x, y, ax, ay, az]) => {
    const g = new THREE.Group();
    const dir = new THREE.Vector3(ax - x, ay - y, az - TRACK_Z).normalize();
    const can = new THREE.Mesh(new THREE.CylinderGeometry(0.045, 0.045, 0.15, 24), mats.black);
    can.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir);
    const p = new THREE.Vector3(x, y, TRACK_Z - 0.09).addScaledVector(dir, 0.05);
    can.position.copy(p);
    const stem = new THREE.Mesh(new THREE.CylinderGeometry(0.012, 0.012, 0.07, 8), mats.black);
    stem.rotation.x = Math.PI / 2;
    stem.position.set(x, y, TRACK_Z - 0.035);
    const lens = new THREE.Mesh(new THREE.CircleGeometry(0.038, 24), lensMat);
    lens.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), dir);
    lens.position.copy(p).addScaledVector(dir, 0.0755);
    g.add(can, stem, lens);
    add(g, 'spot');
    const l = new THREE.SpotLight(kelvin(SPOT.kelvin), 1, 12, SPOT.cone, SPOT.penumbra, 2);
    l.position.copy(p).addScaledVector(dir, 0.08);
    l.target.position.set(ax, ay, az);
    group.add(l, l.target);
    return l;
  });

  return {
    setParams(p) {
      const on = p.background === 1 && p.ceiling > 0;
      const c = kelvin(p.ceilingKelvin);
      emitter.emissive.copy(c);
      emitter.emissiveIntensity = 6 * p.ceiling;
      for (const l of rects) { l.intensity = 10 * p.ceiling; l.color.copy(c); l.visible = on; }
      lensMat.emissiveIntensity = 20 * p.ceiling;
      for (const l of spots) { l.intensity = 40 * p.ceiling; l.visible = on; }
    },
  };
}

// For the lighting agent: every ceiling light in world coordinates.
export const CEILING_LIGHTS = { LED, TRACK_X, BAYS, SPOTS, SPOT };
