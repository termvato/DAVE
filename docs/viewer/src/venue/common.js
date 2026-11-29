import * as THREE from 'three/webgpu';
import { texture, uv, vec2, vec3 } from 'three/tsl';

// Shared by the venue modules: metric-frame constants, the room's measured shell, small helpers.
// Metric frame. Positions from our LiDAR (captures 1 and 2) use their metric registrations; anything capture 2
// covers is placed from capture 2 directly. The organisers' room scan is oversized: a fit of it to capture 2
// (photoreal/fit_org_scan.py, measured/org_scan_to_metric.json) gives a best single scale of 0.958 about the world
// origin on all overlap (per axis x 0.945, y 0.959, z 0.987; 0.971 on static structure above the table), with large
// residuals (median 0.35..0.46 m), so ORG is uncertain by a few percent. Use o() only outside capture 2's reach, and
// there prefer a local fit to nearby structure both scans see. (Earlier value 1/1.0842 = 0.922 came from cell
// objects in the audit.)
export const ORG = 0.958;
export const o = (v) => v * ORG;
export const METRIC_FLOOR = -0.738;   // LiDAR: floor 0.738 m below the table top (median of floor points)

// Room shell (owned by venue/shell.js; read by the other modules).
// All values from capture 2 (metric LiDAR, back-projected depth frames, confidence 2) unless noted. The organisers'
// scan is too distorted beyond the cell to place walls (its partition lands at x 5.3, capture 2 sees it at 5.95).
export const ROOM = {
  floor: METRIC_FLOOR,
  ceiling: 2.645,       // slab underside: median of 55k points between z 2.5 and 2.8
  wallX: -1.62,         // window wall room face: median x of 714k points between windows 2 and 3 (y -1.4..-0.2)
  wallT: 0.30,          // to the outer face, just behind the frames (reveal points reach x -1.95)
  glassX: -1.90,        // glass plane: 79k points at x -1.88 (window 2), 3.6k at -1.92 (window 3)
  x1: 5.95,             // partition (far wall) face: median of 177k points, seen y -0.55..5.75
  x2: 7.04,             // deeper wall beyond the partition's south end: median of 18k points, seen y -0.6..-8.0
  partition: [-0.55, 5.75],  // partition span in y; return wall at y -0.55 from x1 to x2
  // North of the partition the room runs on east as a deep open area (capture 2 frame 920 and the venue video show
  // it continuing far, with glazing at its end); its walls were not measured: x3 is an inference.
  x3: 10.0,
  // Room ends in y (inference): just past the farthest LiDAR returns along the room (capture 2 rays reach y 11.2
  // north of the partition and y -10.2 along the deeper wall; frame 920 shows the room running on far past the
  // partition's north end). Neither end wall was seen.
  y0: -10.4, y1: 11.4,
  pier: [-1.26, -3.90, -3.53],  // pier on the window wall: front face x, y south face (unseen, ~0.37 wide), y north face
  downstand: [-5.95, 1.73],     // beam across the room: north face y, underside z (points x -1.6..-1.0 and 1.2..1.8)
  sill: 0.39,           // sill top z -0.35 (0.39 above the floor): point peaks at z -0.36 in windows 2 and 3
  head: 2.58,           // window head z 1.84: wall points resume at z 1.85 above windows 2 and 3
  // Reveals measured at y -2.705/-1.615 and 0.295/1.385 (one more at 4.395): 1.09 m openings every 3.00 m.
  // The others are placed by that period (window 4's north reveal checked; the rest not seen clearly).
  windows: [[-8.705, -7.615], [-5.705, -4.615], [-2.705, -1.615], [0.295, 1.385], [3.295, 4.385], [6.295, 7.385],
    [9.295, 10.385]],
};

export function box(w, d, h, mat, x, y, z, name = 'wall') {
  const m = new THREE.Mesh(new THREE.BoxGeometry(w, d, h), mat);
  m.name = name;
  m.position.set(x, y, z);
  m.castShadow = m.receiveShadow = true;
  return m;
}

export const OAK = () => new THREE.MeshPhysicalNodeMaterial({ color: 0xc8955c, roughness: 0.5, clearcoat: 0.25 });

export function placed(g, x, y, z, yaw = 0) {
  g.position.set(x, y, z);
  g.rotation.z = yaw;
  g.traverse((o) => { if (o.isMesh) o.castShadow = o.receiveShadow = true; });
  return g;
}

export function cyl(r0, r1, h, mat, seg = 24) {
  const m = new THREE.Mesh(new THREE.CylinderGeometry(r1, r0, h, seg), mat);
  m.rotation.x = Math.PI / 2;  // along z
  return m;
}

export function mulberry(a) {
  return () => { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
}
