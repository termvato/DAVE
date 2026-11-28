import * as THREE from 'three/webgpu';
import { texture, uv, vec2, vec3 } from 'three/tsl';

// Shared by the venue modules: metric-frame constants, the room's measured shell, small helpers.
// Metric frame. The organisers' room scans are about 8 % oversized (audit: table, fixture footprint and board all
// 4 to 9 % over; our LiDAR is metric), so every position read off their scans is scaled by ORG about the world
// origin. Positions from our LiDAR (captures 1 and 2) use their metric registrations.
export const ORG = 1 / 1.0842;
export const o = (v) => v * ORG;
export const METRIC_FLOOR = -0.738;   // LiDAR: floor 0.738 m below the table top (median of floor points)

// Room shell (owned by venue/shell.js; read by the other modules).
export const ROOM = {
  floor: METRIC_FLOOR,
  ceiling: 2.65,        // capture 2: ceiling slab underside 2.65 m above the table top
  wallX: -1.63,         // captures 1 and 2: window wall plane
  wallT: 0.25,
  x1: o(6.42),          // org floor plan: floor reaches x 6.42 (scan units)
  y0: o(-7.0), y1: o(7.56),  // org floor plan: floor from y -7.0 to 7.56 (scan units)
  sill: 0.42, head: 2.42,
  // capture 2: window reveals at y 0.28/1.39 and -2.74/-1.63, repeating every 3.02 m
  windows: [[-5.76, -4.65], [-2.74, -1.63], [0.28, 1.39], [3.30, 4.41]],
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
