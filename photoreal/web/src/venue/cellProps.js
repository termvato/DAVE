import * as THREE from 'three/webgpu';
import { texture, uv, vec2, vec3 } from 'three/tsl';
import { ORG, o, METRIC_FLOOR, ROOM, box, OAK, placed, cyl, mulberry } from './common.js';

// Around the cell: camera tripods (tall and mini) with the Orbbec cameras; later cables, power strip, pendant, cups, floor tape.
export async function build({ sim, group }) {
  const F = ROOM.floor;
  for (const name of ['left', 'right']) group.add(tripod(sim.cameras[name], name === 'left' ? 0 : F, 1.07));
  return {};
}

// Tall tripods stand on the floor beyond the table's far edge with the camera on a short arm reaching over
// the table (capture frames); mini tripods stand on the table under the camera.
function tripod(cam, baseZ, tableEdgeX) {
  const g = new THREE.Group();
  g.name = 'tripod';
  const black = new THREE.MeshStandardNodeMaterial({ color: 0x141415, roughness: 0.45, metalness: 0.4 });
  const p = cam.position.clone();
  const tall = baseZ < -0.1;
  const rod = (from, to, r) => {
    const d = new THREE.Vector3().subVectors(to, from);
    const m = new THREE.Mesh(new THREE.CylinderGeometry(r, r, d.length(), 10), black);
    m.position.copy(from).addScaledVector(d, 0.5);
    m.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), d.clone().normalize());
    m.castShadow = true;
    return m;
  };
  const head = new THREE.Vector3(p.x, p.y, p.z - 0.035);  // ball head under the camera
  // Tall tripod: apex and feet triangulated in LiDAR capture frames 0 and 120 (3 to 4 mm ray agreement);
  // the column rises from the apex to the camera head. Mini tripod: a small three-leg stand under the head.
  // (values from the first registration, converted to the metric one: /1.0842 about the origin, +0.08 m in y)
  const m = (x, y, z) => new THREE.Vector3(x / 1.0842, y / 1.0842 + 0.08, z / 1.0842);
  const apex = tall ? m(1.225, -0.334, 0.07) : new THREE.Vector3(head.x, head.y, baseZ + 0.06);
  const feet = tall ? [[1.566, -0.357], [1.072, -0.635], [1.062, -0.006]].map(([x, y]) => { const v = m(x, y, 0); v.z = baseZ; return v; })
    : [0, 1, 2].map((i) => new THREE.Vector3(head.x + 0.08 * Math.cos(i * 2.094 + 0.4), head.y + 0.08 * Math.sin(i * 2.094 + 0.4), baseZ));
  const rad = tall ? 0.011 : 0.005;
  g.add(rod(apex, head, rad * 1.6));
  for (const f of feet) g.add(rod(apex, f, rad));
  // Orbbec Gemini 336 body: 124 x 29 x 26 mm bar, long axis along the camera x.
  const body = new THREE.Mesh(new THREE.BoxGeometry(0.124, 0.029, 0.026), new THREE.MeshPhysicalNodeMaterial({ color: 0x2d2e31, roughness: 0.35, clearcoat: 0.5 }));
  body.position.copy(p).add(new THREE.Vector3(0, 0, 0.014).applyQuaternion(cam.quaternion));
  body.quaternion.copy(cam.quaternion);
  body.castShadow = true;
  g.add(body);
  return g;
}
