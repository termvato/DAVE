import * as THREE from 'three/webgpu';
import { texture, uv, vec2, vec3 } from 'three/tsl';
import { ORG, o, METRIC_FLOOR, ROOM, box, OAK, placed, cyl, mulberry } from './common.js';

// The robot cell table at its LiDAR size (top, apron, corner legs) and the side table at its near end.
export async function build({ sim, group }) {
  const F = ROOM.floor;
  // LiDAR top surface (normals up, metric): x 0.07..1.07, y -1.04..1.29 (2.33 m, as the LiDAR fit).
  const TOP = { x0: 0.07, x1: 1.07, len: 2.33, cy: 0.125, thick: 0.05 };
  const simTable = sim.scene.getObjectByName('table');
  const top = new THREE.Mesh(new THREE.BoxGeometry(TOP.x1 - TOP.x0, TOP.len, TOP.thick), simTable.material);
  top.position.set((TOP.x0 + TOP.x1) / 2, TOP.cy, -TOP.thick / 2);
  top.castShadow = top.receiveShadow = true;
  top.name = 'table';
  group.add(top);
  const apronMat = new THREE.MeshPhysicalNodeMaterial({ color: 0x2a1f19, roughness: 0.5, clearcoat: 0.3 });
  group.add(box(TOP.x1 - TOP.x0 - 0.12, TOP.len - 0.12, 0.09, apronMat, (TOP.x0 + TOP.x1) / 2, TOP.cy, -TOP.thick - 0.045, 'table'));
  const legMat = new THREE.MeshPhysicalNodeMaterial({ color: 0x2a1f19, roughness: 0.45, clearcoat: 0.4 });
  const lx = (TOP.x1 - TOP.x0) / 2, ly = TOP.len / 2, legH = -TOP.thick - F, s = 0.09;
  for (const sx of [-1, 1]) for (const sy of [-1, 1])
    group.add(box(s, s, legH, legMat, (TOP.x0 + TOP.x1) / 2 + sx * (lx - s / 2), TOP.cy + sy * (ly - s / 2), F + legH / 2, 'table'));
  const organiserLegs = [0, 1, 2, 3].map((i) => sim.scene.getObjectByName(`table_leg${i}`));
  group.add(sideTable(0.68, -1.33, F));  // LiDAR: laptop at table height at x 0.44..0.94, y -1.54..-1.27
  return {
    setParams(p) {
      const on = p.background === 1;
      for (const l of organiserLegs) l.visible = !on;
      simTable.visible = !on;
    },
  };
}

// Small table pushed against the robot table's near end, carrying the laptop (LiDAR + capture frame 0).
function sideTable(x, y, F) {
  const g = new THREE.Group();
  g.name = 'sideTable';
  const wood = new THREE.MeshPhysicalNodeMaterial({ color: 0x2a1f19, roughness: 0.45, clearcoat: 0.4 });
  const h = -F;  // top flush with the robot table
  const top = new THREE.Mesh(new THREE.BoxGeometry(0.7, 0.55, 0.04), wood);
  top.position.z = h - 0.02;
  g.add(top);
  for (const [lx, ly] of [[-0.31, -0.24], [0.31, -0.24], [-0.31, 0.24], [0.31, 0.24]]) {
    const leg = new THREE.Mesh(new THREE.BoxGeometry(0.05, 0.05, h - 0.04), wood);
    leg.position.set(lx, ly, (h - 0.04) / 2);
    g.add(leg);
  }
  g.add(laptop(0.0, 0.02, h, Math.PI / 2, mulberry(3)));
  const cup = cyl(0.035, 0.042, 0.1, new THREE.MeshStandardNodeMaterial({ color: 0xf4f2ec, roughness: 0.6 }), 16);
  cup.position.set(-0.22, 0.18, h + 0.05);
  g.add(cup);
  return placed(g, x, y, F);
}

function laptop(x, y, z, yaw, r) {
  const g = new THREE.Group();
  g.name = 'laptop';
  const alu = new THREE.MeshPhysicalNodeMaterial({ color: r() < 0.6 ? 0xb9bcc1 : 0x3a3b3f, metalness: 0.9, roughness: 0.35 });
  const base = new THREE.Mesh(new THREE.BoxGeometry(0.31, 0.22, 0.012), alu);
  base.position.z = 0.006;
  const lid = new THREE.Group();
  const shell = new THREE.Mesh(new THREE.BoxGeometry(0.31, 0.008, 0.21), alu);
  shell.position.set(0, 0, 0.105);
  const screen = new THREE.Mesh(new THREE.PlaneGeometry(0.28, 0.18), new THREE.MeshStandardNodeMaterial({ color: 0x0a0a0a, emissive: [0x8fb4ff, 0xf3f3f3, 0x2a3140][Math.floor(3 * r())], emissiveIntensity: 0.6 }));
  screen.rotation.x = Math.PI / 2;
  screen.position.set(0, -0.0045, 0.105);
  lid.add(shell, screen);
  lid.position.y = 0.11;
  lid.rotation.x = -0.25;
  g.add(base, lid);
  return placed(g, x, y, z, yaw);
}
