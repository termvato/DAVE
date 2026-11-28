import * as THREE from 'three/webgpu';
import { texture, uv, vec2, vec3 } from 'three/tsl';
import { ORG, o, METRIC_FLOOR, ROOM, box, OAK, placed, cyl, mulberry } from './common.js';

// Furniture: TV on its easel, work tables with laptops and cups, chairs, bar stools, speaker.
// org floor plan: black-clothed work tables (centre x, centre y, length along x, depth along y)
const WORK_TABLES = [[0.75, 3.05, 1.7, 0.75], [3.65, 3.0, 1.6, 0.8], [3.85, 0.75, 1.6, 0.85], [3.95, -1.1, 1.7, 0.9], [0.95, -3.0, 1.8, 0.8], [3.95, -3.0, 1.7, 0.8]].map((t) => t.map(o));

export async function build({ group }) {
  const F = ROOM.floor;
  group.add(tvOnEasel(-1.18, -3.1, F, 0.28, 0.70 - F));  // LiDAR: screen from (-1.35, -2.5) to (-1.0, -3.7), 0.35..1.05 above the table
  group.add(chair(o(-0.25), o(-2.8), F, 2.6));            // left frame u 70..110, v 140..180
  const rw = mulberry(21);
  for (const [tx, ty, tl, td] of WORK_TABLES) {
    group.add(workTable(tx, ty, tl, td, F, rw));
    for (const side of [-1, 1]) for (let k = 0; k < 2; k++)
      group.add(darkChair(tx + (k - 0.5) * tl * 0.5 + 0.1 * (rw() - 0.5), ty + side * (td / 2 + 0.3 + 0.1 * rw()), F, side > 0 ? -Math.PI / 2 + 0.3 * (rw() - 0.5) : Math.PI / 2 + 0.3 * (rw() - 0.5)));
  }
  group.add(barStool(-1.5, -1.6, F));                 // left frame u 300..325; LiDAR leg cluster (-1.42, -1.70)
  group.add(barStool(-1.40, 2.28, F));                // LiDAR: round seat r 0.14 at 0.75 m, (-1.40, 2.28)
  group.add(speaker(-0.98, 2.15, F, -0.91, 2.22));    // LiDAR: black box x -1.25..-0.79, y 2.03..2.33; column at (-0.91, 2.22)
  group.add(chair(-1.03, -0.33, F, 0));               // LiDAR: oak seat 0.45 m high at x -1.12..-0.92, y -0.56..-0.10
  return {};
}

// Black 65 inch display on a wooden easel stand (video frame at 16 s).
function tvOnEasel(x, y, F, yaw, screenZ) {
  const g = new THREE.Group();
  g.name = 'tvOnEasel';
  const black = new THREE.MeshPhysicalNodeMaterial({ color: 0x08080a, roughness: 0.3, metalness: 0.2 });  // switched-off screen
  const wood = OAK();
  const screen = new THREE.Mesh(new THREE.BoxGeometry(0.04, 1.40, 0.72), black);
  screen.position.set(0, 0, screenZ);
  g.add(screen);
  for (const sy of [-0.45, 0.45]) {
    const leg = new THREE.Mesh(new THREE.BoxGeometry(0.035, 0.05, 2.0), wood);
    leg.position.set(-0.08, sy, (screenZ + 0.45) / 2);
    leg.scale.z = (screenZ + 0.45) / 2.0;
    leg.rotation.y = -0.08;
    g.add(leg);
  }
  const back = new THREE.Mesh(new THREE.BoxGeometry(0.035, 0.05, 1.9), wood);
  back.position.set(0.35, 0, 0.93);
  back.rotation.y = 0.35;
  g.add(back);
  const shelf = new THREE.Mesh(new THREE.BoxGeometry(0.22, 1.0, 0.025), wood);
  shelf.position.set(-0.02, 0, screenZ - 0.42);
  g.add(shelf);
  return placed(g, x, y, F, yaw);
}

// Oak dining chair: tapered legs, rear legs continuing up as back posts, a curved top rail (video, left frame).
function chair(x, y, F, yaw) {
  const g = new THREE.Group();
  g.name = 'chair';
  const wood = OAK();
  const rod = (from, to, r) => {
    const d = new THREE.Vector3().subVectors(to, from);
    const m = new THREE.Mesh(new THREE.CylinderGeometry(r * 0.85, r, d.length(), 10), wood);
    m.position.copy(from).addScaledVector(d, 0.5);
    m.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), d.normalize());
    return m;
  };
  for (const ly of [-0.2, 0.2]) {
    g.add(rod(new THREE.Vector3(0.21, ly, 0), new THREE.Vector3(0.2, ly, 0.45), 0.016));            // front leg
    g.add(rod(new THREE.Vector3(-0.23, ly * 1.05, 0), new THREE.Vector3(-0.2, ly, 0.85), 0.016));  // rear leg and post
  }
  const seat = new THREE.Mesh(new THREE.BoxGeometry(0.45, 0.44, 0.022), wood);
  seat.position.z = 0.46;
  g.add(seat);
  const arc = new THREE.CatmullRomCurve3([[-0.2, -0.21, 0.8], [-0.25, -0.1, 0.82], [-0.26, 0, 0.82], [-0.25, 0.1, 0.82], [-0.2, 0.21, 0.8]].map((v) => new THREE.Vector3(...v)));
  g.add(new THREE.Mesh(new THREE.TubeGeometry(arc, 20, 0.022, 8), wood));
  return placed(g, x, y, F, yaw);
}

// Work table with a black tablecloth to the floor; laptops, cups and cans on it (video).
function workTable(x, y, l, d, F, r) {
  const g = new THREE.Group();
  g.name = 'workTable';
  const cloth = new THREE.MeshPhysicalNodeMaterial({ color: 0x0c0c0d, roughness: 0.95, sheen: 0.6, sheenRoughness: 0.5, sheenColor: 0x444444 });
  const h = 0.75;
  const top = new THREE.Mesh(new THREE.BoxGeometry(l + 0.04, d + 0.04, 0.02), cloth);
  top.position.z = h;
  g.add(top);
  // Skirt: a slightly flared, gently wavy drape.
  const skirt = new THREE.CylinderGeometry(1, 1.04, h - 0.01, 4, 6, true, Math.PI / 4).rotateX(Math.PI / 2);
  const sp = skirt.attributes.position;
  for (let i = 0; i < sp.count; i++) {
    const a = Math.atan2(sp.getY(i), sp.getX(i)), z = sp.getZ(i);
    const wave = 1 + 0.012 * Math.sin(a * 23) * (0.5 - z / h);
    sp.setXYZ(i, sp.getX(i) * wave, sp.getY(i) * wave, z);
  }
  skirt.computeVertexNormals();
  const sk = new THREE.Mesh(skirt, cloth);
  sk.material.side = THREE.DoubleSide;
  sk.scale.set((l + 0.04) / Math.SQRT2, (d + 0.04) / Math.SQRT2, 1);
  sk.position.z = h / 2;
  g.add(sk);
  const n = 1 + Math.floor(3 * r());
  for (let i = 0; i < n; i++) {
    const lx = (i + 0.5) / n * l - l / 2, side = r() < 0.5 ? -1 : 1;
    g.add(laptop(lx, side * d * 0.22, h + 0.01, side > 0 ? Math.PI : 0, r));
    const cup = cyl(0.035, 0.04, 0.1, new THREE.MeshStandardNodeMaterial({ color: r() < 0.5 ? 0xf2f0ea : 0xc33b2b, roughness: 0.5 }), 16);
    cup.position.set(lx + 0.3, side * d * 0.3, h + 0.06);
    g.add(cup);
  }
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

// Walnut chair with a dark grey upholstered seat, at the work tables (video).
function darkChair(x, y, F, yaw) {
  const g = new THREE.Group();
  g.name = 'darkChair';
  const walnut = new THREE.MeshPhysicalNodeMaterial({ color: 0x3b2618, roughness: 0.5, clearcoat: 0.3 });
  const fabric = new THREE.MeshPhysicalNodeMaterial({ color: 0x3d3e40, roughness: 0.95, sheen: 0.5, sheenColor: 0x777777 });
  for (const [lx, ly] of [[0.19, -0.19], [0.19, 0.19]]) {
    const leg = cyl(0.018, 0.014, 0.45, walnut, 10);
    leg.position.set(lx, ly, 0.225);
    g.add(leg);
  }
  for (const ly of [-0.19, 0.19]) {
    const post = new THREE.Mesh(new THREE.CylinderGeometry(0.014, 0.018, 0.82, 10), walnut);
    post.position.set(-0.2, ly, 0.41);
    post.rotation.set(Math.PI / 2, 0, 0);
    post.rotation.y = 0.12;
    g.add(post);
  }
  const seat = new THREE.Mesh(new THREE.BoxGeometry(0.44, 0.44, 0.05), fabric);
  seat.position.z = 0.47;
  const back = new THREE.Mesh(new THREE.BoxGeometry(0.03, 0.4, 0.16), walnut);
  back.position.set(-0.24, 0, 0.74);
  back.rotation.y = 0.12;
  g.add(seat, back);
  return placed(g, x, y, F, yaw);
}

// Bar stool: oak legs, round seat, black footring (video, in front of the windows).
function barStool(x, y, F) {
  const g = new THREE.Group();
  g.name = 'barStool';
  const wood = OAK();
  for (let i = 0; i < 4; i++) {
    const a = i * Math.PI / 2 + Math.PI / 4;
    const leg = cyl(0.015, 0.013, 0.75, wood, 10);
    leg.position.set(0.15 * Math.cos(a), 0.15 * Math.sin(a), 0.375);
    leg.rotation.set(Math.PI / 2 + 0.08 * Math.sin(a), 0, 0);
    g.add(leg);
  }
  const seat = cyl(0.18, 0.18, 0.03, wood, 32);
  seat.position.z = 0.75;
  g.add(seat);
  const ring = new THREE.Mesh(new THREE.TorusGeometry(0.17, 0.007, 8, 32), new THREE.MeshStandardNodeMaterial({ color: 0x111111, metalness: 0.7, roughness: 0.4 }));
  ring.position.z = 0.28;
  g.add(ring);
  return placed(g, x, y, F);
}

// Black column speaker on a subwoofer base (video).
function speaker(x, y, F, colX = x, colY = y) {
  const g = new THREE.Group();
  g.name = 'speaker';
  const mat = new THREE.MeshStandardNodeMaterial({ color: 0x151516, roughness: 0.6 });
  const sub = new THREE.Mesh(new THREE.BoxGeometry(0.33, 0.33, 0.6), mat);
  sub.scale.set(1.35, 1.0, 1.0);  // LiDAR: 0.46 m across
  sub.position.z = 0.3;
  const col = new THREE.Mesh(new THREE.BoxGeometry(0.07, 0.09, 1.3), mat);
  col.position.set(colX - x, colY - y, 1.25);  // column to about 1.9 m (frames)
  g.add(sub, col);
  return placed(g, x, y, F);
}
