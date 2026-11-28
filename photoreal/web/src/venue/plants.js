import * as THREE from 'three/webgpu';
import { texture, uv, vec2, vec3 } from 'three/tsl';
import { ORG, o, METRIC_FLOOR, ROOM, box, OAK, placed, cyl, mulberry } from './common.js';

// Plants: kentia palms, bird of paradise, Christmas tree.
export async function build({ group }) {
  const F = ROOM.floor;
  const tree = christmasTree(-0.35, -4.2, F);  // LiDAR: tall foliage x -1.1..0.27, y -4.47..-3.92
  group.add(tree.group);
  group.add(palm(-1.24, 1.77, F, 3, 1.9, 0.75));      // LiDAR: beige pot r 0.2 at (-1.24, 1.77); frames: kentia about 1.9 m tall
  group.add(palm(-1.45, 2.75, F, 9, 1.8, 0.7));       // frames: second kentia right of the speaker, by the window
  group.add(birdOfParadise(-1.3, 3.15, F));           // frames: large banana-like leaves beyond the second palm
  group.add(palm(o(-1.4), o(5.6), F, 4));             // org floor plan: plant near the far window
  return { setParams() { tree.lights.emissiveIntensity = 3; } };
}

// Christmas tree: tiers of instanced branch cards, red and gold baubles, warm fairy lights (video).
function christmasTree(x, y, F) {
  const g = new THREE.Group();
  g.name = 'christmasTree';
  const r = mulberry(11);
  const needles = new THREE.MeshStandardNodeMaterial({ color: 0x1f3a22, roughness: 0.85, side: THREE.DoubleSide });
  const branchGeo = new THREE.ConeGeometry(0.06, 0.5, 5, 1, true).rotateZ(-Math.PI / 2).translate(0.25, 0, 0);
  const N = 2600, H = 2.3;
  const branches = new THREE.InstancedMesh(branchGeo, needles, N);
  const m = new THREE.Matrix4(), q = new THREE.Quaternion(), e = new THREE.Euler();
  for (let i = 0; i < N; i++) {
    const h = 0.35 + (H - 0.35) * Math.pow(r(), 0.8);
    const reach = 0.78 * (1 - (h - 0.35) / (H - 0.2)) + 0.05;
    e.set(0, -0.25 - 0.3 * r(), 2 * Math.PI * r());
    q.setFromEuler(e);
    m.compose(new THREE.Vector3(0, 0, h), q, new THREE.Vector3(reach / 0.5 * (0.7 + 0.3 * r()), 1, 1));
    branches.setMatrixAt(i, m);
  }
  g.add(branches);
  // Dense inner foliage: the real tree stops LiDAR rays at its outer branches (no gaps through to the wall).
  const core = new THREE.Mesh(new THREE.ConeGeometry(0.62, H - 0.5, 24, 1).rotateX(Math.PI / 2), new THREE.MeshStandardNodeMaterial({ color: 0x14281a, roughness: 0.95 }));
  core.position.z = 0.35 + (H - 0.5) / 2;
  g.add(core);
  const trunk = cyl(0.05, 0.03, H, new THREE.MeshStandardNodeMaterial({ color: 0x3b2a1c, roughness: 0.9 }));
  trunk.position.z = H / 2;
  g.add(trunk);
  const pot = cyl(0.28, 0.32, 0.35, new THREE.MeshStandardNodeMaterial({ color: 0xd9d2c5, roughness: 0.8 }));
  pot.position.z = 0.175;
  g.add(pot);
  const bauble = (color) => new THREE.MeshPhysicalNodeMaterial({ color, metalness: 0.8, roughness: 0.2 });
  const mats = [bauble(0xa01822), bauble(0xc9a24a)];
  const lights = new THREE.MeshStandardNodeMaterial({ color: 0x221100, emissive: 0xffc070, emissiveIntensity: 3 });
  const surface = (k) => { const h = 0.45 + (H - 0.6) * r(); const a = 2 * Math.PI * r(); const rad = (0.8 * (1 - (h - 0.35) / (H - 0.2)) + 0.03) * k; return [rad * Math.cos(a), rad * Math.sin(a), h]; };
  for (let i = 0; i < 40; i++) {
    const b = new THREE.Mesh(new THREE.SphereGeometry(0.035 + 0.02 * r(), 16, 12), mats[i % 2]);
    b.position.set(...surface(0.9));
    g.add(b);
  }
  const bulbs = new THREE.InstancedMesh(new THREE.SphereGeometry(0.008, 6, 4), lights, 260);
  for (let i = 0; i < bulbs.count; i++) { m.makeTranslation(...surface(0.95)); bulbs.setMatrixAt(i, m); }
  g.add(bulbs);
  return { group: placed(g, x, y, F), lights };
}

// Kentia palm in a round beige pot: arching fronds of instanced leaflets (video).
function palm(x, y, F, seed, top = 1.9, spread = 0.8) {  // top: canopy height above the floor; spread: canopy radius
  const g = new THREE.Group();
  g.name = 'palm';
  const r = mulberry(seed);
  const pot = cyl(0.2, 0.26, 0.42, new THREE.MeshStandardNodeMaterial({ color: 0xcdbca5, roughness: 0.85 }), 32);
  pot.position.z = 0.21;
  g.add(pot);
  const leafMat = new THREE.MeshPhysicalNodeMaterial({ color: 0x4a7a36, roughness: 0.45, sheen: 0.3, side: THREE.DoubleSide });
  const leafGeo = new THREE.PlaneGeometry(0.42, 0.018, 8, 1).translate(0.21, 0, 0);
  const lp = leafGeo.attributes.position;
  for (let i = 0; i < lp.count; i++) lp.setZ(i, -0.55 * lp.getX(i) * lp.getX(i));  // droop along the leaflet
  leafGeo.computeVertexNormals();
  const stemMat = new THREE.MeshStandardNodeMaterial({ color: 0x4a6a35, roughness: 0.7 });
  const fronds = 14, perSide = 30;
  const leaves = new THREE.InstancedMesh(leafGeo, leafMat, fronds * perSide * 2);
  const m = new THREE.Matrix4(), q = new THREE.Quaternion(), e = new THREE.Euler();
  let k = 0;
  for (let f = 0; f < fronds; f++) {
    const az = 2 * Math.PI * f / fronds + 0.3 * r(), lift = 1.3 + 1.0 * r(), len = (0.75 + 0.45 * r()) * spread / 0.8;
    const base = new THREE.Vector3(0, 0, 0.4);
    const pts = [];
    for (let i = 0; i <= 12; i++) {
      const t = i / 12, outward = 0.55 * len * t * t + 0.1 * len * t, up = (top - 0.42) * (1.6 * t - 0.5 * t * t) / 1.1 * (lift / 1.8);
      pts.push(new THREE.Vector3(base.x + outward * Math.cos(az), base.y + outward * Math.sin(az), base.z + 0.02 + up));  // stems rise from the pot
    }
    const curve = new THREE.CatmullRomCurve3(pts);
    g.add(new THREE.Mesh(new THREE.TubeGeometry(curve, 16, 0.006, 5), stemMat));
    for (let i = 0; i < perSide; i++) {
      const t = 0.45 + 0.55 * i / perSide;  // leaflets on the outer part of each frond
      const p = curve.getPoint(t), d = curve.getTangent(t);
      for (const side of [-1, 1]) {
        const yaw = Math.atan2(d.y, d.x) + side * (1.1 - 0.4 * t);
        e.set(0.35 * side + 0.3 * (r() - 0.5), 0.35 + 0.3 * t + 0.25 * (r() - 0.5), yaw + 0.25 * (r() - 0.5));
        q.setFromEuler(e);
        const sc = 0.45 + 0.75 * Math.sin(Math.PI * t) * (0.85 + 0.3 * r());
        m.compose(p, q, new THREE.Vector3(sc, 1, 1));
        leaves.setMatrixAt(k++, m);
      }
    }
  }
  g.add(leaves);
  return placed(g, x, y, F);
}

// Bird of paradise (Strelitzia): long stems with large paddle leaves (capture frames 640..700).
function birdOfParadise(x, y, F) {
  const g = new THREE.Group();
  g.name = 'birdOfParadise';
  const r = mulberry(17);
  const pot = cyl(0.22, 0.27, 0.45, new THREE.MeshStandardNodeMaterial({ color: 0xcdbca5, roughness: 0.85 }), 32);
  pot.position.z = 0.225;
  g.add(pot);
  const leafMat = new THREE.MeshPhysicalNodeMaterial({ color: 0x3e6b34, roughness: 0.5, sheen: 0.2, side: THREE.DoubleSide });
  const stemMat = new THREE.MeshStandardNodeMaterial({ color: 0x55703e, roughness: 0.7 });
  for (let i = 0; i < 9; i++) {
    const az = 2 * Math.PI * i / 9 + 0.4 * r(), h = 1.0 + 0.8 * r(), lean = 0.15 + 0.25 * r();
    const tip = new THREE.Vector3(lean * Math.cos(az), lean * Math.sin(az), 0.45 + h);
    const stem = new THREE.Mesh(new THREE.TubeGeometry(new THREE.LineCurve3(new THREE.Vector3(0, 0, 0.45), tip), 2, 0.012, 6), stemMat);
    g.add(stem);
    // Paddle leaf: an ellipse blade, slightly folded along its midrib, hanging off the stem tip.
    const L = 0.55 + 0.3 * r(), W = 0.16 + 0.06 * r();
    const blade = new THREE.PlaneGeometry(W, L, 4, 10);
    const bp = blade.attributes.position;
    for (let k = 0; k < bp.count; k++) {
      const u = bp.getX(k) / (W / 2), v = bp.getY(k) / L + 0.5;
      const width = Math.sin(Math.PI * Math.min(Math.max(v, 0), 1));
      bp.setXYZ(k, bp.getX(k) * width, bp.getY(k) + L / 2, 0.04 * Math.abs(u) * width - 0.12 * v * v);
    }
    blade.computeVertexNormals();
    const leaf = new THREE.Mesh(blade, leafMat);
    leaf.position.copy(tip);
    leaf.rotation.set(0.3 + 0.5 * r(), 0, az - Math.PI / 2);
    g.add(leaf);
  }
  return placed(g, x, y, F);
}
