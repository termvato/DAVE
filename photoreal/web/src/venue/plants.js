import * as THREE from 'three/webgpu';
import { ROOM, cyl, placed, mulberry } from './common.js';

// Plants built from real imagery (sources in assets/venue/real/plants/README.md; cut-out tool
// tmp/plants/scripts/cutout.py, tree cards and decorations tmp/plants/scripts/tree_decor.py):
// - kentia palm and bird of paradise: leaf cards (RGBA cut-outs of real fronds and blades from capture 1 frame 630
//   and capture 2 frame 216, alpha from the foliage mask against the wall and windows) on curved stems, real pot
//   and soil textures;
// - Christmas tree: whorls of real fir-foliage cards, baubles and fairy lights at the positions detected in two real
//   frames and projected onto the measured envelope; a dark core stops LiDAR rays like the dense real foliage.
// Positions and sizes: LiDAR depth picked at capture-frame pixels (capture 1 frame 615, capture 2 frames 180, 216,
// 495, 528, 582, 1122, 1137) and leaf tips intersected with the vertical plane through each pot.
const DIR = './assets/venue/real/plants/';

export async function build({ group }) {
  const F = ROOM.floor;
  const loader = new THREE.TextureLoader();
  const tex = async (name, srgb = true) => {
    const t = await loader.loadAsync(DIR + name);
    t.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
    t.anisotropy = 8;
    return t;
  };
  group.add(await kentia(-1.27, 1.84, F, tex));
  group.add(await birdOfParadise(-1.15, 2.83, F, tex));
  const tree = await christmasTree(-0.2, -4.2, F, tex);
  group.add(tree.group);
  group.add(giftBox(-0.45, -4.0, F));
  // Wreaths at the foot of the windows, against the glass (capture 2 frames 495 and 582: needles and berries at
  // x -1.75..-1.83, y -2.04..-2.33, z -0.32..0.0; frame 216: second wreath in the window at y 0.28..1.39).
  group.add(wreath(-1.78, -2.2, F + ROOM.sill + 0.19));
  group.add(wreath(-1.78, 0.68, F + ROOM.sill + 0.19));
  return { setParams() { tree.lights.emissiveIntensity = 1.6; } };
}

const mat = (color, o = {}) => new THREE.MeshStandardNodeMaterial({ color, roughness: 0.6, ...o });
const cardMat = (map, o = {}) => new THREE.MeshStandardNodeMaterial({ map, alphaTest: 0.6, side: THREE.DoubleSide, roughness: 0.55, ...o });

// Card for a cut-out leaf or frond: base at the origin, along +y (length 1, the texture's bottom row is the base),
// width = aspect, bent backwards along its length and folded along its midline (both in units of the length).
function cardGeometry(aspect, bend, fold) {
  const g = new THREE.PlaneGeometry(aspect, 1, 4, 10).translate(0, 0.5, 0);
  const p = g.attributes.position;
  for (let i = 0; i < p.count; i++) {
    const x = p.getX(i), y = p.getY(i);
    p.setZ(i, -bend * y * y + fold * Math.abs(x));
  }
  g.computeVertexNormals();
  return g;
}

// Unit leaflet along +x (length 1, half-width 1): lanceolate outline, folded along the midrib (V) and bent down
// along its length; the instance scale sets length, width and fold depth.
function leafletGeometry(seg = 7) {
  const pos = [], idx = [];
  for (let i = 0; i <= seg; i++) {
    const t = i / seg, w = Math.pow(Math.sin(Math.PI * Math.min(0.06 + t, 1)), 0.7) * (1 - 0.3 * t);
    for (const s of [-1, 0, 1]) pos.push(t, s * w, (s === 0 ? 0 : 0.4 * w) - 7 * t * t);
  }
  for (let i = 0; i < seg; i++) {
    const a = 3 * i;
    idx.push(a, a + 3, a + 1, a + 1, a + 3, a + 4, a + 1, a + 4, a + 2, a + 2, a + 4, a + 5);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setIndex(idx);
  g.computeVertexNormals();
  return g;
}

// Instances split over several materials (shade variants; the path tracer reads material colours only).
function instanced(geo, mats, matrices, pick) {
  const buckets = mats.map(() => []);
  matrices.forEach((m, i) => buckets[pick(i)].push(m));
  return buckets.map((b, k) => {
    const im = new THREE.InstancedMesh(geo, mats[k], b.length);
    b.forEach((m, i) => im.setMatrixAt(i, m));
    return im;
  }).filter((im) => im.count);
}

// Place a card of length L at `base`, its axis along `dir`, its face normal as close as possible to `face`.
function placeCard(mesh, base, dir, face, L) {
  const Y = dir.clone().normalize();
  const Z = face.clone().addScaledVector(Y, -face.dot(Y)).normalize();
  const X = new THREE.Vector3().crossVectors(Y, Z);
  mesh.matrixAutoUpdate = false;
  mesh.matrix.makeBasis(X, Y, Z).scale(new THREE.Vector3(L, L, L)).setPosition(base);
  return mesh;
}

// Pot as a lathe of (radius, height) points with a real surface texture, and a soil disc with a real texture.
function pot(profile, potMap, soilMap, around) {
  const g = new THREE.Group();
  potMap.wrapS = potMap.wrapT = THREE.MirroredRepeatWrapping;
  potMap.repeat.set(around, 1);
  g.add(new THREE.Mesh(new THREE.LatheGeometry(profile.map(([r, h]) => new THREE.Vector2(r, h)), 48).rotateX(Math.PI / 2),
    new THREE.MeshStandardNodeMaterial({ map: potMap, roughness: 0.85 })));
  const [rTop, hTop] = profile[profile.length - 1];
  soilMap.wrapS = soilMap.wrapT = THREE.MirroredRepeatWrapping;
  soilMap.repeat.set(3, 6);
  const soil = new THREE.Mesh(new THREE.CircleGeometry(rTop, 32), new THREE.MeshStandardNodeMaterial({ map: soilMap, roughness: 1 }));
  soil.position.z = hTop;
  g.add(soil);
  return g;
}

// Kentia palm (Howea forsteriana). Pot: capture 1 frame 630 and capture 2 frame 216, 0.41 m across at the rim,
// 0.44 m tall, egg-cup profile, soil 3 cm under the rim; centre from capture 1 frame 615 and capture 2 frame 216
// (front surface at x -1.14, y 1.77..1.89, pushed back by the radius along each view; LiDAR pot-height slice arc
// near (-1.27, 1.84)). Plant (capture 1 frame 630, capture 2 frame 216): about 12 thin stems rising nearly
// vertically from the pot, fronds fanning out at their tops; crown top 1.72 m above the floor (z 0.98), frond tips
// 0.55..0.8 m from the axis. Frond card lengths from the cut-out pixel size at the plant's distance (capture 1:
// 2.9 m, fx 1344; capture 2: 3.6 m, fx 1338).
async function kentia(x, y, F, tex) {
  const g = new THREE.Group();
  g.name = 'kentia';
  const r = mulberry(3);
  const soilH = 0.41;
  g.add(pot([[0.0, 0.0], [0.11, 0.0], [0.15, 0.03], [0.185, 0.12], [0.203, 0.25], [0.205, 0.38], [0.2, 0.44], [0.186, 0.44], [0.186, soilH]],
    await tex('kentia_pot.jpg'), await tex('kentia_soil.jpg'), 6));
  // Leaflets: narrow (2.6 cm), 0.22..0.42 m, folded along the midrib and bent down along their length; colours:
  // capture 1 frame 615 leaf median and p85, capture 2 frame 216 leaf median and p85.
  const mats = [0x506035, 0x5c6d3b, 0x7d8c61, 0x889766].map((c) => mat(c, { side: THREE.DoubleSide, roughness: 0.6 }));
  const geo = leafletGeometry();
  const M = [];
  const stemMat = mat(0x465215, { roughness: 0.55 });  // capture 2 frame 216 stem median
  const up = new THREE.Vector3(0, 0, 1);
  const n = 16;
  for (let i = 0; i < n; i++) {
    const az = 2 * Math.PI * (i * 0.618 + 0.25 * r());
    const inner = i % 4 === 0;  // younger, more upright fronds in the centre
    // Bare petiole (straight, steep), then the arching rachis that carries the leaflets (frame 630).
    const pLen = inner ? 0.8 + 0.15 * r() : 0.55 + 0.3 * r(), rLen = inner ? 0.55 + 0.1 * r() : 0.6 + 0.15 * r();
    const e0 = inner ? 1.42 : 1.05 + 0.3 * r(), e1 = inner ? 0.9 : -0.2 + 0.5 * r();
    const b0 = new THREE.Vector3(0.09 * (r() - 0.5), 0.09 * (r() - 0.5), soilH);
    const pts = [b0.clone()];
    const steps = 20;
    for (let k = 0; k < steps; k++) {
      const s = (k + 0.5) / steps * (pLen + rLen);
      const e = s < pLen ? e0 : e0 + (Math.min(e0, 1.15) - e0) * 0 + (e1 - Math.min(e0, 1.2)) * (s - pLen) / rLen + (Math.min(e0, 1.2) - e0) * Math.min(1, (s - pLen) / 0.08);
      const st = (pLen + rLen) / steps, p = pts[k].clone();
      p.x += st * Math.cos(e) * Math.cos(az); p.y += st * Math.cos(e) * Math.sin(az); p.z += st * Math.sin(e);
      pts.push(p);
    }
    const curve = new THREE.CatmullRomCurve3(pts);
    g.add(new THREE.Mesh(new THREE.TubeGeometry(curve, 24, 0.0035, 5), stemMat));
    const t0 = pLen / (pLen + rLen), per = 17;
    for (let j = 0; j < per; j++) {
      const t = t0 + (1 - t0) * (j + 0.5) / per, u = (t - t0) / (1 - t0);
      const p = curve.getPointAt(Math.min(t, 1)), T = curve.getTangentAt(Math.min(t, 1));
      const S = new THREE.Vector3().crossVectors(T, up).normalize();
      const U = new THREE.Vector3().crossVectors(S, T).normalize();
      const L = (0.28 + 0.16 * Math.sin(Math.PI * (0.25 + 0.7 * u))) * (1 - 0.4 * u * u);  // longest mid-rachis, short at the tip
      for (const side of [-1, 1]) {
        const a = 0.6 - 0.3 * u + 0.15 * (r() - 0.5);        // angle from the rachis (leaflets point forwards, V-shaped frond)
        const droop = inner ? -0.2 + 0.35 * r() : 0.05 + 0.55 * r();  // negative: leaflets held above the rachis plane
        const D = T.clone().multiplyScalar(Math.cos(a))
          .addScaledVector(S, side * Math.sin(a) * Math.cos(droop))
          .addScaledVector(U, -Math.sin(a) * Math.sin(droop)).normalize();
        const Y = new THREE.Vector3().crossVectors(U, D).normalize();
        const Z = new THREE.Vector3().crossVectors(D, Y);
        const m = new THREE.Matrix4().makeBasis(D, Y, Z).scale(new THREE.Vector3(L * (0.8 + 0.4 * r()), 0.013, 0.013 * (0.7 + 0.6 * r())));
        m.setPosition(p);
        M.push(m);
      }
    }
  }
  for (const im of instanced(geo, mats, M, () => Math.floor(r() * 4))) g.add(im);
  return placed(g, x, y, F);
}

// Bird of paradise (Strelitzia nicolai). Pot: large stone-grey tapered planter behind the black pedestal (capture 2
// frame 216: right edge at (-1.27, 3.08); capture 1 frame 615: rim at (-1.13, 2.34, -0.13); LiDAR rim arc at z
// -0.3..-0.1 centred near (-1.15, 2.83)), rim radius 0.33, 0.61 m tall; texture capture 1 frame 630. Leaves (capture
// 2 frame 216, capture 1 frame 630): long thin petioles rising almost vertically from the pot in a fan along the
// wall (y), blades 0.45..0.8 m continuing them; LiDAR hits on blades at z -0.05..2.02, y 2.4..3.85 (capture 2
// frames 180 and 216). Blade lengths from the cut-out pixel size at 3.3 m (fx 1338); card width 0.85 of the cut-out
// aspect (the cut blades are seen face-on, the cards turn; judge rounds found the blades too broad).
async function birdOfParadise(x, y, F, tex) {
  const g = new THREE.Group();
  g.name = 'birdOfParadise';
  const r = mulberry(21);
  const soilH = 0.57;
  // Pot: same beige planter family as the kentia's (capture 1 frame 630 shows both side by side): its real texture.
  const potMap = await tex('kentia_pot.jpg');
  potMap.wrapS = potMap.wrapT = THREE.MirroredRepeatWrapping;
  potMap.repeat.set(10, 1);
  const potMat = new THREE.MeshStandardNodeMaterial({ map: potMap, roughness: 0.85 });
  const lathe = new THREE.Mesh(new THREE.LatheGeometry([[0.0, 0.0], [0.24, 0.0], [0.26, 0.02], [0.3, 0.3], [0.33, 0.58], [0.335, 0.61], [0.312, 0.61], [0.312, soilH]]
    .map(([a, h]) => new THREE.Vector2(a, h)), 48).rotateX(Math.PI / 2), potMat);
  g.add(lathe);
  const soilMap = await tex('kentia_soil.jpg');
  soilMap.wrapS = soilMap.wrapT = THREE.MirroredRepeatWrapping;
  soilMap.repeat.set(4, 8);
  const soil = new THREE.Mesh(new THREE.CircleGeometry(0.312, 32), new THREE.MeshStandardNodeMaterial({ map: soilMap, roughness: 1 }));
  soil.position.z = soilH;
  g.add(soil);
  const blades = await Promise.all([
    ['bop_blade_a.png', 0.77, 0.85 * 140 / 307], ['bop_blade_torn.png', 0.77, 0.85 * 140 / 307], ['bop_blade_b.png', 0.76, 0.85 * 132 / 300]
  ].map(async ([f, L, a]) => ({ m: cardMat(await tex(f), { roughness: 0.95, alphaTest: 0.4 }), L, a })));
  const stemMat = mat(0x424a35, { roughness: 0.7 });  // capture 2 frame 216 petiole median
  // Leaves as seen in capture 2 frames 180 and 216 and capture 1 frame 630 (y along the wall, + towards the window
  // beyond the plant): [petiole length, lean towards +y, lean towards the room (+x), blade length, blade pitch from
  // vertical (rad, + bends over), blade side (+1 towards +y)]. Tall upright blades reach z 1.8..2.02 (LiDAR hits),
  // several lower leaves arch over and hang towards the window and the room (frames 180, 630).
  const leaves = [
    [1.45, -0.12, 0.02, 1.0, 0.25, -1], [1.5, 0.05, -0.05, 0.95, 0.15, 1], [1.3, 0.22, 0.05, 1.05, 0.6, 1],
    [1.15, -0.3, 0.1, 0.9, 0.9, -1], [1.0, 0.38, 0.15, 1.0, 1.5, 1], [0.85, 0.55, 0.3, 0.95, 2.1, 1],
    [0.9, 0.1, 0.4, 0.9, 1.7, 1], [0.7, 0.3, -0.25, 0.8, 1.2, 1],
    // lower cluster spreading towards the window (+y) and the room at table height (capture 1 frame 630, capture 2 frame 180)
    [0.5, 0.45, 0.35, 0.85, 1.7, 1],
    // mid-height leaves (z about 0.3..0.9 above the soil; frames 180, 216 and 630 show a dense band of blades there,
    // several of them torn along the veins)
    [0.75, -0.15, 0.25, 0.85, 1.0, -1], [0.65, 0.2, 0.3, 0.8, 1.3, 1], [0.8, 0.35, 0.05, 0.85, 0.9, 1], [0.6, -0.35, -0.1, 0.75, 1.4, -1],
  ];
  leaves.forEach(([len, ly, lx, bl, pitch, side], i) => {
    const d = new THREE.Vector3(Math.sin(lx), Math.sin(ly), 1).normalize();
    const b0 = new THREE.Vector3(0.1 * (r() - 0.5), 0.12 * (r() - 0.5), soilH);
    const top = b0.clone().addScaledVector(d, len);
    // Petioles curve: steep at the base, bending towards their lean (frame 216).
    const mid = b0.clone().add(new THREE.Vector3(0, 0, len * 0.55)).addScaledVector(d, len * 0.05);
    g.add(new THREE.Mesh(new THREE.TubeGeometry(new THREE.QuadraticBezierCurve3(b0, mid, top), 12, 0.009, 6), stemMat));
    const b = blades[i % blades.length];
    const L = bl * 1.05;
    const dir = new THREE.Vector3(0.3 * Math.sin(lx) * Math.sin(pitch), side * Math.sin(pitch), Math.cos(pitch)).normalize();
    const face = new THREE.Vector3(1, 0, 0).applyAxisAngle(new THREE.Vector3(0, 0, 1), 2.2 * (r() - 0.5));
    const tangent = top.clone().sub(mid).normalize();
    const card = new THREE.Mesh(cardGeometry(b.a, 0.1 + 0.12 * r(), 0.1), b.m);
    // Blade starts along the petiole and bends to `dir`: base direction halfway between them.
    g.add(placeCard(card, top.clone().addScaledVector(tangent, -0.04), tangent.clone().add(dir).normalize(), face, L));
  });
  return placed(g, x, y, F);
}

// Christmas tree (Nordmann fir), in 3D. Centre (-0.2, -4.2): LiDAR foliage in top-down slices of both captures and
// the vertical plane through the trunk in capture 2 frames 1122 and 1137. Tip at z 2.1 (frame 1137), lowest
// branches near z -0.45; reach 0.85 m at z 0.35 (frame 1137 plane intersections: 1.04 left flank, 0.65 right), growing
// linearly downwards to at most 1.05 m. Branches: whorls of instanced cards of real fir foliage (fir_card_a/b.png, cut from
// frame 1137, baubles and lights inpainted, dark gaps transparent, branch-shaped ragged alpha) drooping out from the
// trunk, a sparse leader at the tip. Baubles and fairy lights: detected in frames 1137 and 528 and projected through
// each frame's camera onto this envelope (tree_decor.json, tmp/plants/scripts/tree_decor.py); the side of the tree no
// capture frame sees gets the same decorations turned by 180 degrees about the trunk (inference, not measured).
async function christmasTree(x, y, F, tex) {
  const g = new THREE.Group();
  g.name = 'christmasTree';
  const r = mulberry(11);
  const TOP = 2.1, LOW = -0.45;                         // world z
  const reach = (z) => Math.min(0.85 * (TOP - z) / (TOP - 0.35), 1.05);
  const cards = await Promise.all(['fir_card_a.png', 'fir_card_b.png'].map(async (f) => {
    const m = await tex(f);
    return new THREE.MeshStandardNodeMaterial({ map: m, alphaTest: 0.4, side: THREE.DoubleSide, roughness: 0.8 });
  }));
  const geo = cardGeometry(0.75, 0.25, 0.08);           // card aspect about the cut-outs' (W / H 0.7..0.8)
  const M = [[], []];
  const up = new THREE.Vector3(0, 0, 1);
  for (let z = LOW; z < TOP - 0.12; z += 0.13) {        // whorls about 13 cm apart (frame 1137)
    const R = reach(z), n = Math.max(4, Math.round(6 + 11 * R));
    for (let k = 0; k < n; k++) {
      const az = 2 * Math.PI * (k + 0.6 * r()) / n;
      const out = new THREE.Vector3(Math.cos(az), Math.sin(az), 0);
      const L = R * (0.85 + 0.3 * r()) + 0.08;
      // Branch direction: outward, rising slightly near the top, drooping lower down; face tilted up and out so
      // the flat sprays are seen from the side and from above.
      const elev = 0.15 - 0.35 * (1 - (z - LOW) / (TOP - LOW)) + 0.15 * (r() - 0.5);
      const dir = out.clone().multiplyScalar(Math.cos(elev)).addScaledVector(up, Math.sin(elev)).normalize();
      const side = new THREE.Vector3().crossVectors(up, out).normalize();
      const face = up.clone().applyAxisAngle(side, -(0.7 + 0.5 * r())).applyAxisAngle(dir, 0.5 * (r() - 0.5));
      const Z = face.clone().addScaledVector(dir, -face.dot(dir)).normalize();
      const X = new THREE.Vector3().crossVectors(dir, Z);
      const m = new THREE.Matrix4().makeBasis(X, dir, Z).scale(new THREE.Vector3(L, L, L));
      m.setPosition(new THREE.Vector3(0, 0, z - F).addScaledVector(out, 0.03));
      M[Math.floor(r() * 2)].push(m);
    }
  }
  // Leader: a few short upright sprays at the tip (frame 1137: thin sparse spire).
  for (let k = 0; k < 4; k++) {
    const az = 2 * Math.PI * k / 4 + r(), L = 0.25 + 0.1 * r();
    const dir = new THREE.Vector3(0.15 * Math.cos(az), 0.15 * Math.sin(az), 1).normalize();
    const Z = new THREE.Vector3(Math.cos(az + 1.57), Math.sin(az + 1.57), 0);
    const X = new THREE.Vector3().crossVectors(dir, Z);
    M[k % 2].push(new THREE.Matrix4().makeBasis(X, dir, Z).scale(new THREE.Vector3(L * 0.6, L, L)).setPosition(new THREE.Vector3(0, 0, TOP - 0.3 - F)));
  }
  M.forEach((list, k) => {
    const im = new THREE.InstancedMesh(geo, cards[k], list.length);
    list.forEach((m, i) => im.setMatrixAt(i, m));
    im.name = 'firBranches';
    g.add(im);
  });
  // Inner foliage (frame 1122 needle median) at 60 % of the reach: the real interior is dense and dark, and it
  // stops the LiDAR rays.
  const coreH = TOP - 0.3 - LOW;
  const core = new THREE.Mesh(new THREE.ConeGeometry(0.6 * reach(LOW), coreH, 20, 1).rotateX(Math.PI / 2), mat(0x424f27, { roughness: 0.95 }));  // frame 1122 needle median
  core.position.z = LOW - F + coreH / 2;
  core.name = 'firCore';
  g.add(core);
  const trunk = cyl(0.05, 0.02, TOP - F, mat(0x3b2a1c, { roughness: 0.9 }));
  trunk.position.z = (TOP - F) / 2;
  g.add(trunk);
  const decor = await (await fetch(DIR + 'tree_decor.json')).json();
  const local = (p, turn) => {
    const dx = p[0] - x, dy = p[1] - y;
    return turn ? new THREE.Vector3(-dx, -dy, p[2] - F) : new THREE.Vector3(dx, dy, p[2] - F);
  };
  // Baubles: glass, colour = median of the detected blob; radius from the blob, at least 3.5 cm (frame 1137:
  // 7..11 cm across).
  const ball = new THREE.SphereGeometry(1, 18, 12);
  const byColor = new Map();
  for (const b of decor.baubles) for (const turn of [false, true]) {
    const key = b.color;
    if (!byColor.has(key)) byColor.set(key, []);
    const s = Math.max(b.r, 0.035);
    byColor.get(key).push(new THREE.Matrix4().compose(local(b.p, turn), new THREE.Quaternion(), new THREE.Vector3(s, s, s)));
  }
  for (const [color, list] of byColor) {
    const im = new THREE.InstancedMesh(ball, new THREE.MeshPhysicalNodeMaterial({ color: Number(color), metalness: 0.6, roughness: 0.25, clearcoat: 1 }), list.length);
    list.forEach((m, i) => im.setMatrixAt(i, m));
    im.name = 'baubles';
    g.add(im);
  }
  // Fairy lights: warm white LEDs at the detected positions (frame 1137 / 528 pixels brighter than 225, saturation
  // under 0.35).
  const lights = mat(0x221100, { emissive: 0xffe2b0, emissiveIntensity: 2.5 });
  const bulbs = new THREE.InstancedMesh(new THREE.SphereGeometry(0.0045, 6, 4), lights, 2 * decor.lights.length);
  decor.lights.forEach((p, i) => {
    bulbs.setMatrixAt(2 * i, new THREE.Matrix4().makeTranslation(local(p, false)));
    bulbs.setMatrixAt(2 * i + 1, new THREE.Matrix4().makeTranslation(local(p, true)));
  });
  bulbs.name = 'fairyLights';
  g.add(bulbs);
  return { group: placed(g, x, y, F), lights };
}

// Red wrapped gift under the tree (capture 2 frame 528: front face at (-0.43, -3.85), 0.3 m tall; colour p85 of the
// box in that frame, it stands in the tree's shade).
function giftBox(x, y, F) {
  const g = new THREE.Group();
  g.name = 'giftBox';
  const b = new THREE.Mesh(new THREE.BoxGeometry(0.34, 0.28, 0.3), mat(0x82442b, { roughness: 0.7 }));
  b.position.z = 0.15;
  g.add(b);
  return placed(g, x, y, F, 0.4);
}

// Wreath of cedar and eucalyptus with red berries, 0.38 m across (capture 2 frame 582: needle median 0x323b2e,
// eucalyptus p85 0x44534b; berries frame 528 red bauble median, no clear view of the berries alone), standing
// against the glass and facing the room.
function wreath(x, y, z) {
  const g = new THREE.Group();
  g.name = 'wreath';
  const r = mulberry(Math.round(Math.abs(y) * 100) + 1);
  const ring = new THREE.Mesh(new THREE.TorusGeometry(0.15, 0.045, 8, 40), mat(0x323b2e, { roughness: 0.9 }));
  g.add(ring);
  const leafGeo = new THREE.CircleGeometry(0.03, 8).scale(1, 0.55, 1);
  const leaves = new THREE.InstancedMesh(leafGeo, mat(0x44534b, { roughness: 0.7, side: THREE.DoubleSide }), 60);
  for (let i = 0; i < 60; i++) {
    const a = 2 * Math.PI * r(), rad = 0.15 + 0.05 * (r() - 0.5);
    const q = new THREE.Quaternion().setFromEuler(new THREE.Euler(0.8 * (r() - 0.5), 0.8 * (r() - 0.5), a + 1.2));
    leaves.setMatrixAt(i, new THREE.Matrix4().compose(new THREE.Vector3(rad * Math.cos(a), rad * Math.sin(a), 0.03 + 0.02 * r()), q, new THREE.Vector3(1, 1, 1)));
  }
  g.add(leaves);
  const berries = new THREE.InstancedMesh(new THREE.SphereGeometry(0.012, 8, 6), new THREE.MeshPhysicalNodeMaterial({ color: 0xa42928, roughness: 0.25, clearcoat: 1 }), 24);
  for (let i = 0; i < 24; i++) {
    const a = 2 * Math.PI * (Math.floor(i / 3) + 0.3 * r()) / 8, rad = 0.15 + 0.04 * (r() - 0.5);
    berries.setMatrixAt(i, new THREE.Matrix4().makeTranslation(rad * Math.cos(a), rad * Math.sin(a), 0.05));
  }
  g.add(berries);
  g.rotation.set(0, Math.PI / 2 - 0.15, 0);  // ring plane faces +x (the room)
  g.position.set(x, y, z);
  g.traverse((o) => { if (o.isMesh) o.castShadow = o.receiveShadow = true; });
  return g;
}
