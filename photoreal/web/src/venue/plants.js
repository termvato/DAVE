import * as THREE from 'three/webgpu';
import { ROOM, cyl, placed, mulberry } from './common.js';

// Plants built from real imagery (sources in assets/venue/real/plants/README.md; cut-out tool
// tmp/plants/scripts/cutout.py, tree textures tmp/plants/scripts/tree_tex.py):
// - kentia palm and bird of paradise: leaf cards (RGBA cut-outs of real fronds and blades from capture 1 frame 630
//   and capture 2 frame 216, alpha from the foliage mask against the wall and windows) on curved stems, real pot
//   and soil textures;
// - Christmas tree: a jagged cone envelope textured by projecting the sharpest real view, capture 2 frame 1137 (the
//   people in front of its lower part replaced by quilted patches of the frame's own clean lower foliage) through
//   its recorded camera, alpha from the tree mask, the fairy lights as an emissive map;
//   baubles and lights are therefore the real ones; a dark core stops LiDAR rays like the dense real foliage.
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
  const views = await (await fetch(DIR + 'tree_views.json')).json();
  group.add(await kentia(-1.27, 1.84, F, tex));
  group.add(await birdOfParadise(-1.15, 2.83, F, tex));
  const tree = await christmasTree(-0.2, -4.2, F, tex, views);
  group.add(tree.group);
  group.add(giftBox(-0.45, -4.0, F));
  // Wreaths at the foot of the windows, against the glass (capture 2 frames 495 and 582: needles and berries at
  // x -1.75..-1.83, y -2.04..-2.33, z -0.32..0.0; frame 216: second wreath in the window at y 0.28..1.39).
  group.add(wreath(-1.78, -2.2, F + ROOM.sill + 0.19));
  group.add(wreath(-1.78, 0.68, F + ROOM.sill + 0.19));
  return { setParams() { tree.lights.emissiveIntensity = 2.5; } };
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
    const e0 = inner ? 1.47 : 1.2 + 0.25 * r(), e1 = inner ? 0.95 : -0.1 + 0.5 * r();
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
    ['bop_blade_a.png', 0.77, 0.85 * 140 / 307], ['bop_blade_a.png', 0.77, 0.85 * 140 / 307], ['bop_blade_b.png', 0.76, 0.85 * 132 / 300]
  ].map(async ([f, L, a]) => ({ m: cardMat(await tex(f), { roughness: 0.95 }), L, a })));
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

// Christmas tree (Nordmann fir). Centre (-0.2, -4.2): LiDAR foliage in top-down slices of both captures (x
// -0.75..0.4, y -4.7..-3.65) and the vertical plane through the trunk in capture 2 frames 1122 and 1137. Tip at z
// 2.05 (frame 1137: 2.10; frame 1122: 1.93), lowest branches near z -0.45, reach 0.8 m at the bottom (frame 1137:
// 1.5 m wide at z 0.35). The envelope is a cone made a little wider than the real reach so the real outline (the
// texture's alpha) lies inside it, with radial jitter so the surface is not smooth in depth.
async function christmasTree(x, y, F, tex, views) {
  const g = new THREE.Group();
  g.name = 'christmasTree';
  const r = mulberry(11);
  const zLow = -0.45, top = 2.1;  // world z
  const reach = (z) => 1.1 * Math.pow(Math.max(0, (top - z) / (top - zLow)), 0.95) + 0.03;  // wider than the real reach: the alpha is the outline
  const make = async (k, z0, z1) => {
    const v = views[k];
    const rows = Math.ceil((z1 - z0) / 0.06), cols = 64;
    const pos = [], uvs = [], idx = [];
    const M = new THREE.Matrix4().fromArray(v.cam_to_world_opencv.flat()).transpose();  // row-major in the JSON
    const W2C = M.clone().invert();
    const [bx0, by0, bx1, by1] = v.box;
    for (let i = 0; i <= rows; i++) {
      const z = z0 + (z1 - z0) * i / rows;
      for (let j = 0; j <= cols; j++) {
        const a = 2 * Math.PI * j / cols, rad = reach(z) * (0.95 + 0.1 * r());
        const p = new THREE.Vector3(x + rad * Math.cos(a), y + rad * Math.sin(a), z);
        pos.push(p.x - x, p.y - y, z - F);
        const c = p.clone().applyMatrix4(W2C);
        const u = v.fx * c.x / c.z + v.cx, w = v.fy * c.y / c.z + v.cy;   // landscape pixel
        const ux = v.height - 1 - w, uy = u;                              // upright (rotated clockwise) pixel
        uvs.push((ux - bx0) / (bx1 - bx0), 1 - (uy - by0) / (by1 - by0));
      }
    }
    for (let i = 0; i < rows; i++) for (let j = 0; j < cols; j++) {
      const a = i * (cols + 1) + j;
      idx.push(a, a + 1, a + cols + 1, a + 1, a + cols + 2, a + cols + 1);
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
    geo.setIndex(idx);
    geo.computeVertexNormals();
    const map = await tex(`tree_${k}.png`);
    map.wrapS = map.wrapT = THREE.ClampToEdgeWrapping;
    const lightsMap = await tex(`tree_${k}_lights.jpg`);
    const m = cardMat(map, { emissiveMap: lightsMap, emissive: 0xffffff, emissiveIntensity: 2.5, roughness: 0.7 });
    const mesh = new THREE.Mesh(geo, m);
    mesh.name = 'firFoliage';
    return mesh;
  };
  const foliage = await make('1137', zLow, top);
  g.add(foliage);
  // Dark inner foliage (frame 1122 needle p15): the real tree stops LiDAR rays at its outer branches.
  const coreH = top - zLow - 0.5;
  const core = new THREE.Mesh(new THREE.ConeGeometry(0.62, coreH, 20, 1).rotateX(Math.PI / 2), mat(0x202a11, { roughness: 0.95 }));
  core.position.z = zLow - F + coreH / 2;
  g.add(core);
  const trunk = cyl(0.05, 0.03, top - 0.6 - F, mat(0x3b2a1c, { roughness: 0.9 }));
  trunk.position.z = (top - 0.6 - F) / 2;
  g.add(trunk);
  return { group: placed(g, x, y, F), lights: foliage.material };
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
