// Appearance of the robot, gripper, wrist mount, fixture and parts (owned by the robot-appearance work).
// Called by CellSim.material() for every MuJoCo geom that is not the room, the table or the pedestal.
// g: exported geom, body: its MuJoCo body name, rgb: the organisers' colour, std(o): MeshPhysicalNodeMaterial.
//
// Colours: matched to the real policy frames (web/out/real) by rendering at the same joint states and comparing
// crops (tmp/robot/targets.py; numbers in the comments are real sRGB medians). Albedos are what gives those
// medians under the current lights and exposure, so they move if the lighting does.
// `?robotIds=1` draws every class in a flat key colour (masks for tmp/robot/measure.py and targets.py).
import * as THREE from 'three/webgpu';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';

const IDS = typeof location !== 'undefined' && new URLSearchParams(location.search).get('robotIds') === '1';
const ID_COLOURS = {  // hues 30 deg apart: they survive tone mapping (classified by hue)
  housing: 0xff0000, baseHousing: 0xff0000, flange: 0x00ff00, cap: 0x0000ff, ring: 0xffff00, wrap: 0xff00ff,
  gripperBlack: 0xff8000, gripperGrey: 0xff8000, plate: 0xff8000, wristMount: 0xff8000, fixture: 0x00ffff,
  fixtureText: 0x00ffff, part: 0x8000ff, cable: 0x00ff80, handle: 0x0080ff,
};
const ASSETS = './assets/venue/real/robot/';

// Which part a geom is. UR12e: the organisers' rgba picks the part (0.033 rings, 0.278 joint housings,
// 0.82 tubes and tool flange, (0.49, 0.68, 0.80) caps).
function partClass(g, body) {
  if (g.name.startsWith('fixture_body')) return 'fixture';
  if (g.name.startsWith('fixture_text')) return 'fixtureText';
  if (g.name.startsWith('part_')) return 'part';
  if (g.name.startsWith('wrist_')) return 'wristMount';
  if (body.startsWith('gripper')) {
    if (body.endsWith('_pad')) return 'plate';
    return g.rgba[0] > 0.4 ? 'gripperGrey' : 'gripperBlack';
  }
  const r = g.rgba[0];
  if (r < 0.1) return 'ring';
  if (r < 0.35) return body === 'base_link_inertia' ? 'baseHousing' : 'housing';
  if (g.rgba[2] > 0.75 && g.rgba[0] < 0.6) return 'cap';
  if (body === 'upper_arm_link' || body === 'forearm_link') return 'wrap';
  return 'flange';  // wrist_3 tool flange section: grey like the housings on the real arm
}

const idMaterial = (cls) => new THREE.MeshBasicNodeMaterial({ color: new THREE.Color().setHex(ID_COLOURS[cls], THREE.SRGBColorSpace) });
const srgb = (r, g, b) => new THREE.Color().setRGB(r / 255, g / 255, b / 255, THREE.SRGBColorSpace);

// Wrap: texture from the venue video, in albedo for the policy cameras (whistle_wrap.json; real left camera
// frame 0 wrap (111, 98, 124)).
const PURPLE = srgb(56, 48, 70);  // the same wrap colour without the logo (purple printed wrist mount)

export function robotMaterial(g, body, rgb, std, meta) {
  const cls = partClass(g, body);
  if (cls === 'plate') {  // the organisers' wide pad is replaced by the real thin plate (addRobotExtras)
    const m = std({});
    m.visible = false;
    return m;
  }
  if (IDS) { const m = idMaterial(cls); m.userData.wrap = cls === 'wrap'; return m; }
  switch (cls) {
    // Real cyan, policy cameras: left (102, 180, 210), right (147, 240, 242), wrist (59, 219, 232): paler sky
    // blue than the organisers' (69, 202, 241), slightly waxy (judge round 1).
    case 'fixture': return std({ color: srgb(92, 196, 220), roughness: 0.55, sheen: 0.3, clearcoat: 0.1, clearcoatRoughness: 0.4 });
    case 'fixtureText': return std({ color: srgb(80, 178, 202), roughness: 0.6 });  // tone on tone  // engraved in the body colour
    // Grey PLA: real (134, 135, 126) left frame 7, (120, 131, 136) wrist frame 2.
    // Between the crop medians above and the audit's wrist reading (170, 177, 184) (judge round 1: too dark).
    // Raised from (130, 133, 134): in the wrist view at survey height real bolts read luma 162 to 179 (real wrist
    // frames 7 and 3), the renderers 141; with this value 151 to 164 (closed-loop page, hours 15.75 and 16.6).
    case 'part': return std({ color: srgb(176, 180, 182), roughness: 0.7 });  // matte PLA (judge round 5)
    // Mount bracket: black on the real arm (judge round 4); its purple collar is added in addRobotExtras.
    case 'wristMount': return std({ color: srgb(26, 26, 27), roughness: 0.4, clearcoat: 0.2 });
    case 'gripperGrey': return std({ color: srgb(60, 61, 64), roughness: 0.4, metalness: 0.5 });
    case 'gripperBlack': return std({ color: srgb(30, 30, 32), roughness: 0.3, metalness: 0.3, clearcoat: 0.3 });
    case 'ring': return std({ color: srgb(14, 14, 15), roughness: 0.55 });
    // Painted grey housings: real left frame 0 (130, 131, 126).
    case 'housing': return std({ color: srgb(92, 92, 88), roughness: 0.32, clearcoat: 0.35, clearcoatRoughness: 0.25 });
    // Base: polished aluminium, real left frame 0 (217, 221, 216).
    case 'baseHousing': return std({ color: srgb(170, 166, 160), roughness: 0.2, metalness: 0.85 });
    // Pale blue caps: real left frame 0 (156, 186, 196).
    case 'cap': return std({ color: srgb(108, 129, 126), roughness: 0.35, clearcoat: 0.3 });
    // Tube under the wrap: its bare end is polished aluminium (real left camera frame 0).
    case 'wrap': { const m = std({ color: srgb(190, 192, 194), roughness: 0.25, metalness: 0.8 }); m.userData.wrap = true; return m; }
    default: return std({ color: srgb(86, 86, 82), roughness: 0.35, clearcoat: 0.2, clearcoatRoughness: 0.35 });  // tool flange section, housing grey
  }
}

// Real finger plate, in the pad body frame (z along the finger toward the tip, +y toward the other finger,
// checked by projection in tmp/robot/pad_proj.py). The organisers' pad: 7.5 x 27 x 65.8 mm box, z 0..0.0655.
// Real (left camera, dataset frame k=3, 2x crops; right camera k=9): a black plate about 4 mm thick seen edge
// on, the same 27 mm wide seen face on, reaching about 15 mm further toward the tip and starting about 4 mm
// further out. The grip face (+y) stays where the organisers' pad face is, so contacts still agree.
const PLATE = { t: 0.004, w: 0.027, z0: 0.004, z1: 0.080, face: 0.00375 };

function geomEnds(mesh) {  // tube mesh in its geom frame: axis z; radius at both ends
  const p = mesh.geometry.attributes.position;
  let zmin = Infinity, zmax = -Infinity;
  for (let i = 0; i < p.count; i++) { zmin = Math.min(zmin, p.getZ(i)); zmax = Math.max(zmax, p.getZ(i)); }
  let rlo = 0, rhi = 0;
  const tol = (zmax - zmin) * 0.05;
  for (let i = 0; i < p.count; i++) {
    const r = Math.hypot(p.getX(i), p.getY(i));
    if (p.getZ(i) < zmin + tol) rlo = Math.max(rlo, r);
    if (p.getZ(i) > zmax - tol) rhi = Math.max(rhi, r);
  }
  return { zmin, zmax, rlo, rhi };
}

// Robot cables (user, 28 Nov: no rigid rods ending in the air). Two black strands run from the tool connector
// on wrist 3, across the wrist, along the forearm with clips, over the elbow, along the upper arm, past the
// shoulder, down the base and the pedestal to the floor (venue video t = 16 to 22 s; capture 1 frames 600 and
// 640; real left camera frame 0: two strands in front of the shoulder down to the base). Clip points are fixed
// in link frames (MuJoCo body frames: joint axis = local z, links along local -x); the points that carry a
// span across a joint are recomputed from the current poses, and the whole route is rebuilt every time the
// poses change, as short rigid segments (an instanced cylinder), which both the rasteriser and the path tracer
// draw from their instance matrices.
const CABLE_R = 0.0055;     // m, radius (real left camera frame 0: about 2 px at 1.1 m)
const CABLE_N = 300;        // segments per strand, fixed (the path tracer sizes its instance list once): about 9 mm
// Link geometry from the organisers' meshes (tmp/robot/tube.py): tube axis along body -x, at body z = 0.176
// (upper arm) and 0.039 (forearm); radius at the shoulder end 0.075, elbow 0.058 (upper arm), elbow 0.058,
// wrist 0.044 (forearm). The cables run on the +y side of the tubes (in the joints' bending plane; the -y side
// pierced more housings over the dataset's states, tmp/robot/cable_pierce2.py).
const UA = { z: 0.176, x0: -0.093, x1: -0.538, r0: 0.075, r1: 0.058 };
const FA = { z: 0.039, x0: -0.076, x1: -0.508, r0: 0.058, r1: 0.044 };
const tubeClip = (t, f, strand) => {  // f: 0 near end .. 1 far end of the tube
  const r = t.r0 + (t.r1 - t.r0) * f + CABLE_R + 0.006;
  return [t.x0 + (t.x1 - t.x0) * f, r, t.z + (strand ? 0.013 : -0.013)];
};

function addCables(sim, bodyOf) {
  const root = sim.robotRoot;
  const B = (n) => bodyOf(n);
  const mat = IDS ? idMaterial('cable') : new THREE.MeshPhysicalNodeMaterial({ color: srgb(18, 18, 19), roughness: 0.45 });
  const geo = new THREE.CylinderGeometry(CABLE_R, CABLE_R, 1, 8, 1, true);
  const v = (a) => new THREE.Vector3(...a);
  const at = (body, p) => v(p).applyMatrix4(body.matrix);  // body frame -> robot root frame (bodies are root children)
  const strands = [0, 1].map((strand) => {
    const mesh = new THREE.InstancedMesh(geo, mat, CABLE_N);
    mesh.frustumCulled = false;
    mesh.castShadow = mesh.receiveShadow = true;
    mesh.name = `cable_${strand}`;
    root.add(mesh);
    return { strand, mesh };
  });
  // A point outside a joint housing: from the joint axis (body frame of the child link, local z), out along
  // the bisector away from the two links it joins, at radius `out`, half way between the z of the two ends.
  const around = (child, a, b, out) => {
    const m = child.matrix, c = v([0, 0, (a.z + b.z) / 2]).applyMatrix4(m);
    const ax = new THREE.Vector3().setFromMatrixColumn(m, 2).normalize();
    const flat = (p) => { const d = p.clone().sub(c); return d.sub(ax.clone().multiplyScalar(d.dot(ax))).normalize(); };
    const da = flat(a.p), db = flat(b.p);
    let o = da.clone().add(db).negate();
    if (o.length() < 0.3) o = new THREE.Vector3().crossVectors(ax, da).multiplyScalar(Math.sign(new THREE.Vector3().crossVectors(ax, da).z) || 1);
    return c.add(o.normalize().multiplyScalar(out)).add(new THREE.Vector3(0, 0, -0.02));  // and a little sag
  };
  // Housings the cable must stay outside of, as cylinders along a local axis of a body frame:
  // [body, axis, centre in the radial plane, from, to, radius at from, radius at to]. Extents from the
  // organisers' visual meshes in body frames (tmp/robot, mesh extents per body).
  const HOUSINGS = [
    ['shoulder_link', 'z', [0, 0], -0.085, 0.097, 0.088, 0.088],
    ['upper_arm_link', 'z', [0, 0], 0.092, 0.272, 0.08, 0.08],
    ['upper_arm_link', 'z', [-0.6127, 0], 0.092, 0.272, 0.066, 0.066],
    ['upper_arm_link', 'x', [0, 0.176], -0.538, -0.093, 0.058, 0.075],
    ['forearm_link', 'z', [0, 0], -0.022, 0.109, 0.064, 0.064],
    ['forearm_link', 'z', [-0.5716, 0], -0.022, 0.109, 0.062, 0.062],
    ['forearm_link', 'x', [0, 0.039], -0.508, -0.076, 0.044, 0.058],
    // Wrist housings: their mesh extents fit both a cylinder about the joint (z) and one along y; keep out of both.
    ['wrist_1_link', 'z', [0, 0], -0.071, 0.05, 0.064, 0.064],
    ['wrist_1_link', 'y', [0, -0.01], -0.07, 0.061, 0.06, 0.06],
    ['wrist_2_link', 'z', [0, 0], -0.056, 0.049, 0.064, 0.064],
    ['wrist_2_link', 'y', [0, -0.004], -0.06, 0.071, 0.056, 0.056],
    ['wrist_3_link', 'z', [0, 0], -0.052, 0.003, 0.054, 0.054],
  ];
  // World-to-body matrix of each housing, computed once per pose update (it was inverted for every point of the
  // route: 21,000 inversions per frame, most of setFrame's time).
  const lp = new THREE.Vector3();
  const housingInv = HOUSINGS.map(() => new THREE.Matrix4());
  const pushOut = (p) => {
    for (let hi = 0; hi < HOUSINGS.length; hi++) {
      const [name, axis, c, a0, a1, r0, r1] = HOUSINGS[hi];
      const body = B(name);
      lp.copy(p).applyMatrix4(housingInv[hi]);
      const [u, w, h] = { z: ['x', 'y', 'z'], x: ['y', 'z', 'x'], y: ['x', 'z', 'y'] }[axis];  // radial plane (u, w), axis h
      if (lp[h] < a0 - CABLE_R || lp[h] > a1 + CABLE_R) continue;
      const du = lp[u] - c[0], dw = lp[w] - c[1], d = Math.hypot(du, dw);
      const r = r0 + (r1 - r0) * Math.min(Math.max((lp[h] - a0) / (a1 - a0), 0), 1) + CABLE_R + 0.002;
      if (d >= r || d < 1e-6) continue;
      lp[u] = c[0] + du * r / d; lp[w] = c[1] + dw * r / d;
      p.copy(lp.applyMatrix4(body.matrix));
    }
    // Base housing (robot root frame, about the z axis) and the pedestal column (box, 76 mm half width).
    const d = Math.hypot(p.x, p.y);
    if (p.z > 0.18 && p.z < 0.30 && d < 0.095 + CABLE_R) p.multiply(new THREE.Vector3((0.095 + CABLE_R) / d, (0.095 + CABLE_R) / d, 1));
    if (p.z < 0.19 && p.z > -0.80 && Math.abs(p.x) < 0.076 + CABLE_R && Math.abs(p.y) < 0.076 + CABLE_R) {
      if (Math.abs(p.x) > Math.abs(p.y)) p.x = Math.sign(p.x) * (0.076 + CABLE_R); else p.y = Math.sign(p.y) * (0.076 + CABLE_R);
    }
  };
  const update = () => {
    HOUSINGS.forEach(([name], hi) => housingInv[hi].copy(B(name).matrix).invert());
    for (const { strand, mesh } of strands) {
      const dz = strand ? 0.012 : -0.012;
      const ua = (f) => at(B('upper_arm_link'), tubeClip(UA, f, strand));
      const fa = (f) => at(B('forearm_link'), tubeClip(FA, f, strand));
      const tool = at(B('tool0'), [-0.03, -0.09, 0.03 + dz]);             // the wrist camera's cable at its bracket
      const w2 = at(B('wrist_2_link'), [-0.075, 0.0, dz]);              // beside the wrist 2 housing (fewest hits of 4 sides)
      const faW = { p: fa(1), z: FA.z }, uaE = { p: ua(1), z: UA.z }, faE = { p: fa(0), z: FA.z };
      // Past the wrist 1 housing on the clips' side (the bisector side made the cable cross the tube end).
      const w1 = B('wrist_1_link').matrix, w1c = v([0, 0, 0]).applyMatrix4(w1), w1ax = new THREE.Vector3().setFromMatrixColumn(w1, 2).normalize();
      const toClip = faW.p.clone().sub(w1c); toClip.sub(w1ax.clone().multiplyScalar(toClip.dot(w1ax))).normalize();
      const wristOut = w1c.clone().add(toClip.multiplyScalar(0.12)).add(w1ax.clone().multiplyScalar(-0.03));
      const elbowOut = around(B('forearm_link'), faE, { p: uaE.p, z: UA.z }, 0.105);
      const uaS = ua(0);
      const shoulderOut = at(B('upper_arm_link'), [0.02, UA.r0 + 0.05, UA.z + dz]);
      const pts = [
        tool, w2, wristOut,
        fa(0.97), fa(0.75), fa(0.5), fa(0.25), fa(0.03),
        elbowOut,
        ua(0.97), ua(0.75), ua(0.5), ua(0.25), uaS,
        shoulderOut,
        // Base and pedestal (robot root frame: base at z 0.187 above the table top, pedestal column 152 mm
        // square, floor at z -0.738).
        // Beside the base housing (radius about 0.09 m), then down the column side 15 mm off its face.
        v([0.02 + dz, 0.125, 0.30]), v([0.02 + dz, 0.11, 0.2]), v([0.02 + dz, 0.094, 0.0]), v([0.02 + dz, 0.094, -0.3]),
        // Over the white base plate (top z -0.652, rim 0.374 m about (0.050, -0.020)) and off its edge to the floor.
        v([0.02 + dz, 0.094, -0.6]), v([0.02 + dz, 0.15, -0.644]), v([0.02 + dz, 0.3, -0.645]), v([0.01 + dz, 0.37, -0.66]),
        v([0.0 + dz, 0.395, -0.71]), v([-0.04 + dz, 0.5, -0.732]), v([-0.3 + dz, 0.9, -0.732]),
      ];
      mesh.userData.anchors = pts;  // route control points (checks: tmp/robot/cable_pierce2.py)
      const curve = new THREE.CatmullRomCurve3(pts, false, 'centripetal');
      const n = CABLE_N;
      const sp = curve.getSpacedPoints(n);
      for (let pass = 0; pass < 3; pass++) for (const p of sp) pushOut(p);
      const m = new THREE.Matrix4(), q = new THREE.Quaternion(), up = new THREE.Vector3(0, 1, 0);
      for (let i = 0; i < n; i++) {
        const a = sp[i], b = sp[i + 1], d = b.clone().sub(a), len = d.length();
        q.setFromUnitVectors(up, d.normalize());
        m.compose(a.clone().add(b).multiplyScalar(0.5), q, new THREE.Vector3(1, len * 1.25, 1));
        mesh.setMatrixAt(i, m);
      }
      mesh.instanceMatrix.needsUpdate = true;
    }
  };
  // Rebuild whenever the poses change (sim.js has no per-frame hook for extras yet: wrap its pose setters).
  for (const k of ['setFrame', 'setPoses', 'applyStatic']) {
    const f = sim[k].bind(sim);
    sim[k] = (...args) => { const r = f(...args); update(); return r; };
  }
  update();
}

// Extra geometry carried by the robot's bodies. sim.bodies[id] are THREE.Groups posed from MuJoCo each frame;
// sim.meta.bodies maps id -> MuJoCo body name.
export async function addRobotExtras(sim) {
  const ids = Object.fromEntries(Object.entries(sim.meta.bodies).map(([id, name]) => [name, id]));
  const bodyOf = (name) => sim.bodies[ids[name]];
  const shadow = (m) => { m.castShadow = m.receiveShadow = true; return m; };

  // Finger plates.
  const plateMat = IDS ? idMaterial('plate') : new THREE.MeshPhysicalNodeMaterial({ color: srgb(26, 26, 27), roughness: 0.3, metalness: 0.3, clearcoat: 0.3 });
  for (const side of ['left', 'right']) {
    const p = PLATE;
    const m = shadow(new THREE.Mesh(new THREE.BoxGeometry(p.w, p.t, p.z1 - p.z0), plateMat));
    m.position.set(0, p.face - p.t / 2, (p.z0 + p.z1) / 2);
    m.name = `plate_${side}`;
    bodyOf(`gripper/${side}_pad`).add(m);
  }

  // Whistle wraps: a textured sleeve over each tube (texture unwrapped from the venue video, whistle_wrap.json).
  // The forearm has its own texture: its two prints face opposite ways (whistle_wrap.json, `forearm`).
  const wrapMats = {};
  for (const [link, file] of [['upper_arm_link', 'whistle_wrap.png'], ['forearm_link', 'whistle_wrap_forearm.png']]) {
    wrapMats[link] = idMaterial('wrap');
    if (IDS) continue;
    const tex = await new THREE.TextureLoader().loadAsync(ASSETS + file);
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.anisotropy = 8;
    wrapMats[link] = new THREE.MeshPhysicalNodeMaterial({ map: tex, roughness: 0.55, sheen: 0.3, clearcoat: 0.1 });
  }
  for (const link of ['upper_arm_link', 'forearm_link']) {
    const tube = bodyOf(link).children.find((c) => c.isMesh && c.material.userData.wrap);
    if (!tube) throw new Error(`no wrap tube on ${link}`);
    const e = geomEnds(tube);
    // three's cylinder top (+y, uv v = 1, image row 0) must land on the narrow end, at +z after rotateX.
    if (e.rhi >= e.rlo) throw new Error(`${link}: narrow end not at +z`);
    // The wrap stops short of the wide end: a bare polished band shows there (real left camera frame 0, about
    // 8 px on a 40 px tube, about 25 mm).
    const bare = 0.025, len = e.zmax - e.zmin - bare;
    const rAt = (z) => e.rlo + (e.rhi - e.rlo) * (z - e.zmin) / (e.zmax - e.zmin);
    const geo = new THREE.CylinderGeometry(e.rhi * 1.01 + 0.0005, rAt(e.zmin + bare) * 1.01 + 0.0005, len, 96, 1, true);
    geo.rotateX(Math.PI / 2);
    const sleeve = shadow(new THREE.Mesh(geo, wrapMats[link]));
    sleeve.position.z = e.zmax - len / 2;
    sleeve.name = `wrap_${link}`;
    tube.add(sleeve);
  }

  addCables(sim, bodyOf);

  // Pedestal base plate (capture 2 fused mesh, tmp/robot/disc_fit.py): a white disc on the floor, top at z -0.652
  // (median of its bright top), rim radius 0.374 (0.355 to 0.374 over the arc seen behind the robot; the
  // organisers' 0.405 / 1.0842 = 0.374), centred on the organisers' disc scaled about the base, top colour
  // (206, 198, 183) under the room lights. The organisers' disc (z -0.80 to -0.67, partly under our floor)
  // is hidden; MuJoCo keeps it.
  const orgDisc = sim.robotRoot.children.find((c) => c.name === 'pedestal_disc');
  if (!orgDisc) throw new Error('no pedestal_disc');
  orgDisc.visible = false;
  const plateTop = -0.652, floorZ = -0.738;
  const plate = shadow(new THREE.Mesh(new THREE.CylinderGeometry(0.374, 0.374, plateTop - floorZ, 128),
    IDS ? idMaterial('baseHousing') : new THREE.MeshPhysicalNodeMaterial({ color: srgb(196, 192, 184), roughness: 0.45, clearcoat: 0.2 })));
  plate.rotation.x = Math.PI / 2;
  plate.position.set(0.054 / 1.0842, -0.0214 / 1.0842, (plateTop + floorZ) / 2);
  plate.name = 'pedestal_plate';
  sim.robotRoot.add(plate);

  // ROBOTIQ lettering on both broad faces of the gripper body (real left camera frames 3 and 4: light grey
  // capitals just above the finger links, (185, 186, 190) in light). Drawn text, sized from frame 4 (about 45 x 7 mm, inference).
  if (!IDS) {
    const c = document.createElement('canvas');
    c.width = 512; c.height = 80;
    const x = c.getContext('2d');
    x.fillStyle = '#b9babe'; x.font = 'bold 64px Arial, Helvetica, sans-serif'; x.textAlign = 'center'; x.textBaseline = 'middle';
    x.fillText('ROBOTIQ', 256, 42);
    const map = new THREE.CanvasTexture(c);
    map.colorSpace = THREE.SRGBColorSpace;
    map.wrapS = map.wrapT = THREE.RepeatWrapping;
    map.repeat.set(-1, -1);  // the plane's uv runs against the text here (checked on left camera frame 4)
    const logoMat = new THREE.MeshPhysicalNodeMaterial({ map, roughness: 0.5, alphaTest: 0.4, polygonOffset: true, polygonOffsetFactor: -2 });
    const gbase = bodyOf('gripper/base').children.find((m) => m.isMesh);
    const bb = new THREE.Box3().setFromBufferAttribute(gbase.geometry.attributes.position);
    for (const sx of [-1, 1]) {
      const logo = new THREE.Mesh(new THREE.PlaneGeometry(0.045, 0.007), logoMat);
      logo.position.set(sx * (sx > 0 ? bb.max.x : -bb.min.x) * 1.002, 0, bb.max.z - 0.04);
      logo.lookAt(logo.position.clone().add(new THREE.Vector3(sx, 0, 0)));
      logo.rotateZ(Math.PI / 2 * sx);
      logo.name = 'robotiq_logo';
      gbase.add(logo);
    }
  }

  // Purple collar under the wrist (right camera frame 6: about 20 mm band between the tool flange and the
  // gripper coupling, the same purple as the wraps).
  const collar = shadow(new THREE.Mesh(new THREE.CylinderGeometry(0.047, 0.047, 0.022, 64), IDS ? idMaterial('wrap') : new THREE.MeshPhysicalNodeMaterial({ color: PURPLE, roughness: 0.55, sheen: 0.3 })));
  collar.rotation.x = Math.PI / 2;  // axis along the tool z
  collar.position.z = 0.011;
  collar.name = 'wrist_collar';
  bodyOf('tool0').add(collar);

  // Wrist camera and handle (right camera frames 6 and 11, venue video). The organisers' wrist camera box is
  // the Orbbec bar; on its back sits a black cylindrical grip (purple ring at the outer end) and, at its inner
  // end, a black box with a red button and a white label. Sizes read from the right camera frame 6 against the
  // 90 mm bar (inference, not measured on site).
  const camBox = bodyOf('tool0').children.find((c) => c.name === 'wrist_camera_visual');
  if (!camBox) throw new Error('no wrist_camera_visual on tool0');
  const mat = (cls, o) => (IDS ? idMaterial(cls) : new THREE.MeshPhysicalNodeMaterial(o));
  const black = mat('handle', { color: srgb(24, 23, 22), roughness: 0.35, clearcoat: 0.3 });
  camBox.material = black;
  const s = new THREE.Box3().setFromBufferAttribute(camBox.geometry.attributes.position).getSize(new THREE.Vector3());
  const inv = camBox.quaternion.clone().invert();
  const back = new THREE.Vector3(0, 0, 1).applyQuaternion(sim.cameras.wrist.quaternion).applyQuaternion(inv);  // camera looks along -z
  const axis = ['x', 'y', 'z'].reduce((a, k) => (Math.abs(back[k]) > Math.abs(back[a]) ? k : a), 'y');
  const up = new THREE.Vector3(); up[axis] = Math.sign(back[axis]);
  const inner = Math.sign(camBox.position.clone().negate().applyQuaternion(inv).x);  // toward the tool axis
  const half = s[axis] / 2;
  const grip = shadow(new THREE.Mesh(new THREE.CylinderGeometry(0.013, 0.013, 0.06, 32), black));
  grip.rotation.z = Math.PI / 2;  // along the bar (x)
  grip.position.copy(up).multiplyScalar(half + 0.015).add(new THREE.Vector3(-inner * 0.01, 0, 0));
  const ring = shadow(new THREE.Mesh(new THREE.CylinderGeometry(0.0138, 0.0138, 0.01, 32), mat('handle', { color: srgb(70, 70, 70), roughness: 0.8 })));
  ring.rotation.z = Math.PI / 2;
  ring.position.copy(grip.position).add(new THREE.Vector3(-inner * 0.03, 0, 0));
  const box = shadow(new THREE.Mesh(new RoundedBoxGeometry(0.034, 0.034, 0.034, 4, 0.007), black));
  box.position.copy(up).multiplyScalar(half + 0.02).add(new THREE.Vector3(inner * 0.036, 0, 0));
  const red = mat('handle', { color: srgb(200, 40, 40), roughness: 0.3, clearcoat: 0.6 });
  const button = shadow(new THREE.Mesh(new THREE.SphereGeometry(0.007, 24, 12, 0, 2 * Math.PI, 0, Math.PI / 2), red));  // low dome (judge round 6)
  button.scale.y = 0.5;
  button.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), up);
  button.position.copy(box.position).addScaledVector(up, 0.016).add(new THREE.Vector3(inner * 0.006, 0, 0));
  const label = shadow(new THREE.Mesh(new THREE.BoxGeometry(0.012, 0.012, 0.012), mat('handle', { color: srgb(200, 200, 196), roughness: 0.6 })));
  label.position.copy(box.position).addScaledVector(up, 0.0123).add(new THREE.Vector3(-inner * 0.011, 0, 0));
  camBox.add(grip, ring, box, button, label);
}
