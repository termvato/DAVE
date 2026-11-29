import * as THREE from 'three/webgpu';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
import { ROOM, mulberry } from './common.js';

// Everything small around the robot cell: the two camera tripods with their Orbbec Gemini 336 cameras and
// cables, the floor tape rectangle, the black-and-white tape on the table's far edge, masking tape under the
// mini tripod's feet, the teach pendant, laptop, can and cup at the table's near end, the robot's control box,
// the lime cable reel and the cable heaps on the floor.
//
// Positions: LiDAR capture 1 (fe57344849) and capture 2 (257f4ff57c), metric registrations. "cap1 f120
// (u,v)" is pixel (u,v) of rgb.mp4 frame 120; "tri" = closest point of two such rays (gap in mm), "depth" = the
// LiDAR depth at that pixel. Colours: median of a 9x9 patch at the given pixel, or of a 5x5 patch of a real
// policy frame (web/out/real). Scratch tool used: tmp/cellprops/pt.py.
const C = {
  tripod: 0x0e1213,      // cap1 f0 (520,300): matte black (the leg samples, #252116 at (1450,305), carry the sun's tint)
  column: 0x0e1213,      // same black for the column and the twist locks (shinier)
  head: 0x0e1213,        // cap1 f0 (520,300): ball head body
  knob: 0x5da4d1,        // cap1 f0 (545,365): blue knob caps on the ball head
  camBlack: 0x1c1d1f,    // real_0_right (625,215) region: left camera body seen from the right camera (dark)
  foam: 0x363c3f,        // real_0_right (577,287): mini tripod foam legs (cap1 f300 in sun: #454949)
  // Masking tape: mean of real_0_right (555,309) #9c8f7e and (584,266) #928484 is #978a81; scaled by 0.45 so the
  // render gives back that pixel colour under the current lights (render had #d3c1c9 there with the raw value,
  // and the path tracer still reads it as white at 0.6).
  maskTape: 0x443e3a,
  tapeY: 0xf8e633,       // cap1 f300 (670,690): tape yellow, paler than the sunlit floor sample (#fadd1f at cap1 f0 (1255,160))
  tapeK: 0x262518,       // cap1 f0 (1225,215): floor tape black
  bwWhite: 0xfafafa,     // cap1 f300 (1350,1195): edge tape white
  bwBlack: 0x1d1d1b,     // cap1 f300 (1435,1180) reads #574d3e under sun glare on gloss; black tape
  cable: 0x1a1c18,       // real_0_left (60,200): black cables at the table's near end
  pendant: 0x97adb6,     // mean of cap1 f300 (640,640) #b4ccd6 (sunlit) and real_0_left (150,186) #7a8d95 (dim): frame
  screen: 0x5e9fc0,      // cap1 f300 (590,680): pendant screen (pale blue interface)
  estop: 0xf65440,       // cap1 f300 (597,731): emergency stop
  cup: 0xfdfffe,         // cap1 f0 (1130,1240)
  laptopGrey: 0x666666,  // real_0_left (15,213): closed laptop at the near end
  case: 0x1f241f,        // real_6_left (80,188): flat black case at the near end
  reel: 0xa5aa01,        // cap2 f800 (1850,250): lime cable reel
  reelWhite: 0x9da4a6,   // cap2 f800 (1760,260)
  box: 0x4a4239,         // cap2 f850 (1100,560): control box face
  boxBlack: 0x120e0f,    // cap2 f850 (1230,430)
};

const mats = {};
function mat(name, o = {}) {
  const key = name + JSON.stringify(o);
  mats[key] ??= new THREE.MeshPhysicalNodeMaterial({ color: C[name], roughness: 0.6, metalness: 0, ...o });
  return mats[key];
}

export async function build({ sim, group }) {
  const F = ROOM.floor;
  group.add(tallTripod(sim.cameras.right, F));
  group.add(miniTripod(sim.cameras.left));
  group.add(orbbec(sim.cameras.right, 'camBlack'));  // judges 1, 3 and 5 read the real one as dark gunmetal
  group.add(orbbec(sim.cameras.left, 'camBlack'));
  group.add(cameraCables(sim, F));
  group.add(floorTape(F));
  group.add(edgeTape());
  group.add(pendant());
  group.add(nearEnd());
  group.add(controlBox(F));
  group.add(cableReel(F));
  group.add(floorCables(F));
  group.traverse((o) => { if (o.isMesh) o.castShadow = o.receiveShadow = true; });
  return {};
}

// Cylinder between two points.
function rod(a, b, r, m, seg = 12, r1 = r) {
  const d = new THREE.Vector3().subVectors(b, a);
  const mesh = new THREE.Mesh(new THREE.CylinderGeometry(r1, r, d.length(), seg), m);
  mesh.position.copy(a).addScaledVector(d, 0.5);
  mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), d.clone().normalize());
  return mesh;
}
const V = (x, y, z) => new THREE.Vector3(x, y, z);

// Telescopic leg: sections tapering from the top, a twist lock at each joint, a rubber foot.
function leg(top, foot, rTop, sections, m, lockM) {
  const g = new THREE.Group();
  const n = sections;
  for (let i = 0; i < n; i++) {
    const a = top.clone().lerp(foot, i / n), b = top.clone().lerp(foot, (i + 1) / n);
    const r = rTop * (1 - 0.13 * i);
    g.add(rod(a, b, r, m));
    if (i > 0) g.add(rod(a.clone().lerp(top, 0.035 / top.distanceTo(foot) * n), a.clone().lerp(foot, 0.012 / a.distanceTo(foot)), r + 0.005, lockM));
  }
  const dir = new THREE.Vector3().subVectors(foot, top).normalize();
  g.add(rod(foot.clone().addScaledVector(dir, -0.03), foot, rTop * 0.7, lockM, 10, rTop * 0.55));
  return g;
}

// Tall tripod under the right camera. Spider (leg hub): tri cap1 f0 (1075,395) / f120 (1160,1100) = (1.138,
// -0.220, 0.087), 3 mm gap. Feet on the floor, depth cap1 f0 (1805,255) (1690,735) (1360,455) = (1.444,-0.252),
// (0.993,-0.499), (0.982,0.070) (the first registration's triangulation gave the same within 3 mm). Column from the
// spider up to the ball head under the camera; camera head tri cap1 f0 (430,330) / f120 (480,1250) = (1.087,
// -0.184, 0.580), within 3 cm of the right camera's calibrated pose. Legs: four sections with twist locks
// (cap1 f0), the top of one leg in a foam grip.
function tallTripod(cam, F) {
  const g = new THREE.Group();
  g.name = 'tallTripod';
  const black = mat('tripod', { roughness: 0.75, metalness: 0 });
  const lock = mat('column', { roughness: 0.25, metalness: 0.85 });  // metal twist locks catch highlights
  const apex = V(1.138, -0.22, 0.087);
  const feet = [V(1.444, -0.252, F), V(0.993, -0.499, F), V(0.982, 0.07, F)];
  const hub = new THREE.Mesh(new THREE.CylinderGeometry(0.034, 0.03, 0.055, 20), lock);
  hub.rotation.x = Math.PI / 2;
  hub.position.copy(apex);
  g.add(hub);
  feet.forEach((f, i) => {
    const top = apex.clone().lerp(f, 0.04);
    g.add(leg(top, f, 0.0095, 4, black, lock));
    if (i === 1) g.add(rod(top.clone().lerp(f, 0.04), top.clone().lerp(f, 0.22), 0.0145, mat('foam', { roughness: 0.9 }), 14));
  });
  const head = ballHead(cam, 1);
  const headBase = head.userData.base;
  // Column end hanging below the spider, with a hook (cap1 f0, f120).
  const low = apex.clone().add(V(0, 0, -0.2));
  g.add(rod(low, apex.clone().add(V(0, 0, 0.03)), 0.011, lock));
  const hook = new THREE.Mesh(new THREE.TorusGeometry(0.012, 0.0025, 8, 20, Math.PI * 1.4), lock);
  hook.rotation.x = Math.PI / 2;
  hook.position.copy(low).add(V(0, 0, -0.012));
  g.add(hook);
  g.add(rod(apex, headBase, 0.012, lock));
  g.add(rod(apex.clone().lerp(headBase, 0.5), apex.clone().lerp(headBase, 0.56), 0.0155, black));  // column lock
  g.add(head);
  return g;
}

// Ball head: base drum, ball, clamp on the camera's underside (under the body's centre, behind the optical
// centre, so it stays out of the camera's own view), two knobs with blue caps (cap1 f0 close-up).
// userData.base = bottom of the drum, where the column or stem ends.
function ballHead(cam, s) {
  const g = new THREE.Group();
  const m = mat('head', { roughness: 0.3, metalness: 0.5 });
  const loc = (x, y, z) => V(x, y, z).applyQuaternion(cam.quaternion).add(cam.position);
  const mount = loc(0, -0.0145, 0.013);
  const clamp = new THREE.Mesh(new THREE.BoxGeometry(0.045 * s, 0.012 * s, 0.04 * s), m);
  clamp.position.copy(loc(0, -0.0145 - 0.006 * s, 0.013));
  clamp.quaternion.copy(cam.quaternion);
  g.add(clamp);
  const ball = mount.clone().add(V(0, 0, -0.03 * s));
  const base = ball.clone().add(V(0, 0, -0.04 * s));
  g.add(rod(ball, loc(0, -0.0145 - 0.01 * s, 0.013), 0.008 * s, m));
  const sphere = new THREE.Mesh(new THREE.SphereGeometry(0.019 * s, 20, 14), m);
  sphere.position.copy(ball);
  g.add(sphere);
  g.add(rod(base, base.clone().lerp(ball, 0.6), 0.024 * s, m, 20));
  const kz = base.clone().lerp(ball, 0.35);
  for (const [dx, dy] of [[1, 0], [0, 1]]) {
    const out = kz.clone().add(V(dx * 0.038 * s, dy * 0.038 * s, 0));
    g.add(rod(kz, out, 0.0055 * s, m));
    g.add(rod(out, out.clone().add(V(dx * 0.012 * s, dy * 0.012 * s, 0)), 0.011 * s, m, 16));
    g.add(rod(out.clone().add(V(dx * 0.012 * s, dy * 0.012 * s, 0)), out.clone().add(V(dx * 0.0135 * s, dy * 0.0135 * s, 0)), 0.0085 * s, mat('knob', { roughness: 0.4 }), 16));
  }
  g.userData.base = base;
  return g;
}

// Mini tripod on the table under the left camera: two foam-covered legs and a thin one, masking tape under the
// feet. Placed from the right policy frames (what the policy sees): the masking tape under two feet at
// real_0_right pixels (584,266) and (555,309), back-projected through the calibrated right camera onto the table
// top, = (0.996,0.375) and (1.029,0.257); the thin third leg reaches the far edge (real_8_right). The LiDAR
// measurements below put the whole tripod about 3.5 cm nearer -x, the same shift as between the LiDAR camera
// heads and the calibrated camera poses (left +0.031/-0.018, right +0.034/-0.014), so the policy frames win here.
// LiDAR feet: tri cap1 f120 / f300 (995,390)/(1580,978), (1015,540)/(1395,1072), (1072,435)/(1558,1188), 14 to 25 mm
// gaps, averaged with the LiDAR depth at the f120 pixels: (0.960,0.395), (0.970,0.252), (1.052,0.328). Leg hub:
// tri f120 (950,447) / f300 (1440,1080) = (0.999,0.334,0.084), 26 mm gap. Camera: tri (850,455)/(1290,1105) =
// (0.995,0.321,0.189), within 3 cm of the left camera's calibrated pose.
function miniTripod(cam) {
  const g = new THREE.Group();
  g.name = 'miniTripod';
  // LiDAR positions (above). The earlier placement went through the organisers' provisional right-camera pose and
  // sat 3.5 cm too far out, with a foot on the edge tape (user, 28 Nov); the side cameras now use the refitted
  // poses (measured/cameras.json), which agree with the LiDAR.
  const hub = V(0.999, 0.334, 0.084);
  const feet = [V(0.960, 0.395, 0.006), V(0.970, 0.252, 0.006), V(1.052, 0.328, 0.006)];
  const foam = mat('foam', { roughness: 1 });
  const m = mat('head', { roughness: 0.3, metalness: 0.5 });
  const hubMesh = new THREE.Mesh(new THREE.CylinderGeometry(0.017, 0.015, 0.03, 16), m);
  hubMesh.rotation.x = Math.PI / 2;
  hubMesh.position.copy(hub);
  g.add(hubMesh);
  const r = mulberry(11);
  feet.forEach((f, i) => {
    const top = hub.clone().lerp(f, 0.12);
    g.add(i < 2 ? rod(top, f, 0.011, foam, 14) : rod(hub, f, 0.0045, m, 10));
    const capEnd = f.clone().lerp(hub, -0.03);
    g.add(rod(f, capEnd, 0.0085, m, 12));
    // Masking tape square under the foot (about 3.5 cm in the right policy frames).
    const t = new THREE.Mesh(new THREE.PlaneGeometry(0.034 + 0.008 * r(), 0.03 + 0.008 * r()), mat('maskTape', { roughness: 0.75, polygonOffset: true, polygonOffsetFactor: -3 }));
    t.position.set(f.x, f.y, 0.0005);
    t.rotation.z = r() * Math.PI;
    g.add(t);
  });
  // Stem from the hub up to a small ball head under the camera.
  const head = ballHead(cam, 0.7);
  g.add(rod(hub, head.userData.base, 0.0065, m));
  g.add(head);
  return g;
}

// Orbbec Gemini 336 (124 x 29 x 26 mm, Orbbec data sheet): front glass with the lens windows, body, a finned
// back (cap1 f0 and f300 close-ups), USB-C plug out of one end. Placed at the camera pose (optical centre on the
// front face; three.js cameras look along -z).
function orbbec(cam, bodyColour) {
  const g = new THREE.Group();
  g.name = 'orbbec';
  const body = mat(bodyColour, { roughness: 0.5, metalness: bodyColour === 'fins' ? 0.3 : 0.2 });
  const glass = mat('head', { roughness: 0.08, metalness: 0, clearcoat: 1 });
  const shell = new THREE.Mesh(new THREE.BoxGeometry(0.124, 0.029, 0.016), body);
  shell.position.z = 0.011;
  const front = new THREE.Mesh(new THREE.BoxGeometry(0.122, 0.027, 0.004), glass);
  front.position.z = 0.002;
  g.add(shell, front);
  for (let i = 0; i < 9; i++) {
    const fin = new THREE.Mesh(new THREE.BoxGeometry(0.003, 0.024, 0.006), body);
    fin.position.set(-0.048 + i * 0.012, 0, 0.0215);
    g.add(fin);
  }
  for (const x of [-0.045, -0.02, 0.0, 0.045]) {
    const lens = new THREE.Mesh(new THREE.CircleGeometry(x === 0.0 ? 0.0055 : 0.0045, 20), mat('tripod', { roughness: 0.05, metalness: 0.8 }));
    lens.position.set(x, 0, -0.0002);
    lens.rotation.y = Math.PI;
    g.add(lens);
  }
  // Black cage holding the camera (cap1 f0 close-up): end brackets and a small plate on the back.
  const cage = mat('head', { roughness: 0.35, metalness: 0.4 });
  for (const x of [-0.065, 0.065]) {
    const end = new THREE.Mesh(new THREE.BoxGeometry(0.004, 0.031, 0.026), cage);
    end.position.set(x, 0, 0.013);
    g.add(end);
  }
  const plate = new THREE.Mesh(new THREE.BoxGeometry(0.04, 0.03, 0.004), cage);
  plate.position.set(0, 0, 0.0245);
  g.add(plate);
  const plug = new THREE.Mesh(new THREE.BoxGeometry(0.02, 0.01, 0.007), mat('bwWhite', { roughness: 0.5 }));
  plug.position.set(0.072, 0, 0.012);
  g.add(plug);
  g.position.copy(cam.position);
  g.quaternion.copy(cam.quaternion);
  return g;
}

function tube(points, r, m, closed = false) {
  const curve = new THREE.CatmullRomCurve3(points, closed, 'centripetal');
  return new THREE.Mesh(new THREE.TubeGeometry(curve, Math.max(16, points.length * 10), r, 6, closed), m);
}

// Coiled loop of cable lying on a surface at height z: centre, radius, turns, wobble.
function coil(cx, cy, z, rad, turns, r, seed) {
  const rnd = mulberry(seed);
  const pts = [];
  const n = Math.round(turns * 14);
  for (let i = 0; i <= n; i++) {
    const a = (i / 14) * 2 * Math.PI;
    const rr = rad * (0.85 + 0.3 * rnd());
    pts.push(V(cx + rr * Math.cos(a), cy + rr * 0.8 * Math.sin(a), z + 0.006 * (i / n)));
  }
  return pts;
}

// Camera cables (USB, about 5 mm). Left camera: out of the camera's end, across the table to the far edge at
// y 0.45 and down to the floor (cap1 f300, f120 and the right policy frames). Right camera: down the column and a
// leg to the floor. Both end in loose loops on the floor between the tall tripod's feet (cap1 f0, f120; cap2 f50).
function cameraCables(sim, F) {
  const g = new THREE.Group();
  g.name = 'cables';
  const m = mat('cable', { roughness: 0.55 });
  // Plug end of each camera body (local +x end, see orbbec()), then a short drop out of the plug.
  const end = (cam, d) => V(0.085 + d, 0, 0.012).applyQuaternion(cam.quaternion).add(cam.position);  // in sim.world's frame
  const l0 = end(sim.cameras.left, 0), l1 = end(sim.cameras.left, 0.04);
  const r0 = end(sim.cameras.right, 0), r1 = end(sim.cameras.right, 0.04);
  const z0 = F + 0.006;
  // A second, thinner strand runs beside each camera cable to the floor and loops on its own (cap1 f0, f120).
  g.add(tube([V(1.075, 0.46, -0.01), V(1.085, 0.44, -0.3), V(1.1, 0.41, -0.6), V(1.14, 0.37, z0), V(1.22, 0.3, z0), V(1.27, 0.18, z0), V(1.2, 0.12, z0), V(1.15, 0.2, z0), V(1.25, 0.26, z0), V(1.38, 0.2, z0)], 0.0018, m));
  g.add(tube([V(1.15, -0.215, 0.12), V(1.18, -0.26, -0.25), V(1.24, -0.33, -0.6), V(1.27, -0.36, z0), V(1.22, -0.45, z0), V(1.12, -0.42, z0), V(1.1, -0.3, z0), V(1.2, -0.25, z0), V(1.3, -0.28, z0)], 0.0018, m));
  g.add(tube([l0, l1, V(l1.x - 0.02, l1.y + 0.02, l1.z - 0.06), V(0.95, 0.45, 0.03), V(0.96, 0.49, 0.006),
    V(1.03, 0.5, 0.004), V(1.075, 0.47, -0.01), V(1.09, 0.45, -0.25), V(1.11, 0.43, -0.6), V(1.16, 0.4, z0), V(1.3, 0.3, z0),
    V(1.42, 0.12, z0), V(1.36, -0.05, z0), V(1.22, -0.06, z0), V(1.2, 0.05, z0), V(1.31, 0.08, z0), V(1.45, -0.1, z0), V(1.5, -0.35, z0)], 0.0025, m));
  g.add(tube([r0, r1, V(r1.x + 0.01, r1.y + 0.01, r1.z - 0.08), V(1.15, -0.2, 0.35), V(1.15, -0.215, 0.12),
    V(1.2, -0.3, -0.25), V(1.27, -0.38, -0.6), V(1.3, -0.4, z0), V(1.38, -0.5, z0), V(1.27, -0.62, z0),
    V(1.15, -0.55, z0), V(1.2, -0.42, z0), V(1.36, -0.4, z0), V(1.5, -0.35, z0), V(1.62, -0.3, z0)], 0.0025, m));
  return g;
}

// Hazard texture: stripes at 45 degrees, 4 tape widths per repeat (same layout as sim.js buildTape).
// Canvas = 4 tape widths long; `n` slanted blocks of colour b on colour a, each `frac` of its period, the top
// edge shifted by `slant` px against the bottom.
function stripes(a, b, n = 4, frac = 0.5, slant = 64) {
  const c = document.createElement('canvas');
  c.width = 256; c.height = 64;
  const x = c.getContext('2d');
  x.fillStyle = `#${a.toString(16).padStart(6, '0')}`; x.fillRect(0, 0, 256, 64);
  x.fillStyle = `#${b.toString(16).padStart(6, '0')}`;
  const P = 256 / n, w = P * frac;
  for (let i = -2 * P; i < 256 + 2 * P; i += P) { x.beginPath(); x.moveTo(i, 64); x.lineTo(i + w, 64); x.lineTo(i + w + slant, 0); x.lineTo(i + slant, 0); x.fill(); }
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  t.wrapS = THREE.RepeatWrapping;
  t.anisotropy = 8;
  return t;
}

function strip(map, a, b, z, w, rough) {
  const len = a.distanceTo(b);
  const t = map.clone();
  t.repeat.set(len / (w * 4), 1);
  t.needsUpdate = true;
  const mesh = new THREE.Mesh(new THREE.PlaneGeometry(len, w), new THREE.MeshPhysicalNodeMaterial({ map: t, roughness: rough, clearcoat: 0.2, polygonOffset: true, polygonOffsetFactor: -2 }));
  mesh.position.set((a.x + b.x) / 2, (a.y + b.y) / 2, z);
  mesh.rotation.z = Math.atan2(b.y - a.y, b.x - a.x);
  return mesh;
}

// Floor tape (yellow and black, 50 mm): three sides of a rectangle beyond the table's far edge, open towards
// the table. Corners, LiDAR depth in cap2 f50: (1165,232) = (1.707,0.503), (1525,488) = (1.745,-0.686), ends at
// the table (1092,535) = (1.012,0.453) and (1382,848) = (1.098,-0.737); all at floor height (-0.744..-0.759).
function floorTape(F) {
  const g = new THREE.Group();
  g.name = 'floorTape';
  const map = stripes(C.tapeY, C.tapeK);
  const z = F + 0.0006;
  const pts = [V(1.05, 0.478, z), V(1.72, 0.478, z), V(1.72, -0.712, z), V(1.1, -0.712, z)];
  for (let i = 0; i < 3; i++) g.add(strip(map, pts[i], pts[i + 1], z, 0.05, 0.6));
  return g;
}

// Black-and-white tape (50 mm) folded over the table's far edge; its top half (x 1.045..1.07) is modelled,
// y -0.546 .. 0.431: depth cap1 f0 (1320,760) = (1.038,-0.546) and cap1 f300 (1700,1100) = (1.050,0.431); the
// right policy frames show its white segments on the edge itself (real_6_right (612,348)).
function edgeTape() {
  const g = new THREE.Group();
  g.name = 'edgeTape';
  // Black tape with square-cut white blocks, about 1:1 along the edge with a 12 cm period (cap1 f300 close-up;
  // judge rounds 4 to 6): one block per canvas, the canvas stretched to 0.12 m.
  const map = stripes(C.bwBlack, C.bwWhite, 1, 0.5, 0);
  const band = strip(map, V(1.0575, -0.546, 0), V(1.0575, 0.431, 0), 0.0004, 0.025, 0.55);
  band.material.map.repeat.set(0.977 / 0.12, 1);
  g.add(band);
  return g;
}

// UR e-Series teach pendant lying on the table at the near end, long side along y: corners by LiDAR depth in
// cap2 f800 (1300,40) (1480,30) (1250,390) (1390,400) = x 0.12..0.36, y -0.96..-0.66; its top at z 0.04.
// Frame light blue-grey, screen, red emergency stop in a yellow collar; its cable runs to the near edge.
function pendant() {
  const g = new THREE.Group();
  g.name = 'pendant';
  const W = 0.235, L = 0.3, H = 0.03;
  const frame = new THREE.Mesh(new RoundedBoxGeometry(W, L, H, 3, 0.012), mat('pendant', { roughness: 0.5 }));
  frame.position.z = H / 2;
  // Screen: the pale blue interface (cap1 f300), lit only faintly by itself.
  const screen = new THREE.Mesh(new THREE.PlaneGeometry(W - 0.05, L - 0.08), new THREE.MeshPhysicalNodeMaterial({ color: C.screen, emissive: C.screen, emissiveIntensity: 0.08, roughness: 0.15, clearcoat: 1 }));
  screen.position.set(0, 0.012, H + 0.0005);
  // Emergency stop on the bezel at one short end (cap1 f300 close-up: no collar).
  const button = new THREE.Mesh(new THREE.CylinderGeometry(0.015, 0.017, 0.016, 24), mat('estop', { roughness: 0.35 }));
  button.rotation.x = Math.PI / 2;
  button.position.set(0.02, -L / 2 + 0.02, H + 0.008);
  g.add(frame, screen, button);
  // Left policy frames (real_0_left): the pendant spans pixels u 114..200 at v 179..190 near the table end, its
  // e-stop at u 172. Long side along x at y -0.95 from x 0.15 to 0.45 projects to u 194..119 (checked with the
  // calibrated left camera), e-stop at the -x end. (cap2 f800 had it at y -0.81, long side along y: it moves.)
  g.position.set(0.3, -0.95, 0);
  g.rotation.z = -Math.PI / 2;
  // Its cable leaves the +x end, runs back along the table to the robot-side edge (x 0.07) and down to the floor.
  const out = new THREE.Group();
  out.name = 'pendant';
  g.name = '';
  out.add(g, tube([V(0.455, -0.95, 0.02), V(0.5, -0.92, 0.006), V(0.47, -0.85, 0.004), V(0.3, -0.83, 0.004), V(0.12, -0.8, 0.004),
    V(0.07, -0.79, -0.01), V(0.06, -0.77, -0.3), V(0.12, -0.6, -0.72)], 0.0045, mat('cable', { roughness: 0.55 })));
  // The pendant cable's coiled stretch on the table (cap1 f300, cap2 f800).
  const helix = [];
  for (let i = 0; i <= 120; i++) { const t = i / 120, a = t * 2 * Math.PI * 14; helix.push(V(0.44 - 0.16 * t, -0.84 + 0.012 * Math.cos(a), 0.014 + 0.012 * Math.sin(a))); }
  out.add(tube(helix, 0.0025, mat('cable', { roughness: 0.55 })));
  return out;
}

// Near end of the robot table, as the left policy frames show it (real_0_left, real_6_left): a flat black case
// with cables spilling off it and a closed grey laptop beside it; back-projected onto the table top: case
// u 40..114 = x 0.47..0.68 at y -1.0; laptop u 0..45, v 203..216 = about (0.78,-0.93). (The LiDAR
// captures had an open laptop at the same place: cap2 f50 depth (870,1080) = (0.794,-0.830,0.116).) A paper cup,
// cap2 f50 (920,965) = (0.911,-0.716), out of the policy views; the cans and cups around it change between the
// two captures, so they are left out. The cup
// cap1 shows at (0.66,-0.70) is not in the policy frames (the left camera would see it at about (80,199)).
function nearEnd() {
  const g = new THREE.Group();
  g.name = 'nearEnd';
  const laptop = new THREE.Mesh(new THREE.BoxGeometry(0.31, 0.22, 0.016), mat('laptopGrey', { metalness: 0.6, roughness: 0.4 }));
  laptop.position.set(0.78, -0.93, 0.008);
  laptop.rotation.z = 0.3;
  const kase = new THREE.Mesh(new THREE.BoxGeometry(0.21, 0.15, 0.03), mat('case', { roughness: 0.7 }));
  kase.position.set(0.58, -1.0, 0.015);
  kase.rotation.z = 0.1;
  g.add(laptop, kase);
  const c = mat('cable', { roughness: 0.55 });
  g.add(tube([V(0.62, -0.93, 0.03), V(0.64, -0.88, 0.01), V(0.6, -0.84, 0.004), V(0.52, -0.86, 0.004), V(0.47, -0.9, 0.004), V(0.42, -1.0, 0.004), V(0.4, -1.06, -0.05)], 0.003, c));
  g.add(tube([V(0.66, -1.02, 0.015), V(0.7, -0.98, 0.004), V(0.66, -0.9, 0.004), V(0.56, -0.86, 0.004), V(0.5, -0.92, 0.004), V(0.46, -1.0, 0.004), V(0.42, -1.04, -0.04)], 0.0025, c));
  g.add(tube([V(0.52, -1.06, 0.02), V(0.47, -1.07, -0.02), V(0.45, -1.06, -0.2)], 0.003, c));
  // More of the tangle the left policy frames show around the case (real_0_left, real_6_left).
  g.add(tube([V(0.68, -0.96, 0.004), V(0.6, -0.9, 0.004), V(0.55, -0.82, 0.004), V(0.45, -0.8, 0.004), V(0.42, -0.9, 0.004), V(0.5, -0.97, 0.03), V(0.6, -1.0, 0.032), V(0.66, -1.06, 0.004), V(0.62, -1.08, -0.06)], 0.0022, c));
  g.add(tube([V(0.7, -0.86, 0.017), V(0.66, -0.8, 0.004), V(0.58, -0.76, 0.004), V(0.48, -0.78, 0.004), V(0.4, -0.84, 0.004), V(0.36, -0.94, 0.004), V(0.38, -1.03, 0.004), V(0.36, -1.06, -0.08)], 0.0022, c));
  g.add(tube([V(0.52, -0.93, 0.03), V(0.5, -0.89, 0.004), V(0.45, -0.86, 0.004), V(0.38, -0.88, 0.004), V(0.3, -0.85, 0.004), V(0.2, -0.86, 0.004), V(0.08, -0.84, 0.004), V(0.06, -0.82, -0.1)], 0.003, c));
  const cup = new THREE.Mesh(new THREE.CylinderGeometry(0.04, 0.03, 0.095, 24, 1, true), mat('cup', { roughness: 0.7, side: THREE.DoubleSide }));
  cup.rotation.x = Math.PI / 2;
  cup.position.set(0.9, -0.716, 0.0475);
  g.add(cup);
  return g;
}

// Robot control box, under the table beside the pedestal: face corners by LiDAR depth in cap2 f850
// (950,480) (1240,510) (1010,650) (1230,650) = x 0.09..0.30, y -0.09..-0.22, z -0.62..-0.23; a small black box
// beside it (1230,420) = (0.247,-0.300,-0.603).
function controlBox(F) {
  const g = new THREE.Group();
  g.name = 'controlBox';
  const box = new THREE.Mesh(new THREE.BoxGeometry(0.22, 0.25, 0.39), mat('box', { roughness: 0.55, metalness: 0.2 }));
  box.position.set(0.195, -0.03, -0.425);
  const small = new THREE.Mesh(new THREE.BoxGeometry(0.14, 0.1, 0.13), mat('boxBlack', { roughness: 0.6 }));
  small.position.set(0.25, -0.3, F + 0.065 + 0.07);
  g.add(box, small);
  return g;
}

// Lime cable reel on the floor under the near end: LiDAR depth cap2 f800 (1790,290) = (0.268,-0.813,-0.539),
// (1700,250) = (0.516,-0.853,-0.685); cap1 f120 (1260,1340) = (0.524,-0.847,-0.679), (1280,1390) = (0.539,-0.921);
// drum about 0.25 m across with white sockets on its face.
function cableReel(F) {
  const g = new THREE.Group();
  g.name = 'cableReel';
  // Lime flanges and hub, black cable wound on the core, white sockets on the top face (cap2 f800 close-up).
  const lime = mat('reel', { roughness: 0.45 });
  const disc = (r, h, z, m) => { const d = new THREE.Mesh(new THREE.CylinderGeometry(r, r, h, 32), m); d.rotation.x = Math.PI / 2; d.position.z = z; return d; };
  g.add(disc(0.125, 0.012, 0.006, lime), disc(0.125, 0.012, 0.184, lime), disc(0.06, 0.18, 0.095, lime));
  g.add(disc(0.108, 0.16, 0.095, mat('cable', { roughness: 0.5 })));
  const face = disc(0.07, 0.03, 0.205, mat('reelWhite', { roughness: 0.5 }));
  g.add(face);
  g.position.set(0.45, -0.86, F);
  return g;
}

// Cable heaps on the floor: under the table's near end by the pedestal (cap2 f850 depth (1450,250) =
// (0.168,-0.544), (1300,150) = (0.381,-0.569); f50 (1220,980) = (0.510,-0.499)) and behind the robot base
// (right policy frames: loops round the stool legs at x < 0, y 0.2..0.6).
function floorCables(F) {
  const g = new THREE.Group();
  g.name = 'floorCables';
  const m = mat('cable', { roughness: 0.55 });
  const z = F + 0.005;
  g.add(tube(coil(0.2, -0.52, z, 0.13, 3.2, 0, 21), 0.0045, m));
  g.add(tube(coil(0.4, -0.55, z, 0.11, 2.6, 0, 22), 0.004, m));
  g.add(tube(coil(0.5, -0.47, z, 0.08, 2.2, 0, 23), 0.004, m));
  g.add(tube(coil(-0.15, 0.35, z, 0.14, 2.4, 0, 24), 0.004, m));
  g.add(tube([V(0.05, 0.08, z), V(-0.05, 0.2, z), V(-0.2, 0.3, z), V(-0.3, 0.5, z), V(-0.15, 0.62, z), V(0.0, 0.55, z)], 0.0045, m));
  // Robot-side floor seen past the table edge by the wrist camera (real_0_wrist, real_10_wrist: loose loops).
  g.add(tube(coil(-0.22, -0.02, z, 0.12, 1.6, 0, 25), 0.004, m));
  g.add(tube(coil(-0.3, 0.22, z, 0.1, 1.3, 0, 26), 0.0035, m));
  g.add(tube(coil(-0.1, 0.12, z, 0.09, 1.8, 0, 30), 0.003, m));
  g.add(tube(coil(-0.35, -0.2, z, 0.12, 1.5, 0, 31), 0.0035, m));
  // A loose loop by the tall tripod's foot (cap1 f0, f120).
  g.add(tube(coil(1.3, -0.36, z, 0.08, 1.6, 0, 27), 0.0022, m));
  return g;
}
