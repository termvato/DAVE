import * as THREE from 'three/webgpu';
import { vec4, positionLocal, cameraPosition, modelWorldMatrixInverse } from 'three/tsl';
import { ROOM } from './common.js';

// Outside the windows, four real layers, all reprojected from LiDAR capture 2's posed colour frames by
// photoreal/exterior_bake.py (frames and coverage in assets/venue/real/exterior/sources.json), so world verticals
// stay vertical and parallax through each window is right:
//   terrace floor, a vertical "board" (terrace furniture, planters, parapet as seen from the room), the London
//   skyline (cylinder, sky cut out) and a sky dome (the real overcast sky behind the skyline, glass reflections
//   removed, extended to the whole sky). Their light follows the time of day, cloud and rain (setParams).
// Materials are plain map x colour (unlit), so the rasteriser and the path tracer draw them the same way.
// Layer geometry: measured on capture 2 by exterior_bake.py and read from sources.json (layers), so the bake and the
// scene cannot disagree: terrace floor z, the tile's real extent and grout phase, the board's plan polyline and
// cap height, the parapet, the skyline cylinder.
const SKY_R = 1000;                // sky dome; sky_dome.jpg: azimuth 0..360 deg, elevation 90..-10 deg
// Far layers are drawn shrunk towards the camera (same rays, so the same image and parallax) to fit the
// cameras' 30 m far plane: skyline 200 m -> 20 m, sky 1 km -> 25 m. The path tracer uses the true geometry.
const CITY_SCALE = 0.1, SKY_SCALE = 0.025;
const DEG = Math.PI / 180;
// The parapet face's colour, sampled from board.png top rows (y -6.5..-4.5, z 0.35..0.5): grey render.
const PARAPET = new THREE.Color(0.16, 0.17, 0.17);

export async function build({ group }) {
  const loader = new THREE.TextureLoader();
  const tex = async (name, wrapS = THREE.ClampToEdgeWrapping) => {
    const t = await loader.loadAsync(`./assets/venue/real/exterior/${name}`);
    t.colorSpace = THREE.SRGBColorSpace;
    t.wrapS = wrapS;
    t.anisotropy = 8;
    return t;
  };
  const [floorTex, boardTex, cityTex, skyTex, src] = await Promise.all([
    tex('floor_tile.png', THREE.RepeatWrapping), tex('board.png', THREE.MirroredRepeatWrapping),
    tex('city.png', THREE.RepeatWrapping), tex('sky_dome.jpg', THREE.RepeatWrapping),
    fetch('./assets/venue/real/exterior/sources.json').then((r) => r.json())]);
  floorTex.wrapT = THREE.RepeatWrapping;
  const L = src.layers;
  const FLOOR_Z = L.floor_tile.z, CAP_Z = L.board.z[1], CAP_X = L.parapet.x;
  const CITY_R = L.city.radius, CITY_Z0 = L.city.z0, CITY_AZ = L.city.azimuth_deg, CITY_EL = L.city.elevation_deg;

  const shrink = (m, s) => {
    const camLocal = modelWorldMatrixInverse.mul(vec4(cameraPosition, 1)).xyz;
    m.positionNode = camLocal.add(positionLocal.sub(camLocal).mul(s));
  };
  const unlit = (map, o = {}) => new THREE.MeshBasicNodeMaterial({ map, side: THREE.DoubleSide, ...o });

  // Terrace floor: from the outer wall face to the parapet, the real tile row repeated in phase with the real grout
  // grid (u along y, v along x). It runs on behind the board, whose texels that showed this floor are cut out.
  const xWall = ROOM.wallX - ROOM.wallT;
  const [tx0, tx1] = L.floor_tile.x, [ty0, ty1] = L.floor_tile.y;
  const tuv = (x, y) => [(y - ty0) / (ty1 - ty0), -(x - tx0) / (tx1 - tx0)];  // image row 0 = x tx0 = v 1
  const poly = L.board.polyline_yx;  // [[y, x], ...] in plan view
  const floorMat = unlit(floorTex), boardMat = unlit(boardTex, { alphaTest: 0.5 });
  const fp = [], fu = [], fi = [];
  poly.forEach(([y], i) => {
    fp.push(xWall, y, FLOOR_Z, CAP_X, y, FLOOR_Z);
    fu.push(...tuv(xWall, y), ...tuv(CAP_X, y));
    if (i) { const k = 2 * i; fi.push(k - 2, k - 1, k, k - 1, k + 1, k); }
  });
  const floor = new THREE.Mesh(geometry(fp, fu, fi), floorMat);
  floor.name = 'terraceFloor';
  // Board: terrace furniture, planters and parapet as seen from the room, standing on the polyline; u by y over the
  // texture's y span (mirrored beyond it), v from the cap (1) to the floor (0).
  const [by0, by1] = L.board.y;
  const bp = [], bu = [], bi = [];
  poly.forEach(([y, x], i) => {
    bp.push(x, y, CAP_Z, x, y, FLOOR_Z);
    const u = (y - by0) / (by1 - by0);
    bu.push(u, 1, u, 0);
    if (i) { const k = 2 * i; bi.push(k - 2, k - 1, k, k - 1, k + 1, k); }
  });
  const board = new THREE.Mesh(geometry(bp, bu, bi), boardMat);
  board.name = 'terraceBoard';
  const yA = poly[0][0], yB = poly[poly.length - 1][0];
  // Parapet behind the board up to the cap, seen only over the board's top edge.
  const parapetMat = new THREE.MeshBasicNodeMaterial({ color: PARAPET.clone() });
  const parapet = new THREE.Mesh(new THREE.BoxGeometry(0.3, yB - yA, CAP_Z - FLOOR_Z), parapetMat);
  parapet.position.set(CAP_X - 0.15, (yA + yB) / 2, (CAP_Z + FLOOR_Z) / 2);
  parapet.name = 'parapet';
  // Skyline: cylinder about the origin, rows uniform in elevation, sky cut out by the texture's alpha.
  const cityMat = unlit(cityTex, { alphaTest: 0.5 });
  shrink(cityMat, CITY_SCALE);
  const city = new THREE.Mesh(arcGeometry(CITY_R, CITY_AZ, CITY_EL, 140, 44, CITY_Z0), cityMat);
  city.name = 'skyline';
  // Sky dome.
  const skyMat = unlit(skyTex, { depthWrite: false });
  shrink(skyMat, SKY_SCALE);
  const sky = new THREE.Mesh(arcGeometry(SKY_R, [0, 360], [90, -10], 96, 40, null), skyMat);
  sky.name = 'skyDome';
  sky.renderOrder = -1;
  // Bistro set by window 4, in front of the board: round marble table and a dark wicker chair. Position and
  // height from a plane sweep of capture 2 frames at table-top height (tmp/exterior/scripts/table_sweep.py: top
  // sharp at 0.73 m, centre x -2.81, y 1.65, diameter 0.6 m); colours sampled there: marble (176, 187, 193),
  // wicker (49, 40, 37). Simple shapes: seen through the glass from 3 m and more.
  const marbleMat = new THREE.MeshBasicNodeMaterial({ color: new THREE.Color().setRGB(176 / 255, 187 / 255, 193 / 255, THREE.SRGBColorSpace) });
  const wickerMat = new THREE.MeshBasicNodeMaterial({ color: new THREE.Color().setRGB(49 / 255, 40 / 255, 37 / 255, THREE.SRGBColorSpace) });
  const MARBLE = marbleMat.color.clone(), WICKER = wickerMat.color.clone();
  const bistro = new THREE.Group();
  bistro.name = 'bistroSet';
  const cylZ = (r0, r1, h, mat, x, y, z) => {
    const m = new THREE.Mesh(new THREE.CylinderGeometry(r1, r0, h, 32), mat);
    m.rotation.x = Math.PI / 2;
    m.position.set(x, y, z);
    return m;
  };
  const T = [-2.81, 1.65], TOP = FLOOR_Z + 0.73;
  bistro.add(cylZ(0.3, 0.3, 0.025, marbleMat, T[0], T[1], TOP - 0.0125), cylZ(0.03, 0.03, 0.7, wickerMat, T[0], T[1], FLOOR_Z + 0.35),
    cylZ(0.2, 0.2, 0.02, wickerMat, T[0], T[1], FLOOR_Z + 0.01));
  const chairBox = (w, d, h, x, y, z) => { const m = new THREE.Mesh(new THREE.BoxGeometry(w, d, h), wickerMat); m.position.set(x, y, z); return m; };
  const C0 = [T[0] + 0.33, T[1] - 0.32];  // chair between the table and window 4's right edge (frames 401, 445)
  bistro.add(chairBox(0.5, 0.5, 0.06, C0[0], C0[1], FLOOR_Z + 0.45), chairBox(0.5, 0.05, 0.45, C0[0], C0[1] - 0.25, FLOOR_Z + 0.68));
  for (const [dx, dy] of [[-0.22, -0.22], [0.22, -0.22], [-0.22, 0.22], [0.22, 0.22]]) bistro.add(chairBox(0.02, 0.02, 0.45, C0[0] + dx, C0[1] + dy, FLOOR_Z + 0.22));
  group.add(bistro);
  for (const m of [floor, board, parapet, city, sky]) {
    m.castShadow = m.receiveShadow = false;
    m.frustumCulled = false;
    if (!m.geometry.attributes.normal) m.geometry.computeVertexNormals();
    group.add(m);
  }
  return {
    setParams(p) {
      const s = skyState(p);
      for (const m of [floorMat, boardMat, cityMat]) m.color.copy(s.outside);
      parapetMat.color.copy(s.outside).multiply(PARAPET);
      marbleMat.color.copy(s.outside).multiply(MARBLE);
      wickerMat.color.copy(s.outside).multiply(WICKER);
      skyMat.color.copy(s.sky);
    },
  };
}

function geometry(pos, uvs, idx) {
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  g.setIndex(idx);
  return g;
}

// Part of a cylinder (z0 a number: rows at z0 + R tan(elevation)) or of a sphere (z0 null), azimuth and elevation
// ranges in degrees from the first (u 0 / v 1) to the second (u 1 / v 0).
function arcGeometry(R, [az0, az1], [el0, el1], nA, nE, z0) {
  const pos = [], uvs = [], idx = [];
  for (let j = 0; j <= nE; j++) {
    const el = (el0 + (el1 - el0) * j / nE) * DEG;
    for (let i = 0; i <= nA; i++) {
      const az = (az0 + (az1 - az0) * i / nA) * DEG;
      if (z0 === null) pos.push(R * Math.cos(el) * Math.cos(az), R * Math.cos(el) * Math.sin(az), R * Math.sin(el));
      else pos.push(R * Math.cos(az), R * Math.sin(az), z0 + R * Math.tan(el));
      uvs.push(i / nA, 1 - j / nE);
    }
  }
  for (let j = 0; j < nE; j++) for (let i = 0; i < nA; i++) {
    const a = j * (nA + 1) + i, b = a + 1, c = a + nA + 1, e = c + 1;
    idx.push(a, c, b, b, c, e);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  g.setIndex(idx);
  g.computeVertexNormals();
  return g;
}

// Outside light and sky colour from the time of day: the same solar arc as sim.js setParams (London, late
// November: sunrise ~7:40, noon elevation ~16 deg, sunset ~16:00). Linear colours, before exposure.
// Calibration: at midday overcast the layers render at capture 2's own levels (frame 601: sky (194, 220, 242),
// terrace floor (177, 179, 181)); around 08:00 the sky turns the deep blue of the dataset's early episodes
// (left camera window pixels (61, 120, 191)), and bright cyan-white by ~10:00.
const C = (r, g, b) => new THREE.Color(r, g, b);
const lerp = (a, b, t) => new THREE.Color().copy(a).lerp(b, Math.min(Math.max(t, 0), 1));
function skyState(p) {
  const dayFrac = (p.hour - 7.7) / (16.0 - 7.7);
  const elev = dayFrac > 0 && dayFrac < 1 ? 16 * Math.sin(Math.PI * dayFrac) : -10 * Math.min(Math.abs(dayFrac), Math.abs(dayFrac - 1)) - 1;
  const day = THREE.MathUtils.smoothstep(elev, -5, 12);  // night 0 .. full day 1
  // Hue over the photo's own (neutralised) colours: night (London light pollution), blue hour, overcast day.
  let hue = lerp(C(0.9, 0.6, 0.4), C(0.25, 0.55, 1.6), THREE.MathUtils.smoothstep(elev, -8, -2));
  hue = lerp(hue, C(0.8, 1.0, 1.18), THREE.MathUtils.smoothstep(elev, 1, 12));
  hue = lerp(hue, hue.clone().multiply(C(0.7, 0.85, 1.25)), (1 - p.cloud) * day);  // clearer: bluer
  hue = lerp(hue, C(0.9, 0.95, 1.05), p.rain * 0.6);                              // rain: greyer
  const level = (0.01 + day ** 1.3) * (1 - 0.45 * p.rain);
  const sky = hue.multiplyScalar(0.85 * level);
  const tint = lerp(C(0.55, 0.65, 1.0), C(1, 1.03, 1.08), THREE.MathUtils.smoothstep(elev, -2, 8));  // day: capture 2 frames 601 and 641 average
  const outside = tint.multiplyScalar((0.01 + 0.45 * day) * (1 - 0.4 * p.rain));
  return { sky, outside };
}
