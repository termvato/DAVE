// 3D hex map of the map slide: Great Britain in tiles, two units arriving by boat, the city of DAVE.
// Everything is procedural (geometry, canvas textures, shaders). Own palette, independent of the page theme.
import * as THREE from './vendor/three.module.js';

const host = document.querySelector('#map3d'), slide = document.querySelector('#s-map');
const TEAM = '#2f7bff', GOLD = '#ffd35a', INK = '#4e3520';

// ---------- small helpers
let seed = 20261128;
const rng = () => { seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
const rr = (a, b) => a + (b - a) * rng();
const pick = (a) => a[Math.floor(rng() * a.length)];
const clamp = (x, a, b) => Math.min(b, Math.max(a, x)), clamp01 = (x) => clamp(x, 0, 1);
const lerp = (a, b, t) => a + (b - a) * t;
const smooth = (a, b, x) => { const t = clamp01((x - a) / (b - a)); return t * t * (3 - 2 * t); };
const easeOutBack = (t) => 1 + 2.70158 * (t - 1) ** 3 + 1.70158 * (t - 1) ** 2;
const hash2 = (x, y) => { const s = Math.sin(x * 127.1 + y * 311.7) * 43758.5453; return s - Math.floor(s); };
const vnoise = (x, y) => {
  const xi = Math.floor(x), yi = Math.floor(y), xf = x - xi, yf = y - yi, u = xf * xf * (3 - 2 * xf), v = yf * yf * (3 - 2 * yf);
  return (hash2(xi, yi) * (1 - u) + hash2(xi + 1, yi) * u) * (1 - v) + (hash2(xi, yi + 1) * (1 - u) + hash2(xi + 1, yi + 1) * u) * v;
};
const col = (h) => new THREE.Color(h);
const mix = (a, b, t) => col(a).lerp(col(b), t);

// ---------- geography: longitude / latitude to world, pointy hexes in offset rows
const W = Math.sqrt(3), K = 7.5, COLS = 30, ROWS = 52, OX = COLS * W / 2, OZ = ROWS * 1.5 / 2, WORLD = 220;
const ll = (lon, lat) => [(lon + 7.6) * 0.59 * K - OX, (59.5 - lat) * K - OZ];
const unll = (x, z) => [(x + OX) / (0.59 * K) - 7.6, 59.5 - (z + OZ) / K];
const hexXZ = (c, r) => [W * (c + 0.5 * (r & 1)) - OX, 1.5 * r - OZ];
const nb = (c, r) => { const o = r & 1; return [[c + 1, r], [c + o, r + 1], [c + o - 1, r + 1], [c - 1, r], [c + o - 1, r - 1], [c + o, r - 1]]; };  // E SE SW W NW NE
const corner = (k) => { const a = Math.PI / 3 * k - Math.PI / 6; return [Math.cos(a), Math.sin(a)]; };
const hexDist = (a, b) => { const qa = a.c - (a.r - (a.r & 1)) / 2, qb = b.c - (b.r - (b.r & 1)) / 2, dq = qa - qb, dr = a.r - b.r; return Math.max(Math.abs(dq), Math.abs(dr), Math.abs(dq + dr)); };

const GB = [[-5.7, 50.07], [-5.2, 49.96], [-4.1, 50.35], [-3.65, 50.22], [-3.4, 50.6], [-2.45, 50.52], [-1.9, 50.6], [-1.3, 50.75], [-0.8, 50.73], [0.25, 50.74], [0.97, 50.91], [1.37, 51.13], [1.44, 51.38], [1.0, 51.37], [0.6, 51.42], [0.75, 51.55], [1.2, 51.78], [1.35, 51.95], [1.58, 52.08], [1.76, 52.48], [1.74, 52.6], [1.3, 52.93], [0.5, 52.95], [0.35, 52.8], [0.1, 52.9], [0.35, 53.15], [0.12, 53.58], [-0.3, 53.72], [-0.08, 54.12], [-0.4, 54.28], [-0.6, 54.49], [-1.15, 54.65], [-1.36, 54.9], [-1.42, 55.02], [-2.0, 55.77], [-2.13, 55.92], [-2.5, 56.0], [-3.2, 55.98], [-3.4, 56.03], [-2.6, 56.28], [-3.0, 56.45], [-2.55, 56.55], [-2.07, 57.15], [-1.78, 57.5], [-2.0, 57.7], [-3.3, 57.72], [-4.2, 57.5], [-3.78, 57.87], [-4.0, 57.88], [-3.65, 58.12], [-3.08, 58.44], [-3.02, 58.64], [-3.37, 58.67], [-4.0, 58.6], [-5.0, 58.62], [-5.1, 58.4], [-5.4, 58.25], [-5.3, 57.95], [-5.8, 57.75], [-5.85, 57.4], [-5.72, 57.28], [-5.83, 57.0], [-6.22, 56.73], [-5.5, 56.4], [-5.6, 56.1], [-5.78, 55.3], [-5.55, 55.4], [-5.4, 55.85], [-4.9, 55.95], [-4.75, 55.95], [-4.82, 55.64], [-4.65, 55.46], [-4.86, 55.24], [-5.15, 54.86], [-4.86, 54.63], [-4.4, 54.68], [-4.05, 54.78], [-3.55, 54.97], [-3.07, 54.98], [-3.4, 54.87], [-3.63, 54.5], [-3.2, 54.1], [-2.85, 54.1], [-3.03, 53.93], [-3.05, 53.8], [-3.0, 53.65], [-3.05, 53.42], [-3.1, 53.3], [-3.5, 53.32], [-3.85, 53.34], [-4.3, 53.42], [-4.65, 53.3], [-4.4, 53.13], [-4.75, 52.8], [-4.4, 52.88], [-4.12, 52.85], [-4.05, 52.7], [-4.08, 52.41], [-4.68, 52.12], [-5.3, 51.88], [-5.15, 51.68], [-4.7, 51.65], [-4.2, 51.56], [-3.95, 51.6], [-3.7, 51.47], [-3.17, 51.45], [-2.95, 51.55], [-2.65, 51.6], [-2.7, 51.5], [-3.0, 51.33], [-3.05, 51.2], [-3.47, 51.22], [-4.12, 51.21], [-4.52, 51.02], [-4.55, 50.83], [-4.95, 50.55], [-5.48, 50.22]];
const IRELAND = [[-6.0, 52.2], [-6.2, 53.3], [-6.0, 54.0], [-5.5, 54.4], [-5.7, 54.8], [-6.2, 55.2], [-7.3, 55.3], [-8.2, 55.2], [-8.6, 54.6], [-8.5, 54.3], [-10.0, 54.2], [-10.1, 53.5], [-9.0, 53.2], [-9.5, 52.7], [-10.4, 52.1], [-10.2, 51.6], [-9.5, 51.5], [-8.3, 51.75], [-7.0, 52.1]];
const CONTINENT = [[-4.8, 48.4], [-4.6, 48.65], [-3.0, 48.85], [-2.0, 48.65], [-1.5, 48.65], [-1.6, 49.65], [-1.25, 49.7], [-1.1, 49.35], [0.1, 49.4], [0.2, 49.7], [1.5, 50.1], [1.6, 50.85], [2.5, 51.05], [3.3, 51.35], [4.2, 51.6], [4.6, 52.4], [5.0, 53.2], [7.0, 53.5], [8.6, 53.9], [8.3, 55.4], [8.1, 57.1], [10.5, 57.7], [24, 58], [24, 40], [-4.8, 40]];
const ISLES = [[-6.25, 57.3, 0.35, 0.2], [-6.7, 58.15, 0.3, 0.3], [-5.95, 56.45, 0.3, 0.13], [-3.1, 59.0, 0.3, 0.13], [-4.5, 54.23, 0.2, 0.18], [-5.25, 55.58, 0.14, 0.13], [-1.3, 50.66, 0.22, 0.07]];
const inPoly = (x, y, P) => { let c = false; for (let i = 0, j = P.length - 1; i < P.length; j = i++) if ((P[i][1] > y) !== (P[j][1] > y) && x < (P[j][0] - P[i][0]) * (y - P[i][1]) / (P[j][1] - P[i][1]) + P[i][0]) c = !c; return c; };
const isLand = (lon, lat) => inPoly(lon, lat, GB) || ISLES.some(([a, b, ra, rb]) => ((lon - a) / ra) ** 2 + ((lat - b) / rb) ** 2 < 1);
const blob = (L, lon, lat) => L.reduce((m, [a, b, ra, rb, s]) => Math.max(m, s * Math.exp(-(((lon - a) / ra) ** 2) - ((lat - b) / rb) ** 2)), 0);
const HIGH = [[-5.0, 57.3, 1.1, 1.0, 1], [-3.9, 56.9, 1.0, 0.45, 1], [-4.6, 56.5, 0.7, 0.4, 0.9], [-3.5, 55.35, 1.0, 0.3, 0.62], [-3.1, 54.5, 0.35, 0.3, 0.95], [-2.3, 54.6, 0.3, 0.6, 0.7], [-2.0, 53.8, 0.3, 0.6, 0.65], [-1.8, 53.3, 0.3, 0.3, 0.62], [-2.2, 55.4, 0.4, 0.25, 0.66], [-3.9, 53.0, 0.4, 0.3, 1], [-3.6, 52.35, 0.4, 0.5, 0.72], [-3.4, 51.9, 0.45, 0.2, 0.78], [-0.95, 54.4, 0.35, 0.15, 0.5], [-3.9, 50.6, 0.25, 0.15, 0.5], [-3.7, 51.15, 0.3, 0.1, 0.5], [-4.6, 50.55, 0.2, 0.1, 0.45], [-1.9, 51.85, 0.3, 0.3, 0.44], [-0.8, 51.78, 0.3, 0.1, 0.42], [-0.5, 50.92, 0.7, 0.08, 0.42], [-6.25, 57.3, 0.3, 0.2, 0.8]];
const FARM = [[0.4, 52.5, 1.3, 0.8, 1], [-0.5, 53.2, 0.6, 0.6, 0.9], [-1.3, 52.4, 0.8, 0.5, 0.7], [0.3, 51.2, 0.9, 0.3, 0.8], [-1.3, 54.0, 0.4, 0.4, 0.7], [-2.6, 53.0, 0.3, 0.4, 0.6], [-3.0, 56.3, 0.4, 0.2, 0.6]];

const tiles = new Map(), key = (c, r) => c + ',' + r, T_ = (c, r) => tiles.get(key(c, r));
for (let r = 0; r < ROWS; r++) for (let c = 0; c < COLS; c++) {
  const [x, z] = hexXZ(c, r);
  let n = isLand(...unll(x, z)) ? 1.5 : 0;
  for (let k = 0; k < 6; k++) { const [cx, cz] = corner(k); n += isLand(...unll(x + cx * 0.55, z + cz * 0.55)) ? 1 : 0; }
  if (n >= 3.5) tiles.set(key(c, r), { c, r, x, z });
}
for (const [a, b] of ISLES) { const t = tileNear(...ll(a, b)); if (!tiles.has(key(t.c, t.r))) tiles.set(key(t.c, t.r), t); }
function tileNear(x, z) {  // nearest hex (land or not) to a world point
  const r0 = Math.round((z + OZ) / 1.5); let best, bd = 1e9;
  for (let r = r0 - 1; r <= r0 + 1; r++) { const c0 = Math.round((x + OX) / W - 0.5 * (r & 1)); for (let c = c0 - 1; c <= c0 + 1; c++) { const [hx, hz] = hexXZ(c, r), d = (hx - x) ** 2 + (hz - z) ** 2; if (d < bd) { bd = d; best = { c, r, x: hx, z: hz }; } } }
  return best;
}
const tileAt = (x, z) => { const t = tileNear(x, z); return T_(t.c, t.r); };

for (const t of tiles.values()) {
  const [lon, lat] = unll(t.x, t.z), e = blob(HIGH, lon, lat) + (vnoise(t.x * 0.6, t.z * 0.6) - 0.5) * 0.2;
  t.coast = nb(t.c, t.r).some(([c, r]) => !T_(c, r));
  t.north = lat > 55.2;
  if (e > 0.62) { t.type = 'mountain'; t.snow = lat > 56.2 || e > 0.9; }
  else if (e > 0.5) t.type = lat > 54.3 ? 'moor' : 'hill';
  else if (e > 0.36) t.type = 'hill';
  else if (blob(FARM, lon, lat) > 0.4 && vnoise(t.x * 0.55 + 20, t.z * 0.55) > 0.38) t.type = 'farm';
  else if (vnoise(t.x * 0.33 + 7, t.z * 0.33 + 3) > 0.57) t.type = 'forest';
  else t.type = 'grass';
}
const LONDON = tileAt(...ll(-0.1, 51.5));

// rivers: control points in world space, flattened valley tiles under them
const riverDefs = [
  { w: [0.12, 0.3], pts: [ll(-2.0, 51.69), ll(-1.6, 51.66), ll(-1.25, 51.76), ll(-1.05, 51.58), ll(-0.75, 51.47), [LONDON.x - 0.95, LONDON.z + 0.62], [LONDON.x + 0.1, LONDON.z + 0.56], [LONDON.x + 1.2, LONDON.z + 0.35], ll(0.45, 51.47), ll(0.9, 51.5), ll(1.4, 51.52)] },
  { w: [0.1, 0.26], pts: [ll(-3.6, 52.45), ll(-3.0, 52.7), ll(-2.7, 52.68), ll(-2.3, 52.4), ll(-2.2, 52.1), ll(-2.3, 51.85), ll(-2.6, 51.62), ll(-3.1, 51.38)] },
  { w: [0.1, 0.24], pts: [ll(-2.0, 53.0), ll(-1.5, 52.85), ll(-1.1, 52.95), ll(-0.8, 53.2), ll(-0.7, 53.6), ll(-0.3, 53.68), ll(0.4, 53.6)] },
  { w: [0.09, 0.2], pts: [ll(-3.3, 55.58), ll(-2.7, 55.6), ll(-2.2, 55.7), ll(-1.7, 55.82)] },
  { w: [0.09, 0.2], pts: [ll(-4.4, 56.6), ll(-3.8, 56.6), ll(-3.4, 56.4), ll(-2.9, 56.42), ll(-2.4, 56.45)] },
];
for (const R of riverDefs) {
  R.curve = new THREE.CatmullRomCurve3(R.pts.map(([x, z]) => new THREE.Vector3(x, 0, z)));
  R.samples = R.curve.getSpacedPoints(Math.ceil(R.curve.getLength() * 5));
  const sea = R.samples.findIndex((p, i) => i > 0 && !tileAt(p.x, p.z)); if (sea > 0) R.samples.length = sea + 1;  // one sample (0.2) past the last land tile: the mouth
  for (const p of R.samples) for (const [dx, dz] of [[0, 0], [0.22, 0], [-0.22, 0], [0, 0.22], [0, -0.22]]) { const t = tileAt(p.x + dx, p.z + dz); if (t) { t.river = true; if (t.type !== 'farm') t.type = 'grass'; } }
}

// landing beach, walking path (breadth first over land) and territory
const fromLondon = new Map([[LONDON, 0]]), parent = new Map();
for (const q = [LONDON]; q.length;) { const t = q.shift(); for (const [c, r] of nb(t.c, t.r)) { const n = T_(c, r); if (n && !fromLondon.has(n)) { fromLondon.set(n, fromLondon.get(t) + 1); parent.set(n, t); q.push(n); } } }
let LANDING, ANCHORS;
for (const [t, d] of fromLondon) {
  if (d < 3 || d > 5 || t.z < LONDON.z - 0.5) continue;
  const N = nb(t.c, t.r), k = [0, 5, 1].find((k) => !T_(...N[k]) && !T_(...N[(k + 1) % 6]));
  if (k === undefined || (LANDING && t.x + 0.5 * t.z < LANDING.x + 0.5 * LANDING.z)) continue;
  LANDING = t; ANCHORS = [N[k], N[(k + 1) % 6]].map(([c, r]) => { const [x, z] = hexXZ(c, r); return [lerp(x, t.x, 0.22), lerp(z, t.z, 0.22)]; });
}
if (!LANDING) throw new Error('map3d: no landing beach found south-east of London');
const PATH = []; for (let t = LANDING; t; t = parent.get(t)) PATH.push(t);
const TERRITORY = [LONDON, ...nb(LONDON.c, LONDON.r).map(([c, r]) => T_(c, r) ?? { c, r, x: hexXZ(c, r)[0], z: hexXZ(c, r)[1], sea: true })];
TERRITORY.forEach((t, i) => { if (!t.sea && i && !t.river) t.type = i % 3 === 1 ? 'farm' : 'grass'; if (!t.sea) t.calm = true; });
LONDON.type = 'grass';
PATH.forEach((t) => { if (t.type !== 'farm') t.type = 'grass'; t.calm = true; });

// sight: only what the units see on their way is ever built; the rest of the island stays a drawn chart
const START = ll(4.3, 52.3), SIGHT = 6 * W, SEA_SIGHT = 5, LAND_SIGHT = 8.5, BOAT_TIME = 11, WALK_SPEED = 1.75;
const SEA_A = new THREE.CatmullRomCurve3([[START[0], START[1]], ll(2.9, 51.85), [ANCHORS[0][0] + 2.2, ANCHORS[0][1] + 0.2], ANCHORS[0]].map(([x, z]) => new THREE.Vector3(x, 0, z)));
const SEA_B = new THREE.CatmullRomCurve3([[START[0] + 2.5, START[1] + 1.2], ll(3.2, 51.7), [ANCHORS[1][0] + 2.4, ANCHORS[1][1] + 0.9], ANCHORS[1]].map(([x, z]) => new THREE.Vector3(x, 0, z)));
const boatEase = (t) => 1 - (1 - clamp01(t)) ** 2.2;
const TRACK = [];  // where the settlers are at each moment of the reveal clock, with their sight radius
for (let i = 0; i <= 40; i++) { const p = SEA_A.getPointAt(boatEase(i / 40 * 1.12)); TRACK.push({ x: p.x, z: p.z, r: lerp(SEA_SIGHT, LAND_SIGHT, i / 40), t: i / 40 * BOAT_TIME }); }
for (let u = 0; u <= PATH.length; u += 0.25) {
  const k = Math.min(Math.floor(u), PATH.length - 1), f = u - k, a = k === 0 ? { x: ANCHORS[0][0], z: ANCHORS[0][1] } : PATH[k - 1], b = PATH[k];
  TRACK.push({ x: lerp(a.x, b.x, f), z: lerp(a.z, b.z, f), r: lerp(LAND_SIGHT, SIGHT, clamp01(u)), t: BOAT_TIME + 1 + u / WALK_SPEED });
}
const REVEAL_END = BOAT_TIME + 1 + (PATH.length + 0.3) / WALK_SPEED + 1;
const seen = (x, z) => { let m = 9, d = 99; for (const q of TRACK) { const k = Math.hypot(x - q.x, z - q.z) / q.r; m = Math.min(m, k); d = Math.min(d, q.t + Math.max(0, k - 1) * 8); } return { m, d }; };  // m <= 1: in sight at some point, d: when
const ALL_LAND = [...tiles.values()].map((t) => [t.x, t.z]);
for (const [k, t] of tiles) { const v = seen(t.x, t.z); t.d = v.d; if (v.m > 1 && TERRITORY.indexOf(t) < 0) tiles.delete(k); }
for (const R of riverDefs) R.samples = R.samples.filter((p) => seen(p.x, p.z).m <= 1);

const SAND = col('#e6d49c'), EARTH = col('#9b6f45'), ROCK = col('#7f786f');
for (const t of tiles.values()) {
  const n = vnoise(t.x * 0.4 + 50, t.z * 0.4 + 9), j = hash2(t.c, t.r);
  t.h = { grass: 0.2 + n * 0.1, farm: 0.19 + j * 0.04, forest: 0.24 + n * 0.1, hill: 0.4 + n * 0.14, moor: 0.5 + n * 0.16, mountain: 0.66 + n * 0.25 }[t.type];
  if (t.river) t.h = 0.13;
  if (t.calm && !t.river) t.h = 0.2;
  t.color = { grass: mix('#8cc24f', '#6eae47', n), farm: col(['#e3c95a', '#d6cf58', '#b7cf55', '#ecd472'][Math.floor(j * 4)]), forest: mix('#5c9c44', '#4e8d3f', n), hill: mix('#a3c35b', '#8fb552', n), moor: mix('#b3a965', '#9c8c6b', j), mountain: t.snow ? col('#a9aeb0') : col('#93997a') }[t.type];
  if (t.coast && t.type === 'grass') t.color.lerp(col('#c9cf78'), 0.35);
}
const hAt = (x, z) => tileAt(x, z)?.h ?? 0;

// ---------- renderer, scene, light
const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping; renderer.toneMappingExposure = 1.12;
renderer.domElement.style.cssText = 'position:absolute;inset:0;width:100%;height:100%;display:block';
host.appendChild(renderer.domElement);
const vignette = document.createElement('div');
vignette.style.cssText = 'position:absolute;inset:0;pointer-events:none;background:radial-gradient(ellipse at 50% 48%,rgba(0,0,0,0) 52%,rgba(46,24,6,.5) 100%)';
host.appendChild(vignette);

const HAZE = col('#eadcbb');
const scene = new THREE.Scene(); scene.background = col('#d9c594'); scene.fog = new THREE.Fog(HAZE, 100, 300);
const camera = new THREE.PerspectiveCamera(32, 16 / 9, 0.5, 600);
scene.add(new THREE.HemisphereLight('#d6e9ff', '#b89462', 1.15));
const sun = new THREE.DirectionalLight('#fff1d6', 2.7), SUN_DIR = new THREE.Vector3(-0.55, 0.78, 0.3).normalize();
sun.castShadow = true; sun.shadow.mapSize.set(4096, 4096); sun.shadow.bias = -0.0004; sun.shadow.normalBias = 0.03; sun.shadow.radius = 3;
sun.shadow.camera.near = 1; sun.shadow.camera.far = 260;
scene.add(sun, sun.target);

// ---------- low-poly modelling kit: coloured parts merged into one flat-shaded geometry
const M4 = new THREE.Matrix4(), Q = new THREE.Quaternion(), EU = new THREE.Euler(), V = new THREE.Vector3(), SC = new THREE.Vector3();
const BOX = new THREE.BoxGeometry(1, 1, 1), CYL = (n) => new THREE.CylinderGeometry(1, 1, 1, n), CONE = (n) => new THREE.ConeGeometry(1, 1, n), ICO = new THREE.IcosahedronGeometry(1, 0), ICO1 = new THREE.IcosahedronGeometry(1, 1);
const arr3 = (s) => typeof s === 'number' ? [s, s, s] : s;
const part = (g, color, p = [0, 0, 0], s = 1, r = [0, 0, 0]) => {
  const n = g.index ? g.toNonIndexed() : g.clone();
  n.applyMatrix4(M4.compose(V.set(...p), Q.setFromEuler(EU.set(...r)), SC.set(...arr3(s))));
  const c = col(color), a = new Float32Array(n.attributes.position.count * 3);
  for (let i = 0; i < a.length; i += 3) { a[i] = c.r; a[i + 1] = c.g; a[i + 2] = c.b; }
  return { pos: n.attributes.position.array, col: a };
};
const merge = (parts) => {
  const len = parts.reduce((s, p) => s + p.pos.length, 0), pos = new Float32Array(len), cl = new Float32Array(len);
  let o = 0; for (const p of parts) { pos.set(p.pos, o); cl.set(p.col, o); o += p.pos.length; }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3)); g.setAttribute('color', new THREE.BufferAttribute(cl, 3));
  g.computeVertexNormals(); return g;
};
const MAT = new THREE.MeshStandardMaterial({ vertexColors: true, flatShading: true, roughness: 0.85 });
const GLOW = new THREE.MeshBasicMaterial({ vertexColors: true, toneMapped: false });
const mesh = (g, m = MAT, shadow = true) => { const o = new THREE.Mesh(g, m); o.castShadow = shadow; o.receiveShadow = shadow; return o; };
const canvas = (w, h = w) => { const c = document.createElement('canvas'); c.width = w; c.height = h; return [c, c.getContext('2d')]; };
const tex = (c, repeat) => { const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 8; if (repeat) t.wrapS = t.wrapT = THREE.RepeatWrapping; return t; };

// instanced meshes that pop up when they come into sight
const reveals = [];
const inst = (g, mat, items, shadow = true) => {
  const m = new THREE.InstancedMesh(g, mat, items.length);
  items.forEach((it, i) => { const s = arr3(it.s ?? 1); reveals.push({ m, i, x: it.x, y: it.y, z: it.z, q: new THREE.Quaternion().setFromEuler(EU.set(0, it.ry ?? 0, 0)), sx: s[0], sy: s[1], sz: s[2], d: it.d, k: -1 }); m.setColorAt(i, it.color ?? col('#fff')); });
  m.castShadow = shadow; m.receiveShadow = true; m.frustumCulled = false; scene.add(m); return m;
};
function applyReveal(t) {
  for (const e of reveals) {
    const k = clamp01((t - e.d + 0.3) / 0.55); if (k === e.k) continue; e.k = k;
    const s = k === 0 ? 0 : easeOutBack(k);
    e.m.setMatrixAt(e.i, M4.compose(V.set(e.x, e.y - (1 - k) ** 2 * 1.3, e.z), e.q, SC.set(e.sx * s, e.sy * s, e.sz * s))); e.m.instanceMatrix.needsUpdate = true;
  }
}

// ---------- tiles
const topGeo = new THREE.BufferGeometry(), sideGeo = new THREE.BufferGeometry();
{
  const p = [], uv = [], sp = [], r1 = 0.91, d = 0.06;
  for (let k = 0; k < 6; k++) {
    const [ax, az] = corner(k), [bx, bz] = corner(k + 1);
    const tri = (...v) => { for (let i = 0; i < v.length; i += 3) { p.push(v[i], v[i + 1], v[i + 2]); uv.push(v[i] * 0.5 + 0.5, v[i + 2] * 0.5 + 0.5); } };
    tri(0, 0, 0, bx * r1, 0, bz * r1, ax * r1, 0, az * r1);
    tri(ax * r1, 0, az * r1, bx * r1, 0, bz * r1, bx, -d, bz, ax * r1, 0, az * r1, bx, -d, bz, ax, -d, az);
    sp.push(ax, -d, az, bx, -d, bz, bx, -3, bz, ax, -d, az, bx, -3, bz, ax, -3, az);
  }
  topGeo.setAttribute('position', new THREE.Float32BufferAttribute(p, 3)); topGeo.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2)); topGeo.computeVertexNormals();
  sideGeo.setAttribute('position', new THREE.Float32BufferAttribute(sp, 3)); sideGeo.computeVertexNormals();
}
const topTexture = (farm) => {
  const [c, x] = canvas(256);
  const g = x.createRadialGradient(128, 128, 20, 128, 128, 128); g.addColorStop(0, '#fff'); g.addColorStop(0.7, '#f4f4f4'); g.addColorStop(1, '#d2d2d2');
  x.fillStyle = g; x.fillRect(0, 0, 256, 256);
  if (farm) { x.translate(128, 128); x.rotate(0.5); for (let i = -200; i < 200; i += 14) { x.fillStyle = 'rgba(90,60,0,.2)'; x.fillRect(-200, i, 400, 4); x.fillStyle = 'rgba(255,255,220,.25)'; x.fillRect(-200, i + 7, 400, 3); } x.rotate(-0.5); x.translate(-128, -128); }
  for (let i = 0; i < 500; i++) { x.fillStyle = rng() < 0.5 ? 'rgba(0,0,0,.07)' : 'rgba(255,255,255,.12)'; x.beginPath(); x.ellipse(rng() * 256, rng() * 256, rr(1, 4), rr(1, 2.5), rng() * 3, 0, 7); x.fill(); }
  return tex(c);
};
const L = { top: [], farm: [], side: [], conifer: [], broad: [], dome: [], snow: [], peak: [], rock: [], bush: [] };
const scatter = (t, n, rad, minD = 0.24) => { const o = []; for (let i = 0; i < 40 && o.length < n; i++) { const a = rng() * 6.283, d = Math.sqrt(rng()) * rad, x = Math.cos(a) * d, z = Math.sin(a) * d; if (o.every(([px, pz]) => Math.hypot(px - x, pz - z) > minD)) o.push([x, z]); } return o; };
const treeTint = () => rng() < 0.07 ? col(pick(['#ffc46b', '#f29c4b', '#e8d868'])) : col('#fff').multiplyScalar(rr(0.82, 1.08));
const tree = (t, x, z, y, d, kind) => L[kind].push({ x: t.x + x, y, z: t.z + z, ry: rng() * 6.28, s: rr(0.8, 1.25), color: treeTint(), d: d + rr(0.12, 0.3) });
for (const t of tiles.values()) {
  const d = t.d;
  (t.type === 'farm' ? L.farm : L.top).push({ x: t.x, y: t.h, z: t.z, ry: t.type === 'farm' ? Math.floor(rng() * 6) * Math.PI / 3 : 0, color: t.color, d });
  L.side.push({ x: t.x, y: t.h, z: t.z, color: t.coast ? SAND : t.type === 'mountain' || t.type === 'moor' ? ROCK : EARTH, d });
  const conif = t.north || t.type === 'hill' || t.type === 'moor';
  if (t === LONDON || t.river) { if (t !== LONDON && rng() < 0.6) for (const [x, z] of scatter(t, 2, 0.7)) if (Math.abs(hAtRiver(t.x + x, t.z + z)) > 0.35) L.bush.push({ x: t.x + x, y: t.h, z: t.z + z, s: rr(0.6, 1), color: treeTint(), d: d + 0.2 }); continue; }
  if (t.type === 'forest') for (const [x, z] of scatter(t, 7, 0.72)) tree(t, x, z, t.h, d, conif || rng() < 0.25 ? 'conifer' : 'broad');
  if (t.type === 'grass' && !t.calm && rng() < 0.45) for (const [x, z] of scatter(t, rng() < 0.4 ? 2 : 1, 0.6)) tree(t, x, z, t.h, d, conif ? 'conifer' : 'broad');
  if (t.type === 'grass' && t.calm && PATH.indexOf(t) < 0 && t !== LONDON) for (const [x, z] of scatter(t, 2, 0.7)) if (Math.hypot(x, z) > 0.5) tree(t, x, z, t.h, d, 'broad');
  if (t.type === 'grass' && rng() < 0.3) for (const [x, z] of scatter(t, 2, 0.7)) L.bush.push({ x: t.x + x, y: t.h, z: t.z + z, s: rr(0.5, 1), color: treeTint(), d: d + 0.2 });
  if (t.type === 'hill' || t.type === 'moor') {
    const c = t.color.clone().lerp(col(t.type === 'moor' ? '#8d7f5c' : '#b9d56a'), 0.3);
    L.dome.push({ x: t.x + rr(-0.1, 0.1), y: t.h - 0.02, z: t.z + rr(-0.1, 0.1), ry: rng() * 6, s: [rr(0.55, 0.68), rr(0.22, 0.36), rr(0.5, 0.62)], color: c, d: d + 0.1 });
    if (rng() < 0.6) L.dome.push({ x: t.x + rr(-0.4, 0.4), y: t.h - 0.02, z: t.z + rr(-0.4, 0.4), ry: rng() * 6, s: [0.34, rr(0.14, 0.22), 0.3], color: c, d: d + 0.15 });
    for (const [x, z] of scatter(t, t.type === 'moor' ? 1 : 2, 0.75)) if (Math.hypot(x, z) > 0.45) tree(t, x, z, t.h, d, 'conifer');
    if (rng() < 0.5) L.rock.push({ x: t.x + rr(-0.6, 0.6), y: t.h + 0.02, z: t.z + rr(-0.6, 0.6), ry: rng() * 6, s: rr(0.05, 0.11), color: col('#9a958c'), d: d + 0.2 });
  }
  if (t.type === 'mountain') {
    const K_ = t.snow ? L.snow : L.peak, tint = () => col('#fff').multiplyScalar(rr(0.88, 1.05));
    K_.push({ x: t.x + rr(-0.08, 0.08), y: t.h, z: t.z + rr(-0.1, 0.05), ry: rng() * 6, s: [rr(0.6, 0.7), rr(0.95, 1.5), rr(0.6, 0.7)], color: tint(), d: d + 0.1 });
    for (const [x, z] of scatter(t, 2, 0.5, 0.5)) if (Math.hypot(x, z) > 0.3) K_.push({ x: t.x + x, y: t.h, z: t.z + z, ry: rng() * 6, s: [rr(0.32, 0.42), rr(0.45, 0.8), rr(0.32, 0.42)], color: tint(), d: d + 0.2 });
  }
}
function hAtRiver(x, z) { let m = 9; for (const R of riverDefs) for (const p of R.samples) m = Math.min(m, Math.hypot(p.x - x, p.z - z)); return m; }
inst(topGeo, new THREE.MeshStandardMaterial({ map: topTexture(false), roughness: 1 }), L.top);
inst(topGeo, new THREE.MeshStandardMaterial({ map: topTexture(true), roughness: 1 }), L.farm);
inst(sideGeo, new THREE.MeshStandardMaterial({ roughness: 1 }), L.side);

const coniferGeo = merge([part(CYL(5), '#6b4a2e', [0, 0.06, 0], [0.03, 0.12, 0.03]), part(CONE(6), '#2d7440', [0, 0.25, 0], [0.17, 0.3, 0.17]), part(CONE(6), '#39894a', [0, 0.41, 0], [0.125, 0.26, 0.125]), part(CONE(6), '#489b52', [0, 0.54, 0], [0.075, 0.2, 0.075])]);
const broadGeo = merge([part(CYL(5), '#6b4a2e', [0, 0.08, 0], [0.035, 0.16, 0.035]), part(ICO, '#5fa843', [0, 0.31, 0], [0.2, 0.18, 0.2]), part(ICO, '#4c9638', [0.1, 0.24, 0.05], 0.12, [0.5, 1, 0]), part(ICO, '#72ba4e', [-0.08, 0.27, -0.05], 0.13, [1, 0.3, 0.6])]);
const bushGeo = merge([part(ICO, '#5a9f40', [0, 0.05, 0], [0.1, 0.08, 0.1]), part(ICO, '#6cb24a', [0.08, 0.04, 0.03], 0.06, [1, 1, 0])]);
const domeGeo = merge([part(new THREE.SphereGeometry(1, 7, 3, 0, 6.2832, 0, 1.5708), '#fff')]);
const rockGeo = merge([part(ICO, '#fff')]);
const peakGeo = (snow) => {
  const g = new THREE.ConeGeometry(1, 1, 7, 3).toNonIndexed(), p = g.attributes.position, c = new Float32Array(p.count * 3);
  for (let i = 0; i < p.count; i++) { const x = p.getX(i), y = p.getY(i), z = p.getZ(i), j = (a) => (hash2(x * 31 + y * 17 + a, z * 23 - y * 5) - 0.5); if (y < 0.49) p.setXYZ(i, x + j(1) * 0.22 * (0.6 - y), y + j(2) * 0.12 + 0.5, z + j(3) * 0.22 * (0.6 - y)); else p.setY(i, y + 0.5); }
  for (let f = 0; f < p.count; f += 3) {
    const cy = (p.getY(f) + p.getY(f + 1) + p.getY(f + 2)) / 3, h = hash2(f, 7.7);
    const cl = snow && cy > 0.42 + h * 0.14 ? col('#f6f9ff') : cy < 0.24 ? mix('#6f8a52', '#8a8676', h) : mix('#8d8880', '#a39c90', h);
    for (let i = f; i < f + 3; i++) { c[i * 3] = cl.r; c[i * 3 + 1] = cl.g; c[i * 3 + 2] = cl.b; }
  }
  g.setAttribute('color', new THREE.BufferAttribute(c, 3)); g.deleteAttribute('uv'); g.computeVertexNormals(); return g;
};
inst(coniferGeo, MAT, L.conifer); inst(broadGeo, MAT, L.broad); inst(bushGeo, MAT, L.bush); inst(domeGeo, MAT, L.dome); inst(rockGeo, MAT, L.rock);
inst(peakGeo(true), MAT, L.snow); inst(peakGeo(false), MAT, L.peak);

// landmarks: a stone circle on the plain and a few windmills on the farms
{
  const s = tileAt(...ll(-1.83, 51.18)), parts = [];
  for (let i = 0; i < 8; i++) { const a = i / 8 * 6.283; parts.push(part(BOX, '#a9a49a', [Math.cos(a) * 0.34, 0.09, Math.sin(a) * 0.34], [0.07, 0.18, 0.05], [0, -a, 0])); if (i % 2 === 0) parts.push(part(BOX, '#b6b1a6', [Math.cos(a + 0.39) * 0.34, 0.2, Math.sin(a + 0.39) * 0.34], [0.07, 0.04, 0.3], [0, -a - 0.39, 0])); }
  if (s && !s.river) inst(merge(parts), MAT, [{ x: s.x, y: s.h, z: s.z, d: s.d + 0.2 }]);
}
const millGeo = merge([part(new THREE.CylinderGeometry(0.6, 1, 1, 6), '#efe6d2', [0, 0.17, 0], [0.11, 0.34, 0.11]), part(CONE(6), '#8a4a34', [0, 0.39, 0], [0.09, 0.12, 0.09])]);
const bladeGeo = merge([0, 1, 2, 3].map((i) => part(BOX, '#f6f0e2', [Math.cos(i * 1.5708) * 0.13, Math.sin(i * 1.5708) * 0.13, 0], [0.26, 0.045, 0.01], [0, 0, i * 1.5708])));
const farms = [...tiles.values()].filter((t) => t.type === 'farm' && !t.river && PATH.indexOf(t) < 0);
const mills = [...farms.filter((t) => t.calm).slice(0, 1), ...farms.filter((t) => !t.calm && hash2(t.c * 3, t.r) > 0.78)].map((t) => {
  const b = mesh(bladeGeo), x = t.x + 0.3, z = t.z - 0.25; b.position.set(x + 0.05, t.h + 0.36, z + 0.1); b.rotation.y = 0.5; scene.add(b);
  return { b, d: t.d + 0.5, item: { x, y: t.h, z, ry: 0.5, d: t.d + 0.2 } };
});
inst(millGeo, MAT, mills.map((m) => m.item));

// rivers: a bright ribbon over a sandy bank
const riverMat = new THREE.MeshStandardMaterial({ color: '#45a9e0', roughness: 0.25, emissive: '#0d4a80', emissiveIntensity: 0.12 });
const bankMat = new THREE.MeshStandardMaterial({ color: '#d2c183', roughness: 1 });
riverDefs.filter((R) => R.samples.length > 3).forEach((R) => [[0.1, bankMat, 0], [0, riverMat, 0.008]].map(([extra, mat, dy]) => {
  const p = [], n = R.samples.length;
  for (let i = 0; i < n; i++) {
    const a = R.samples[Math.max(0, i - 1)], b = R.samples[Math.min(n - 1, i + 1)], s = R.samples[i], w = (lerp(R.w[0], R.w[1], i / n) + extra) / 2 * smooth(0, 6, i) * smooth(0, 3, n - 1 - i);
    const dx = b.x - a.x, dz = b.z - a.z, l = Math.hypot(dx, dz), y = (tileAt(s.x, s.z) ? 0.145 : 0.02) + dy;
    p.push([s.x - dz / l * w, y, s.z + dx / l * w, s.x + dz / l * w, y, s.z - dx / l * w]);
  }
  const v = []; for (let i = 0; i < n - 1; i++) { const a = p[i], b = p[i + 1]; v.push(a[0], a[1], a[2], b[0], b[1], b[2], a[3], a[4], a[5], a[3], a[4], a[5], b[0], b[1], b[2], b[3], b[4], b[5]); }
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(v, 3)); g.computeVertexNormals();
  const m = new THREE.Mesh(g, mat); m.receiveShadow = true; scene.add(m);
}));

// ---------- field texture (land proximity, for the water) and sight texture (red: in sight, green: when; for the fog)
const fieldTex = (() => {
  const N = 2048, [c, x] = canvas(N), px = (v) => (v / WORLD + 0.5) * N, u = N / WORLD;
  x.fillStyle = '#000'; x.fillRect(0, 0, N, N); x.globalCompositeOperation = 'lighter';
  const dab = (wx, wz, r, rgb, a) => { const g = x.createRadialGradient(px(wx), px(wz), 0, px(wx), px(wz), r * u); g.addColorStop(0, `rgba(${rgb},${a})`); g.addColorStop(1, `rgba(${rgb},0)`); x.fillStyle = g; x.fillRect(px(wx) - r * u, px(wz) - r * u, 2 * r * u, 2 * r * u); };
  for (const [tx, tz] of ALL_LAND) dab(tx, tz, 2.3, '255,0,0', 0.5);
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.NoColorSpace; return t;
})();
const seenTex = (() => {
  const N = 320, a = new Uint8Array(N * N * 4);
  for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) { const v = seen(((i + 0.5) / N - 0.5) * WORLD, (0.5 - (j + 0.5) / N) * WORLD); a.set([clamp01(v.m / 2) * 255, clamp01(v.d / REVEAL_END) * 255, 0, 255], (j * N + i) * 4); }
  const t = new THREE.DataTexture(a, N, N, THREE.RGBAFormat); t.magFilter = t.minFilter = THREE.LinearFilter; t.needsUpdate = true; return t;
})();
const detailTex = (() => {
  const N = 256, [c, x] = canvas(N), im = x.createImageData(N, N);
  const pn = (px, py, P) => { const xi = Math.floor(px), yi = Math.floor(py), xf = px - xi, yf = py - yi, u = xf * xf * (3 - 2 * xf), v = yf * yf * (3 - 2 * yf), h = (a, b) => hash2((a % P + P) % P + P * 3.1, (b % P + P) % P); return (h(xi, yi) * (1 - u) + h(xi + 1, yi) * u) * (1 - v) + (h(xi, yi + 1) * (1 - u) + h(xi + 1, yi + 1) * u) * v; };
  for (let i = 0; i < N * N; i++) { const a = i % N / N, b = Math.floor(i / N) / N, v = pn(a * 6, b * 6, 6) * 0.5 + pn(a * 16, b * 16, 16) * 0.3 + pn(a * 48, b * 48, 48) * 0.2; im.data.set([v * 255, v * 255, v * 255, 255], i * 4); }
  x.putImageData(im, 0, 0); const t = new THREE.CanvasTexture(c); t.wrapS = t.wrapT = THREE.RepeatWrapping; return t;
})();

// ---------- parchment of the unexplored world, drawn like an old sea chart
const parchTex = (() => {
  const N = 4096, [c, x] = canvas(N), u = N / WORLD, px = (lon, lat) => { const [wx, wz] = ll(lon, lat); return [(wx / WORLD + 0.5) * N, (wz / WORLD + 0.5) * N]; };
  x.fillStyle = '#e6d3a3'; x.fillRect(0, 0, N, N);
  for (let i = 0; i < 700; i++) { const cx = rng() * N, cy = rng() * N, r = rr(60, 520), g = x.createRadialGradient(cx, cy, 0, cx, cy, r); g.addColorStop(0, rng() < 0.55 ? 'rgba(150,100,45,.07)' : 'rgba(255,244,205,.08)'); g.addColorStop(1, 'rgba(0,0,0,0)'); x.fillStyle = g; x.fillRect(cx - r, cy - r, 2 * r, 2 * r); }
  x.strokeStyle = 'rgba(110,75,35,.07)'; x.lineWidth = 1;
  for (let i = 0; i < 5000; i++) { const cx = rng() * N, cy = rng() * N, a = rng() * 6.28, l = rr(8, 40); x.beginPath(); x.moveTo(cx, cy); x.lineTo(cx + Math.cos(a) * l, cy + Math.sin(a) * l); x.stroke(); }
  const ink = (a) => `rgba(78,53,32,${a})`;
  const text = (s, lon, lat, size, rot = 0, gap = 0.35, a = 0.72, style = 'italic') => {
    const [cx, cy] = px(lon, lat); x.save(); x.translate(cx, cy); x.rotate(rot); x.font = `${style} ${size}px Palatino, "Book Antiqua", "Palatino Linotype", Georgia, serif`; x.fillStyle = ink(a); x.textBaseline = 'middle';
    const ws = [...s].map((ch) => x.measureText(ch).width + size * gap); let o = -ws.reduce((p, q) => p + q, 0) / 2;
    [...s].forEach((ch, i) => { x.fillText(ch, o, 0); o += ws[i]; }); x.restore();
  };
  // graticule and rhumb lines
  x.lineWidth = 1.6; x.strokeStyle = ink(0.2);
  for (let lat = 44; lat <= 66; lat++) { x.beginPath(); x.moveTo(...px(-22, lat)); x.lineTo(...px(14, lat)); x.stroke(); if (lat % 2 === 0) for (const lon of [-12.9, 5.1]) text(lat + '°', lon, lat + 0.13, 22, 0, 0.05, 0.5); }
  for (let lon = -22; lon <= 14; lon += 2) { x.beginPath(); x.moveTo(...px(lon, 44)); x.lineTo(...px(lon, 66)); x.stroke(); }
  const ROSE = px(4.4, 56.2), ROSE2 = px(-10.8, 50.2);
  for (const [o, n] of [[ROSE, 32], [ROSE2, 16]]) for (let i = 0; i < n; i++) { const a = i / n * 6.2832; x.strokeStyle = ink(i % 2 ? 0.1 : 0.17); x.lineWidth = 1.3; x.beginPath(); x.moveTo(o[0], o[1]); x.lineTo(o[0] + Math.cos(a) * 3000, o[1] + Math.sin(a) * 3000); x.stroke(); }
  // lands: shaded coast, ink line, small drawn hills and trees
  const lands = [GB, IRELAND, CONTINENT].map((P) => { const path = new Path2D(); P.forEach((q, i) => (i ? path.lineTo(...px(...q)) : path.moveTo(...px(...q)))); path.closePath(); return path; });
  x.lineJoin = 'round';
  lands.forEach((path, i) => {
    x.strokeStyle = 'rgba(70,110,130,.13)'; x.lineWidth = 46; x.stroke(path);
    x.save(); x.clip(path); x.fillStyle = 'rgba(205,170,105,.35)'; x.fill(path); x.strokeStyle = 'rgba(120,80,40,.2)'; x.lineWidth = 60; x.stroke(path); x.lineWidth = 26; x.stroke(path); x.restore();
    x.strokeStyle = ink(0.8); x.lineWidth = 4; x.stroke(path);
    if (i) for (let k = 0; k < (i === 1 ? 46 : 110); k++) {
      const lon = i === 1 ? rr(-10, -5.6) : rr(-4.5, 9), lat = i === 1 ? rr(51.6, 55.2) : rr(46.3, 53.2), [cx, cy] = px(lon, lat);
      if (!x.isPointInPath(path, cx, cy)) continue;
      x.strokeStyle = ink(0.5); x.lineWidth = 2.2; x.beginPath();
      if (rng() < 0.5) { x.moveTo(cx - 14, cy + 8); x.lineTo(cx, cy - 12); x.lineTo(cx + 14, cy + 8); x.moveTo(cx + 2, cy - 6); x.lineTo(cx + 7, cy + 6); }
      else { x.moveTo(cx, cy + 10); x.lineTo(cx, cy); x.arc(cx, cy - 6, 7, 1.57, 7.85); }
      x.stroke();
    }
  });
  // wave marks at sea
  x.strokeStyle = ink(0.3); x.lineWidth = 2;
  for (let i = 0; i < 520; i++) { const cx = rng() * N, cy = rng() * N; if (lands.some((p) => x.isPointInPath(p, cx, cy))) continue; x.beginPath(); x.arc(cx, cy, 9, 0.3, 2.84); x.arc(cx + 18, cy, 9, 0.3, 2.84); x.stroke(); }
  // compass rose
  const rose = ([cx, cy], R, letter) => {
    x.save(); x.translate(cx, cy);
    x.fillStyle = 'rgba(232,214,168,.9)'; x.beginPath(); x.arc(0, 0, R * 1.02, 0, 7); x.fill();
    x.strokeStyle = ink(0.75); for (const [r, w] of [[R, 3.5], [R * 0.93, 1.5], [R * 0.52, 1.5]]) { x.lineWidth = w; x.beginPath(); x.arc(0, 0, r, 0, 7); x.stroke(); }
    for (let i = 0; i < 64; i++) { const a = i / 64 * 6.2832; x.lineWidth = i % 4 ? 1.2 : 2.4; x.beginPath(); x.moveTo(Math.cos(a) * R * 0.93, Math.sin(a) * R * 0.93); x.lineTo(Math.cos(a) * R, Math.sin(a) * R); x.stroke(); }
    for (const [every, off, len, wd] of [[1, 0.5, 0.42, 0.07], [2, 1, 0.66, 0.1], [2, 0, 0.9, 0.14]]) for (let i = off; i < 8; i += every) {
      const a = i / 8 * 6.2832 - 1.5708, tip = [Math.cos(a) * R * len, Math.sin(a) * R * len];
      for (const s of [-1, 1]) { const b = a + s * 1.5708; x.beginPath(); x.moveTo(0, 0); x.lineTo(...tip); x.lineTo(Math.cos(b) * R * wd, Math.sin(b) * R * wd); x.closePath(); x.fillStyle = s < 0 ? ink(0.85) : (i === 0 && every === 2 && off === 0 ? '#b5482f' : '#ecdcb4'); x.fill(); x.lineWidth = 1.5; x.strokeStyle = ink(0.85); x.stroke(); }
    }
    x.fillStyle = '#c9a24a'; x.beginPath(); x.arc(0, 0, R * 0.06, 0, 7); x.fill(); x.stroke();
    if (letter) { x.font = `bold ${R * 0.3}px Palatino, Georgia, serif`; x.textAlign = 'center'; x.fillStyle = ink(0.85); x.fillText('N', 0, -R * 1.1); }
    x.restore();
  };
  rose(ROSE, 190, true); rose(ROSE2, 110, false);
  // sea serpents
  const serpent = (lon, lat, s, flip) => {
    const [cx, cy] = px(lon, lat); x.save(); x.translate(cx, cy); x.scale(flip ? -s : s, s); x.lineCap = 'round';
    const tube = (draw) => { for (const [w, st] of [[24, ink(0.8)], [15, '#d8c08a']]) { x.lineWidth = w; x.strokeStyle = st; x.beginPath(); draw(); x.stroke(); } };
    for (let i = 0; i < 3; i++) { const r = 46 - i * 9, ox = i * 100 - 20; tube(() => x.arc(ox, 0, r, 3.14, 6.283)); x.lineWidth = 2; x.strokeStyle = ink(0.6); for (let k = 1; k < 6; k++) { const a = 3.14 + k * 0.52; x.beginPath(); x.moveTo(ox + Math.cos(a) * (r - 6), Math.sin(a) * (r - 6)); x.lineTo(ox + Math.cos(a) * (r + 6), Math.sin(a) * (r + 6)); x.stroke(); } }
    tube(() => { x.moveTo(-125, 0); x.bezierCurveTo(-130, -70, -150, -110, -190, -100); });
    x.fillStyle = '#d8c08a'; x.strokeStyle = ink(0.85); x.lineWidth = 5; x.beginPath(); x.ellipse(-205, -98, 30, 17, -0.2, 0, 7); x.fill(); x.stroke();
    x.fillStyle = ink(0.9); x.beginPath(); x.arc(-212, -104, 4, 0, 7); x.fill();
    x.lineWidth = 3; x.beginPath(); x.moveTo(-233, -92); x.lineTo(-262, -84); x.lineTo(-250, -96); x.moveTo(-262, -84); x.lineTo(-256, -72); x.stroke();
    x.beginPath(); x.moveTo(-190, -114); x.lineTo(-178, -134); x.lineTo(-172, -112); x.stroke();
    tube(() => { x.moveTo(250, 0); x.quadraticCurveTo(270, -50, 305, -40); });
    x.lineWidth = 3; x.strokeStyle = ink(0.55); for (let i = -3; i < 6; i++) { x.beginPath(); x.arc(i * 62 - 60, 14, 26, 0.5, 2.64); x.stroke(); }
    x.restore();
  };
  serpent(-10.6, 57.6, 1.25, false); serpent(3.2, 59.3, 0.9, true); serpent(-8.5, 48.6, 0.9, true);
  // an old ship
  const ship = (lon, lat, s) => {
    const [cx, cy] = px(lon, lat); x.save(); x.translate(cx, cy); x.scale(s, s); x.strokeStyle = ink(0.8); x.fillStyle = '#dcc692'; x.lineWidth = 4;
    x.beginPath(); x.moveTo(-70, 0); x.quadraticCurveTo(-50, 40, 0, 40); x.quadraticCurveTo(55, 40, 80, -8); x.lineTo(40, 4); x.lineTo(-40, 4); x.closePath(); x.fill(); x.stroke();
    x.beginPath(); x.moveTo(0, 4); x.lineTo(0, -110); x.moveTo(-38, 4); x.lineTo(-38, -70); x.stroke();
    for (const [ox, oy, w, h] of [[0, -100, 62, 60], [-38, -66, 40, 44]]) { x.beginPath(); x.moveTo(ox - w / 2, oy); x.quadraticCurveTo(ox + w * 0.2, oy + h / 2, ox - w / 2, oy + h); x.lineTo(ox + w / 2, oy + h); x.quadraticCurveTo(ox + w * 0.9, oy + h / 2, ox + w / 2, oy); x.closePath(); x.fill(); x.stroke(); }
    x.beginPath(); x.moveTo(0, -110); x.lineTo(30, -120); x.lineTo(0, -128); x.stroke();
    x.lineWidth = 3; for (let i = -2; i < 3; i++) { x.beginPath(); x.arc(i * 50, 52, 22, 0.5, 2.64); x.stroke(); }
    x.restore();
  };
  ship(-9.2, 53.0 - 4.4, 1.1); ship(5.2, 54.2, 0.9); ship(-1.5, 60.6, 0.8);
  // lettering
  text('NORTH SEA', 3.9, 54.9, 57, 0.12, 0.5, 0.62); text('OCEANVS ATLANTICVS', -11.3, 54.9, 52, -1.35, 0.4, 0.55);
  text('HIBERNIA', -8.0, 53.4, 48, -0.15, 0.4); text('GALLIA', 1.9, 49.0, 60, -0.1, 0.6); text('BELGICA', 4.6, 50.7, 31, -0.2, 0.3, 0.6);
  text('The English Channel', -1.2, 49.85, 35, -0.12, 0.08, 0.6); text('TERRA INCOGNITA', -8.6, 59.6, 43, 0, 0.5, 0.55);
  text('here be bugs', -10.5, 56.6, 32, -0.05, 0.1, 0.7); text('here be dragons', 3.3, 58.5, 27, 0.05, 0.1, 0.65);
  text('ALBION', -1.9, 53.4, 74, -1.2, 0.9, 0.4, '');
  return tex(c);
})();

const HEX_GLSL = `
float hexEdge(vec2 p){ vec2 s = vec2(1.7320508, 3.0); vec2 a = mod(p, s) - s * .5; vec2 b = mod(p - s * .5, s) - s * .5; vec2 q = abs(dot(a, a) < dot(b, b) ? a : b); return max(q.x, q.x * .5 + q.y * .8660254); }
float hash(vec2 p){ p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
float noise(vec2 p){ vec2 i = floor(p), f = fract(p); f = f * f * (3. - 2. * f); return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y); }`;
const VERT = 'varying vec3 vW; varying vec2 vUv; void main(){ vUv = uv; vec4 w = modelMatrix * vec4(position, 1.); vW = w.xyz; gl_Position = projectionMatrix * viewMatrix * w; }';
const U = { uT: { value: 0 }, uField: { value: fieldTex }, uDetail: { value: detailTex }, uMap: { value: parchTex }, uReveal: { value: 0 }, uSeen: { value: seenTex }, uOff: { value: new THREE.Vector2(OX, OZ) }, uFogC: { value: HAZE }, uFog: { value: new THREE.Vector2(100, 300) }, uB1: { value: new THREE.Vector3() }, uB2: { value: new THREE.Vector3() }, uSel: { value: new THREE.Vector4() } };
const plane = new THREE.PlaneGeometry(WORLD, WORLD).rotateX(-Math.PI / 2);
const water = new THREE.Mesh(plane, new THREE.ShaderMaterial({ uniforms: U, vertexShader: VERT, fragmentShader: `
  uniform sampler2D uField; uniform float uT; uniform vec2 uOff, uFog; uniform vec3 uFogC, uB1, uB2; varying vec3 vW; varying vec2 vUv; ${HEX_GLSL}
  float wake(vec3 b, vec2 p){ float d = distance(p, b.xy); return b.z * smoothstep(.55, 1., sin(d * 6. - uT * 5.)) * exp(-d * 1.1); }
  void main(){
    vec2 p = vW.xz; float land = texture2D(uField, vUv).r;
    float n = noise(p * .22 + uT * .05) * .6 + noise(p * .7 - uT * .07) * .4;
    vec3 c = mix(vec3(.022, .15, .36), vec3(.04, .27, .5), n);
    c = mix(c, vec3(.1, .52, .62), smoothstep(.0, .3, land) * .8);
    c = mix(c, vec3(.2, .66, .68), smoothstep(.22, .52, land));
    float w = sin(p.x * 1.3 + p.y * 2.3 + n * 9. + uT * 1.1);
    c += smoothstep(.9, 1., w) * smoothstep(.45, .7, noise(p * 1.3 + uT * .12)) * .07;
    float sp = noise(p * 4.5 + vec2(uT * .8, -uT * .6)) * noise(p * 6.7 - vec2(uT * .5, uT * .7));
    c += smoothstep(.5, .72, sp) * .16 * vec3(1., .97, .85);
    float fw = fract(land * 5. - uT * .11 + n * .5);
    float foam = smoothstep(.86, .97, fw) * smoothstep(.2, .4, land) * .3;
    foam = max(foam, smoothstep(.5, .56, land + (noise(p * 3. + uT * .3) - .5) * .09 + sin(uT * .9 + n * 6.) * .012) * (1. - smoothstep(.66, .8, land)));
    c = mix(c, vec3(.9, .96, .97), foam * .7);
    c += (wake(uB1, p) + wake(uB2, p)) * .5;
    c = mix(c, vec3(.75, .93, 1.), smoothstep(.835, .866, hexEdge(p + uOff)) * .11);
    c = mix(c, uFogC, smoothstep(uFog.x, uFog.y, distance(cameraPosition, vW)));
    gl_FragColor = vec4(c, 1.);
    #include <colorspace_fragment>
  }` }));
scene.add(water);
const parchment = new THREE.Mesh(plane, new THREE.ShaderMaterial({ uniforms: U, vertexShader: VERT, transparent: true, depthWrite: false, depthTest: false, fragmentShader: `
  uniform sampler2D uSeen, uDetail, uMap; uniform float uReveal; uniform vec2 uOff, uFog; uniform vec3 uFogC; varying vec3 vW; varying vec2 vUv; ${HEX_GLSL}
  void main(){
    float det = texture2D(uDetail, vW.xz * .045).r, fine = texture2D(uDetail, vW.xz * .31).r;
    vec2 sn = texture2D(uSeen, vUv).rg; float when = sn.g * REVEAL_END_ + (det - .5) * .5;
    float a = max(smoothstep(.64, .97, sn.r * 2. + (det - .5) * .16), 1. - smoothstep(when - .1, when + .6, uReveal));
    vec3 c = texture2D(uMap, vUv).rgb * (.8 + .22 * det + .2 * fine);
    c = mix(c, c * vec3(.42, .3, .2), hexLine(vW.xz));
    float edge = smoothstep(0., .55, a) * (1. - smoothstep(.55, 1., a));
    c = mix(c, vec3(.3, .19, .1), edge * .45);
    c = mix(c, uFogC * .8, smoothstep(uFog.x, uFog.y * 1.3, distance(cameraPosition, vW)) * .6);
    gl_FragColor = vec4(c, smoothstep(0., .5, a));
    #include <colorspace_fragment>
  }`.replace('REVEAL_END_', REVEAL_END.toFixed(3)).replace('void main', 'uniform float uT; float hexLine(vec2 p){ return smoothstep(.83, .866, hexEdge(p + uOff)) * .16; }\n  void main') }));
parchment.position.y = 0.03; parchment.renderOrder = 1; scene.add(parchment);

// ---------- canvas sprites: unit flags and the city banner
const rounded = (x, a, b, w, h, r) => { x.beginPath(); x.moveTo(a + r, b); x.arcTo(a + w, b, a + w, b + h, r); x.arcTo(a + w, b + h, a, b + h, r); x.arcTo(a, b + h, a, b, r); x.arcTo(a, b, a + w, b, r); x.closePath(); };
const flagSprite = (kind) => {
  const [c, x] = canvas(160, 208);
  x.beginPath(); x.moveTo(18, 14); x.lineTo(142, 14); x.lineTo(142, 124); x.quadraticCurveTo(142, 150, 80, 190); x.quadraticCurveTo(18, 150, 18, 124); x.closePath();
  const g = x.createLinearGradient(0, 0, 0, 190); g.addColorStop(0, kind === 'humans' ? '#4f96ff' : '#35c8c0'); g.addColorStop(1, kind === 'humans' ? '#1b4fc4' : '#12807f');
  x.shadowColor = 'rgba(0,0,0,.45)'; x.shadowBlur = 10; x.shadowOffsetY = 4; x.fillStyle = g; x.fill(); x.shadowColor = 'transparent';
  x.lineWidth = 9; x.strokeStyle = '#ffe08a'; x.stroke(); x.lineWidth = 2.5; x.strokeStyle = '#8a6418'; x.stroke();
  x.fillStyle = x.strokeStyle = '#fff'; x.lineWidth = 8; x.lineJoin = x.lineCap = 'round';
  if (kind === 'humans') { rounded(x, 46, 52, 68, 46, 6); x.stroke(); x.fillRect(34, 108, 92, 10); x.lineWidth = 5; x.beginPath(); x.moveTo(70, 66); x.lineTo(60, 75); x.lineTo(70, 84); x.moveTo(90, 66); x.lineTo(100, 75); x.lineTo(90, 84); x.stroke(); }
  else { rounded(x, 44, 62, 72, 56, 14); x.fill(); x.beginPath(); x.moveTo(80, 62); x.lineTo(80, 42); x.stroke(); x.beginPath(); x.arc(80, 38, 8, 0, 7); x.fill(); x.fillStyle = '#12807f'; x.beginPath(); x.arc(66, 86, 8, 0, 7); x.arc(94, 86, 8, 0, 7); x.fill(); x.fillRect(66, 102, 28, 5); }
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex(c), depthTest: false, transparent: true })); s.center.set(0.5, 0); s.renderOrder = 20; return s;
};
const bannerSprite = (() => {
  const [c, x] = canvas(640, 176);
  x.shadowColor = 'rgba(0,0,0,.5)'; x.shadowBlur = 14; x.shadowOffsetY = 6;
  rounded(x, 60, 26, 560, 112, 56); const g = x.createLinearGradient(0, 26, 0, 138); g.addColorStop(0, '#24437e'); g.addColorStop(1, '#0f1f45'); x.fillStyle = g; x.fill(); x.shadowColor = 'transparent';
  x.lineWidth = 8; x.strokeStyle = '#ffd35a'; x.stroke(); rounded(x, 72, 38, 536, 88, 44); x.lineWidth = 2; x.strokeStyle = 'rgba(255,225,150,.5)'; x.stroke();
  x.beginPath(); x.arc(84, 82, 62, 0, 7); const g2 = x.createRadialGradient(70, 62, 6, 84, 82, 62); g2.addColorStop(0, '#fff2b8'); g2.addColorStop(1, '#e0a52e'); x.fillStyle = g2; x.fill(); x.lineWidth = 6; x.strokeStyle = '#7a5310'; x.stroke();
  x.fillStyle = '#3a2606'; x.font = 'bold 76px "Trebuchet MS", "Avenir Next", Verdana, sans-serif'; x.textAlign = 'center'; x.textBaseline = 'middle'; x.fillText('1', 84, 88);
  x.fillStyle = '#fff'; x.font = 'bold 82px "Trebuchet MS", "Avenir Next", Verdana, sans-serif'; x.textAlign = 'left';
  let o = 196; for (const ch of 'DAVE') { x.fillText(ch, o, 87); o += x.measureText(ch).width + 16; }
  x.fillStyle = '#ffd35a'; x.beginPath(); for (let i = 0; i < 10; i++) { const a = i / 10 * 6.2832 - 1.5708, r = i % 2 ? 11 : 26; x.lineTo(552 + Math.cos(a) * r, 82 + Math.sin(a) * r); } x.fill();
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex(c), depthTest: false, transparent: true })); s.center.set(0.5, 0); s.renderOrder = 21; scene.add(s); return s;
})();

// ---------- units: four figures on a round base, with a flag above
const figureGeo = {
  humans: [['#e8554e', '#f1c9a5', '#3a2a1e'], ['#f2b33d', '#c98f62', '#1c1c22'], ['#8a63e0', '#8d5a3b', '#17171c'], ['#2fa58a', '#f5d6b8', '#d9a94c']].map(([hood, skin, hair]) => [
    merge([part(BOX, '#2c3e66', [-0.04, 0.07, 0], [0.055, 0.14, 0.065]), part(BOX, '#2c3e66', [0.04, 0.07, 0], [0.055, 0.14, 0.065]), part(BOX, hood, [0, 0.225, 0], [0.17, 0.18, 0.105]), part(ICO, hood, [0, 0.3, -0.05], [0.07, 0.05, 0.05]),
      part(ICO1, skin, [0, 0.375, 0], 0.074), part(ICO1, hair, [0, 0.397, -0.014], [0.078, 0.06, 0.078]), part(BOX, hood, [-0.105, 0.22, 0.05], [0.045, 0.055, 0.15]), part(BOX, hood, [0.105, 0.22, 0.05], [0.045, 0.055, 0.15]),
      part(BOX, '#c9ced6', [0, 0.2, 0.135], [0.16, 0.014, 0.1]), part(BOX, '#aab0ba', [0, 0.255, 0.195], [0.16, 0.1, 0.012], [0.28, 0, 0])]),
    merge([part(BOX, '#9fe8ff', [0, 0.255, 0.187], [0.14, 0.082, 0.004], [0.28, 0, 0]), part(BOX, '#ffffff', [0, 0.258, 0.203], [0.03, 0.03, 0.004], [0.28, 0, 0])])]),
  droids: [0, 1, 2, 3].map(() => [
    merge([part(BOX, '#2b2f3a', [-0.078, 0.035, 0], [0.05, 0.07, 0.18]), part(BOX, '#2b2f3a', [0.078, 0.035, 0], [0.05, 0.07, 0.18]), part(CYL(8), '#eef1f5', [0, 0.155, 0], [0.09, 0.17, 0.09]), part(CYL(8), '#22c3bd', [0, 0.115, 0], [0.094, 0.03, 0.094]),
      part(new THREE.SphereGeometry(1, 8, 4, 0, 6.2832, 0, 1.5708), '#d5dbe3', [0, 0.25, 0], [0.09, 0.085, 0.09]), part(BOX, '#141a28', [0, 0.275, 0.055], [0.12, 0.042, 0.06]), part(CYL(5), '#5a606c', [0, 0.37, 0], [0.007, 0.09, 0.007]),
      part(BOX, '#aab3bf', [-0.108, 0.16, 0.02], [0.028, 0.1, 0.035]), part(BOX, '#aab3bf', [0.108, 0.16, 0.02], [0.028, 0.1, 0.035])]),
    merge([part(ICO, '#7ffcff', [-0.03, 0.275, 0.087], 0.016), part(ICO, '#7ffcff', [0.03, 0.275, 0.087], 0.016), part(ICO, '#ff6a55', [0, 0.42, 0], 0.02), part(BOX, '#7ffcff', [0, 0.175, 0.089], [0.035, 0.02, 0.01])])]),
};
const baseGeo = (rim) => merge([part(new THREE.RingGeometry(0.5, 0.54, 48).rotateX(-Math.PI / 2), rim, [0, 0.02, 0])]);  // selection ring only, no filled disc
const SPOTS = [[-0.2, 0.17], [0.2, 0.17], [-0.2, -0.2], [0.2, -0.2]];
const makeUnit = (kind) => {
  const g = new THREE.Group(), base = mesh(baseGeo(kind === 'humans' ? TEAM : '#22c3bd')), flag = flagSprite(kind);
  const figs = figureGeo[kind].map(([body, glow], i) => { const f = new THREE.Group(); f.add(mesh(body), mesh(glow, GLOW, false)); f.scale.setScalar(kind === 'humans' ? 1.12 : 1.05); g.add(f); return f; });
  g.add(base); scene.add(g, flag);
  return { g, base, figs, flag, heading: 0, gy: 0 };
};
const humans = makeUnit('humans'), droids = makeUnit('droids');

// ---------- boats
const HULL = new THREE.CylinderGeometry(1, 0.6, 1, 6);
const boatGeo = (sail, stripe) => merge([part(HULL, '#74482a', [0, 0.07, 0], [0.4, 0.26, 1.05]), part(HULL, stripe, [0, 0.17, 0], [0.44, 0.05, 1.1]), part(CYL(6), '#c99c61', [0, 0.195, 0], [0.37, 0.02, 0.98]),
  part(CYL(6), '#5a3a22', [0, 0.78, 0.38], [0.024, 1.16, 0.024]), part(CYL(5), '#5a3a22', [0, 1.14, 0.38], [0.016, 0.8, 0.016], [0, 0, 1.5708]),
  part(BOX, sail, [0, 0.82, 0.41], [0.76, 0.62, 0.03], [0.07, 0, 0]), part(BOX, stripe, [0, 0.82, 0.43], [0.76, 0.16, 0.02], [0.07, 0, 0]), part(BOX, GOLD, [0.1, 1.4, 0.38], [0.2, 0.08, 0.012]), part(BOX, '#5a3a22', [0, 0.26, -0.98], [0.05, 0.16, 0.05])]);
const makeBoat = (geo, s) => { const g = new THREE.Group(), m = mesh(geo); m.scale.setScalar(s); g.add(m); scene.add(g); return { g, s, heading: 0, deck: new THREE.Vector3() }; };
const boatA = makeBoat(boatGeo('#f6ecd4', TEAM), 1.3), boatB = makeBoat(boatGeo('#f6ecd4', '#22c3bd'), 1.3);
const fishers = [[ll(1.15, 51.62), 1.2, 0.11], [ll(0.75, 50.72), 1.4, -0.08], [ll(1.75, 50.95), 1.1, 0.09]].filter(([c]) => seen(c[0], c[1]).m < 0.75 && !tileAt(c[0], c[1])).map(([c, R, sp], i) => ({ b: makeBoat(boatGeo('#c9553a', '#e9dcc0'), 0.7), c, R, sp, ph: i * 2 }));

// ---------- selection ring, movement path, territory, founding burst, city
const flat = (g) => g.rotateX(-Math.PI / 2);
const addMat = (o = {}) => new THREE.MeshBasicMaterial({ transparent: true, depthWrite: false, side: THREE.DoubleSide, ...o });
const ring = new THREE.Mesh(flat(new THREE.RingGeometry(0.6, 0.7, 48)), addMat({ color: '#ffffff' })), ring2 = new THREE.Mesh(flat(new THREE.RingGeometry(0.66, 0.7, 48)), addMat({ color: '#7fd0ff' }));
scene.add(ring, ring2);
const pathMat = addMat({ color: '#ffffff' }), pathMarks = PATH.map((t, i) => {
  const last = i === PATH.length - 1, g = new THREE.Group();
  g.add(new THREE.Mesh(flat(new THREE.RingGeometry(0.82, 0.87, 6, 1, Math.PI / 6)), pathMat), new THREE.Mesh(flat(last ? new THREE.RingGeometry(0.22, 0.28, 24) : new THREE.CircleGeometry(0.08, 16)), pathMat));
  g.position.set(t.x, t.h + 0.035, t.z); scene.add(g); return g;
});
const pathLine = (() => {  // dashes between the tile centres
  const v = []; for (let i = 0; i < PATH.length - 1; i++) { const a = PATH[i], b = PATH[i + 1], dx = b.x - a.x, dz = b.z - a.z, nx = -dz / W * 0.022, nz = dx / W * 0.022; for (const [f0, f1] of [[0.2, 0.38], [0.44, 0.62], [0.68, 0.84]]) { const p = (f, s) => [a.x + dx * f + nx * s, Math.max(a.h, b.h) + 0.04, a.z + dz * f + nz * s]; v.push(...p(f0, 1), ...p(f1, 1), ...p(f0, -1), ...p(f0, -1), ...p(f1, 1), ...p(f1, -1)); } }
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(v, 3)); const m = new THREE.Mesh(g, pathMat); scene.add(m); return m;
})();
const territory = (() => {
  const v = [], c = [], inT = new Set(TERRITORY.map((t) => key(t.c, t.r))), tc = col('#3f8cff');
  for (const t of TERRITORY) nb(t.c, t.r).forEach(([nc, nr], k) => {
    if (inT.has(key(nc, nr))) return;
    const y = (t.sea ? 0 : t.h) + 0.04, P = (kk, f) => { const [cx, cz] = corner(kk); return [t.x + cx * f, y, t.z + cz * f]; };
    const quad = (f0, f1, c0, c1) => { v.push(...P(k, f0), ...P(k + 1, f0), ...P(k, f1), ...P(k, f1), ...P(k + 1, f0), ...P(k + 1, f1)); for (const q of [c0, c0, c1, c1, c0, c1]) c.push(tc.r, tc.g, tc.b, q); };
    quad(0.995, 0.93, 1, 1); quad(0.93, 0.62, 0.3, 0);
  });
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(v, 3)); g.setAttribute('color', new THREE.Float32BufferAttribute(c, 4));
  const m = new THREE.Mesh(g, addMat({ vertexColors: true })); scene.add(m); return m;
})();
const LY = LONDON.h, CITY = new THREE.Group(); CITY.position.set(LONDON.x, LY, LONDON.z); CITY.scale.setScalar(1.25); scene.add(CITY);
const house = (w, d, h, roof, wall = '#f0e4c9') => [merge([part(BOX, wall, [0, h / 2, 0], [w, h, d]), part(CONE(4), roof, [0, h + h * 0.36, 0], [w * 0.8, h * 0.72, d * 0.8], [0, 0.7854, 0]), part(BOX, '#6b4a2e', [0, h * 0.25, d / 2], [w * 0.22, h * 0.5, 0.01])]),
  merge([part(BOX, '#ffe79a', [w * 0.28, h * 0.6, d / 2 + 0.003], [w * 0.18, h * 0.24, 0.004]), part(BOX, '#ffe79a', [-w * 0.28, h * 0.6, d / 2 + 0.003], [w * 0.18, h * 0.24, 0.004]), part(BOX, '#ffe79a', [w / 2 + 0.003, h * 0.6, 0], [0.004, h * 0.24, d * 0.2])])];
const towerGeo = [merge([part(BOX, '#ddd3be', [0, 0.34, 0], [0.2, 0.68, 0.2]), part(BOX, '#c8bda6', [0, 0.05, 0], [0.26, 0.1, 0.26]), part(BOX, '#cbbfa8', [0, 0.72, 0], [0.26, 0.1, 0.26]),
  ...[[-1, -1], [1, -1], [-1, 1], [1, 1]].map(([a, b]) => part(BOX, '#cbbfa8', [a * 0.105, 0.8, b * 0.105], [0.05, 0.06, 0.05])), part(CONE(4), TEAM, [0, 0.95, 0], [0.17, 0.36, 0.17], [0, 0.7854, 0]),
  part(CYL(5), '#5a606c', [0, 1.19, 0], [0.008, 0.14, 0.008]), part(ICO, GOLD, [0, 1.27, 0], 0.03)]),
merge([0, 1, 2, 3].flatMap((i) => { const a = i * 1.5708, p = (y) => [Math.sin(a) * 0.102, y, Math.cos(a) * 0.102]; return [part(BOX, '#ffe79a', p(0.52), [0.06, 0.1, 0.006], [0, a, 0]), part(BOX, '#9fe8ff', p(0.3), [0.05, 0.07, 0.006], [0, a, 0])]; }))];
const bridgeGeo = [merge([part(BOX, '#b9ae98', [0, 0.02, 0], [0.13, 0.03, 0.62]), part(BOX, '#cbbfa8', [0, 0.06, -0.14], [0.17, 0.2, 0.07]), part(BOX, '#cbbfa8', [0, 0.06, 0.14], [0.17, 0.2, 0.07]), part(CONE(4), TEAM, [0, 0.2, -0.14], [0.1, 0.1, 0.06], [0, 0.7854, 0]), part(CONE(4), TEAM, [0, 0.2, 0.14], [0.1, 0.1, 0.06], [0, 0.7854, 0])]), merge([part(BOX, '#ffe79a', [0.087, 0.1, 0.14], [0.004, 0.04, 0.03])])];
const cityParts = [[towerGeo, 0.02, -0.16, 0], [house(0.2, 0.17, 0.15, '#c8553a'), -0.36, -0.2, 0.3], [house(0.17, 0.2, 0.13, '#5b6b8a'), -0.2, -0.5, -0.2], [house(0.22, 0.18, 0.17, '#b5452f'), 0.26, -0.48, 0.15],
  [house(0.18, 0.18, 0.13, '#c8553a', '#e8d6b4'), 0.46, -0.16, -0.4], [house(0.2, 0.16, 0.14, '#5b6b8a'), 0.34, 0.14, 0.2], [house(0.17, 0.17, 0.12, '#d0663f', '#e8d6b4'), -0.34, 0.12, -0.15], [house(0.16, 0.15, 0.12, '#b5452f'), 0.02, 0.2, 0.5],
  [house(0.13, 0.13, 0.1, '#c8553a'), -0.6, -0.02, 0.8], [bridgeGeo, 0.36, 0.46, 0]].map(([[body, glow], x, z, ry], i) => {
  const g = new THREE.Group(); g.add(mesh(body), mesh(glow, GLOW, false)); g.position.set(x, 0, z); g.rotation.y = ry; CITY.add(g); return { g, t0: i === 0 ? 0.5 : 0.25 + i * 0.1 };
});
const bursts = [0, 1, 2].map(() => { const m = new THREE.Mesh(flat(new THREE.RingGeometry(0.94, 1, 64)), addMat({ color: GOLD })); m.position.set(LONDON.x, LY + 0.06, LONDON.z); scene.add(m); return m; });
const flash = new THREE.PointLight('#ffd98a', 0, 9, 1.6); flash.position.set(LONDON.x, LY + 1.1, LONDON.z); scene.add(flash);
const NP = 90, sparks = (() => {
  const [c, x] = canvas(64), g = x.createRadialGradient(32, 32, 0, 32, 32, 32); g.addColorStop(0, '#fff'); g.addColorStop(0.3, 'rgba(255,255,255,.7)'); g.addColorStop(1, 'rgba(255,255,255,0)'); x.fillStyle = g; x.fillRect(0, 0, 64, 64);
  const geo = new THREE.BufferGeometry(); geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(NP * 3), 3)); geo.setAttribute('color', new THREE.BufferAttribute(new Float32Array(NP * 3), 3));
  const m = new THREE.Points(geo, new THREE.PointsMaterial({ size: 0.11, map: tex(c), vertexColors: true, blending: THREE.AdditiveBlending, depthWrite: false, transparent: true, toneMapped: false })); m.frustumCulled = false; scene.add(m);
  const seeds = [...Array(NP)].map(() => { const a = rng() * 6.283, up = rr(1.6, 4.6), out = rr(0.3, 1.9); return { vx: Math.cos(a) * out, vy: up, vz: Math.sin(a) * out, t0: rr(0, 0.5), life: rr(0.9, 1.9), c: col(pick([GOLD, '#fff6d0', '#8fc7ff', '#ffb347'])) }; });
  return { m, seeds };
})();

// ---------- ambient life: sheep, birds
const sheepGeo = merge([part(ICO1, '#f7f3e8', [0, 0.075, 0], [0.065, 0.055, 0.09]), part(BOX, '#2a2622', [0, 0.095, 0.095], [0.04, 0.045, 0.05]), ...[[-1, -1], [1, -1], [-1, 1], [1, 1]].map(([a, b]) => part(BOX, '#2a2622', [a * 0.035, 0.02, b * 0.05], [0.016, 0.05, 0.016]))]);
const pasture = [...tiles.values()].filter((t) => (t.type === 'grass' || t.type === 'hill') && !t.river && PATH.indexOf(t) < 0 && t !== LONDON);
const flock = pasture.filter((t) => hexDist(t, LONDON) < 5 ? hash2(t.r, t.c) > 0.45 : hash2(t.r, t.c) > 0.9).flatMap((t) => [...Array(t.type === 'hill' ? 2 : 3)].map(() => ({ t, ox: rr(-0.45, 0.45), oz: rr(-0.45, 0.45), ph: rng() * 20, sp: rr(0.25, 0.5), y: t.h + (t.type === 'hill' ? 0.12 : 0) })));
const sheep = new THREE.InstancedMesh(sheepGeo, MAT, flock.length); sheep.castShadow = true; sheep.frustumCulled = false; scene.add(sheep);
const wingGeo = new THREE.BufferGeometry(); wingGeo.setAttribute('position', new THREE.Float32BufferAttribute([0, 0, -0.06, 0, 0, 0.08, 0.3, 0, -0.02], 3));
const birdMat = new THREE.MeshBasicMaterial({ color: '#fbfbf4', side: THREE.DoubleSide });
const flights = [[LONDON.x + 2, LONDON.z + 1, 5.5, 2.6, 0.2], [LANDING.x + 2, LANDING.z + 3, 3, 3, -0.13]].map(([cx, cz, R, h, sp], f) => ({ cx, cz, R, h, sp, birds: [0, 1, 2, 3, 4].map((i) => {
  const g = new THREE.Group(), l = new THREE.Mesh(wingGeo, birdMat), r = new THREE.Mesh(wingGeo, birdMat); r.scale.x = -1; l.castShadow = r.castShadow = true; g.add(l, r); g.scale.setScalar(f ? 0.9 : 0.45); scene.add(g);
  return { g, l, r, side: (i % 2 ? 1 : -1) * Math.ceil(i / 2) * 0.45, back: Math.ceil(i / 2) * 0.5, ph: i * 1.7 };
}) }));

// ---------- state, steps, camera
const S = { running: false, idle: 0, step: -1, stepT: 0, T: 0, reveal: 0, boat: 0, walk: 0, city: 0, sel: 0, fps: 60 };
const UMAX = PATH.length + 0.3, REST = 0.75, CITY_END = 3.2;
const fit = () => 50 * Math.max(1, 1.55 / camera.aspect), MID = [(LONDON.x + LANDING.x) / 2, (LONDON.z + LANDING.z) / 2];
const shots = [
  () => ({ x: MID[0] + 1.5, z: MID[1] - 2, dist: fit(), pitch: 0.8, yaw: 0.45, shift: 0 }),
  () => ({ x: LONDON.x + 1.4, z: LONDON.z + 0.3, dist: 15, pitch: 0.74, yaw: 0.52, shift: 0 }),
  () => ({ x: LONDON.x, z: LONDON.z - 0.5, dist: 12.5, pitch: 0.68, yaw: 0.36, shift: 0.15 }),
];
const cam = { ...shots[0](), v: { x: 0, z: 0, dist: 0, pitch: 0, yaw: 0, shift: 0 } };
const damp = (k, target, time, dt) => { const om = 2 / time, x = om * dt, ex = 1 / (1 + x + 0.48 * x * x + 0.235 * x * x * x), ch = cam[k] - target, tmp = (cam.v[k] + om * ch) * dt; cam.v[k] = (cam.v[k] - om * tmp) * ex; cam[k] = target + (ch + tmp) * ex; };

function setStep(i) {
  if (i === S.step) return;
  const first = S.step === -1; S.step = i; S.stepT = 0;
  if (i === 0) Object.assign(S, { reveal: 0, boat: 0, walk: 0, city: 0 });
  if (i === 1) { S.city = 0; if (first) Object.assign(S, { reveal: REVEAL_END, boat: 1, walk: UMAX }); }
  if (i === 2) Object.assign(S, { reveal: REVEAL_END, boat: 1, walk: UMAX, city: 0 });
  if (first) Object.assign(cam, shots[i]());
  run();
}

const top = (t) => ({ x: t.x, y: t.h, z: t.z });
const turn = (o, target, dt) => { const d = Math.atan2(Math.sin(target - o.heading), Math.cos(target - o.heading)); o.heading += d * Math.min(1, dt * 9); };
function poseBoat(B, curve, e, dt, ph) {
  const p = curve.getPointAt(e), tg = curve.getTangentAt(Math.min(e, 0.999));
  turn(B, Math.atan2(tg.x, tg.z), dt * 3);
  B.g.position.set(p.x, 0.02 + Math.sin(S.T * 1.7 + ph) * 0.025, p.z); B.g.rotation.set(Math.sin(S.T * 1.3 + ph) * 0.04, B.heading, Math.sin(S.T * 1.1 + ph) * 0.05);
  B.deck.set(p.x - Math.sin(B.heading) * 0.5 * B.s, 0.2 * B.s + B.g.position.y, p.z - Math.cos(B.heading) * 0.5 * B.s);
}
function poseUnit(Un, uu, pts, boat, dt, hide) {
  const seg = Math.min(Math.floor(uu), pts.length - 1), f = smooth(0.08, 0.92, uu - seg), a = seg === 0 ? boat.deck : top(pts[seg - 1]), b = top(pts[seg]);
  const moving = f > 0 && f < 1, land = seg === 0 ? f : 1;
  Un.gy = lerp(a.y, b.y, f);
  Un.g.position.set(lerp(a.x, b.x, f), Un.gy + Math.sin(Math.PI * f) * (seg === 0 ? 0.75 : 0.26) + (moving || uu === 0 ? 0 : Math.sin(S.T * 1.6) * 0.012), lerp(a.z, b.z, f));
  turn(Un, moving ? Math.atan2(b.x - a.x, b.z - a.z) : uu === 0 ? boat.heading : REST, uu === 0 ? 1 : dt);
  Un.g.rotation.y = Un.heading;
  const k = 1 - hide; Un.g.scale.setScalar(Math.max(k, 0.0001)); Un.g.visible = k > 0.001;
  Un.base.scale.setScalar(Math.max(0.0001, land));
  Un.figs.forEach((fg, i) => {
    const sp = lerp(0.66, 1, land), walk = moving && seg > 0;
    fg.position.set(SPOTS[i][0] * sp, 0.045 * land + (walk ? Math.abs(Math.sin(S.walk * 6.2832 + i * 1.4)) * 0.05 : Math.sin(S.T * 2.2 + i * 1.9) * 0.008 + 0.008), SPOTS[i][1] * sp - (1 - land) * 0.05);
    fg.rotation.z = walk ? Math.sin(S.walk * 6.2832 + i * 1.4) * 0.13 : 0; fg.rotation.y = walk ? 0 : Math.sin(S.T * 0.7 + i * 2.1) * 0.25;
  });
  const d = camera.position.distanceTo(Un.g.position), fs = Math.max(0.42, d * 0.02) * k;
  Un.flag.scale.set(fs * 0.77, fs, 1); Un.flag.position.set(Un.g.position.x, Un.g.position.y + 0.62 + Math.sin(S.T * 2 + Un.gy * 9) * 0.03, Un.g.position.z); Un.flag.visible = k > 0.01;
  return { moving, x: Un.g.position.x, z: Un.g.position.z };
}

let last = performance.now();
function frame(now) {
  const dt = Math.min(0.05, (now - last) / 1000); S.fps = lerp(S.fps, 1000 / Math.max(1, now - last), 0.05); last = now;
  S.stepT += dt;
  const i = S.step;
  if (i === 0 && S.stepT > 0.4) S.boat = Math.min(1, S.boat + dt / BOAT_TIME);
  if (i === 1) { S.boat = Math.min(1, S.boat + dt / 1.6); if (S.boat >= 1) S.walk = Math.min(UMAX, S.walk + dt * WALK_SPEED); }
  if (i === 2) S.city = Math.min(CITY_END, S.city + dt);
  const sight = S.boat * BOAT_TIME + (S.boat >= 1 ? 1 : 0) + S.walk / WALK_SPEED + (S.walk >= UMAX ? 1 : 0);  // the reveal clock follows the units
  S.reveal = Math.min(sight, S.reveal + dt * 4);
  S.sel = clamp01(S.sel + (i === 1 ? dt : -dt) * 3);

  // camera
  const shot = S.shot ?? shots[i](), time = i === 0 ? 1.1 : 0.85;
  let still = true;
  for (const k of ['x', 'z', 'dist', 'pitch', 'yaw', 'shift']) { damp(k, shot[k], time, dt); if (Math.abs(cam[k] - shot[k]) < 0.004 * (k === 'dist' ? 20 : 1)) { cam[k] = shot[k]; cam.v[k] = 0; } else still = false; }
  const done = still && S.reveal >= sight && S.boat >= 1 && (i === 0 || S.walk >= UMAX) && (i === 2 ? S.city >= CITY_END && S.sel <= 0 : i === 0 || S.sel >= 1);
  S.idle = done ? S.idle + dt : 0;
  const cp = Math.cos(cam.pitch), viewW = 2 * cam.dist * Math.tan(camera.fov * Math.PI / 360) * camera.aspect;
  const tx = cam.x + Math.cos(cam.yaw) * cam.shift * viewW, tz = cam.z - Math.sin(cam.yaw) * cam.shift * viewW;
  camera.position.set(tx + Math.sin(cam.yaw) * cp * cam.dist, Math.sin(cam.pitch) * cam.dist, tz + Math.cos(cam.yaw) * cp * cam.dist); camera.lookAt(tx, 0.2, tz);
  const half = clamp(cam.dist * 0.62, 11, 64), sc = sun.shadow.camera;
  sun.target.position.set(tx, 0, tz); sun.position.copy(sun.target.position).addScaledVector(SUN_DIR, 120);
  sc.left = sc.bottom = -half; sc.right = sc.top = half; sc.updateProjectionMatrix();
  scene.fog.near = cam.dist * 1.15; scene.fog.far = cam.dist * 3.4 + 30; U.uFog.value.set(scene.fog.near, scene.fog.far);

  // world reveal
  applyReveal(S.reveal); U.uReveal.value = S.reveal; U.uT.value = S.T;
  for (const m of mills) { m.b.rotation.z = S.T * 1.4; m.b.scale.setScalar(Math.max(0.0001, clamp01((S.reveal - m.d) * 2))); }

  // boats and units
  const eA = boatEase(S.boat * 1.12), eB = boatEase(S.boat * 1.12 - 0.12);
  poseBoat(boatA, SEA_A, eA, dt, 0); poseBoat(boatB, SEA_B, eB, dt, 2);
  U.uB1.value.set(boatA.g.position.x, boatA.g.position.z, S.boat > 0 && eA < 1 ? 1 : 0.25); U.uB2.value.set(boatB.g.position.x, boatB.g.position.z, S.boat > 0 && eB < 1 ? 1 : 0.25);
  for (const f of fishers) { const a = S.T * f.sp + f.ph, vis = 1; f.b.g.position.set(f.c[0] + Math.cos(a) * f.R, 0.02 + Math.sin(S.T * 1.5 + f.ph) * 0.02, f.c[1] + Math.sin(a) * f.R * 0.6); f.b.g.rotation.set(0, Math.atan2(-Math.sin(a) * f.R, Math.cos(a) * f.R * 0.6) , Math.sin(S.T + f.ph) * 0.06); f.b.g.scale.setScalar(Math.max(0.0001, vis)); }
  const n = PATH.length, hide = smooth(0.05, 0.4, S.city);
  const H = poseUnit(humans, Math.min(S.walk, n), PATH, boatA, dt, hide);
  poseUnit(droids, clamp(S.walk - 1.3, 0, n - 1), PATH.slice(0, n - 1), boatB, dt, 0);

  // selection ring and movement path
  const pulse = 0.5 + 0.5 * Math.sin(S.T * 4), land = S.walk >= 1 ? 1 : 0;
  ring.position.set(H.x, humans.gy + 0.05, H.z); ring.scale.setScalar(1 + pulse * 0.07); ring.material.opacity = S.sel * land * 0.9;
  const rp = (S.T * 0.7) % 1; ring2.position.copy(ring.position); ring2.scale.setScalar(1 + rp * 0.9); ring2.visible = false;
  pathMat.opacity = S.sel * 0.7 * (1 - smooth(n - 0.6, n, S.walk) * 0.25);
  pathMarks.forEach((g, k) => { g.visible = pathLine.visible = S.sel > 0.01; g.scale.setScalar(k === n - 1 ? 1 + pulse * 0.05 : 1); });

  // city
  const c = S.city;
  cityParts.forEach(({ g, t0 }) => { const k = clamp01((c - t0) / 0.5), s = k === 0 ? 0.0001 : easeOutBack(k); g.scale.set(0.5 + 0.5 * s, s, 0.5 + 0.5 * s); g.visible = k > 0; });
  bursts.forEach((m, k) => { const q = clamp01((c - 0.05 - k * 0.22) / 1.2); m.scale.setScalar(0.2 + (1 - (1 - q) ** 3) * (3.2 + k * 0.7)); m.material.opacity = c > 0 ? (1 - q) ** 1.5 * 0.7 : 0; m.visible = c > 0 && q < 1; });
  const glowK = smooth(0, 0.2, c) * (1 - smooth(0.5, 1.8, c));
  flash.intensity = glowK * 5;
  const pa = sparks.m.geometry.attributes.position, pc = sparks.m.geometry.attributes.color;
  sparks.m.visible = c > 0 && c < 3;
  if (sparks.m.visible) { sparks.seeds.forEach((s, k) => { const t = c - 0.1 - s.t0, a = t < 0 ? 0 : clamp01(1 - t / s.life); pa.setXYZ(k, LONDON.x + s.vx * t, LY + 0.2 + s.vy * t - 2.6 * t * t, LONDON.z + s.vz * t); pc.setXYZ(k, s.c.r * a, s.c.g * a, s.c.b * a); }); pa.needsUpdate = pc.needsUpdate = true; }
  const bk = clamp01((c - 1.0) / 0.45), bs = bk === 0 ? 0 : easeOutBack(bk) * Math.max(0.3, camera.position.distanceTo(CITY.position) * 0.036);
  bannerSprite.visible = bk > 0; bannerSprite.scale.set(bs * 640 / 176 * 0.94, bs * 0.94, 1); bannerSprite.position.set(LONDON.x, LY + 1.72 + Math.sin(S.T * 1.5) * 0.02, LONDON.z - 0.2);
  territory.material.opacity = smooth(0.7, 1.7, c) * 0.9; territory.visible = c > 0.7;

  // ambient life
  flock.forEach((s, k) => {
    const a = S.T * s.sp * 0.25 + s.ph, graze = Math.sin(S.T * 0.5 + s.ph) > 0.2, vis = clamp01((S.reveal - s.t.d - 0.4) * 2);
    M4.compose(V.set(s.t.x + s.ox + Math.cos(a) * 0.14, s.y + (graze ? 0 : Math.abs(Math.sin(S.T * 6 + s.ph)) * 0.015), s.t.z + s.oz + Math.sin(a) * 0.14), Q.setFromEuler(EU.set(graze ? 0.25 : 0, -a, 0)), SC.setScalar(vis * 0.8)); sheep.setMatrixAt(k, M4);
  });
  sheep.instanceMatrix.needsUpdate = true;
  for (const f of flights) { const a = S.T * f.sp, hd = a + (f.sp > 0 ? Math.PI / 2 : -Math.PI / 2), fx = Math.cos(hd), fz = Math.sin(hd); for (const b of f.birds) { b.g.position.set(f.cx + Math.cos(a) * f.R - fx * b.back - fz * b.side, f.h + Math.sin(S.T * 0.8 + b.ph) * 0.2, f.cz + Math.sin(a) * f.R - fz * b.back + fx * b.side); b.g.rotation.y = Math.atan2(fx, fz); const fl = Math.sin(S.T * 8 + b.ph) * 0.55; b.l.rotation.z = fl; b.r.rotation.z = -fl; } }

  renderer.render(scene, camera);
  if (S.idle > 0.7) { S.running = false; renderer.setAnimationLoop(null); }  // at rest: nothing moves, nothing renders
}

// ---------- page contract: size, pause when the slide is hidden, steps
new ResizeObserver(() => { const w = host.clientWidth, h = host.clientHeight; if (!w || !h) return; renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix(); run(); }).observe(host);
function run() { last = performance.now(); S.idle = 0; S.running = slide.classList.contains('on'); renderer.setAnimationLoop(S.running ? frame : null); }
new MutationObserver(run).observe(slide, { attributes: true, attributeFilter: ['class'] });
window.Map3D = { setStep, state: S, tiles: [ALL_LAND.length, tiles.size] };
setStep(+slide.dataset.step || 0);
