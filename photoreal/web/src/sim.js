// Photoreal renderer of the Reality Check cell. MuJoCo (export_scene.py) gives geometry and body poses;
// this file only draws them. World frame is MuJoCo's (z up, table top at z = 0), held in a group turned
// to three.js's y up, so every pose from the exporter is used as is.
import * as THREE from 'three/webgpu';
import {
  pass, mrt, output, normalView, diffuseColor, velocity, packNormalToRGB, unpackRGBToNormal, sample,
  vec2, vec3, vec4, float, uniform, texture, uv, positionWorld, dot, mix, smoothstep, perspectiveDepthToViewZ,
} from 'three/tsl';
import { ssgi } from 'three/addons/tsl/display/SSGINode.js';
import { traa } from 'three/addons/tsl/display/TRAANode.js';
import { denoise } from 'three/addons/tsl/display/DenoiseNode.js';
import { ao } from 'three/addons/tsl/display/GTAONode.js';
import { buildVenue } from './venue.js';
import { robotMaterial, addRobotExtras } from './robot_look.js';
import { loadSplat } from './splat.js';
import { cameraModel } from './camera_model.js';
import { PathTracer } from './pathtracer/pathtracer.js';
import { RectAreaLightTexturesLib } from 'three/addons/lights/RectAreaLightTexturesLib.js';
import { StaticMerge, HIDDEN } from './fast/merge.js';
import { FastBake } from './fast/bake.js';
import { FastLighting } from './fast/light.js';

THREE.RectAreaLightNode.setLTC(RectAreaLightTexturesLib.init());

const DEG = Math.PI / 180;

// Kelvin -> linear RGB (Tanner Helland fit), normalised to max 1.
export function kelvin(k) {
  const t = k / 100;
  const r = t <= 66 ? 255 : 329.698727446 * Math.pow(t - 60, -0.1332047592);
  const g = t <= 66 ? 99.4708025861 * Math.log(t) - 161.1195681661 : 288.1221695283 * Math.pow(t - 60, -0.0755148492);
  const b = t >= 66 ? 255 : t <= 19 ? 0 : 138.5177312231 * Math.log(t - 10) - 305.0447927307;
  const c = new THREE.Color().setRGB(...[r, g, b].map((v) => Math.min(Math.max(v, 0), 255) / 255), THREE.SRGBColorSpace);
  const m = Math.max(c.r, c.g, c.b);
  return c.multiplyScalar(1 / m);
}

// Sun position for the venue (London, 51.507 N, 0.128 W) on 28 November 2026, NOAA's low-precision solar
// equations; hour is local time (GMT in November). Returns elevation and compass azimuth (deg, from north,
// clockwise). Checked values: 14.7 h 8.0 deg (capture 2, 14:42), 15.92 h -0.4 deg (sunset about 15:55 with
// refraction), 16.7 h -6.7 deg (capture 3, 16:41, end of civil twilight).
export function solarPosition(hour, dayOfYear = 332, lat = 51.5074, lon = -0.1278) {
  const g = (2 * Math.PI / 365) * (dayOfYear - 1 + (hour - 12) / 24);
  const eqt = 229.18 * (0.000075 + 0.001868 * Math.cos(g) - 0.032077 * Math.sin(g) - 0.014615 * Math.cos(2 * g) - 0.040849 * Math.sin(2 * g));
  const decl = 0.006918 - 0.399912 * Math.cos(g) + 0.070257 * Math.sin(g) - 0.006758 * Math.cos(2 * g) + 0.000907 * Math.sin(2 * g)
    - 0.002697 * Math.cos(3 * g) + 0.00148 * Math.sin(3 * g);
  const ha = ((hour * 60 + eqt + 4 * lon) / 4 - 180) * DEG, la = lat * DEG;
  const cz = Math.sin(la) * Math.sin(decl) + Math.cos(la) * Math.cos(decl) * Math.cos(ha);
  const elevation = 90 - Math.acos(Math.min(Math.max(cz, -1), 1)) / DEG;
  const azimuth = (Math.atan2(Math.sin(ha), Math.cos(ha) * Math.sin(la) - Math.tan(decl) * Math.cos(la)) / DEG + 180 + 360) % 360;
  return { elevation, azimuth };
}

// Daylight on a horizontal surface under overcast sky, relative to its level at 14:42 (capture 2): Krochmann's
// overcast fit 0.3 + 21 sin(h) klx above the horizon, falling 0.345 decades per degree below it (about 300 lux at
// sunset to 3 lux at the end of civil twilight).
export function overcastDaylight(elevation) {
  const E = (h) => (h >= 0 ? 0.3 + 21 * Math.sin(h * DEG) : 0.3 * 10 ** (0.345 * h));
  return E(elevation) / E(8.01);
}

// Light outside the windows (linear, scene units): sky dome radiance and the terrace / skyline layers. Level:
// overcastDaylight() of the real solar elevation plus a night sky glow, calibrated at the two real endpoints
// (SKY_DAY at 14:42 against capture 2, NIGHT_GLOW at 16:41 against capture 3; region ratios in the report). Hue
// after the exterior work's curve (capture 2 frames 601 and 641 by day, the dataset's early-episode blue at
// twilight, London's orange sky glow at night).
// Colours are relative to the policy cameras' white point (the room's LEDs read neutral there, ceilingKelvin
// 5600), so daylight carries the extra blue the phone saw against the interior. Calibrated on scene-linear
// path-traced HDR at the captures' own poses against the sRGB-decoded frames, as ratios of region medians to the
// wall median (exposure and white-balance free; tmp/lighting/tod/regions.py, LiDAR depth masks): capture 2 frames
// 200..1200, capture 3 frames 60..810.
const SKY_DAY = 3.0;       // sky radiance at 14:42 overcast, scene units
const NIGHT_GLOW = 0.0057; // sky radiance after dark
const DAY_TILT = new THREE.Color(0.45, 1, 1.2), NIGHT_TILT = new THREE.Color(1.32, 1, 0.33);
const OUTSIDE = 0.53;     // terrace and skyline radiance per unit of sky radiance (exterior work's day levels)
export function daylightState(p, elev) {
  const C = (r, g, b) => new THREE.Color(r, g, b);
  const lerp = (a, b, t) => new THREE.Color().copy(a).lerp(b, Math.min(Math.max(t, 0), 1));
  const day = THREE.MathUtils.smoothstep(elev, -5, 12);
  let hue = lerp(C(0.9, 0.6, 0.4), C(0.25, 0.55, 1.6), THREE.MathUtils.smoothstep(elev, -8, -2));
  hue = lerp(hue, C(0.8, 1.0, 1.18), THREE.MathUtils.smoothstep(elev, 1, 12));
  hue = lerp(hue, hue.clone().multiply(C(0.7, 0.85, 1.25)), (1 - p.cloud) * day);  // clearer: bluer
  hue = lerp(hue, C(0.9, 0.95, 1.05), p.rain * 0.6);                              // rain: greyer
  const level = DAY_TILT.clone().multiplyScalar(SKY_DAY * overcastDaylight(elev) * (1 - 0.45 * p.rain))
    .add(NIGHT_TILT.clone().multiplyScalar(NIGHT_GLOW));
  const tint = lerp(C(0.55, 0.65, 1.0), C(1, 1.03, 1.08), THREE.MathUtils.smoothstep(elev, -2, 8));
  return { sky: hue.multiply(level), outside: tint.multiply(level).multiplyScalar(OUTSIDE), elevation: elev };
}
const lum3 = (c) => 0.2126 * c.r + 0.7152 * c.g + 0.0722 * c.b;

// Every knob the variation draws. Units: metres, degrees, lux-like intensities in three.js physical units.
export const DEFAULTS = {
  hour: 15.7,            // local time (GMT): real solar elevation for 28 Nov in London; viewer slider 14.7 (capture 2,
                         // overcast day) .. 16.7 (capture 3, after dark); the real-arm run is at 15:30..16:00
  sunAzimuth: 200,       // deg, world-frame direction of due south (inference: the windows, facing world 180 deg,
                         // look roughly south-south-west over the skyline)
  cloud: 0.7,            // 0 clear .. 1 heavy overcast (London, November)
  rain: 0.0,             // 0..1 darker, bluer sky
  ceiling: 1.0,          // ceiling LED level, 0 off
  ceilingKelvin: 5600,    // relative to the camera's white point: the real cameras white-balance to the room's LEDs
                          // (white walls read neutral in every dataset frame), so the LEDs are near-white here
  lamps: 0,              // extra lamps placed by lampSeed
  lampSeed: 1,
  lampPower: 1.0,
  lampKelvin: 3000,
  robotDx: 0.0, robotDy: 0.0, robotYaw: 0.0,  // visual offset of the robot and pedestal (m, m, deg)
  camJitter: 0.0,        // side-camera pose noise: metres (and x 10 degrees)
  camSeed: 0,
  exposure: 2.0,         // camera model knobs (read by src/camera_model.js, not by the lighting)
  whiteBalance: -0.75,
  noise: 0.012,
  vignette: 0.25,
  renderer: 1,           // 1 path tracer (default, src/pathtracer/), 0 rasteriser (fast preview), 2 fast (baked):
                         // lighting baked by the path tracer per lighting variation, forward draw (src/fast/)
  fastSamples: 1024,     // fast renderer: paths per irradiance probe of a bake
  fastEnvSamples: 64,    // fast renderer: paths per pixel of the baked environment map (1024 x 512)
  fastShadowSoft: 0.35,  // fast renderer: penumbra width of the dynamic shadow per metre of occluder height
  fastAoRadius: 0.04,    // fast renderer: ambient occlusion radius (m): the fixture holes are 20 to 30 mm wide
  fastAoScale: 0.8,      // fast renderer: ambient occlusion strength; 0 = no occlusion pass (set before the first draw)
  fastSupersample: 1,    // fast renderer: 1 = 4x multisampling at the image's resolution (H100: 10 ms of GPU per step for the
                         // 3 cameras, 18 ms per step recorded by one browser), 2 = drawn at twice the resolution (slower,
                         // not measured since the 29 Nov speed work; same image metrics). Set before the first draw.
  ptSamples: 64,         // path tracer: samples per pixel for capture()
  ptBounces: 3,          // path tracer: bounces after the first hit
  ptAdaptive: 0.5,       // path tracer: extra adaptive samples, as a fraction of ptSamples, for noisy pixels only
  ptAdaptiveError: 0.05, // path tracer: target relative standard error of a pixel's mean
  ptDenoise: 4,          // path tracer: a-trous iterations, 0 = raw mean
  ptDenoiseSigma: 3,     // path tracer: luminance edge-stopping, in standard deviations of the pixel mean
  ptClamp: 2,            // path tracer: max indirect radiance per sample (firefly clamp, linear units)
  tableGloss: 1.0,       // varnish clearcoat strength (1 = full lacquer, F0 0.04)
  tableCoatRoughness: 0.2,  // varnish roughness: the real right camera sees the arm and fixture mirrored in the
                             // top (dataset frames 0..11), so the coat is near-mirror; blur comes from the wood under it
  roomGain: 1.0,         // baked room scan brightness
  background: 1,         // 1 modelled venue (default), 0 organisers' scans, 2 Gaussian splat
};

// Chunks are collected and joined at the end; Content-Length only drives the progress fraction (it can be
// absent, or differ from the decoded size when the server compresses).
async function fetchWithProgress(url, onFraction) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  const total = Number(r.headers.get('Content-Length')) || 0;
  const reader = r.body.getReader();
  const chunks = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    got += value.length;
    if (total) onFraction(Math.min(got / total, 1));
  }
  const out = new Uint8Array(got);
  let at = 0;
  for (const c of chunks) { out.set(c, at); at += c.length; }
  return out.buffer;
}

function mjQuat(q) { return new THREE.Quaternion(q[1], q[2], q[3], q[0]); }

function rng(seed) {
  let s = (seed * 2654435761) >>> 0 || 1;
  return () => ((s = (s ^ (s << 13)) >>> 0, s = (s ^ (s >>> 17)) >>> 0, s = (s ^ (s << 5)) >>> 0) / 4294967296);
}

function shapeGeometry(g, meshes, blob) {
  const [a, b, c] = g.size;
  switch (g.shape) {
    case 'box': return new THREE.BoxGeometry(2 * a, 2 * b, 2 * c);
    case 'sphere': return new THREE.SphereGeometry(a, 32, 16);
    case 'ellipsoid': return new THREE.SphereGeometry(1, 32, 16).scale(a, b, c);
    case 'cylinder': return new THREE.CylinderGeometry(a, a, 2 * b, 64).rotateX(Math.PI / 2);
    case 'capsule': return new THREE.CapsuleGeometry(a, 2 * b, 8, 32).rotateX(Math.PI / 2);
    case 'plane': return new THREE.PlaneGeometry(2 * (a || 20), 2 * (b || 20));
    case 'mesh': {
      const m = meshes[g.mesh];
      const n = m.count;
      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(blob, m.offset, n * 3), 3));
      geo.setAttribute('normal', new THREE.BufferAttribute(new Float32Array(blob, m.offset + n * 12, n * 3), 3));
      geo.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(blob, m.offset + n * 24, n * 2), 2));
      return geo;
    }
  }
  throw new Error(`unknown shape ${g.shape}`);
}

// Planar UVs for MuJoCo's texuniform box mapping (texture repeat per metre of the face).
function uniformBoxUV(geo, repeat) {
  const p = geo.attributes.position, n = geo.attributes.normal, uvs = geo.attributes.uv;
  for (let i = 0; i < p.count; i++) {
    const ax = Math.abs(n.getX(i)), ay = Math.abs(n.getY(i));
    const [u, v] = ax > 0.5 ? [p.getY(i), p.getZ(i)] : ay > 0.5 ? [p.getX(i), p.getZ(i)] : [p.getX(i), p.getY(i)];
    uvs.setXY(i, u * repeat[0], v * repeat[1]);
  }
}

export class CellSim {
  constructor(canvasParent, { width = 640, height = 360, pixelRatio = 1 } = {}) {
    this.parent = canvasParent;
    this.size = { width, height };
    this.pixelRatio = pixelRatio;
    this.params = { ...DEFAULTS };
    this.uniforms = {
      skyGain: uniform(1.0), interiorGain: uniform(1.0), roomGain: uniform(1.0), ceilZ: uniform(2.0),
      frame: uniform(0),
    };
  }

  // progress: a LoadProgress (src/progress.js) weighted by measured step durations.
  async init(base = './assets/scene/', states = 'states.json', progress) {
    progress.step('scene');
    // The path tracer binds 10 storage buffers per stage and needs large buffers (BVH, triangles).
    const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
    const requiredLimits = adapter ? {
      maxStorageBuffersPerShaderStage: Math.min(10, adapter.limits.maxStorageBuffersPerShaderStage),
      maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
      maxBufferSize: adapter.limits.maxBufferSize,
    } : undefined;
    const renderer = this.renderer = new THREE.WebGPURenderer({ antialias: false, alpha: false, requiredLimits });
    await renderer.init();
    this.backend = renderer.backend.isWebGPUBackend ? 'webgpu' : 'webgl2';
    renderer.setPixelRatio(this.pixelRatio);
    renderer.setSize(this.size.width, this.size.height);
    renderer.toneMapping = THREE.NeutralToneMapping;
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.VSMShadowMap;  // smooth soft shadows; PCF's sampling left a dotted pattern
    this.parent.appendChild(renderer.domElement);

    const [scene, blob] = await Promise.all([
      fetch(base + 'scene.json').then((r) => r.json()),
      fetchWithProgress(base + 'meshes.bin', (f) => progress.sub(f)),
    ]);
    this.meta = scene;
    this.states = await fetch(base + states).then((r) => r.json());

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x202020);
    this.world = new THREE.Group();
    this.world.rotation.x = -Math.PI / 2;  // MuJoCo z up -> three.js y up
    this.scene.add(this.world);
    this.robotRoot = new THREE.Group();  // visual robot offset (robotDx, robotDy, robotYaw)
    this.world.add(this.robotRoot);

    const loader = new THREE.TextureLoader();
    const textures = {};
    const tex = async (name) => {
      if (!textures[name]) {
        textures[name] = loader.loadAsync(base + name).then((t) => {
          t.colorSpace = THREE.SRGBColorSpace;
          t.anisotropy = 8;
          t.flipY = false;
          return t;
        });
      }
      return textures[name];
    };

    const robot = new Set(scene.robot_bodies);
    this.bodies = {};
    for (const [id, name] of Object.entries(scene.bodies)) {
      const g = new THREE.Group();
      g.name = name;
      g.matrixAutoUpdate = false;
      this.bodies[id] = g;
      if (id === '0') this.world.add(g);
      else (robot.has(Number(id)) ? this.robotRoot : this.world).add(g);
    }
    this.roomMeshes = [];
    for (const g of scene.geoms) {
      const geo = shapeGeometry(g, scene.meshes, blob);
      if (g.name === 'table') uniformBoxUV(geo, g.texrepeat);
      const mat = await this.material(g, geo, tex);
      const mesh = new THREE.Mesh(geo, mat);
      mesh.name = g.name || scene.bodies[g.body];
      mesh.position.fromArray(g.pos);
      mesh.quaternion.copy(mjQuat(g.quat));
      const isRoom = g.name.startsWith('room_');
      mesh.castShadow = !isRoom || g.name.endsWith('scan') || g.name.endsWith('scan2');
      mesh.receiveShadow = true;
      if (isRoom) this.roomMeshes.push(mesh);
      const parent = (g.name.startsWith('pedestal')) ? this.robotRoot : this.bodies[g.body];
      parent.add(mesh);
    }
    progress.step('tape and cameras');
    this.tape = await fetch(base + 'table_tape.json').then((r) => r.json());
    this.buildTape(this.tape.layout);
    this.applyStatic();
    this.setFrame(0);

    this.cameras = {};
    // Side cameras at their calibrated poses (measured/cameras.json: refit on the robot silhouette, 40 mm and
    // 61 mm from the organisers' provisional cell.json poses), not scene.nominal_cameras.
    const calibrated = await fetch('./assets/cameras.json').then((r) => { if (!r.ok) throw new Error('assets/cameras.json missing'); return r.json(); });
    for (const [name, c] of Object.entries(calibrated.cameras).filter(([n]) => n !== 'wrist')) {
      const cam = new THREE.PerspectiveCamera(c.fovy, 16 / 9, 0.02, 30);
      cam.userData.nominal = c;
      this.world.add(cam);
      this.cameras[name] = cam;
    }
    const w = scene.cameras.wrist;
    const wrist = new THREE.PerspectiveCamera(w.fovy, 16 / 9, 0.01, 30);
    // Wrist camera mount fitted on real wrist frames (gripper outlines + scene features, cross-validated by
    // episode; measured/camera_model.json): +20 mm along camera-up and about 1 deg from the organisers' mount
    // (+-3 mm, +-0.5 deg). Held-out fingertip row 206 -> 238 px (real about 242).
    const WRIST_FIT = { pos: [-0.06888, -0.11256, 0.06864], quat: [-0.18411, -0.96407, 0.18776, 0.03781] };
    wrist.position.fromArray(WRIST_FIT.pos);
    wrist.quaternion.copy(mjQuat(WRIST_FIT.quat));
    this.bodies[w.body].add(wrist);
    this.cameras.wrist = wrist;
    this.cameras.orbit = new THREE.PerspectiveCamera(45, this.size.width / this.size.height, 0.02, 50);
    this.cameras.orbit.position.set(2.6, 1.6, 1.4);
    this.scene.add(this.cameras.orbit);
    this.cameras.probe = new THREE.PerspectiveCamera(50, 4 / 3, 0.02, 50);  // set by setProbe
    this.cameras.probe.matrixAutoUpdate = false;
    this.world.add(this.cameras.probe);
    this.active = this.cameras.orbit;

    progress.step('lights');
    this.buildLights();
    this.buildEnvironment();
    this.setCamera('orbit');
    progress.step('robot extras');
    await addRobotExtras(this);  // cables, handle, wraps attached to robot bodies (src/robot_look.js)
    this.placeCameras(this.params);  // the venue's tripods stand at the camera poses
    this.venue = await buildVenue(this, progress);
    this.merge = new StaticMerge(this);  // draw-call merge of the static meshes for the rasterisers (src/fast/merge.js)
    this.splat = null;  // loaded on demand by useSplat(): only background 2 draws it
    progress.step('shaders');
    this.setParams({});
    await this.render();  // compiles the shaders
    progress.finish();
    return this;
  }

  async material(g, geo, tex) {
    const body = this.meta.bodies[g.body];
    const rgb = new THREE.Color().setRGB(g.rgba[0], g.rgba[1], g.rgba[2], THREE.SRGBColorSpace);
    const std = (o) => new THREE.MeshPhysicalNodeMaterial({ color: rgb, roughness: 0.5, metalness: 0, ...o });
    if (g.name.startsWith('room_')) return this.roomMaterial(g, g.texture ? await tex(g.texture) : null, rgb);
    if (g.name === 'table') {
      const map = await tex(g.texture);
      map.wrapS = map.wrapT = THREE.RepeatWrapping;
      // Varnish: a near-mirror coat (the real right camera sees the arm reflected in the top; the wrist camera sees
      // the ceiling lights as small sharp spots), over a satin wood base.
      const m = std({ map, color: 0xffffff, roughness: 0.42, clearcoat: 1.0, clearcoatRoughness: 0.07 });
      this.tableMaterial = m;
      return m;
    }
    if (g.name.startsWith('table_leg')) return std({ color: 0x2a211b, roughness: 0.6 });
    if (g.name === 'pedestal_column') return std({ color: 0x18181a, roughness: 0.45, metalness: 0.2 });
    if (g.name === 'pedestal_disc') return std({ color: 0x8e9093, roughness: 0.35, metalness: 0.7 });
    return robotMaterial(g, body, rgb, std, this.meta);  // robot, gripper, fixture, parts: src/robot_look.js
  }

  // The scans carry their own (baked) lighting: shown as emission, split into window/exterior pixels
  // (bright, below the ceiling) that follow the sky, and the rest that follows the interior lights. A
  // low albedo lets added lamps and the sun still brighten them and receive shadows.
  roomMaterial(g, map, rgb) {
    const u = this.uniforms;
    const m = new THREE.MeshStandardNodeMaterial({ roughness: 0.9, metalness: 0 });
    const base = map ? texture(map, uv()).rgb : vec3(rgb.r, rgb.g, rgb.b);
    const lum = dot(base, vec3(0.2126, 0.7152, 0.0722));
    const z = positionWorld.y;  // three.js y = MuJoCo z (table top 0)
    const window = smoothstep(0.55, 0.8, lum).mul(float(1).sub(smoothstep(u.ceilZ.sub(0.5), u.ceilZ, z)));
    const gain = mix(u.interiorGain, u.skyGain, window).mul(u.roomGain);
    m.colorNode = base.mul(0.25);
    m.emissiveNode = base.mul(gain).mul(0.85);
    if (g.name.endsWith('pano')) m.side = THREE.BackSide;
    return m;
  }

  // Yellow and black hazard tape (50 mm, stripes at 45 deg), on the strips measured from the real right camera.
  buildTape(strips) {
    const c = document.createElement('canvas');
    c.width = 256; c.height = 64;
    const x = c.getContext('2d');
    // The real table tape is black with sparse slanted yellow blocks (capture 1 frame 300 close-up: black
    // #100f07 at (660,650), yellow #f8e633 at (670,690)), not dense 50/50 stripes.
    x.fillStyle = '#100f07'; x.fillRect(0, 0, 256, 64);
    x.fillStyle = '#f8e633';
    for (let i = -64; i < 256 + 64; i += 64) { x.beginPath(); x.moveTo(i, 64); x.lineTo(i + 22, 64); x.lineTo(i + 86, 0); x.lineTo(i + 64, 0); x.fill(); }
    const map = new THREE.CanvasTexture(c);
    map.colorSpace = THREE.SRGBColorSpace;
    map.wrapS = THREE.RepeatWrapping;
    map.anisotropy = 8;
    for (const st of strips) {
      const a = new THREE.Vector2(...st.a), b = new THREE.Vector2(...st.b);
      const len = a.distanceTo(b);
      const m = map.clone();
      m.repeat.set(len / (st.width * 4), 1);  // texture is 4 tape widths long
      const mesh = new THREE.Mesh(new THREE.PlaneGeometry(len, st.width),
        new THREE.MeshPhysicalNodeMaterial({ map: m, roughness: 0.35, clearcoat: 0.3, polygonOffset: true, polygonOffsetFactor: -2 }));
      mesh.position.set((a.x + b.x) / 2, (a.y + b.y) / 2, 0.0003);
      mesh.rotation.z = Math.atan2(b.y - a.y, b.x - a.x);
      mesh.receiveShadow = true;
      mesh.name = 'tape';
      this.world.add(mesh);
    }
  }

  buildLights() {
    const w = this.world;
    this.hemi = new THREE.HemisphereLight(0xffffff, 0x8a7560, 0.3);
    this.hemi.position.set(0, 1, 0);
    this.scene.add(this.hemi);
    // Ceiling: long LED strips (venue video) as rect area lights, which give the long soft highlight the
    // real wrist camera sees on the varnished table, plus one soft key light for the contact shadows.
    this.ceilingLights = [];
    this.ceilingStrips = [];
    for (const [x, y] of [[0.35, -0.9], [0.35, 0.6], [1.35, -0.9], [1.35, 0.6]]) {
      const l = new THREE.RectAreaLight(0xffffff, 1, 1.6, 0.12);
      l.position.set(x, y, 2.0);
      w.add(l);
      w.updateMatrixWorld(true);
      l.lookAt(new THREE.Vector3(x + 1e-4, y, 0).applyMatrix4(w.matrixWorld));  // straight down (world target)
      this.ceilingStrips.push(l);
    }
    const key = new THREE.SpotLight(0xffffff, 1, 8, 75 * DEG, 1.0, 1.4);
    key.position.set(0.7, -0.2, 2.0);
    key.target.position.set(0.6, 0.0, 0);
    key.castShadow = true;
    key.shadow.mapSize.set(2048, 2048);
    key.shadow.radius = 10;
    key.shadow.bias = -0.0004;
    key.shadow.normalBias = 0.01;
    w.add(key, key.target);
    this.ceilingLights.push(key);
    this.sun = new THREE.DirectionalLight(0xffffff, 1);
    this.sun.castShadow = true;
    this.sun.shadow.mapSize.set(4096, 4096);
    Object.assign(this.sun.shadow.camera, { left: -4, right: 4, top: 4, bottom: -4, near: 0.1, far: 30 });
    this.sun.shadow.bias = -0.0003;
    this.sun.shadow.normalBias = 0.02;
    w.add(this.sun, this.sun.target);
    this.sun.target.position.set(0.6, 0, 0);
    this.lamps = [];
    // Rasteriser ambient: an irradiance probe path traced from the scene's own lights (multi-bounce from walls,
    // floor and ceiling), refreshed after each setParams; replaces the hemisphere fill when it is ready.
    this.probe = new THREE.LightProbe(undefined, 0);
    this.scene.add(this.probe);
  }

  async updateProbe() {
    this.pt ??= new PathTracer(this, this.size.width, this.size.height);
    // Above the bench centre (MuJoCo 0.6, 0, 0.35 -> three.js x, z up = y).
    const sh = await this.pt.probeSH(new THREE.Vector3(0.6, 0.35, 0));
    this.probe.sh.copy(sh);
    this.probe.intensity = 1;
    this.hemi.visible = false;
  }

  // Reflections come from the room itself: a cube capture of the scans (robot hidden) from above the bench.
  buildEnvironment() {
    this.cubeTarget = new THREE.CubeRenderTarget(256, { type: THREE.HalfFloatType, generateMipmaps: true,
      minFilter: THREE.LinearMipmapLinearFilter });
    this.cubeCamera = new THREE.CubeCamera(0.05, 30, this.cubeTarget);
    this.cubeCamera.position.set(0.6, 0.45, 0.0);  // three.js frame: above the table centre
    this.scene.add(this.cubeCamera);
    this.scene.environment = this.cubeTarget.texture;
    this.scene.environmentIntensity = 1.0;
  }

  refreshEnvironment() {
    const hidden = [this.robotRoot, ...Object.values(this.bodies).filter((b) => b.name.startsWith('part_') || b.name === 'fixture')];
    hidden.forEach((o) => (o.visible = false));
    const env = this.scene.environment;
    this.scene.environment = null;
    this.cubeCamera.update(this.renderer, this.scene);
    this.scene.environment = env;
    hidden.forEach((o) => (o.visible = true));
  }

  // Scene-linear HDR to the camera model (src/camera_model.js), which owns everything from the lens on.
  buildPipeline(name) {
    const pipeline = new THREE.RenderPipeline(this.renderer);
    pipeline.outputColorTransform = false;
    if (this.params.renderer === 1) {
      this.pt ??= new PathTracer(this, this.size.width, this.size.height);
      pipeline.outputNode = vec4(cameraModel(texture(this.pt.hdr).rgb, name, this).rgb, 1);
      return pipeline;
    }
    if (this.params.renderer === 2) {
      // Fast: one forward draw with 4 samples per pixel for the edges (multisampling, or twice the resolution with
      // fastSupersample 2), ambient occlusion from
      // its depth and normals for what the probes and the one shadow map cannot resolve (holes of the fixture,
      // threads, creases and contacts within a few centimetres), then the camera model on the 2 x 2 average.
      const p = this.params;
      if (p.fastAoScale === 0) {  // without the occlusion: 4x multisampling (fastSupersample 1) or the 2 x 2 average
        const plain = pass(this.scene, this.active, p.fastSupersample === 1 ? { samples: 4 } : {});
        plain.setResolutionScale(p.fastSupersample);
        pipeline.outputNode = vec4(cameraModel(plain.getTextureNode('output'), name, this).rgb, 1);
        return pipeline;
      }
      const fastPass = pass(this.scene, this.active, p.fastSupersample === 1 ? { samples: 4 } : {});
      fastPass.setResolutionScale(p.fastSupersample);
      fastPass.setMRT(mrt({ output, normal: packNormalToRGB(normalView) }));
      fastPass.getTexture('normal').type = THREE.UnsignedByteType;
      const fastColor = fastPass.getTextureNode('output'), fastNormal = fastPass.getTextureNode('normal');
      const depthTex = fastPass.getTextureNode('depth');
      const viewDist = (d) => perspectiveDepthToViewZ(d, float(this.active.near), float(this.active.far)).negate();
      const occlusion = ao(depthTex, sample((c) => unpackRGBToNormal(fastNormal.sample(c))), this.active);
      occlusion.radius.value = this.params.fastAoRadius;
      occlusion.scale.value = this.params.fastAoScale;
      occlusion.samples.value = 24;
      this.fastAo ??= [];
      this.fastAo.push(occlusion);
      const dist = viewDist(depthTex);
      // The occlusion pass has per-pixel noise (3 slice directions per pixel, turned by a 5 x 5 pattern): it stippled
      // small parts and threads. It is drawn at half resolution and averaged here over 4 x 4 of its texels (4
      // bilinear taps), each tap weighted down when its depth is not the pixel's (3 % of the distance), so the
      // occlusion of a part does not bleed onto the table under it.
      occlusion.resolutionScale = 0.5;
      let sum = float(0), weight = float(0);
      for (const [dx, dy] of [[-1, -1], [1, -1], [-1, 1], [1, 1]]) {
        const c = uv().add(vec2(2 * dx / this.size.width, 2 * dy / this.size.height));
        const w = viewDist(depthTex.sample(c).r).sub(dist).abs().div(dist.mul(0.03)).oneMinus().max(0.001);
        sum = sum.add(occlusion.getTextureNode().sample(c).r.mul(w));
        weight = weight.add(w);
      }
      // The cell only: beyond 1.5 to 2.5 m the occlusion is left out (at that distance it is depth-buffer noise
      // on the walls, and the room's own occlusion is in the baked probes).
      const occ = mix(sum.div(weight), float(1), smoothstep(1.5, 2.5, dist));
      pipeline.outputNode = vec4(cameraModel(vec4(fastColor.rgb.mul(occ), 1), name, this).rgb, 1);
      return pipeline;
    }
    const scenePass = pass(this.scene, this.active);
    scenePass.setMRT(mrt({ output, diffuseColor, normal: packNormalToRGB(normalView), velocity }));
    const color = scenePass.getTextureNode('output');
    const diffuse = scenePass.getTextureNode('diffuseColor');
    const depth = scenePass.getTextureNode('depth');
    const normalTex = scenePass.getTextureNode('normal');
    const vel = scenePass.getTextureNode('velocity');
    scenePass.getTexture('diffuseColor').type = THREE.UnsignedByteType;
    scenePass.getTexture('normal').type = THREE.UnsignedByteType;
    const normal = sample((c) => unpackRGBToNormal(normalTex.sample(c)));
    const gi = ssgi(color, depth, normal, this.active);
    gi.sliceCount.value = 3; gi.stepCount.value = 12; gi.radius.value = 4; gi.giIntensity.value = 4;
    gi.thickness.value = 0.5; gi.useLinearThickness.value = true;
    const giClean = denoise(gi, depth, normal, this.active);  // edge-aware blur of the ray-marched GI and occlusion
    const composed = vec4(color.rgb.mul(giClean.a).add(diffuse.rgb.mul(giClean.rgb)), color.a);
    const aa = traa(composed, depth, vel, this.active);
    pipeline.outputNode = vec4(cameraModel(aa.rgb, name, this).rgb, 1);
    return pipeline;
  }

  // One pipeline per camera, built once: rebuilding on every switch leaks GPU textures until the device is lost.
  setCamera(name) {
    const cam = this.cameras[name];
    if (!cam) throw new Error(`no camera ${name}`);
    this.active = cam;
    this.pipelines ??= {};
    const key = `${this.params.renderer}:${name}:${this.params.renderer === 2 ? `${this.params.fastSupersample}:${this.params.fastAoScale === 0}` : ''}`;
    this.activeName = name;
    this.pipelines[key] ??= this.buildPipeline(name);
    this.pipeline = this.pipelines[key];
  }

  applyStatic() {
    for (const [id, p] of Object.entries(this.meta.static_pose)) this.setBody(id, p);
  }

  setBody(id, p) {
    const b = this.bodies[id];
    b.matrix.compose(new THREE.Vector3(p[0], p[1], p[2]), mjQuat(p.slice(3, 7)), new THREE.Vector3(1, 1, 1));
    b.matrixWorldNeedsUpdate = true;
  }

  setFrame(i) {
    const f = this.states.frames[i % this.states.frames.length];
    this.states.bodies.forEach((id, k) => this.setBody(String(id), f.slice(7 * k, 7 * k + 7)));
  }

  // Body poses straight from MuJoCo: {bodyId: [x, y, z, qw, qx, qy, qz]}
  setPoses(poses) { for (const [id, p] of Object.entries(poses)) this.setBody(id, p); }

  // Load the Gaussian splat background the first time it is selected (it costs about 0.6 s to load).
  async useSplat() {
    this.splat ??= await loadSplat(this);
  }

  setParams(changes) {
    const p = Object.assign(this.params, changes);
    const u = this.uniforms;
    // Sun: real position for the hour; world angle = due south's world angle minus the compass offset (compass
    // azimuth runs clockwise seen from above, world angles anticlockwise).
    const sol = solarPosition(p.hour);
    const elev = sol.elevation;
    const az = (p.sunAzimuth - (sol.azimuth - 180)) * DEG;
    const el = Math.max(elev, 0.5) * DEG;
    const dir = new THREE.Vector3(Math.cos(el) * Math.cos(az), Math.cos(el) * Math.sin(az), Math.sin(el));
    this.sun.position.copy(this.sun.target.position).addScaledVector(dir, 12);
    const daylight = THREE.MathUtils.smoothstep(elev, -6, 6);  // civil twilight to day (raster fills only)
    const clear = 1 - p.cloud;
    this.sun.intensity = clear * clear * (1 - p.rain) * 5.0 * THREE.MathUtils.smoothstep(elev, 0, 12);
    this.sun.color.copy(kelvin(3000 + 2800 * THREE.MathUtils.smoothstep(elev, 0, 25)));
    this.daylight = daylightState(p, elev);
    this.sun.shadow.radius = 2 + 10 * p.cloud;
    u.skyGain.value = lum3(this.daylight.sky) / lum3(daylightState({ ...DEFAULTS, hour: 14.7 }, 8.01).sky);  // 1 at capture 2
    u.interiorGain.value = 0.25 + 0.55 * p.ceiling + 0.35 * daylight;
    u.roomGain.value = p.roomGain;
    this.hemi.intensity = 0.15 + 0.35 * daylight * (1 - 0.5 * p.rain);
    this.hemi.color.copy(kelvin(6500 + 1500 * p.cloud + 2000 * p.rain));
    // Stand-in ceiling strips and key light for the scan backgrounds; the modelled venue (background 1) has its
    // own measured fittings and track spots (venue/ceiling.js), so these are off there.
    const standIn = p.ceiling > 0 && p.background !== 1;
    for (const l of this.ceilingStrips) {
      l.intensity = 14 * p.ceiling;
      l.color.copy(kelvin(p.ceilingKelvin));
      l.visible = standIn;
    }
    for (const l of this.ceilingLights) {
      l.intensity = 4 * p.ceiling;
      l.color.copy(kelvin(p.ceilingKelvin));
      l.visible = standIn;
    }
    this.placeLamps(p);
    for (const m of this.roomMeshes) m.visible = p.background === 0;
    this.venue.group.visible = p.background === 1;
    if (this.splat) this.splat.object.visible = p.background === 2;
    this.venue.setParams(p);
    this.calibrateVenueLights(p);
    this.applyDaylight();
    this.splat?.setParams(p);
    this.robotRoot.position.set(p.robotDx, p.robotDy, 0);
    this.robotRoot.rotation.set(0, 0, p.robotYaw * DEG);
    this.placeCameras(p);
    if (![0, 1, 2].includes(p.renderer)) throw new Error(`renderer ${p.renderer}: 0 rasteriser, 1 path tracer, 2 fast (baked)`);
    if (p.renderer !== 0 && p.background === 2) throw new Error('the path tracer and the fast renderer do not draw the Gaussian splat (background 2)');
    // Rasterisers draw the static meshes merged per material; the path tracer keeps the original meshes.
    this.merge.set(p.renderer !== 1);
    // Fast renderer: the baked light replaces every real light (hidden from the cameras by layer; the path
    // tracer, which bakes from them, reads lights by visibility) and the raster environment capture.
    const fast = p.renderer === 2;
    if (fast) this.fast ??= { bake: new FastBake(this), lighting: new FastLighting(this) };
    this.scene.traverse((o) => { if (o.isLight) o.layers.set(!!o.isBakedLight === fast ? 0 : HIDDEN); });
    this.scene.environment = fast ? null : this.cubeTarget.texture;
    this.fastDirty = fast;
    if (this.tableMaterial) {
      this.tableMaterial.clearcoat = p.tableGloss;
      this.tableMaterial.clearcoatRoughness = p.tableCoatRoughness;
    }
    // Reflections: captured once (re-capturing per variation leaks PMREM targets until the device is lost),
    // scaled by how bright the room is under this variation.
    this.scene.environmentIntensity = 0.5 * u.interiorGain.value + 0.5 * u.skyGain.value;
    this.envDirty ??= true;
    if (this.fast) this.fast.lighting.u.shadowSoft.value = p.fastShadowSoft;
    for (const o of this.fastAo || []) { o.radius.value = p.fastAoRadius; o.scale.value = p.fastAoScale; }
    this.pt?.invalidate();  // materials, lights and visibility may have changed
    this.probeDirty = p.renderer === 0 && p.background !== 2;
    if (p.background === 2) { this.probe.intensity = 0; this.hemi.visible = true; }
    if (this.activeName) this.setCamera(this.activeName);  // renderer switch picks the other pipeline
  }

  // Photometric calibration of the venue's ceiling lights (venue/ceiling.js keeps their positions, shapes and
  // relative levels). Scene unit: 1 = 159 cd/m2 radiance, 159 lux irradiance, 159 cd (a white diffuse surface
  // under pi units of irradiance, about 500 lux, reads 1.0). A 1.2 m x 60 mm LED batten of about 4000 lm has a
  // luminance of about 4000 / (pi x 0.072) = 17700 cd/m2, about 110 units; the real policy frames' level
  // (compare.py against web/out/real at the camera model's exposure) is met at LED_UNITS below. The emitting
  // faces get the same luminance so their reflections in the varnish match the light they cast.
  calibrateVenueLights(p) {
    const LED_UNITS = 50;   // rect light radiance at ceiling = 1 (venue/ceiling.js sets 10)
    const SPOT_GAIN = 1.0;  // track spots (venue/ceiling.js: 40 cd-units, about 6400 cd, a 2000 lm 36 deg lamp)
    const ceiling = this.venue.group.children.find((c) => c.name === 'ceiling');  // the module group
    const near = (o) => Math.hypot(o.position.x - 0.6, o.position.y) < 2.2;  // fittings the policy cameras feel
    let spotCd = 0;
    ceiling.traverse((o) => {
      if (o.isRectAreaLight) {
        o.intensity = LED_UNITS * p.ceiling;
        // The rasteriser keeps area lights only near the cell (60 of them double its frame time); the path
        // tracer uses all of them.
        if (p.renderer === 0 && !near(o)) o.visible = false;
      } else if (o.isSpotLight) { o.intensity *= SPOT_GAIN; spotCd = o.intensity; }
      else if (o.isMesh && o.parent?.name === 'ledFitting' && o.material.emissive && o.material.emissiveIntensity > 0) o.material.emissiveIntensity = LED_UNITS * p.ceiling;
    });
    // Spot lenses: the lamp's intensity over its lens area (38 mm radius) is the lens luminance, thousands of
    // units, so the camera model clips and blooms them like the real ones.
    ceiling.traverse((o) => {
      if (o.isMesh && o.geometry.type === 'CircleGeometry' && o.material.emissive) o.material.emissiveIntensity = spotCd / (Math.PI * 0.038 ** 2);
    });
  }

  // The exterior layers (venue/exterior.js, unlit, map x colour) take their level and colour from
  // this.daylight: the terrace floor's colour is the module's own outside light, so every outside layer is
  // rescaled by daylight.outside / that, and the sky dome to daylight.sky.
  applyDaylight() {
    const ext = this.venue.group.children.find((c) => c.name === 'exterior');
    const floor = ext.getObjectByName('terraceFloor'), sky = ext.getObjectByName('skyDome');
    if (!floor || !sky) throw new Error('exterior: terraceFloor or skyDome missing');
    const k = new THREE.Color(this.daylight.outside.r / floor.material.color.r, this.daylight.outside.g / floor.material.color.g,
      this.daylight.outside.b / floor.material.color.b);
    const done = new Set([sky.material]);
    sky.material.color.copy(this.daylight.sky);
    ext.traverse((o) => { if (o.isMesh && !done.has(o.material)) { done.add(o.material); o.material.color.multiply(k); } });
  }

  // A fixed pool of shadowed spot lamps, moved and switched per variation (re-creating lights frees shadow
  // maps the renderer still holds, which loses the WebGPU device).
  placeLamps(p) {
    const MAX = 6;
    if (p.lamps > MAX) throw new Error(`at most ${MAX} lamps`);
    while (this.lamps.length < MAX) {
      const l = new THREE.SpotLight(0xffffff, 0, 10, 0.5, 0.5, 2);
      l.castShadow = true;
      l.shadow.mapSize.set(1024, 1024);
      l.shadow.bias = -0.0005;
      this.world.add(l, l.target);
      this.lamps.push(l);
    }
    const r = rng(p.lampSeed);
    this.lamps.forEach((l, i) => {
      const a = r() * 2 * Math.PI, dist = 1.0 + 1.5 * r(), h = 0.3 + 1.6 * r();
      l.color.copy(kelvin(p.lampKelvin * (0.8 + 0.4 * r())));
      const on = i < p.lamps;
      l.intensity = on ? p.lampPower * (2 + 6 * r()) : 0;
      l.visible = l.castShadow = on;  // lamps that are off render no shadow map (88-100 ms -> 25 ms per frame)
      l.angle = (25 + 40 * r()) * DEG;
      l.penumbra = 0.5 + 0.5 * r();
      l.position.set(0.6 + dist * Math.cos(a), dist * Math.sin(a), h);
      l.target.position.set(0.4 + 0.4 * r(), -0.3 + 0.6 * r(), 0);
      l.shadow.radius = 3 + 6 * r();
    });
  }

  placeCameras(p) {
    const r = rng(1000 + p.camSeed);
    for (const [name, cam] of Object.entries(this.cameras)) {
      const c = cam.userData.nominal;
      if (!c) continue;
      const x = new THREE.Vector3().fromArray(c.xyaxes, 0), y = new THREE.Vector3().fromArray(c.xyaxes, 3);
      const z = new THREE.Vector3().crossVectors(x, y);
      cam.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(x, y, z));
      cam.position.fromArray(c.pos);
      if (p.camJitter > 0) {
        cam.position.add(new THREE.Vector3(r() - 0.5, r() - 0.5, r() - 0.5).multiplyScalar(2 * p.camJitter));
        const e = new THREE.Euler(...[0, 0, 0].map(() => (r() - 0.5) * 2 * p.camJitter * 10 * DEG));
        cam.quaternion.multiply(new THREE.Quaternion().setFromEuler(e));
      }
    }
  }

  // Put the probe camera at a real capture pose: camToWorld is a row-major 4x4 in the MuJoCo world frame,
  // OpenCV convention (x right, y down, z forward); intrinsics in pixels for a width x height frame.
  setProbe(camToWorld, fx, fy, cx, cy, width, height) {
    const m = new THREE.Matrix4().set(...camToWorld.flat());
    m.multiply(new THREE.Matrix4().makeScale(1, -1, -1));  // OpenCV -> three.js camera axes
    const cam = this.cameras.probe;
    cam.matrix.copy(m);
    cam.matrixWorldNeedsUpdate = true;
    // Field of view from the intrinsics (principal point within 2 px of centre for the capture); a custom
    // projection matrix would be overwritten by the temporal anti-aliasing jitter, which rebuilds it from fov.
    cam.fov = 2 * Math.atan(height / 2 / fy) * 180 / Math.PI;
    cam.aspect = (width / height) * (fy / fx);
    cam.updateProjectionMatrix();
    cam.userData.fixedProjection = true;  // resize() keeps this camera's aspect
  }

  // Static geometry for the LiDAR score: every visible mesh except the robot and the loose parts (they move),
  // as world-frame triangles (MuJoCo frame), with one label per mesh. Returns { positions (base64 float32
  // xyz per vertex, 3 per triangle), labels: [[name, triangleCount], ...] }.
  exportStatic() {
    this.world.updateMatrixWorld(true);
    const toWorld = new THREE.Matrix4().copy(this.world.matrixWorld).invert();
    const dynamic = (o) => { for (let p = o; p; p = p.parent) if (p === this.robotRoot || p.name.startsWith('part_')) return true; return false; };
    const visible = (o) => { for (let p = o; p; p = p.parent) if (!p.visible) return false; return true; };
    const out = [], labels = [];
    const m = new THREE.Matrix4(), mi = new THREE.Matrix4(), v = new THREE.Vector3();
    this.world.traverse((o) => {
      if (!o.isMesh || !visible(o) || dynamic(o) || o.parent.userData.rasterOnly) return;  // not the merged copies
      if (o.material.transparent && o.material.opacity < 0.5) return;  // glass: the real LiDAR sees through it
      const geo = o.geometry.index ? o.geometry.toNonIndexed() : o.geometry;
      const pos = geo.attributes.position;
      const count = o.isInstancedMesh ? o.count : 1;
      // Label: the nearest named object group below 'venue' (chair, workTable, ...), else the mesh's own name.
      let label = o.name || 'unnamed';
      const inVenue = (() => { for (let p = o.parent; p; p = p.parent) if (p.name === 'venue') return true; return false; })();
      if (inVenue) for (let p = o; p && p.name !== 'venue'; p = p.parent) if (p.userData.instance) { label = p.userData.instance; break; }
      for (let k = 0; k < count; k++) {
        m.multiplyMatrices(toWorld, o.matrixWorld);
        if (o.isInstancedMesh) { o.getMatrixAt(k, mi); m.multiply(mi); }
        for (let i = 0; i < pos.count; i++) { v.fromBufferAttribute(pos, i).applyMatrix4(m); out.push(v.x, v.y, v.z); }
      }
      labels.push([label, (pos.count / 3) * count]);
    });
    const bytes = new Uint8Array(new Float32Array(out).buffer);
    let bin = '';
    for (let i = 0; i < bytes.length; i += 0x8000) bin += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
    const pivots = {};
    this.venue.group.traverse((c) => { if (c.userData.instance) pivots[c.userData.instance] = [c.position.x, c.position.y, c.rotation.z]; });
    return { positions: btoa(bin), labels, pivots };
  }

  resize(width, height) {
    this.size = { width, height };
    this.renderer.setSize(width, height);
    for (const cam of Object.values(this.cameras)) {
      if (cam.userData.fixedProjection) continue;
      cam.aspect = width / height;
      cam.updateProjectionMatrix();
    }
  }

  // Viewer: the rasteriser draws a frame; the path tracer adds one sample per pixel to a still image (restarts
  // when the camera, the robot or the lights move) and shows it denoised.
  async render() {
    this.newFrame();
    this.uniforms.frame.value = (this.uniforms.frame.value + 1) % 1000;
    if (this.params.renderer === 1) {
      if (this.ptBusy) return;  // the animation loop does not wait for a rebuild
      this.ptBusy = true;
      await this.pt.prepare(this.active);
      // Still image: after 32 samples the new ones go to the pixels that are still noisy.
      this.pt.trace(this.active, 1, this.pt.samples >= 32 ? this.params.ptAdaptiveError : 0);
      this.pt.resolve(this.params.ptDenoise);
      this.ptBusy = false;
    } else if (this.params.renderer === 2) {
      if (this.fastBusy) return;  // a bake is running (the animation loop does not wait)
      if (this.fastDirty) { this.fastBusy = true; await this.prepareFast(); this.fastBusy = false; }
      this.fastStep();
    } else {
      if (this.envDirty) { this.refreshEnvironment(); this.envDirty = false; }  // first frame only
      if (this.probeDirty && this.params.background !== 2 && !this.probeBusy) {
        this.probeBusy = true;
        await this.updateProbe();
        this.probeDirty = this.probeBusy = false;
      }
    }
    if (this.params.renderer === 2) { this.scene.matrixWorldAutoUpdate = false; this.pipeline.render(); this.scene.matrixWorldAutoUpdate = true; }
    else this.pipeline.render();
  }

  // three.js redraws a scene pass (and every other per-frame node) once per "frame", and only its own
  // requestAnimationFrame callback starts a new frame. Renders issued faster than the display's frames, as every
  // headless batch does, then reuse the scene image of the previous render: the output showed the previous pose
  // or lighting ("the same state renders differently depending on what was rendered before"). Each render of this
  // class starts a new frame itself.
  newFrame() { this.renderer._nodes.nodeFrame.update(); }

  // Fast renderer, once per lighting variation: bake (or take from the cache) the static lighting of the current
  // params and load it; world matrices of the whole scene are brought up to date (fastStep only updates what moves).
  async prepareFast() {
    this.fast.lighting.apply(await this.fast.bake.get());
    this.scene.updateMatrixWorld(true);
    this.fastDirty = false;
  }

  // Fast renderer, once per sim step (before the cameras are drawn): world matrices of what moves, then the
  // dynamic shadow map. The static scene's matrices are frozen: pipelines draw with matrixWorldAutoUpdate off.
  fastStep() {
    this.newFrame();
    this.robotRoot.updateMatrixWorld(true);
    for (const id of this.states.bodies) this.bodies[id].updateMatrixWorld(true);
    for (const cam of Object.values(this.cameras)) cam.updateMatrixWorld(true);
    this.scene.matrixWorldAutoUpdate = false;
    this.fast.lighting.renderShadow();
    this.scene.matrixWorldAutoUpdate = true;
  }

  // Fast renderer: draw one camera of the current step (after fastStep) to the canvas, or to a render target of
  // the canvas's size (the batch recorder reads those back).
  fastDraw(name, target = null) {
    if (this.activeName !== name) this.setCamera(name);
    this.scene.matrixWorldAutoUpdate = false;
    this.renderer.setRenderTarget(target);
    this.pipeline.render();
    this.renderer.setRenderTarget(null);
    this.scene.matrixWorldAutoUpdate = true;
  }

  // A still image as a PNG data URL: rasteriser, `samples` frames (temporal filters converge); path tracer,
  // params.ptSamples samples per pixel, then the denoiser. Timing of the last capture in this.lastCapture.
  async capture(camera, samples = 12) {
    if (camera && this.cameras[camera] !== this.active) this.setCamera(camera);
    const t0 = performance.now();
    if (this.params.renderer === 1) {
      const pt = this.pt;
      await pt.prepare(this.active);
      pt.samples = 0;
      const t1 = performance.now();
      pt.trace(this.active, this.params.ptSamples);
      pt.trace(this.active, Math.round(this.params.ptAdaptive * this.params.ptSamples), this.params.ptAdaptiveError);
      pt.resolve(this.params.ptDenoise);
      await this.renderer.backend.device.queue.onSubmittedWorkDone();
      const t2 = performance.now();
      this.uniforms.frame.value = (this.uniforms.frame.value + 1) % 1000;
      this.newFrame();
      this.pipeline.render();
      this.lastCapture = { prepareMs: Math.round(t1 - t0), traceMs: Math.round(t2 - t1), msPerBaseSample: +((t2 - t1) / this.params.ptSamples).toFixed(2), ...pt.stats };
      console.log(`path tracer ${this.activeName}: ${JSON.stringify(this.lastCapture)}`);
      return this.renderer.domElement.toDataURL('image/png');
    }
    if (this.params.renderer === 2) samples = 1;  // no temporal filter: one draw is the image
    for (let i = 0; i < samples; i++) {
      await this.render();
      if (i < samples - 1) await new Promise((res) => requestAnimationFrame(res));
    }
    this.lastCapture = { ms: performance.now() - t0 };
    return this.renderer.domElement.toDataURL('image/png');
  }
}
