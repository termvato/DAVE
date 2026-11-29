// Bakes of the static lighting for the fast renderer (renderer 2), computed by the path tracer's own shader on
// the static scene only (robot, gripper, fixture and parts left out), once per lighting variation:
//  - irradiance volumes: a regular grid of probes, each holding the irradiance (direct light of every fixture, the
//    sun and the lamps, plus every bounce) received by a surface facing +x, -x, +y, -y, +z, -z ("ambient cube",
//    exact for axis-aligned surfaces: table top, floor, walls, fixture faces). Two grids: the room, and a finer
//    one over the cell;
//  - an environment map: the radiance seen from above the table centre in every direction (equirectangular),
//    lights and their emitting faces included, for glossy reflections;
//  - the share of the table's irradiance that comes straight from the lights (strength of the dynamic shadow) and
//    its mean direction (direction of the shadow map).
// All positions and directions here are in the three.js world frame (y up; MuJoCo (x, y, z) = three (x, z, -y)).
import * as THREE from 'three/webgpu';
import { TRACE } from '../pathtracer/shaders.js';
import { PathTracer } from '../pathtracer/pathtracer.js';

const GRID = /* wgsl */ `
struct Grid { origin: vec4f, step: vec4f, dims: vec4u, opt: vec4u }  // opt: samples per dispatch, seed, 1 = with direct light
@group(1) @binding(0) var<uniform> G: Grid;
@group(1) @binding(1) var<storage, read_write> gout: array<vec4f>;

struct Direct { dir: vec3f, E: vec3f }

// One sample of the direct light arriving at p: its direction and the irradiance it gives a surface facing it
// (light chosen in proportion to its unshadowed level at p, as nee() does at a surface).
fn directAt(p: vec3f) -> Direct {
  var D: Direct; D.dir = vec3f(0.0, 1.0, 0.0); D.E = vec3f(0.0);
  let nL = P.counts.x;
  var tot = 0.0; var k = 0u; var wk = 0.0;
  for (var i = 0u; i < nL; i++) {
    let L = lights[i]; let t = u32(L.a.x);
    var w = 0.0;
    if (t == 2u) { w = L.d.x; } else {
      let dv = L.a.yzw - p; let d2 = max(dot(dv, dv), 1e-4); let ld = dv * inverseSqrt(d2);
      if (t == 0u) { w = L.d.w * max(dot(-ld, L.c.xyz), 0.0) / d2; }
      else { w = L.d.y * smoothstep(L.c.w, L.d.w, dot(-ld, L.c.xyz)) / d2; }
    }
    if (w <= 0.0) { continue; }
    tot += w;
    if (rnd() * tot < w) { k = i; wk = w; }
  }
  if (tot <= 0.0 || wk <= 0.0) { return D; }
  let pk = wk / tot;
  let L = lights[k]; let t = u32(L.a.x);
  var dir: vec3f; var dist: f32; var Li: vec3f;
  if (t == 0u) {
    let q = L.a.yzw + (2.0 * rnd() - 1.0) * L.d.xyz + (2.0 * rnd() - 1.0) * L.e.xyz;
    let dv = q - p; let d2 = dot(dv, dv); dist = sqrt(d2); dir = dv / dist;
    let cl = dot(-dir, L.c.xyz);
    if (cl <= 0.0) { return D; }
    Li = L.b.xyz * (4.0 * length(L.d.xyz) * length(L.e.xyz)) * cl / d2;
  } else if (t == 1u) {
    let dc = L.a.yzw - p; let dcl = length(dc);
    let ph = 2.0 * PI * rnd(); let rr = L.d.x * sqrt(rnd());
    let dv = dc + frame(dc / dcl) * vec3f(rr * cos(ph), rr * sin(ph), 0.0);
    dist = length(dv); dir = dv / dist;
    var fall = 1.0 / max(pow(dcl, L.e.w), 0.01);
    if (L.b.w > 0.0) { let r = dcl / L.b.w; fall *= pow(clamp(1.0 - r * r * r * r, 0.0, 1.0), 2.0); }
    Li = L.b.xyz * fall * smoothstep(L.c.w, L.d.w, dot(-dc / dcl, L.c.xyz));
  } else {
    let ca = cos(P.misc.x);
    let z = 1.0 - rnd() * (1.0 - ca); let ph = 2.0 * PI * rnd(); let st = sqrt(1.0 - z * z);
    dir = frame(L.c.xyz) * vec3f(st * cos(ph), st * sin(ph), z);
    dist = 1e4; Li = L.b.xyz;
  }
  D.dir = dir; D.E = Li / pk * shadow(p, dir, dist * 0.999);
  return D;
}

// Probe i of the grid: adds opt.x samples to gout[7 i .. 7 i + 5] (irradiance sums for +x, -x, +y, -y, +z, -z) and
// to gout[7 i + 6] (x: rays whose first hit was the back of a one-sided surface, y: samples).
@compute @workgroup_size(64)
fn grid(@builtin(global_invocation_id) gid: vec3u) {
  let n = G.dims.x * G.dims.y * G.dims.z; let i = gid.x;
  if (i >= n) { return; }
  let ix = i % G.dims.x; let iy = (i / G.dims.x) % G.dims.y; let iz = i / (G.dims.x * G.dims.y);
  let p = G.origin.xyz + G.step.xyz * vec3f(f32(ix), f32(iy), f32(iz));
  probeMode = true;
  var E: array<vec3f, 6>; var back = 0.0;
  for (var si = 0u; si < G.opt.x; si++) {
    rngState = (i * 9781u + 1u) ^ ((G.opt.y + si) * 6271u + 0x9e3779b9u);
    rnd();
    let z = 1.0 - 2.0 * rnd(); let ph = 2.0 * PI * rnd(); let st = sqrt(max(0.0, 1.0 - z * z));
    let d = vec3f(st * cos(ph), st * sin(ph), z);
    let h = trace(p, d, INF);
    if (h.tri != 0xffffffffu) { let s = surface(h, p, d); if (s.cull) { back += 1.0; } }
    let L = radiance(p, d) * (4.0 * PI);
    E[0] += L * max(d.x, 0.0); E[1] += L * max(-d.x, 0.0);
    E[2] += L * max(d.y, 0.0); E[3] += L * max(-d.y, 0.0);
    E[4] += L * max(d.z, 0.0); E[5] += L * max(-d.z, 0.0);
    if (G.opt.z == 1u) {
      let D = directAt(p);
      E[0] += D.E * max(D.dir.x, 0.0); E[1] += D.E * max(-D.dir.x, 0.0);
      E[2] += D.E * max(D.dir.y, 0.0); E[3] += D.E * max(-D.dir.y, 0.0);
      E[4] += D.E * max(D.dir.z, 0.0); E[5] += D.E * max(-D.dir.z, 0.0);
    }
  }
  for (var k = 0u; k < 6u; k++) { gout[7u * i + k] += vec4f(E[k], 0.0); }
  gout[7u * i + 6u] += vec4f(back, f32(G.opt.x), 0.0, 0.0);
}

// Environment map seen from G.origin: pixel (x, y) of a dims.x by dims.y equirectangular image (three.js
// equirectUV: u = atan2(d.z, d.x) / 2 pi + 0.5, v = asin(d.y) / pi + 0.5), opt.x more samples into gout.
@compute @workgroup_size(8, 8)
fn envmap(@builtin(global_invocation_id) gid: vec3u) {
  let W = G.dims.x; let H = G.dims.y;
  if (gid.x >= W || gid.y >= H) { return; }
  let i = gid.y * W + gid.x;
  var c = vec3f(0.0);
  for (var si = 0u; si < G.opt.x; si++) {
    rngState = (i * 9781u + 1u) ^ ((G.opt.y + si) * 6271u + 0x9e3779b9u);
    rnd();
    let ph = ((f32(gid.x) + rnd()) / f32(W) - 0.5) * 2.0 * PI; let th = ((f32(gid.y) + rnd()) / f32(H) - 0.5) * PI;
    c += radiance(G.origin.xyz, vec3f(cos(th) * cos(ph), sin(th), cos(th) * sin(ph)));
  }
  gout[i] += vec4f(c, f32(G.opt.x));
}
`;

// Lighting parameters a bake depends on (sim.params keys); anything else (camera, robot offset, sensor) does not.
export const LIGHT_KEYS = ['hour', 'sunAzimuth', 'cloud', 'rain', 'ceiling', 'ceilingKelvin', 'lamps', 'lampSeed', 'lampPower',
  'lampKelvin', 'roomGain', 'background', 'ptBounces', 'ptClamp', 'fastSamples', 'fastEnvSamples'];

// Grids, in the three.js world frame. Heights: a probe layer sits 10 mm above the floor (MuJoCo z -0.738) and one
// 10 mm above the table top (z 0), 0.738 m apart = 3 coarse or 6 fine steps, so that the two main horizontal
// surfaces are lit by probes just above them, never by an average with the probes below them.
// Room extent (venue/shell.js, MuJoCo): x -1.9 .. 10.2, y -10.6 .. 11.6, z -0.74 .. 2.65.
const STEP = 0.738 / 3;
export const VOLUMES = [
  { name: 'room', origin: [-2.0, -0.728, -11.7], step: [STEP, STEP, STEP], dims: [50, 15, 91] },
  // The cell: table (x 0.07 .. 1.07, y -1.61 .. 1.29), robot, pedestal and the floor around them.
  { name: 'cell', origin: [-0.7, -0.728, -1.5], step: [STEP / 2, STEP / 2, STEP / 2], dims: [22, 20, 28] },
];
export const ENV = { width: 1024, height: 512, origin: [0.6, 0.35, 0.0] };  // above the table centre (MuJoCo 0.6, 0, 0.35)

export class FastBake {
  constructor(sim) {
    this.sim = sim;
    this.cache = new Map();  // key -> bake
  }

  key(p) { return LIGHT_KEYS.map((k) => p[k]).join('|'); }

  init() {
    const sim = this.sim;
    sim.pt ??= new PathTracer(sim, sim.size.width, sim.size.height);
    const d = this.device = sim.renderer.backend.device;
    const module = d.createShaderModule({ code: TRACE + GRID });
    module.getCompilationInfo().then((info) => { for (const e of info.messages) if (e.type === 'error') throw new Error(`fast bake WGSL ${e.lineNum}:${e.linePos} ${e.message}`); });
    this.pipes = Object.fromEntries(['grid', 'envmap'].map((e) => [e, d.createComputePipeline({ layout: 'auto', compute: { module, entryPoint: e } })]));
    this.gridParams = d.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  }

  // Run one entry point over `count` items until `samples` samples each; returns the sums (Float32Array).
  async run(entry, { origin, step, dims }, vec4PerItem, count, samples, perDispatch, direct, workgroups) {
    const d = this.device, pt = this.sim.pt;
    const size = 16 * vec4PerItem * count;
    const out = d.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    const pipe = this.pipes[entry];
    const B = (buffer) => ({ buffer });
    const res = [B(pt.params), B(pt.nodeBuf), B(pt.triBuf), B(pt.attrBuf), B(pt.instBuf), B(pt.tlasBuf), B(pt.matBuf), B(pt.lightBuf)];
    const bind0 = d.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [
      ...res.map((r, i) => ({ binding: i, resource: r })),
      { binding: 10, resource: pt.texArray.createView({ dimension: '2d-array' }) }, { binding: 11, resource: pt.sampler },
    ] });
    const bind1 = d.createBindGroup({ layout: pipe.getBindGroupLayout(1), entries: [{ binding: 0, resource: B(this.gridParams) }, { binding: 1, resource: B(out) }] });
    for (let done = 0; done < samples; done += perDispatch) {
      const a = new ArrayBuffer(64);
      new Float32Array(a, 0, 8).set([...origin, 0, ...step, 0]);
      new Uint32Array(a, 32, 8).set([...dims, 0, perDispatch, 7919 + done, direct ? 1 : 0, 0]);
      d.queue.writeBuffer(this.gridParams, 0, a);
      const enc = d.createCommandEncoder();
      const ps = enc.beginComputePass();
      ps.setPipeline(pipe); ps.setBindGroup(0, bind0); ps.setBindGroup(1, bind1); ps.dispatchWorkgroups(...workgroups); ps.end();
      d.queue.submit([enc.finish()]);
      this.stage = `${entry} ${done}/${samples}`;  // shown by the viewer while it waits
      await d.queue.onSubmittedWorkDone();  // one dispatch at a time: long queues trip the browser's GPU watchdog
    }
    const rb = d.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = d.createCommandEncoder();
    enc.copyBufferToBuffer(out, 0, rb, 0, size);
    d.queue.submit([enc.finish()]);
    await rb.mapAsync(GPUMapMode.READ);
    const data = new Float32Array(rb.getMappedRange().slice(0));
    rb.destroy(); out.destroy();
    return data;
  }

  // Irradiance of the probes of a grid: Float32Array(6 * 3 * n) (direction, probe, rgb), invalid probes filled.
  async volume(v, samples, direct = true) {
    const n = v.dims[0] * v.dims[1] * v.dims[2];
    // Paths per dispatch: about 4 million (64 per probe for the room grid, thousands for a single probe).
    const per = Math.min(samples, Math.max(64, 2 ** Math.floor(Math.log2(4e6 / n))));
    const raw = await this.run('grid', v, 7, n, samples, Math.min(per, 4096), direct, [Math.ceil(n / 64), 1, 1]);
    const E = new Float32Array(18 * n), valid = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
      const cnt = raw[4 * (7 * i + 6) + 1];
      // A probe inside an object (most rays leave through the back of its walls) holds no usable light.
      valid[i] = raw[4 * (7 * i + 6)] / cnt < 0.25 ? 1 : 0;
      for (let k = 0; k < 6; k++) for (let c = 0; c < 3; c++) E[3 * (k * n + i) + c] = raw[4 * (7 * i + k) + c] / cnt;
    }
    // Invalid probes take the mean of their valid neighbours, layer by layer outwards.
    const [nx, ny, nz] = v.dims;
    let invalid = n - valid.reduce((a, b) => a + b, 0);
    const filled = invalid;
    for (let pass = 0; pass < 12 && invalid > 0; pass++) {
      const next = valid.slice();
      for (let z = 0; z < nz; z++) for (let y = 0; y < ny; y++) for (let x = 0; x < nx; x++) {
        const i = x + nx * (y + ny * z);
        if (valid[i]) continue;
        const nb = [];
        if (x > 0 && valid[i - 1]) nb.push(i - 1); if (x < nx - 1 && valid[i + 1]) nb.push(i + 1);
        if (y > 0 && valid[i - nx]) nb.push(i - nx); if (y < ny - 1 && valid[i + nx]) nb.push(i + nx);
        if (z > 0 && valid[i - nx * ny]) nb.push(i - nx * ny); if (z < nz - 1 && valid[i + nx * ny]) nb.push(i + nx * ny);
        if (!nb.length) continue;
        for (let k = 0; k < 6; k++) for (let c = 0; c < 3; c++) {
          let s = 0;
          for (const j of nb) s += E[3 * (k * n + j) + c];
          E[3 * (k * n + i) + c] = s / nb.length;
        }
        next[i] = 1; invalid--;
      }
      valid.set(next);
    }
    return { E, filled };
  }

  // The bake of the current lighting (sim.params), from the cache when it was done before.
  async get() {
    const sim = this.sim, p = sim.params;
    const key = this.key(p);
    if (this.cache.has(key)) return this.cache.get(key);
    if (!this.pipes) this.init();
    const pt = sim.pt, t0 = performance.now();
    // The path tracer sees the original meshes (not the rasteriser's merged copy) and the scene's real lights.
    const mergedVisible = sim.merge.group.visible;
    sim.merge.group.visible = false;
    pt.staticOnly = true;
    const cam = { matrixWorld: new THREE.Matrix4().makeTranslation(...ENV.origin), fov: 90, zoom: 1, aspect: 1, near: 0 };
    await pt.prepare(cam);
    pt.writeParams(cam, 0);
    const t1 = performance.now();
    const volumes = [];
    for (const v of VOLUMES) volumes.push({ ...v, ...(await this.volume(v, p.fastSamples)) });
    const t2 = performance.now();
    // Middle of the table (a 0.35 m patch of 8 x 8 probes, 10 mm above the top): all light, and bounced light
    // only, for the dynamic shadow.
    const patch = { origin: [0.425, 0.01, -0.175], step: [0.05, 1, 0.05], dims: [8, 1, 8] };
    const all = (await this.volume(patch, 512, true)).E, bounced = (await this.volume(patch, 512, false)).E;
    const lum = (E, k) => { let s = 0; for (let i = 0; i < 64; i++) s += 0.2126 * E[3 * (64 * k + i)] + 0.7152 * E[3 * (64 * k + i) + 1] + 0.0722 * E[3 * (64 * k + i) + 2]; return s / 64; };
    const up = 2;  // +y: the table top's normal
    const dir = new THREE.Vector3(...[0, 2, 4].map((k) => (lum(all, k) - lum(bounced, k)) - (lum(all, k + 1) - lum(bounced, k + 1))));
    const shadow = { strength: lum(all, up) > 0 ? 1 - lum(bounced, up) / lum(all, up) : 0,
      direction: dir.lengthSq() > 0 ? dir.normalize().toArray() : [0, 1, 0] };
    const t3 = performance.now();
    const n = ENV.width * ENV.height;
    const raw = await this.run('envmap', { origin: ENV.origin, step: [0, 0, 0], dims: [ENV.width, ENV.height, 1] }, 1, n, p.fastEnvSamples, 16, false,
      [Math.ceil(ENV.width / 8), Math.ceil(ENV.height / 8), 1]);
    const env = new Uint16Array(4 * n);
    for (let i = 0; i < n; i++) {
      for (let c = 0; c < 3; c++) env[4 * i + c] = THREE.DataUtils.toHalfFloat(Math.min(raw[4 * i + c] / raw[4 * i + 3], 60000));
      env[4 * i + 3] = THREE.DataUtils.toHalfFloat(1);
    }
    pt.staticOnly = false;
    pt.lastKey = null;  // the path tracer's parameter buffer was used: its next image starts again
    sim.merge.group.visible = mergedVisible;
    const bake = { key, volumes, env, shadow, ms: { prepare: Math.round(t1 - t0), volumes: Math.round(t2 - t1), shadowProbe: Math.round(t3 - t2),
      env: Math.round(performance.now() - t3), total: Math.round(performance.now() - t0) } };
    console.log(`fast bake: ${JSON.stringify({ ...bake.ms, filled: volumes.map((v) => v.filled), shadow })}`);
    this.put(bake);
    return bake;
  }

  put(bake) {
    this.cache.set(bake.key, bake);
    if (this.cache.size > 16) this.cache.delete(this.cache.keys().next().value);  // about 10 MB per bake: keep the last 16
  }
}
