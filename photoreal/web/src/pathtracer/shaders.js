// WGSL for the path tracer: trace (two-level BVH, PBR close to three.js MeshPhysicalMaterial, next-event
// estimation on the three.js lights), denoise (edge-aware a-trous on albedo-demodulated light) and the final
// write of scene-linear HDR into a texture; the camera model (src/camera_model.js) takes it from there. Units follow three.js physical lights: rect area light = radiance (nits),
// spot and point = candela with three.js's distance falloff, directional = irradiance (lux); emissive = radiance.

const COMMON = /* wgsl */ `
struct Params {
  camPos: vec4f,     // xyz, near plane (rays start there: the lens is at the front of the camera body)
  camRight: vec4f,   // xyz * tan(half fov x), unused
  camUp: vec4f,      // xyz * tan(half fov y), sample index of this dispatch
  camFwd: vec4f,     // xyz, indirect clamp
  size: vec4u,       // width, height, samples per dispatch, seed
  counts: vec4u,     // lights, max bounces, texture layers, dynamic instance count
  sky: vec4f,        // radiance of rays leaving the scene, emitter threshold
  misc: vec4f,       // sun angular radius (rad), adaptive threshold (relative error of the pixel mean; 0 = off)
}
`;

export const TRACE = COMMON + /* wgsl */ `
struct Inst { w0: vec4f, w1: vec4f, w2: vec4f, l0: vec4f, l1: vec4f, l2: vec4f, base: vec4u }
struct Mat {
  base: vec4f,    // linear rgb, opacity
  emis: vec4f,    // linear rgb radiance (multiplies the emissive layer), roughness
  pbr: vec4f,     // metalness, clearcoat, clearcoat roughness, transmission
  tex: vec4f,     // map layer (-1 none), emissive layer, flags, sheen
  mapU: vec4f, mapV: vec4f, emU: vec4f, emV: vec4f,  // uv transforms (rows of a 2x3)
}
struct Light { a: vec4f, b: vec4f, c: vec4f, d: vec4f, e: vec4f }
// a: type (0 rect, 1 spot/point, 2 directional), position; b: rgb * intensity, cutoff distance;
// c: direction (rect normal / spot axis / towards the sun), cos outer; d: rect half width vector (spot: x =
// emitter radius), cos inner;
// e: rect half height vector, decay.

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> nodes: array<vec4f>;
@group(0) @binding(2) var<storage, read> tris: array<vec4f>;
@group(0) @binding(3) var<storage, read> attrs: array<vec4f>;
@group(0) @binding(4) var<storage, read> insts: array<Inst>;
@group(0) @binding(5) var<storage, read> tlas: array<vec4f>;
@group(0) @binding(6) var<storage, read> mats: array<Mat>;
@group(0) @binding(7) var<uniform> lights: array<Light, 256>;  // uniform: constant cache, read for every light at every hit
@group(0) @binding(8) var<storage, read_write> accum: array<vec4f>;
@group(0) @binding(9) var<storage, read_write> gbuf: array<vec4f>;
@group(0) @binding(10) var texs: texture_2d_array<f32>;
@group(0) @binding(11) var smp: sampler;

const PI = 3.14159265;
const INF = 1e30;
const F_DOUBLE = 1u; const F_BACK = 64u; const F_GLASS = 128u; const F_UNLIT = 2u; const F_ALPHAMAP = 4u; const F_LIGHTS = 8u; const F_CLAMP = 16u; const F_EMCLAMP = 32u;

var<private> rngState: u32;
fn rnd() -> f32 {
  rngState = rngState * 747796405u + 2891336453u;
  var w = ((rngState >> ((rngState >> 28u) + 4u)) ^ rngState) * 277803737u;
  w = (w >> 22u) ^ w;
  return f32(w) * (1.0 / 4294967296.0);
}
fn lum(c: vec3f) -> f32 { return dot(c, vec3f(0.2126, 0.7152, 0.0722)); }

fn boxHit(o: vec3f, inv: vec3f, mn: vec3f, mx: vec3f, tmax: f32) -> f32 {
  let t0 = (mn - o) * inv; let t1 = (mx - o) * inv;
  let tn = max(max(min(t0.x, t1.x), min(t0.y, t1.y)), min(t0.z, t1.z));
  let tf = min(min(max(t0.x, t1.x), max(t0.y, t1.y)), max(t0.z, t1.z));
  if (tf >= max(tn, 0.0) && tn < tmax) { return tn; }
  return INF;
}

struct Hit { t: f32, u: f32, v: f32, tri: u32, inst: u32 }


// Moller-Trumbore; returns (t, u, v) or t = INF.
fn triHit(o: vec3f, d: vec3f, i: u32) -> vec3f {
  let v0 = tris[3u * i].xyz; let e1 = tris[3u * i + 1u].xyz; let e2 = tris[3u * i + 2u].xyz;
  let p = cross(d, e2); let det = dot(e1, p);
  if (abs(det) < 1e-12) { return vec3f(INF, 0.0, 0.0); }
  let id = 1.0 / det; let s = o - v0;
  let u = dot(s, p) * id;
  if (u < 0.0 || u > 1.0) { return vec3f(INF, 0.0, 0.0); }
  let q = cross(s, e1); let v = dot(d, q) * id;
  if (v < 0.0 || u + v > 1.0) { return vec3f(INF, 0.0, 0.0); }
  let t = dot(e2, q) * id;
  if (t <= 0.0) { return vec3f(INF, 0.0, 0.0); }
  return vec3f(t, u, v);
}

fn toLocal(I: Inst, p: vec3f, w: f32) -> vec3f {
  let h = vec4f(p, w);
  return vec3f(dot(I.w0, h), dot(I.w1, h), dot(I.w2, h));
}

// Closest hit within one bottom-level BVH (ray in its local frame).
fn blas(o: vec3f, d: vec3f, I: Inst, ii: u32, best: ptr<function, Hit>) {
  let inv = 1.0 / d;
  let nb = I.base.x; let tb = I.base.y;
  var stk: array<u32, 40>; var sp = 0u; var node = 0u;
  loop {
    let a = nodes[2u * (nb + node)]; let b = nodes[2u * (nb + node) + 1u];
    let cnt = bitcast<u32>(b.w); let first = bitcast<u32>(a.w);
    if (cnt > 0u) {
      for (var k = 0u; k < cnt; k++) {
        let h = triHit(o, d, tb + first + k);
        if (h.x < (*best).t) { (*best).t = h.x; (*best).u = h.y; (*best).v = h.z; (*best).tri = tb + first + k; (*best).inst = ii; }
      }
      if (sp == 0u) { break; }
      sp--; node = stk[sp]; continue;
    }
    let c1 = first; let c2 = first + 1u;
    let a1 = nodes[2u * (nb + c1)]; let b1 = nodes[2u * (nb + c1) + 1u];
    let a2 = nodes[2u * (nb + c2)]; let b2 = nodes[2u * (nb + c2) + 1u];
    var d1 = boxHit(o, inv, a1.xyz, b1.xyz, (*best).t);
    var d2 = boxHit(o, inv, a2.xyz, b2.xyz, (*best).t);
    var n1 = c1; var n2 = c2;
    if (d1 > d2) { let t = d1; d1 = d2; d2 = t; n1 = c2; n2 = c1; }
    if (d1 == INF) {
      if (sp == 0u) { break; }
      sp--; node = stk[sp];
    } else {
      node = n1;
      if (d2 != INF) { stk[sp] = n2; sp++; }
    }
  }
}

fn trace(o: vec3f, d: vec3f, tmax: f32) -> Hit {
  var best: Hit; best.t = tmax; best.tri = 0xffffffffu;
  let inv = 1.0 / d;
  var stk: array<u32, 24>; var sp = 0u; var node = 0u;
  loop {
    let a = tlas[2u * node]; let b = tlas[2u * node + 1u];
    if (boxHit(o, inv, a.xyz, b.xyz, best.t) < INF) {
      let cnt = bitcast<u32>(b.w); let first = bitcast<u32>(a.w);
      if (cnt > 0u) {
        for (var k = 0u; k < cnt; k++) {
          let I = insts[first + k];
          blas(toLocal(I, o, 1.0), toLocal(I, d, 0.0), I, first + k, &best);
        }
      } else {
        stk[sp] = first + 1u; sp++;
        stk[sp] = first; sp++;
      }
    }
    if (sp == 0u) { break; }
    sp--; node = stk[sp];
  }
  return best;
}

fn matOf(tri: u32) -> u32 { return bitcast<u32>(tris[3u * tri].w); }

// Shadow rays: product of what the occluders let through (alpha and transmission pass light, opaque stops it).
fn passLight(i: u32) -> vec3f {
  let b = mats[i].base;
  let tr = mats[i].pbr.w;
  if ((u32(mats[i].tex.z) & F_GLASS) != 0u) { return 0.92 * mix(vec3f(1.0), b.xyz, 0.3); }
  var t = vec3f(1.0 - b.w);
  if (tr > 0.0 && (u32(mats[i].tex.z) & F_UNLIT) == 0u) { t += b.w * tr * b.xyz; }
  return t;
}

fn blasShadow(o: vec3f, d: vec3f, I: Inst, tmax: f32, tr: ptr<function, vec3f>) {
  let inv = 1.0 / d;
  let nb = I.base.x; let tb = I.base.y;
  var stk: array<u32, 40>; var sp = 0u; var node = 0u;
  loop {
    let a = nodes[2u * (nb + node)]; let b = nodes[2u * (nb + node) + 1u];
    let cnt = bitcast<u32>(b.w); let first = bitcast<u32>(a.w);
    if (cnt > 0u) {
      for (var k = 0u; k < cnt; k++) {
        let h = triHit(o, d, tb + first + k);
        if (h.x < tmax) {
          *tr *= passLight(matOf(tb + first + k));
          if (max(max((*tr).x, (*tr).y), (*tr).z) < 1e-3) { *tr = vec3f(0.0); return; }
        }
      }
    } else {
      let c1 = first; let c2 = first + 1u;
      let a1 = nodes[2u * (nb + c1)]; let b1 = nodes[2u * (nb + c1) + 1u];
      let a2 = nodes[2u * (nb + c2)]; let b2 = nodes[2u * (nb + c2) + 1u];
      if (boxHit(o, inv, a1.xyz, b1.xyz, tmax) < INF) { stk[sp] = c1; sp++; }
      if (boxHit(o, inv, a2.xyz, b2.xyz, tmax) < INF) { stk[sp] = c2; sp++; }
    }
    if (sp == 0u) { break; }
    sp--; node = stk[sp];
  }
}

fn shadow(o: vec3f, d: vec3f, tmax: f32) -> vec3f {
  var tr = vec3f(1.0);
  let inv = 1.0 / d;
  var stk: array<u32, 24>; var sp = 0u; var node = 0u;
  loop {
    let a = tlas[2u * node]; let b = tlas[2u * node + 1u];
    if (boxHit(o, inv, a.xyz, b.xyz, tmax) < INF) {
      let cnt = bitcast<u32>(b.w); let first = bitcast<u32>(a.w);
      if (cnt > 0u) {
        for (var k = 0u; k < cnt; k++) {
          let I = insts[first + k];
          blasShadow(toLocal(I, o, 1.0), toLocal(I, d, 0.0), I, tmax, &tr);
          if (tr.x + tr.y + tr.z == 0.0) { return tr; }
        }
      } else {
        stk[sp] = first + 1u; sp++;
        stk[sp] = first; sp++;
      }
    }
    if (sp == 0u) { break; }
    sp--; node = stk[sp];
  }
  return tr;
}

fn srgbToLinear(c: vec3f) -> vec3f {
  return select(pow((c + 0.055) / 1.055, vec3f(2.4)), c / 12.92, c <= vec3f(0.04045));
}
fn texel(layer: f32, uv: vec2f) -> vec4f {
  let t = textureSampleLevel(texs, smp, uv, i32(layer), 0.0);
  return vec4f(srgbToLinear(t.xyz), t.w);
}

struct Surf {
  p: vec3f, n: vec3f, ng: vec3f, base: vec3f, alpha: f32, emis: vec3f, rough: f32,
  metal: f32, cc: f32, ccRough: f32, trans: f32, flags: u32, sheen: f32, cull: bool,
}

fn surface(h: Hit, o: vec3f, d: vec3f) -> Surf {
  var s: Surf;
  let I = insts[h.inst];
  let w = 1.0 - h.u - h.v;
  let a0 = attrs[4u * h.tri]; let a1 = attrs[4u * h.tri + 1u]; let a2 = attrs[4u * h.tri + 2u]; let a3 = attrs[4u * h.tri + 3u];
  let nl = a0.xyz * w + a1.xyz * h.u + a2.xyz * h.v;
  let uv = vec2f(a0.w, a1.w) * w + vec2f(a2.w, a3.x) * h.u + a3.yz * h.v;
  let e1 = tris[3u * h.tri + 1u].xyz; let e2 = tris[3u * h.tri + 2u].xyz;
  let gl = cross(e1, e2);
  // Normals to world: transpose of the world-to-local 3x3.
  s.n = normalize(I.w0.xyz * nl.x + I.w1.xyz * nl.y + I.w2.xyz * nl.z);
  s.ng = normalize(I.w0.xyz * gl.x + I.w1.xyz * gl.y + I.w2.xyz * gl.z);
  s.p = o + d * h.t;
  let m = mats[matOf(h.tri)];
  s.flags = u32(m.tex.z);
  s.base = m.base.xyz; s.alpha = m.base.w;
  if (m.tex.x >= 0.0) {
    var tu = vec2f(dot(m.mapU.xyz, vec3f(uv, 1.0)), dot(m.mapV.xyz, vec3f(uv, 1.0)));
    if ((s.flags & F_CLAMP) != 0u) { tu = clamp(tu, vec2f(0.0005), vec2f(0.9995)); }
    let t = texel(m.tex.x, tu);
    s.base *= t.xyz;
    if ((s.flags & F_ALPHAMAP) != 0u) { s.alpha *= t.w; }
  }
  s.emis = m.emis.xyz;
  if (m.tex.y >= 0.0) {
    var tu = vec2f(dot(m.emU.xyz, vec3f(uv, 1.0)), dot(m.emV.xyz, vec3f(uv, 1.0)));
    if ((s.flags & F_EMCLAMP) != 0u) { tu = clamp(tu, vec2f(0.0005), vec2f(0.9995)); }
    s.emis *= texel(m.tex.y, tu).xyz;
  }
  s.rough = clamp(m.emis.w, 0.0525, 1.0);
  s.metal = m.pbr.x; s.cc = m.pbr.y; s.ccRough = clamp(m.pbr.z, 0.0525, 1.0); s.trans = m.pbr.w; s.sheen = m.tex.w;
  // Sidedness as in three.js: a front-side material is invisible from behind (rays pass), back-side the reverse.
  let back = dot(s.ng, d) > 0.0;
  s.cull = (s.flags & F_DOUBLE) == 0u && (back != ((s.flags & F_BACK) != 0u));
  if (back) { s.ng = -s.ng; }
  if (dot(s.n, s.ng) < 0.0) { s.n = -s.n; }
  return s;
}

fn schlick(f0: vec3f, c: f32) -> vec3f { return f0 + (1.0 - f0) * pow(1.0 - clamp(c, 0.0, 1.0), 5.0); }
fn ggxD(nh: f32, a: f32) -> f32 { let a2 = a * a; let k = nh * nh * (a2 - 1.0) + 1.0; return a2 / (PI * k * k); }
fn smithG1(nx: f32, a: f32) -> f32 { let a2 = a * a; return 2.0 * nx / (nx + sqrt(a2 + (1.0 - a2) * nx * nx)); }
fn visCorr(nv: f32, nl: f32, a: f32) -> f32 {  // Smith height-correlated G / (4 nv nl)
  let a2 = a * a;
  let gv = nl * sqrt(a2 + (1.0 - a2) * nv * nv); let gl = nv * sqrt(a2 + (1.0 - a2) * nl * nl);
  return 0.5 / max(gv + gl, 1e-7);
}

fn frame(n: vec3f) -> mat3x3f {
  let s = select(-1.0, 1.0, n.z >= 0.0);
  let a = -1.0 / (s + n.z); let b = n.x * n.y * a;
  return mat3x3f(vec3f(1.0 + s * n.x * n.x * a, s * b, -s * n.x), vec3f(b, s + n.y * n.y * a, -n.y), n);
}

// Visible-normal sampling of GGX (Dupuy and Benyoub 2023, spherical caps), v in the tangent frame.
fn sampleVNDF(v: vec3f, a: f32) -> vec3f {
  let vh = normalize(vec3f(a * v.x, a * v.y, v.z));
  let phi = 2.0 * PI * rnd();
  let z = (1.0 - rnd()) * (1.0 + vh.z) - vh.z;
  let st = sqrt(clamp(1.0 - z * z, 0.0, 1.0));
  let h = vec3f(st * cos(phi), st * sin(phi), z) + vh;
  return normalize(vec3f(a * h.x, a * h.y, max(h.z, 1e-6)));
}

struct Lobes { pd: f32, ps: f32, pc: f32 }
fn lobes(s: Surf, nv: f32) -> Lobes {
  let f0 = mix(vec3f(0.04), s.base, s.metal);
  let fc = s.cc * 0.04 + s.cc * 0.96 * pow(1.0 - nv, 5.0);
  let wd = lum(s.base) * (1.0 - s.metal) * (1.0 - s.trans) * (1.0 - fc);
  let ws = lum(schlick(f0, nv)) * (1.0 - fc);
  let wc = fc;
  let t = max(wd + ws + wc, 1e-6);
  var L: Lobes; L.pd = wd / t; L.ps = ws / t; L.pc = wc / t;
  return L;
}

// BSDF times cos and its pdf (mixture of the three lobes), world vectors.
fn evalBSDF(s: Surf, v: vec3f, l: vec3f, L: Lobes) -> vec4f { return evalBSDFc(s, v, l, L, 1.0); }
fn evalBSDFc(s: Surf, v: vec3f, l: vec3f, L: Lobes, coat: f32) -> vec4f {
  let nl = dot(s.n, l); let nv = max(dot(s.n, v), 1e-4);
  if (nl <= 0.0 || dot(s.ng, l) <= 0.0) { return vec4f(0.0); }
  let h = normalize(v + l); let nh = max(dot(s.n, h), 0.0); let vh = max(dot(v, h), 0.0);
  let a = s.rough * s.rough; let ac = s.ccRough * s.ccRough;
  let f0 = mix(vec3f(0.04), s.base, s.metal);
  let fcv = s.cc * (0.04 + 0.96 * pow(1.0 - nv, 5.0));
  let diff = s.base * (1.0 - s.metal) * (1.0 - s.trans) / PI;
  // Sheen (cloth): a soft grazing lift, a cheap stand-in for three.js's Charlie sheen.
  let sheen = s.sheen * 0.25 * pow(1.0 - nl * nv, 3.0) / PI;
  let spec = schlick(f0, vh) * ggxD(nh, a) * visCorr(nv, nl, a);
  let ccs = coat * s.cc * schlick(vec3f(0.04), vh) * ggxD(nh, ac) * visCorr(nv, nl, ac);
  let f = ((diff + spec + sheen) * (1.0 - fcv) + ccs) * nl;
  let pdf = L.pd * nl / PI + L.ps * ggxD(nh, a) * smithG1(nv, a) / (4.0 * nv) + L.pc * ggxD(nh, ac) * smithG1(nv, ac) / (4.0 * nv);
  return vec4f(f, pdf);
}

fn sampleBSDF(s: Surf, v: vec3f, L: Lobes) -> vec4f {  // direction, lobe roughness (or 1 for diffuse)
  let F = frame(s.n);
  let vt = transpose(F) * v;
  let r = rnd();
  if (r < L.pd) {
    let u1 = rnd(); let u2 = rnd();
    let rr = sqrt(u1); let ph = 2.0 * PI * u2;
    return vec4f(F * vec3f(rr * cos(ph), rr * sin(ph), sqrt(max(0.0, 1.0 - u1))), 1.0);
  }
  let rough = select(s.ccRough, s.rough, r < L.pd + L.ps);
  let a = rough * rough;
  let m = sampleVNDF(vt, a);
  return vec4f(F * reflect(-vt, m), rough);
}

// Light choice proportional to an unshadowed estimate at the point (luminance x falloff x cone).
fn lightWeight(i: u32, p: vec3f, n: vec3f) -> f32 {
  let L = lights[i];
  let t = u32(L.a.x);
  // Luminance (x area for rect lights) is precomputed on the CPU: rect d.w, spot/point d.y, directional d.x.
  if (t == 2u) { return L.d.x * max(dot(n, L.c.xyz), 0.05); }
  let dv = L.a.yzw - p; let d2 = max(dot(dv, dv), 1e-4);
  let ld = dv * inverseSqrt(d2);
  if (t == 0u) {
    let cl = max(dot(-ld, L.c.xyz), 0.0);
    return L.d.w * (cl + 0.05) * (max(dot(n, ld), 0.0) + 0.05) / d2;
  }
  let cone = smoothstep(L.c.w, L.d.w, dot(-ld, L.c.xyz));
  return L.d.y * cone * (max(dot(n, ld), 0.0) + 0.05) / d2;
}

fn offsetP(p: vec3f, n: vec3f) -> vec3f { return p + n * (2e-5 * (1.0 + max(max(abs(p.x), abs(p.y)), abs(p.z)))); }

fn nee(s: Surf, v: vec3f, Lb: Lobes) -> vec3f {
  let nL = P.counts.x;
  if (nL == 0u) { return vec3f(0.0); }
  // Light chosen in proportion to its unshadowed estimate at the point, in one pass over the lights (weighted
  // reservoir sampling: light i replaces the choice with probability w_i / running total; same distribution as
  // the former two-pass inverse-CDF choice, half the light evaluations).
  var tot = 0.0; var k = 0u; var wk = 0.0;
  for (var i = 0u; i < nL; i++) {
    let w = lightWeight(i, s.p, s.n);
    if (w <= 0.0) { continue; }
    tot += w;
    if (rnd() * tot < w) { k = i; wk = w; }
  }
  if (tot <= 0.0 || wk <= 0.0) { return vec3f(0.0); }
  let pk = wk / tot;
  let L = lights[k];
  let t = u32(L.a.x);
  var dir: vec3f; var dist: f32; var Li: vec3f;
  if (t == 0u) {
    let q = L.a.yzw + (2.0 * rnd() - 1.0) * L.d.xyz + (2.0 * rnd() - 1.0) * L.e.xyz;
    let dv = q - s.p; let d2 = dot(dv, dv); dist = sqrt(d2); dir = dv / dist;
    let cl = dot(-dir, L.c.xyz);
    if (cl <= 0.0) { return vec3f(0.0); }
    let area = 4.0 * length(L.d.xyz) * length(L.e.xyz);
    Li = L.b.xyz * area * cl / d2;  // radiance / solid-angle pdf
  } else if (t == 1u) {
    // Emitter of radius d.x (lamp lens): a disc facing the point gives soft shadows; falloff from the centre.
    let dc = L.a.yzw - s.p; let dcl = length(dc);
    let ph = 2.0 * PI * rnd(); let rr = L.d.x * sqrt(rnd());
    let dv = dc + frame(dc / dcl) * vec3f(rr * cos(ph), rr * sin(ph), 0.0);
    dist = length(dv); dir = dv / dist;
    var fall = 1.0 / max(pow(dcl, L.e.w), 0.01);
    if (L.b.w > 0.0) { let r = dcl / L.b.w; fall *= pow(clamp(1.0 - r * r * r * r, 0.0, 1.0), 2.0); }
    Li = L.b.xyz * fall * smoothstep(L.c.w, L.d.w, dot(-dc / dcl, L.c.xyz));
  } else {
    // Sun disc (angular radius widened by cloud): uniform in the cone.
    let ca = cos(P.misc.x);
    let z = 1.0 - rnd() * (1.0 - ca); let ph = 2.0 * PI * rnd(); let st = sqrt(1.0 - z * z);
    dir = frame(L.c.xyz) * vec3f(st * cos(ph), st * sin(ph), z);
    dist = 1e4; Li = L.b.xyz;
  }
  // Rect lights have emitting faces (LED battens): the varnish coat sees those faces by reflection (glossy chains
  // count emitters), so the coat lobe is left out here to count each highlight once.
  let fb = evalBSDFc(s, v, dir, Lb, select(1.0, 0.0, t == 0u && s.ccRough < 0.4));
  if (fb.w <= 0.0 && fb.x + fb.y + fb.z <= 0.0) { return vec3f(0.0); }
  let c = fb.xyz * Li / pk;
  if (max(max(c.x, c.y), c.z) <= 0.0) { return vec3f(0.0); }
  return c * shadow(offsetP(s.p, s.ng), dir, dist * 0.999);
}

var<private> gA: vec3f; var<private> gN: vec3f; var<private> gZ: f32;  // first-hit guides of the current pixel
var<private> probeMode = false;  // irradiance probe: emitters that stand for analytic lights are not counted

// One path from o along d: radiance (scene-linear), first-hit guides added to gA, gN, gZ.
fn radiance(o0: vec3f, d0: vec3f) -> vec3f {
  var o = o0; var d = d0;
  var thr = vec3f(1.0); var col = vec3f(0.0);
  var specPrev = !probeMode; var bounce = 0u; var passes = 0u; var gDone = false;
  loop {
    let h = trace(o, d, INF);
    if (h.tri == 0xffffffffu) { col += thr * P.sky.xyz; if (!gDone) { gA += vec3f(1.0); gN += -d; gZ += 1e3; gDone = true; } break; }
    let s = surface(h, o, d);
    let nv = max(dot(s.n, -d), 1e-4);
    // Window glass (thin dielectric): Fresnel reflection off both faces, the rest passes straight through. No
    // diffuse term (three.js's alpha-blended glass would add a lit haze that real panes do not have).
    if ((s.flags & F_GLASS) != 0u) {
      let fg = min(2.0 * (0.04 + 0.96 * pow(1.0 - nv, 5.0)), 1.0);
      if (!gDone) { gA += vec3f(1.0); gN += s.n; gZ += h.t; gDone = true; }
      if (rnd() < fg) { d = reflect(d, s.n); o = offsetP(s.p, s.ng); }
      else { thr *= mix(vec3f(1.0), s.base, 0.3); o = offsetP(s.p, -s.ng); }
      passes++;
      if (passes > 8u) { break; }
      continue;
    }
    // Alpha coverage (three.js blending) and thin transmission: pass straight through.
    let fr = 0.04 + 0.96 * pow(1.0 - nv, 5.0);
    let pT = s.alpha * s.trans * (1.0 - fr);
    let r = rnd();
    if (s.cull || r > s.alpha || r < pT) {
      if (!s.cull && r < pT) { thr *= s.base; }
      o = offsetP(s.p, -s.ng); passes++;
      if (passes > 8u) { break; }
      continue;
    }
    if (pT > 0.0) { thr /= (1.0 - pT / s.alpha); }
    if (!gDone) {
      let alb = select(mix(s.base, vec3f(0.5), s.metal * 0.5), vec3f(1.0), (s.flags & F_UNLIT) != 0u);
      gA += max(alb, vec3f(0.02)); gN += s.n; gZ += h.t; gDone = true;
    }
    // Emission: seen by the camera, in glossy reflections, and always for emitters that light the room.
    let showEmis = (bounce == 0u && !probeMode) || specPrev || (s.flags & F_LIGHTS) != 0u;
    if ((s.flags & F_UNLIT) != 0u) { if (showEmis) { col += thr * s.base; } break; }
    if (showEmis) { col += thr * s.emis; }
    if (bounce >= P.counts.y) { break; }
    let v = -d;
    let Lb = lobes(s, nv);
    var c = thr * nee(s, v, Lb);
    if (bounce > 0u) { let m = max(max(c.x, c.y), c.z); if (m > P.camFwd.w) { c *= P.camFwd.w / m; } }
    col += c;
    let sm = sampleBSDF(s, v, Lb);
    let fb = evalBSDF(s, v, sm.xyz, Lb);
    if (fb.w <= 1e-8) { break; }
    thr *= fb.xyz / fb.w;
    specPrev = specPrev && sm.w < 0.4;  // only camera-to-glossy chains see small emitters (no caustic fireflies)
    d = sm.xyz; o = offsetP(s.p, s.ng);
    bounce++;
    if (bounce > 2u) {
      let q = clamp(max(max(thr.x, thr.y), thr.z), 0.05, 0.95);
      if (rnd() > q) { break; }
      thr /= q;
    }
  }
  if (!gDone) { gA += vec3f(1.0); gN += -d0; gZ += 1e3; }  // path ended in pass-throughs: guides still defined
  if (bounce > 0u) { let m = max(max(col.x, col.y), col.z); if (m > 4.0 * P.camFwd.w) { col *= 4.0 * P.camFwd.w / m; } }
  return col;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let W = P.size.x; let H = P.size.y;
  if (gid.x >= W || gid.y >= H) { return; }
  let pix = gid.y * W + gid.x;
  // Adaptive pass: pixels whose mean is already known to the threshold are skipped.
  if (P.misc.y > 0.0) {
    let n = gbuf[2u * pix + 1u].w; let a = accum[pix];
    let m = lum(a.xyz) / n;
    let err = sqrt(max(a.w / n - m * m, 0.0) / n) / (m + 0.005);
    if (err < P.misc.y) { return; }
  }
  var sumC = vec3f(0.0); var sumL2 = 0.0;
  gA = vec3f(0.0); gN = vec3f(0.0); gZ = 0.0;
  for (var si = 0u; si < P.size.z; si++) {
    rngState = (pix * 9781u + 1u) ^ ((P.size.w + si) * 6271u + 0x9e3779b9u);
    rnd(); rnd();
    let jx = (f32(gid.x) + rnd()) / f32(W) * 2.0 - 1.0;
    let jy = 1.0 - (f32(gid.y) + rnd()) / f32(H) * 2.0;
    let d = normalize(P.camFwd.xyz + jx * P.camRight.xyz + jy * P.camUp.xyz);
    let col = radiance(P.camPos.xyz + d * (P.camPos.w / dot(d, P.camFwd.xyz)), d);
    sumC += col; sumL2 += lum(col) * lum(col);
  }
  if (P.camUp.w == 0.0) {
    accum[pix] = vec4f(sumC, sumL2);
    gbuf[2u * pix] = vec4f(gA, gZ); gbuf[2u * pix + 1u] = vec4f(gN, f32(P.size.z));
  } else {
    accum[pix] += vec4f(sumC, sumL2);
    gbuf[2u * pix] += vec4f(gA, gZ); gbuf[2u * pix + 1u] += vec4f(gN, f32(P.size.z));  // w: samples of this pixel
  }
}

// Irradiance probe for the rasteriser: incoming radiance at P.camPos along Fibonacci direction i of
// P.size.x, mean of P.size.z paths, into accum[i]. The CPU projects it on spherical harmonics.
@compute @workgroup_size(64)
fn probe(@builtin(global_invocation_id) gid: vec3u) {
  let n = P.size.x; let i = gid.x;
  if (i >= n) { return; }
  probeMode = true;
  let z = 1.0 - (2.0 * f32(i) + 1.0) / f32(n);
  let ph = f32(i) * 2.39996323;
  let st = sqrt(max(0.0, 1.0 - z * z));
  let d = vec3f(st * cos(ph), z, st * sin(ph));
  var c = vec3f(0.0);
  for (var si = 0u; si < P.size.z; si++) {
    rngState = (i * 9781u + 1u) ^ ((P.size.w + si) * 6271u + 0x9e3779b9u);
    rnd();
    c += radiance(P.camPos.xyz, d);
  }
  accum[i] = vec4f(c / f32(P.size.z), 0.0);
}
`;

// Denoiser: prep (demodulate, variance), a-trous iterations, remodulate. Buffers hold vec4 per pixel.
export const DENOISE = COMMON + /* wgsl */ `
struct DN { size: vec4u, sig: vec4f }  // width, height, step, samples; sigma luminance, normal power, depth, final
@group(0) @binding(0) var<uniform> D: DN;
@group(0) @binding(1) var<storage, read> accum: array<vec4f>;
@group(0) @binding(2) var<storage, read> gbuf: array<vec4f>;
@group(0) @binding(3) var<storage, read> src: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> dst: array<vec4f>;

fn lum(c: vec3f) -> f32 { return dot(c, vec3f(0.2126, 0.7152, 0.0722)); }
fn cnt(i: u32) -> f32 { return max(gbuf[2u * i + 1u].w, 1.0); }
fn albedo(i: u32) -> vec3f { return gbuf[2u * i].xyz / cnt(i); }
fn nrm(i: u32) -> vec3f { let v = gbuf[2u * i + 1u].xyz; return v / max(length(v), 1e-6); }

@compute @workgroup_size(8, 8)
fn prep(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= D.size.x || g.y >= D.size.y) { return; }
  let i = g.y * D.size.x + g.x;
  let n = cnt(i);
  let a = accum[i];
  let c = a.xyz / n; let al = max(albedo(i), vec3f(1e-3));
  let l = lum(c);
  let varMean = max(a.w / n - l * l, 0.0) / n;
  let la = max(lum(al), 1e-3);
  dst[i] = vec4f(c / al, varMean / (la * la));
}

@compute @workgroup_size(8, 8)
fn atrous(@builtin(global_invocation_id) g: vec3u) {
  let W = i32(D.size.x); let H = i32(D.size.y);
  if (i32(g.x) >= W || i32(g.y) >= H) { return; }
  let i = g.y * D.size.x + g.x;
  let step = i32(D.size.z);
  let cp = src[i];
  let np = nrm(i); let zp = gbuf[2u * i].w / cnt(i);
  let lp = lum(cp.xyz);
  let sl = D.sig.x * sqrt(max(cp.w, 0.0)) + 1e-4;
  let k = array<f32, 3>(0.375, 0.25, 0.0625);
  var acc = vec3f(0.0); var accV = 0.0; var ws = 0.0;
  for (var dy = -2; dy <= 2; dy++) {
    for (var dx = -2; dx <= 2; dx++) {
      let x = i32(g.x) + dx * step; let y = i32(g.y) + dy * step;
      if (x < 0 || y < 0 || x >= W || y >= H) { continue; }
      let j = u32(y * W + x);
      let cq = src[j];
      let nq = nrm(j); let zq = gbuf[2u * j].w / cnt(j);
      let wn = pow(max(dot(np, nq), 0.0), D.sig.y);
      let wz = exp(-abs(zp - zq) / (D.sig.z * zp * f32(step) + 1e-4));
      // Edge stop on the larger of the two pixels' noise: an outlier (a dark pixel that missed a highlight) is
      // as uncertain as its neighbours and gets averaged in, instead of surviving as salt-and-pepper noise.
      let wl = exp(-abs(lp - lum(cq.xyz)) / max(sl, D.sig.x * sqrt(max(cq.w, 0.0)) + 1e-4));
      let w = k[abs(dx)] * k[abs(dy)] * wn * wz * wl;
      acc += w * cq.xyz; accV += w * w * cq.w; ws += w;
    }
  }
  dst[i] = vec4f(acc / max(ws, 1e-8), accV / max(ws * ws, 1e-16));
}

`;

// Last stage: remodulated (or raw mean) scene-linear colour into the half-float texture three.js reads.
export const FINAL = COMMON + /* wgsl */ `
struct DN { size: vec4u, sig: vec4f }  // sig.w = 1 when the reader samples with y up
@group(0) @binding(0) var<uniform> D: DN;
@group(0) @binding(1) var<storage, read> accum: array<vec4f>;
@group(0) @binding(2) var<storage, read> gbuf: array<vec4f>;
@group(0) @binding(3) var<storage, read> src: array<vec4f>;
@group(0) @binding(4) var outTex: texture_storage_2d<rgba16float, write>;

fn put(g: vec3u, c: vec3f) {
  let y = select(g.y, D.size.y - 1u - g.y, D.sig.w > 0.5);
  textureStore(outTex, vec2i(i32(g.x), i32(y)), vec4f(min(c, vec3f(60000.0)), 1.0));
}

@compute @workgroup_size(8, 8)
fn remod(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= D.size.x || g.y >= D.size.y) { return; }
  let i = g.y * D.size.x + g.x;
  put(g, src[i].xyz * max(gbuf[2u * i].xyz / max(gbuf[2u * i + 1u].w, 1.0), vec3f(1e-3)));
}

@compute @workgroup_size(8, 8)
fn raw(@builtin(global_invocation_id) g: vec3u) {  // no denoising: mean colour
  if (g.x >= D.size.x || g.y >= D.size.y) { return; }
  let i = g.y * D.size.x + g.x;
  put(g, accum[i].xyz / max(gbuf[2u * i + 1u].w, 1.0));
}
`;
