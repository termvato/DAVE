// WebGPU path tracer for the cell (selected with the `renderer` param = 1). It shares three.js's GPU device and
// reads the three.js scene as is: meshes, materials (MeshStandard / MeshPhysical / MeshBasic node materials) and
// lights. Output: scene-linear HDR in `this.hdr` (a three.js StorageTexture) that sim.js feeds to the camera model.
//
// Geometry: one bottom-level BVH (binned SAH) over every static triangle in world space, built when the static
// set changes (background switch, invalidate()); one BVH per moving mesh (robot links, gripper, parts) in its own
// frame; a top-level BVH over the instances rebuilt on the CPU every frame (about 100 boxes, well under 1 ms).
// Materials: colour, map, roughness, metalness, clearcoat, emissive, opacity, transmission, sheen. A colorNode or
// emissiveNode (TSL) is baked once per material into a texture in uv space by three.js itself, so any node
// graph (tints, uv scaling, world-position masks) is reproduced. Normal and roughness maps are not used.
import * as THREE from 'three/webgpu';
import { vec4, vec3, float, uv, uniform, mix, step, clamp } from 'three/tsl';
import { buildBVH } from './bvh.js';
import { TRACE, DENOISE, FINAL } from './shaders.js';

const LAYER = 2048;          // texture array layer size (px); maps are resampled to it
const EMIT_SCALE = 8;        // baked emission is stored divided by this (rgba8)
const EMIT_LIGHTS_MAX = 2.0; // emitters up to this radiance light the scene; brighter ones (LED tubes) are only
                             // seen directly and in glossy reflections, their light comes from the analytic lights
const SPOT_RADIUS = 0.04;   // m, emitter radius of spot and point lights (track spot lens) unless light.userData.radius
const F = { DOUBLE: 1, UNLIT: 2, ALPHAMAP: 4, LIGHTS: 8, CLAMP: 16, EMCLAMP: 32, BACK: 64, GLASS: 128 };
const MAT_VEC4 = 8, LIGHT_VEC4 = 5, INST_VEC4 = 7, MAX_LIGHTS = 256;

const srgbEncode = (c) => mix(c.mul(12.92), c.pow(1 / 2.4).mul(1.055).sub(0.055), step(0.0031308, c));

export class PathTracer {
  constructor(sim, width, height) {
    this.sim = sim;
    this.renderer = sim.renderer;
    this.device = sim.renderer.backend.device;
    this.W = width; this.H = height;
    this.samples = 0;
    this.seed = 0;
    this.dirty = true;     // static geometry, materials and textures need extracting
    this.staticOnly = false;  // true: rays see the static geometry only (bakes for the fast renderer, src/fast/)
    this.stats = {};
    this.hdr = new THREE.StorageTexture(width, height);
    this.hdr.type = THREE.HalfFloatType;
    this.hdr.format = THREE.RGBAFormat;
    this.hdr.colorSpace = THREE.NoColorSpace;
    this.hdr.generateMipmaps = false;
    this.hdr.minFilter = THREE.LinearFilter;
    this.renderer.initTexture(this.hdr);
    this.initPipelines();
  }

  invalidate() { this.dirty = true; }

  initPipelines() {
    const d = this.device;
    const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
    this.params = d.createBuffer({ size: 128, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const n = this.W * this.H;
    this.accum = d.createBuffer({ size: 16 * n, usage: S | GPUBufferUsage.COPY_SRC });
    this.gbuf = d.createBuffer({ size: 32 * n, usage: S });
    this.ping = d.createBuffer({ size: 16 * n, usage: S });
    this.pong = d.createBuffer({ size: 16 * n, usage: S });
    this.dnParams = [0, 1, 2, 3, 4, 5, 6, 7].map(() => d.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }));
    this.sampler = d.createSampler({ addressModeU: 'repeat', addressModeV: 'repeat', magFilter: 'linear', minFilter: 'linear' });
    const mod = (code) => {
      const m = d.createShaderModule({ code });
      m.getCompilationInfo().then((info) => { for (const e of info.messages) if (e.type === 'error') console.error(`WGSL ${e.lineNum}:${e.linePos} ${e.message}`); });
      return m;
    };
    const trace = mod(TRACE);
    this.tracePipe = d.createComputePipeline({ layout: 'auto', compute: { module: trace, entryPoint: 'main' } });
    this.probePipe = d.createComputePipeline({ layout: 'auto', compute: { module: trace, entryPoint: 'probe' } });
    const dn = mod(DENOISE), fin = mod(FINAL);
    this.dnPipes = Object.fromEntries(['prep', 'atrous'].map((e) => [e, d.createComputePipeline({ layout: 'auto', compute: { module: dn, entryPoint: e } })]));
    for (const e of ['remod', 'raw']) this.dnPipes[e] = d.createComputePipeline({ layout: 'auto', compute: { module: fin, entryPoint: e } });
  }

  // ---------- scene extraction ----------

  isDynamic(o) {
    const moving = this.movingBodies ??= new Set(this.sim.states.bodies.map(String));
    for (let p = o; p; p = p.parent) {
      if (p === this.sim.robotRoot) return true;
      for (const [id, g] of Object.entries(this.sim.bodies)) if (g === p && moving.has(id)) return true;
    }
    return false;
  }

  visibleMeshes() {
    const out = [];
    const skip = this.sim.splat?.object;
    const walk = (o) => {
      if (!o.visible || o === skip || o.userData.rasterOnly) return;  // rasterOnly: the rasterisers' merged copy of the static meshes
      if (o.isMesh && o.geometry?.attributes?.position) out.push(o);
      for (const c of o.children) walk(c);
    };
    walk(this.sim.scene);
    return out;
  }

  rebuild() {
    const t0 = performance.now();
    this.sim.scene.updateMatrixWorld(true);
    const meshes = this.visibleMeshes();
    this.textures = new Map();   // key -> layer
    this.texJobs = [];           // { layer, kind: 'image' | 'bake', ... }
    this.materials = [];
    this.matIndex = new Map();
    const stat = { pos: [], attr: [], mat: [] };
    const blasList = [];         // { nodes, tris, attrs, root bounds, mesh, instanceMatrix }
    for (const mesh of meshes) {
      const dyn = this.isDynamic(mesh);
      const count = mesh.isInstancedMesh ? mesh.count : 1;
      if (dyn) {
        const g = this.triangles(mesh, null);
        if (!g.mat.length) continue;  // nothing drawn (hidden material)
        const b = this.blas(g);
        for (let k = 0; k < count; k++) blasList.push({ ...b, mesh, k });
      } else {
        for (let k = 0; k < count; k++) {
          const m = mesh.matrixWorld.clone();
          if (mesh.isInstancedMesh) { const mi = new THREE.Matrix4(); mesh.getMatrixAt(k, mi); m.multiply(mi); }
          const g = this.triangles(mesh, m);
          stat.pos.push(g.pos); stat.attr.push(g.attr); stat.mat.push(g.mat);
        }
      }
    }
    const cat = (arrs) => { const n = arrs.reduce((a, b) => a + b.length, 0); const o = new Float32Array(n); let i = 0; for (const a of arrs) { o.set(a, i); i += a.length; } return o; };
    const catU = (arrs) => { const n = arrs.reduce((a, b) => a + b.length, 0); const o = new Uint32Array(n); let i = 0; for (const a of arrs) { o.set(a, i); i += a.length; } return o; };
    const staticB = this.blas({ pos: cat(stat.pos), attr: cat(stat.attr), mat: catU(stat.mat) });
    const all = [{ ...staticB, mesh: null, k: 0 }, ...blasList];
    // Concatenate every BLAS into the shared node and triangle buffers.
    let nNodes = 0, nTris = 0;
    for (const b of all) { b.nodeBase = nNodes; b.triBase = nTris; nNodes += b.nodeCount; nTris += b.triCount; }
    const nodes = new Float32Array(8 * nNodes), tris = new Float32Array(12 * nTris), attrs = new Float32Array(16 * nTris);
    const seen = new Set();
    for (const b of all) {
      if (seen.has(b.nodes)) { const first = all.find((x) => x.nodes === b.nodes); b.nodeBase = first.nodeBase; b.triBase = first.triBase; continue; }
      seen.add(b.nodes);
      nodes.set(new Float32Array(b.nodes), 8 * b.nodeBase);
      tris.set(b.tris, 12 * b.triBase);
      attrs.set(b.attrs, 16 * b.triBase);
    }
    this.instances = all;
    const d = this.device;
    const buf = (data) => { const g = d.createBuffer({ size: Math.max(16, data.byteLength), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }); d.queue.writeBuffer(g, 0, data); return g; };
    for (const k of ['nodeBuf', 'triBuf', 'attrBuf', 'instBuf', 'tlasBuf', 'matBuf', 'lightBuf']) this[k]?.destroy();
    this.nodeBuf = buf(nodes); this.triBuf = buf(tris); this.attrBuf = buf(attrs);
    this.instBuf = d.createBuffer({ size: 16 * INST_VEC4 * all.length, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.tlasBuf = d.createBuffer({ size: 32 * 2 * all.length, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.lightBuf = d.createBuffer({ size: 16 * LIGHT_VEC4 * MAX_LIGHTS, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.stats.triangles = nTris;
    this.stats.staticTriangles = staticB.triCount;
    this.stats.instances = all.length;
    this.stats.buildMs = Math.round(performance.now() - t0);
    this.staticMeshes = meshes;
  }

  // Triangles of a mesh: world space if `m` is given, else the mesh's own frame. Returns pos (9 per tri),
  // attr (16 per tri: normals and uvs packed for the shader), mat (material index per tri).
  triangles(mesh, m) {
    const geo = mesh.geometry;
    const P = geo.attributes.position, N = geo.attributes.normal, U = geo.attributes.uv;
    const idx = geo.index;
    const nTri = (idx ? idx.count : P.count) / 3;
    const groups = geo.groups.length ? geo.groups : [{ start: 0, count: idx ? idx.count : P.count, materialIndex: 0 }];
    const nm = m ? new THREE.Matrix3().getNormalMatrix(m) : null;
    // three.js flips the front face of mirrored meshes (negative determinant); keep the same faces visible.
    const flip = (m ?? mesh.matrixWorld).determinant() < 0;
    const order = flip ? [0, 2, 1] : [0, 1, 2];
    const pos = new Float32Array(9 * nTri), attr = new Float32Array(16 * nTri), mat = new Uint32Array(nTri);
    const v = new THREE.Vector3(), n = new THREE.Vector3(), fn = new THREE.Vector3();
    let t = 0;
    for (const gr of groups) {
      const material = Array.isArray(mesh.material) ? mesh.material[gr.materialIndex] : mesh.material;
      if (!material || !material.visible) continue;
      const mi = this.materialIndex(material, mesh);
      const end = Math.min(gr.start + gr.count, idx ? idx.count : P.count);
      for (let s = gr.start; s + 2 < end; s += 3, t++) {
        mat[t] = mi;
        if (!N) {  // no vertex normals (e.g. unlit billboards): the face normal
          const ia = idx ? idx.getX(s) : s, ib = idx ? idx.getX(s + 1) : s + 1, ic = idx ? idx.getX(s + 2) : s + 2;
          const a = new THREE.Vector3().fromBufferAttribute(P, ia), b = new THREE.Vector3().fromBufferAttribute(P, ib);
          fn.fromBufferAttribute(P, ic).sub(a).cross(b.sub(a)).negate().normalize();
        }
        for (let c = 0; c < 3; c++) {
          const i = idx ? idx.getX(s + order[c]) : s + order[c];
          v.fromBufferAttribute(P, i); if (m) v.applyMatrix4(m);
          if (N) n.fromBufferAttribute(N, i); else n.copy(fn);
          if (nm) n.applyMatrix3(nm).normalize();
          pos[9 * t + 3 * c] = v.x; pos[9 * t + 3 * c + 1] = v.y; pos[9 * t + 3 * c + 2] = v.z;
          const u0 = U ? U.getX(i) : 0, u1 = U ? U.getY(i) : 0;
          // attr: [n0, u0.x] [n1, u0.y] [n2, u1.x] [u1.y, u2.x, u2.y, 0]
          attr[16 * t + 4 * c] = n.x; attr[16 * t + 4 * c + 1] = n.y; attr[16 * t + 4 * c + 2] = n.z;
          if (c === 0) { attr[16 * t + 3] = u0; attr[16 * t + 7] = u1; }
          if (c === 1) { attr[16 * t + 11] = u0; attr[16 * t + 12] = u1; }
          if (c === 2) { attr[16 * t + 13] = u0; attr[16 * t + 14] = u1; }
        }
      }
    }
    return { pos: pos.subarray(0, 9 * t), attr: attr.subarray(0, 16 * t), mat: mat.subarray(0, t) };
  }

  blas({ pos, attr, mat }) {
    const n = pos.length / 9;
    if (n === 0) throw new Error('path tracer: empty triangle set');
    const lo = new Float32Array(3 * n), hi = new Float32Array(3 * n);
    for (let t = 0; t < n; t++) for (let a = 0; a < 3; a++) {
      const x0 = pos[9 * t + a], x1 = pos[9 * t + 3 + a], x2 = pos[9 * t + 6 + a];
      lo[3 * t + a] = Math.min(x0, x1, x2); hi[3 * t + a] = Math.max(x0, x1, x2);
    }
    const bvh = buildBVH(lo, hi);
    const tris = new Float32Array(12 * n), attrs = new Float32Array(16 * n);
    const tu = new Uint32Array(tris.buffer);
    for (let k = 0; k < n; k++) {
      const t = bvh.order[k];
      const p = 9 * t;
      tris[12 * k] = pos[p]; tris[12 * k + 1] = pos[p + 1]; tris[12 * k + 2] = pos[p + 2]; tu[12 * k + 3] = mat[t];
      for (let a = 0; a < 3; a++) { tris[12 * k + 4 + a] = pos[p + 3 + a] - pos[p + a]; tris[12 * k + 8 + a] = pos[p + 6 + a] - pos[p + a]; }
      attrs.set(attr.subarray(16 * t, 16 * t + 16), 16 * k);
    }
    const root = new Float32Array(bvh.nodes, 0, 8);
    return { nodes: bvh.nodes, nodeCount: bvh.count, tris, attrs, triCount: n,
      box: new THREE.Box3(new THREE.Vector3(root[0], root[1], root[2]), new THREE.Vector3(root[4], root[5], root[6])) };
  }

  // ---------- materials and textures ----------

  layerFor(key, job) {
    if (!this.textures.has(key)) { this.textures.set(key, this.textures.size); this.texJobs.push({ layer: this.textures.size - 1, ...job }); }
    return this.textures.get(key);
  }

  uvBox(geo) {
    const U = geo.attributes.uv;
    if (!U) return [0, 0, 1, 1];
    let a = Infinity, b = Infinity, c = -Infinity, d = -Infinity;
    for (let i = 0; i < U.count; i++) { const x = U.getX(i), y = U.getY(i); a = Math.min(a, x); b = Math.min(b, y); c = Math.max(c, x); d = Math.max(d, y); }
    if (c - a < 1e-6) c = a + 1; if (d - b < 1e-6) d = b + 1;
    return [a, b, c, d];
  }

  materialIndex(material, mesh) {
    const nodeMat = material.colorNode || material.emissiveNode;
    const key = nodeMat ? `${material.uuid}|${this.uvBox(mesh.geometry).join(',')}` : material.uuid;
    if (this.matIndex.has(key)) return this.matIndex.get(key);
    const i = this.materials.length;
    this.matIndex.set(key, i);
    this.materials.push({ material, mesh, key });
    return i;
  }

  // 8 vec4 per material (layout in shaders.js, struct Mat).
  packMaterials() {
    const out = new Float32Array(4 * MAT_VEC4 * this.materials.length);
    const ident = [1, 0, 0, 0, 1, 0];
    this.materials.forEach(({ material: m, mesh }, i) => {
      const o = 4 * MAT_VEC4 * i;
      const unlit = m.isMeshBasicMaterial;
      let flags = 0;
      if (unlit) flags |= F.UNLIT;
      if (m.side === THREE.DoubleSide) flags |= F.DOUBLE;
      if (m.side === THREE.BackSide) flags |= F.BACK;
      // Clear glass: a smooth, non-metal, mostly transparent surface (venue/shell.js window panes).
      if (!unlit && m.transparent && m.opacity < 0.5 && (m.roughness ?? 1) < 0.15 && !(m.metalness > 0)) flags |= F.GLASS;
      let base = m.color ? [m.color.r, m.color.g, m.color.b] : [1, 1, 1];
      let mapLayer = -1, mapT = ident, emLayer = -1, emT = ident;
      const uvb = this.uvBox(mesh.geometry);
      const bakeT = [1 / (uvb[2] - uvb[0]), 0, -uvb[0] / (uvb[2] - uvb[0]), 0, 1 / (uvb[3] - uvb[1]), -uvb[1] / (uvb[3] - uvb[1])];
      if (m.colorNode) {
        mapLayer = this.layerFor(`${m.uuid}|c|${uvb}`, { kind: 'bake', node: m.colorNode, mesh, uvb, scale: unlit ? EMIT_SCALE : 1 });
        mapT = bakeT; flags |= F.CLAMP;
        base = unlit ? [EMIT_SCALE, EMIT_SCALE, EMIT_SCALE] : [1, 1, 1];
      } else if (m.map?.image) {
        mapLayer = this.layerFor(m.map.uuid, { kind: 'image', texture: m.map });
        m.map.updateMatrix();
        const e = m.map.matrix.elements;
        mapT = [e[0], e[3], e[6], e[1], e[4], e[7]];
        if (m.map.wrapS === THREE.ClampToEdgeWrapping) flags |= F.CLAMP;
        if (m.transparent || m.alphaTest > 0 || m.alphaHash) flags |= F.ALPHAMAP;  // hashed alpha cut-outs (leaf cards) too
      }
      let emis = m.emissive ? [0, 1, 2].map((k) => [m.emissive.r, m.emissive.g, m.emissive.b][k] * (m.emissiveIntensity ?? 1)) : [0, 0, 0];
      if (m.emissiveNode) {
        emLayer = this.layerFor(`${m.uuid}|e|${uvb}`, { kind: 'bake', node: m.emissiveNode, mesh, uvb, scale: EMIT_SCALE });
        emT = bakeT; flags |= F.EMCLAMP; emis = [EMIT_SCALE, EMIT_SCALE, EMIT_SCALE];
      } else if (m.emissiveMap?.image) {
        emLayer = this.layerFor(m.emissiveMap.uuid, { kind: 'image', texture: m.emissiveMap });
        m.emissiveMap.updateMatrix();
        const e = m.emissiveMap.matrix.elements;
        emT = [e[0], e[3], e[6], e[1], e[4], e[7]];
      }
      // Baked (node) emitters are large surfaces (exterior view, room scans): they always light the scene.
      const emisLevel = (m.colorNode && unlit) || m.emissiveNode ? 0 : unlit ? Math.max(...base) : Math.max(...emis);
      if (emisLevel <= EMIT_LIGHTS_MAX) flags |= F.LIGHTS;
      const opacity = m.transparent ? m.opacity : 1;
      out.set([...base, opacity, ...emis, unlit ? 1 : m.roughness ?? 1,
        unlit ? 0 : m.metalness ?? 0, m.clearcoat ?? 0, m.clearcoatRoughness ?? 0, m.transmission ?? 0,
        mapLayer, emLayer, flags, m.sheen ?? 0,
        mapT[0], mapT[1], mapT[2], 0, mapT[3], mapT[4], mapT[5], 0,
        emT[0], emT[1], emT[2], 0, emT[3], emT[4], emT[5], 0], o);
    });
    return out;
  }

  // Fill the texture array: images resampled to LAYER x LAYER (flipped like three.js does on upload), node
  // materials baked in uv space with three.js (sRGB-encoded rgba8, emission divided by EMIT_SCALE).
  async fillTextures() {
    const d = this.device;
    const layers = Math.max(1, this.texJobs.length);
    if (!this.texArray || this.texArray.depthOrArrayLayers !== layers) {
      this.texArray?.destroy();
      this.texArray = d.createTexture({ size: [LAYER, LAYER, layers], format: 'rgba8unorm',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT });
      this.layerKeys = new Array(layers).fill(null);
    }
    // A layer is uploaded only when its texture (uuid, version) changed: setParams invalidates the path tracer on
    // every slider move and batch variation, and redrawing every 2048^2 layer took most of the rebuild.
    const t0 = performance.now();
    const canvas = new OffscreenCanvas(LAYER, LAYER);
    const ctx = canvas.getContext('2d');
    for (const job of this.texJobs) {
      if (job.kind !== 'image') continue;
      const lk = `${job.texture.uuid}:${job.texture.version}:${job.texture.flipY}`;
      if (this.layerKeys[job.layer] === lk) continue;
      this.layerKeys[job.layer] = lk;
      const img = job.texture.image;
      if (img instanceof HTMLImageElement && !img.complete) await img.decode();
      ctx.save();
      ctx.clearRect(0, 0, LAYER, LAYER);
      if (job.texture.flipY) { ctx.translate(0, LAYER); ctx.scale(1, -1); }
      ctx.drawImage(img, 0, 0, LAYER, LAYER);
      ctx.restore();
      d.queue.copyExternalImageToTexture({ source: canvas }, { texture: this.texArray, origin: [0, 0, job.layer] }, [LAYER, LAYER]);
    }
    const t1 = performance.now();
    const bakes = this.texJobs.filter((j) => j.kind === 'bake');
    if (bakes.length) await this.bake(bakes);
    for (const j of bakes) this.layerKeys[j.layer] = null;  // baked layers hold node-graph output: redone each time
    this.stats.texUploadMs = Math.round(t1 - t0);
    this.stats.bakeMs = Math.round(performance.now() - t1);
  }

  async bake(jobs) {
    const r = this.renderer;
    if (!this.bakeRT) {
      this.bakeRT = new THREE.RenderTarget(LAYER, LAYER, { type: THREE.UnsignedByteType, depthBuffer: false });
      this.bakeScene = new THREE.Scene();
      this.bakeCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
      this.bakeShift = uniform(new THREE.Vector2());
      this.bakeBox = uniform(new THREE.Vector4());
    }
    // Wait for every texture the node graphs sample (loaders that were not awaited).
    await Promise.all(jobs.map(async (j) => {
      const imgs = [];
      j.node.traverse?.((n) => { const img = n.value?.image; if (img instanceof HTMLImageElement) imgs.push(img); });
      await Promise.all(imgs.map((im) => (im.complete && im.naturalWidth ? null : new Promise((ok, err) => { im.addEventListener('load', ok, { once: true }); im.addEventListener('error', () => err(new Error(`texture ${im.src} failed`)), { once: true }); }))));
    }));
    const prevTarget = r.getRenderTarget();
    const prevClear = r.getClearColor(new THREE.Color()), prevAlpha = r.getClearAlpha();
    for (const j of jobs) {
      const b = this.bakeBox;
      const uvT = uv().sub(b.xy).div(b.zw.sub(b.xy));
      const m = new THREE.MeshBasicNodeMaterial({ side: THREE.DoubleSide, depthTest: false, depthWrite: false });
      m.vertexNode = vec4(uvT.x.mul(2).sub(1).add(this.bakeShift.x), float(1).sub(uvT.y.mul(2)).add(this.bakeShift.y), 0, 1);
      m.colorNode = vec4(srgbEncode(clamp(vec3(j.node).div(j.scale), 0, 1)), 1);
      m.toneMapped = false;
      const mesh = new THREE.Mesh(j.mesh.geometry, m);
      mesh.matrixAutoUpdate = false;
      mesh.matrix.copy(j.mesh.matrixWorld);
      mesh.matrixWorld.copy(j.mesh.matrixWorld);
      mesh.frustumCulled = false;
      this.bakeScene.add(mesh);
      b.value.set(...j.uvb);
      r.setRenderTarget(this.bakeRT);
      r.setClearColor(0x000000, 1);
      r.clear();
      // Dilate: shifted copies first (2 px), the exact one last, so bilinear lookups at uv seams find colour.
      for (const [dx, dy] of [[-2, 0], [2, 0], [0, -2], [0, 2], [-2, -2], [2, 2], [-2, 2], [2, -2], [0, 0]]) {
        this.bakeShift.value.set((2 * dx) / LAYER, (2 * dy) / LAYER);
        r.render(this.bakeScene, this.bakeCam);
      }
      this.bakeScene.remove(mesh);
      m.dispose();
      const src = r.backend.get(this.bakeRT.texture).texture;
      const enc = this.device.createCommandEncoder();
      enc.copyTextureToTexture({ texture: src }, { texture: this.texArray, origin: [0, 0, j.layer] }, [LAYER, LAYER, 1]);
      this.device.queue.submit([enc.finish()]);
    }
    r.setRenderTarget(prevTarget);
    r.setClearColor(prevClear, prevAlpha);
  }

  // ---------- per frame ----------

  lightsData() {
    const out = new Float32Array(4 * LIGHT_VEC4 * MAX_LIGHTS);
    let n = 0;
    const p = new THREE.Vector3(), q = new THREE.Vector3(), x = new THREE.Vector3(), y = new THREE.Vector3(), z = new THREE.Vector3();
    const visible = (o) => { for (let a = o; a; a = a.parent) if (!a.visible) return false; return true; };
    const lum = (c) => 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
    const rects = [];
    const push = (row) => {
      if (n >= MAX_LIGHTS) throw new Error(`path tracer: more than ${MAX_LIGHTS} lights`);
      out.set(row, 4 * LIGHT_VEC4 * n++);
    };
    this.sim.scene.traverse((l) => {
      if (!l.isLight || l.isHemisphereLight || l.isAmbientLight || l.isLightProbe || !(l.intensity > 0) || !visible(l)) return;
      const c = [l.color.r * l.intensity, l.color.g * l.intensity, l.color.b * l.intensity];
      p.setFromMatrixPosition(l.matrixWorld);
      if (l.isRectAreaLight) {
        l.matrixWorld.extractBasis(x, y, z);
        const sx = x.length(), sy = y.length();
        rects.push({ p: p.clone(), n: z.clone().normalize().negate(), hx: x.clone().normalize().multiplyScalar(0.5 * l.width * sx),
          hy: y.clone().normalize().multiplyScalar(0.5 * l.height * sy), c });
      } else if (l.isSpotLight || l.isPointLight) {
        let axis = [0, -1, 0], cosO = -2, cosI = -1;
        if (l.isSpotLight) {
          q.setFromMatrixPosition(l.target.matrixWorld);
          axis = q.sub(p).normalize().toArray();
          cosO = Math.cos(l.angle); cosI = Math.cos(l.angle * (1 - l.penumbra));
        }
        // d.y: luminance of the intensity, precomputed for the light choice (lightWeight)
        push([1, p.x, p.y, p.z, ...c, l.distance, ...axis, cosO, l.userData.radius ?? SPOT_RADIUS, lum(c), 0, cosI, 0, 0, 0, l.decay]);
      } else if (l.isDirectionalLight) {
        q.setFromMatrixPosition(l.target.matrixWorld);
        push([2, p.x, p.y, p.z, ...c, 0, ...p.clone().sub(q).normalize().toArray(), 0, lum(c), 0, 0, 0, 0, 0, 0, 0]);  // d.x: luminance
      }
    });
    // Rect lights in a row (LED battens of one track: same colour, normal and width, on one line, gaps under
    // 0.35 m) become one light with the same emitted power (radiance x area / merged area). The light choice loops
    // over every light at every path vertex, so fewer lights is a direct saving (64 ceiling fittings -> about half);
    // the fittings' emissive faces stay separate, so what the cameras and the glossy reflections see is unchanged.
    const key = (r) => {
      const u = r.hy.clone().normalize();
      const line = r.p.clone().addScaledVector(u, -r.p.dot(u));  // which line (track) the light sits on
      return [...r.c, ...r.n.toArray(), r.hx.length(), ...u.toArray().map(Math.abs), ...line.toArray().map((v) => v * 0.1)]
        .map((v) => Math.round(v * 1000) || 0).join();  // || 0: -0 and 0 alike; line to 1 cm
    };
    const groups = new Map();
    let merged = 0;
    for (const r of rects) { const k = key(r); if (!groups.has(k)) groups.set(k, []); groups.get(k).push(r); }
    for (const g of groups.values()) {
      const u = g[0].hy.clone().normalize();
      g.sort((a, b) => a.p.dot(u) - b.p.dot(u));
      let run = [g[0]];
      const flush = () => {
        const a = run[0], b = run[run.length - 1];
        const lo = a.p.dot(u) - a.hy.length(), hi = b.p.dot(u) + b.hy.length();
        const centre = a.p.clone().addScaledVector(u, (lo + hi) / 2 - a.p.dot(u));
        const hy = u.clone().multiplyScalar((hi - lo) / 2);
        const scale = run.reduce((s, r) => s + r.hy.length(), 0) / hy.length();  // emitting length / merged length
        const c = a.c.map((v) => v * scale);
        const area = 4 * a.hx.length() * hy.length();
        // d.w: luminance x area, precomputed for the light choice
        push([0, centre.x, centre.y, centre.z, ...c, 0, ...a.n.toArray(), 0, ...a.hx.toArray(), lum(c) * area, ...hy.toArray(), 0]);
        merged++;
      };
      for (const r of g.slice(1)) {
        const prev = run[run.length - 1];
        const off = r.p.clone().sub(prev.p);
        const gap = off.dot(u) - prev.hy.length() - r.hy.length();
        if (gap < 0.35 && off.clone().addScaledVector(u, -off.dot(u)).length() < 0.01) run.push(r);
        else { flush(); run = [r]; }
      }
      flush();
    }
    this.stats.rectLights = `${rects.length} -> ${merged}`;
    return { data: out, count: n };
  }

  // World matrices of the dynamic instances (static geometry is in world space already), for change detection.
  instanceMatrices() {
    const all = this.staticOnly ? this.instances.slice(0, 1) : this.instances;
    const out = new Float32Array(16 * all.length);
    const m = new THREE.Matrix4(), mi = new THREE.Matrix4();
    all.forEach((b, i) => {
      if (!b.mesh) return;
      m.copy(b.mesh.matrixWorld);
      if (b.mesh.isInstancedMesh) { b.mesh.getMatrixAt(b.k, mi); m.multiply(mi); }
      out.set(m.elements, 16 * i);
    });
    return out;
  }

  updateInstances() {
    const all = this.staticOnly ? this.instances.slice(0, 1) : this.instances;  // instance 0 is the static set
    const data = new Float32Array(4 * INST_VEC4 * all.length);
    const du = new Uint32Array(data.buffer);
    const lo = new Float32Array(3 * all.length), hi = new Float32Array(3 * all.length);
    const m = new THREE.Matrix4(), mi = new THREE.Matrix4(), inv = new THREE.Matrix4(), box = new THREE.Box3();
    const rows = all.map((b) => {
      if (b.mesh) { m.copy(b.mesh.matrixWorld); if (b.mesh.isInstancedMesh) { b.mesh.getMatrixAt(b.k, mi); m.multiply(mi); } } else m.identity();
      inv.copy(m).invert();
      box.copy(b.box).applyMatrix4(m);
      const e = inv.elements, f = m.elements;  // column-major
      return { w: [e[0], e[4], e[8], e[12], e[1], e[5], e[9], e[13], e[2], e[6], e[10], e[14]],
        l: [f[0], f[4], f[8], f[12], f[1], f[5], f[9], f[13], f[2], f[6], f[10], f[14]], box: box.clone(), b };
    });
    rows.forEach((r, i) => { lo.set(r.box.min.toArray(), 3 * i); hi.set(r.box.max.toArray(), 3 * i); });
    const tl = buildBVH(lo, hi, 1);
    tl.order.forEach((src, k) => {
      const r = rows[src], o = 4 * INST_VEC4 * k;
      data.set([...r.w, ...r.l], o);
      du[o + 24] = r.b.nodeBase; du[o + 25] = r.b.triBase;
    });
    return { inst: data, tlas: new Float32Array(tl.nodes) };
  }

  writeParams(cam, sampleIndex, adaptive = 0) {
    const e = cam.matrixWorld.elements;
    const ty = Math.tan((cam.fov * Math.PI) / 360) / cam.zoom, tx = ty * cam.aspect;
    const right = new THREE.Vector3(e[0], e[1], e[2]).normalize(), up = new THREE.Vector3(e[4], e[5], e[6]).normalize();
    const fwd = new THREE.Vector3(-e[8], -e[9], -e[10]).normalize();
    const f = new Float32Array(32), u = new Uint32Array(f.buffer);
    const p = this.sim.params;
    f.set([e[12], e[13], e[14], cam.near, right.x * tx, right.y * tx, right.z * tx, 0, up.x * ty, up.y * ty, up.z * ty, sampleIndex,
      fwd.x, fwd.y, fwd.z, p.ptClamp], 0);
    u.set([this.W, this.H, 1, this.seed + sampleIndex * 7919, this.lightCount, p.ptBounces, this.texJobs.length, this.instances.length - 1], 16);
    // Rays that leave the model (gaps in the shell) see the rasteriser's background colour, not a bright sky:
    // the real room is closed and its windows are modelled (exterior view).
    const bg = this.sim.scene.background;
    f.set([bg.r, bg.g, bg.b, EMIT_LIGHTS_MAX, (0.27 + 2.0 * p.cloud) * Math.PI / 180, adaptive, 0, 0], 24);
    this.device.queue.writeBuffer(this.params, 0, f);
  }

  // Prepare a frame: rebuild if needed, upload instances, lights, materials; returns whether the image changed.
  async prepare(cam) {
    if (this.dirty) {
      // Geometry is rebuilt only when the set of visible meshes changes; materials and bakes every time.
      this.sim.scene.updateMatrixWorld(true);
      const sig = this.visibleMeshes().map((m) => m.uuid).join();
      if (sig !== this.signature) { this.rebuild(); this.signature = sig; }
      const mats = this.packMaterials();
      this.matBuf?.destroy();
      this.matBuf = this.device.createBuffer({ size: Math.max(16, mats.byteLength), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      this.device.queue.writeBuffer(this.matBuf, 0, mats);
      await this.fillTextures();
      this.bind = null;
      this.dirty = false;
      this.lastKey = null;
      this.lastMats = null;  // buffers may be new: upload the instances again
    }
    this.sim.scene.updateMatrixWorld(true);
    // Per frame, only what changed is rebuilt and uploaded: the instance matrices are compared before the top-level
    // BVH is rebuilt (an orbiting viewer camera moves nothing), and change detection compares numbers, not strings.
    const mats = this.instanceMatrices();
    const same = (a, b) => { if (!a || a.length !== b.length) return false; for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false; return true; };
    const instChanged = !same(this.lastMats, mats);
    if (instChanged) {
      const { inst, tlas } = this.updateInstances();
      this.device.queue.writeBuffer(this.instBuf, 0, inst);
      this.device.queue.writeBuffer(this.tlasBuf, 0, tlas);
      this.lastMats = mats;
    }
    const { data: ld, count } = this.lightsData();
    this.lightCount = count;
    this.stats.lights = count;
    const p = this.sim.params;
    const view = new Float32Array([...cam.matrixWorld.elements, cam.fov, cam.aspect, p.ptBounces, p.ptClamp]);
    const lightsNow = ld.subarray(0, 4 * LIGHT_VEC4 * count);
    const changed = this.lastKey === null || instChanged || !same(this.lastKey?.view, view) || !same(this.lastKey?.lights, lightsNow);
    if (changed || !same(this.lastKey?.lights, lightsNow)) this.device.queue.writeBuffer(this.lightBuf, 0, ld);
    this.lastKey = { view, lights: lightsNow.slice() };
    // The random seed is a hash of what defines the image (poses, view, lights), not a counter: the same state
    // gives the same image whatever was rendered before (a counter made frame k differ by its Monte Carlo noise,
    // mean abs 7 levels at 8 samples, depending on the frames rendered earlier in the session).
    if (changed) {
      this.samples = 0;
      let h = 2166136261;
      for (const arr of [mats, view, lightsNow]) { const u = new Uint32Array(arr.buffer, arr.byteOffset, arr.length); for (let i = 0; i < u.length; i++) h = Math.imul(h ^ u[i], 16777619); }
      this.seed = h >>> 0;
    }
    if (!this.bind) this.makeBindGroups();
    return changed;
  }

  makeBindGroups() {
    const d = this.device;
    const B = (buffer) => ({ buffer });
    this.bind = d.createBindGroup({ layout: this.tracePipe.getBindGroupLayout(0), entries: [
      B(this.params), B(this.nodeBuf), B(this.triBuf), B(this.attrBuf), B(this.instBuf), B(this.tlasBuf), B(this.matBuf),
      B(this.lightBuf), B(this.accum), B(this.gbuf), this.texArray.createView({ dimension: '2d-array' }), this.sampler,
    ].map((r, i) => ({ binding: i, resource: r })) });
    this.probeBind = d.createBindGroup({ layout: this.probePipe.getBindGroupLayout(0), entries: [
      B(this.params), B(this.nodeBuf), B(this.triBuf), B(this.attrBuf), B(this.instBuf), B(this.tlasBuf), B(this.matBuf),
      B(this.lightBuf), B(this.accum), this.texArray.createView({ dimension: '2d-array' }), this.sampler,
    ].map((r, i) => ({ binding: i < 9 ? i : i + 1, resource: r })) });
    const hdrView = this.renderer.backend.get(this.hdr).texture.createView({ baseMipLevel: 0, mipLevelCount: 1 });
    // Bindings each entry point uses (auto layouts drop the others).
    const USES = { prep: [0, 1, 2, 4], atrous: [0, 2, 3, 4], remod: [0, 2, 3, 4], raw: [0, 1, 2, 4] };
    const dn = (name, u, src, dst) => {
      const res = { 0: { buffer: u }, 1: { buffer: this.accum }, 2: { buffer: this.gbuf }, 3: { buffer: src }, 4: dst === 'hdr' ? hdrView : { buffer: dst } };
      return d.createBindGroup({ layout: this.dnPipes[name].getBindGroupLayout(0), entries: USES[name].map((b) => ({ binding: b, resource: res[b] })) });
    };
    this.dnBind = {
      prep: dn('prep', this.dnParams[0], null, this.ping),
      atrous: [1, 2, 3, 4, 5].map((k) => dn('atrous', this.dnParams[k], k % 2 ? this.ping : this.pong, k % 2 ? this.pong : this.ping)),
      remodPing: dn('remod', this.dnParams[6], this.ping, 'hdr'),
      remodPong: dn('remod', this.dnParams[6], this.pong, 'hdr'),
      raw: dn('raw', this.dnParams[7], this.ping, 'hdr'),
    };
  }

  // Add `n` samples per pixel (one dispatch each); with `adaptive` > 0 only pixels whose mean still has a
  // relative standard error above it (dark concave corners, glossy highlights) get them.
  trace(cam, n, adaptive = 0) {
    const wg = [Math.ceil(this.W / 8), Math.ceil(this.H / 8)];
    for (let i = 0; i < n; i++) {
      this.writeParams(cam, this.samples, adaptive);
      const enc = this.device.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(this.tracePipe);
      pass.setBindGroup(0, this.bind);
      pass.dispatchWorkgroups(wg[0], wg[1]);
      pass.end();
      this.device.queue.submit([enc.finish()]);
      this.samples++;
    }
  }

  // Irradiance probe for the rasteriser: radiance arriving at `point` (three.js world) from every direction,
  // path traced with the scene's lights, projected on order-2 spherical harmonics (three.js LightProbe input).
  // Emitters that stand for analytic lights (LED tubes) are left out: the rasteriser draws those lights itself.
  async probeSH(point, nDirs = 2048, spp = 24) {
    const cam = { matrixWorld: new THREE.Matrix4().makeTranslation(point.x, point.y, point.z), fov: 90, zoom: 1, aspect: 1, near: 0 };
    await this.prepare(cam);
    this.writeParams(cam, 0);
    const a = new Uint32Array([nDirs, 1, spp, 12345]);
    this.device.queue.writeBuffer(this.params, 64, a);
    const enc = this.device.createCommandEncoder();
    const ps = enc.beginComputePass();
    ps.setPipeline(this.probePipe); ps.setBindGroup(0, this.probeBind); ps.dispatchWorkgroups(Math.ceil(nDirs / 64)); ps.end();
    const rb = this.device.createBuffer({ size: 16 * nDirs, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    enc.copyBufferToBuffer(this.accum, 0, rb, 0, 16 * nDirs);
    this.device.queue.submit([enc.finish()]);
    await rb.mapAsync(GPUMapMode.READ);
    const L = new Float32Array(rb.getMappedRange().slice(0));
    rb.destroy();
    this.lastKey = null;  // the accumulation buffer was used: restart the image
    const sh = new THREE.SphericalHarmonics3(), basis = new Array(9), dir = new THREE.Vector3();
    for (let i = 0; i < nDirs; i++) {
      const z = 1 - (2 * i + 1) / nDirs, ph = i * 2.39996323, st = Math.sqrt(Math.max(0, 1 - z * z));
      THREE.SphericalHarmonics3.getBasisAt(dir.set(st * Math.cos(ph), z, st * Math.sin(ph)), basis);
      for (let k = 0; k < 9; k++) sh.coefficients[k].add(new THREE.Vector3(L[4 * i], L[4 * i + 1], L[4 * i + 2]).multiplyScalar(basis[k] * 4 * Math.PI / nDirs));
    }
    return sh;
  }

  // The last resolved HDR image as Float32Array (rgba, row 0 at the top), for analysis and calibration.
  async readHDR() {
    const d = this.device;
    const bytesPerRow = Math.ceil((8 * this.W) / 256) * 256;
    const buf = d.createBuffer({ size: bytesPerRow * this.H, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = d.createCommandEncoder();
    enc.copyTextureToBuffer({ texture: this.renderer.backend.get(this.hdr).texture }, { buffer: buf, bytesPerRow }, [this.W, this.H, 1]);
    d.queue.submit([enc.finish()]);
    await buf.mapAsync(GPUMapMode.READ);
    const h = new Uint16Array(buf.getMappedRange().slice(0));
    buf.destroy();
    const out = new Float32Array(4 * this.W * this.H);
    const half = (x) => { const e = (x >> 10) & 31, m = x & 1023, s = x >> 15 ? -1 : 1; return e === 0 ? s * m * 2 ** -24 : e === 31 ? s * Infinity : s * (1 + m / 1024) * 2 ** (e - 15); };
    for (let y = 0; y < this.H; y++) for (let x = 0; x < 4 * this.W; x++) out[4 * this.W * y + x] = half(h[(bytesPerRow / 2) * y + x]);
    return out;
  }

  // Denoise (iterations 0 = raw mean) and write the HDR texture.
  resolve(iterations) {
    const d = this.device;
    const wg = [Math.ceil(this.W / 8), Math.ceil(this.H / 8)];
    const p = this.sim.params;
    const flip = 0;  // three.js samples storage textures with row 0 at the top (checked against the raster)
    const set = (buf, step) => {
      const a = new ArrayBuffer(32);
      new Uint32Array(a, 0, 4).set([this.W, this.H, step, this.samples]);
      new Float32Array(a, 16, 4).set([p.ptDenoiseSigma, 64, 0.02, flip]);
      d.queue.writeBuffer(buf, 0, a);
    };
    const enc = d.createCommandEncoder();
    const run = (pipe, bg) => { const ps = enc.beginComputePass(); ps.setPipeline(pipe); ps.setBindGroup(0, bg); ps.dispatchWorkgroups(wg[0], wg[1]); ps.end(); };
    if (iterations === 0) {
      set(this.dnParams[7], 0);
      run(this.dnPipes.raw, this.dnBind.raw);
    } else {
      set(this.dnParams[0], 0);
      run(this.dnPipes.prep, this.dnBind.prep);
      for (let k = 0; k < iterations; k++) {
        set(this.dnParams[k + 1], 1 << k);
        run(this.dnPipes.atrous, this.dnBind.atrous[k]);
      }
      set(this.dnParams[6], 0);
      run(this.dnPipes.remod, iterations % 2 ? this.dnBind.remodPong : this.dnBind.remodPing);
    }
    d.queue.submit([enc.finish()]);
  }
}
