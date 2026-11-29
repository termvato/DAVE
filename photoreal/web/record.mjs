// Batch recorder: policy-camera videos of many episodes with the fast renderer (renderer 2, src/fast/).
//   node record.mjs <out dir> --states <header.json> [--episodes 0-19|0,3,7] [--set k=v,...] [--lag 1]
//        [--instances 1] [--format delivery|h264] [--variations N] [--seed 1] [--limit-steps N]
//
// States file (in assets/scene/ or any path): the usual states JSON { bodies: [body ids], frames: [[x y z qw qx qy qz
// per body], ...] }, optionally with an episode index
//   episodes: [{ id: "ep0007", start: <first frame>, count: <frames>, params: { hour: 15.2, lamps: 1, ... } }, ...]
// (no index: the whole file is one episode). For large batches the frames go in a binary file instead of JSON:
//   { bodies, episodes, frames_f32: "<file name beside the header>" }   little-endian float32, 7 x bodies per frame.
// `params` of an episode are sim params (lighting, camera jitter, sensor); the static lighting is baked once per
// distinct lighting (src/fast/bake.js LIGHT_KEYS) and cached. --variations N draws N random variations
// (window.randomVariation, seeded by --seed) and gives episode k variation k mod N, on top of its own params.
//
// Each step draws the 3 policy cameras at 640x360; --lag L (default 1) draws step t from the state of step t - L:
// the real cameras' images are one frame (50 ms at 20 Hz) behind the joint state they are stored with.
// Output: <out>/<episode id>_<camera>.mp4 (20 Hz) and <out>/manifest.json.
//   --format delivery (default): raw frames go to camera/deliver_stream.py, one process per camera: JPEG quality 80
//     4:2:2 then libx264 crf 18 g 2, the real cameras' delivery chain of record (camera/codec.py), in the mp4.
//   --format h264: H.264 encoded in the page with WebCodecs (6 Mbit/s, key frame every 2 frames), copied into the
//     mp4. Not the delivery chain: no JPEG stage, another encoder and rate control.
// --instances N: N browsers side by side on this GPU, episodes shared between them; a lighting is baked by the first
// browser that needs it and loaded by the others. The GPU is the limit (H100: about 10 ms of GPU per step): 2 browsers
// fill it, more add nothing.
// RECORD_PYTHON: the Python with numpy and pillow for deliver_stream.py (default python3).
import { chromium } from 'playwright';
import { mkdir, writeFile, readFile, open, rm } from 'node:fs/promises';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { serve } from './serve.mjs';

const HERE = fileURLToPath(new URL('.', import.meta.url));
const args = process.argv.slice(2);
const out = args[0];
if (!out) throw new Error('usage: node record.mjs <out dir> --states <header.json> [options]');
const opt = (k, d) => { const i = args.indexOf(`--${k}`); return i < 0 ? d : args[i + 1]; };
const statesArg = opt('states', 'states_heldout.json');
const statesPath = statesArg.includes('/') ? resolve(statesArg) : join(HERE, 'assets/scene', statesArg);
const LAG = Number(opt('lag', '1'));
const INSTANCES = Number(opt('instances', '1'));
const FORMAT = opt('format', 'delivery');
if (!['delivery', 'h264'].includes(FORMAT)) throw new Error(`--format ${FORMAT}: delivery or h264`);
const N_VAR = Number(opt('variations', '0'));
const LIMIT = Number(opt('limit-steps', '0'));
const fixed = Object.fromEntries((opt('set', '') || '').split(',').filter(Boolean).map((kv) => kv.split('=')).map(([k, v]) => [k, Number(v)]));
const CAMS = ['left', 'right', 'wrist'], W = 640, H = 360, FPS = 20;
const PYTHON = process.env.RECORD_PYTHON || 'python3';

const header = JSON.parse(await readFile(statesPath, 'utf8'));
const perFrame = 7 * header.bodies.length;
const totalFrames = header.frames ? header.frames.length : null;
let episodes = header.episodes || [{ id: 'ep0', start: 0, count: totalFrames }];
const sel = opt('episodes', null);
if (sel) {
  const idx = sel.split(',').flatMap((s) => { const [a, b] = s.split('-').map(Number); return b === undefined ? [a] : Array.from({ length: b - a + 1 }, (_, i) => a + i); });
  episodes = idx.map((i) => { if (!episodes[i]) throw new Error(`no episode ${i}`); return episodes[i]; });
}
if (LIMIT) episodes = episodes.map((e) => ({ ...e, count: Math.min(e.count, LIMIT) }));
await mkdir(out, { recursive: true });

// Frames of one episode as float32 bytes.
const f32File = header.frames_f32 ? await open(join(dirname(statesPath), header.frames_f32), 'r') : null;
async function episodeBytes(e) {
  if (f32File) {
    const buf = Buffer.alloc(4 * perFrame * e.count);
    const { bytesRead } = await f32File.read(buf, 0, buf.length, 4 * perFrame * e.start);
    if (bytesRead !== buf.length) throw new Error(`${header.frames_f32}: episode ${e.id} reaches past the end of the file`);
    return buf;
  }
  const a = new Float32Array(perFrame * e.count);
  for (let i = 0; i < e.count; i++) a.set(header.frames[e.start + i], i * perFrame);
  return Buffer.from(a.buffer);
}

// Encoders: one deliver_stream.py per (episode, camera) for --format delivery.
const streams = new Map();  // `${id}/${cam}` -> child process
const order = new Map();  // id -> { next step to deliver, held: later steps that arrived first, tail: the delivery in progress }
function openStreams(id) {
  order.set(id, { next: 0, held: new Map(), tail: Promise.resolve() });
  for (const cam of CAMS) {
    const p = spawn(PYTHON, [join(HERE, '../camera/deliver_stream.py'), join(out, `${id}_${cam}.mp4`), '--fps', String(FPS)], { stdio: ['pipe', 'ignore', 'inherit'] });
    p.done = once(p, 'exit').then(([code]) => { if (code !== 0) throw new Error(`deliver_stream.py ${id} ${cam}: exit ${code}`); });
    streams.set(`${id}/${cam}`, p);
  }
}
async function closeStreams(id) {
  if (order.get(id).held.size) throw new Error(`episode ${id}: steps ${[...order.get(id).held.keys()]} arrived without step ${order.get(id).next}`);
  order.delete(id);
  await Promise.all(CAMS.map(async (cam) => { const p = streams.get(`${id}/${cam}`); p.stdin.end(); await p.done; streams.delete(`${id}/${cam}`); }));
}
async function body(req) { const chunks = []; for await (const c of req) chunks.push(c); return Buffer.concat(chunks); }

const byId = new Map(episodes.map((e) => [String(e.id), e]));
const bakes = new Map();  // lighting key -> promise of [meta JSON, volumes and environment bytes]
const port = 8300 + Math.floor(Math.random() * 90);
const server = await serve(port, async (req, res, url) => {
  if (url.pathname === '/record/states') {  // float32 frames of one episode
    const buf = await episodeBytes(byId.get(url.searchParams.get('id')));
    res.writeHead(200, { 'Content-Type': 'application/octet-stream', 'Content-Length': buf.length }).end(buf);
    return true;
  }
  if (url.pathname === '/record/frames' && req.method === 'POST') {  // one step: the 3 cameras' RGBA frames, in CAMS order
    const id = url.searchParams.get('id'), buf = await body(req);
    if (buf.length !== 3 * W * H * 4) throw new Error(`step of ${id}: ${buf.length} bytes`);
    const q = order.get(id);  // the page posts several steps at once: they go to the encoders in step order
    q.held.set(Number(url.searchParams.get('t')), buf);
    q.tail = q.tail.then(async () => {
      for (let b; (b = q.held.get(q.next)); q.next++) {
        q.held.delete(q.next);
        await Promise.all(CAMS.map((cam, i) => {
          const s = streams.get(`${id}/${cam}`).stdin;
          return s.write(b.subarray(i * W * H * 4, (i + 1) * W * H * 4)) ? null : once(s, 'drain');  // wait when the encoder is behind
        }));
      }
    });
    await q.tail;
    res.writeHead(204).end();
    return true;
  }
  if (url.pathname === '/record/bake') {  // one bake per lighting for all the browsers: the first to ask makes it (204) and posts it
    const key = url.searchParams.get('key');
    if (req.method === 'POST') { bakes.get(key).done([req.headers['x-bake'], await body(req)]); res.writeHead(204).end(); return true; }
    if (!bakes.has(key)) {
      let done;
      bakes.set(key, Object.assign(new Promise((ok) => { done = ok; }), { done }));
      if (bakes.size > 64) bakes.delete(bakes.keys().next().value);  // about 10 MB each
      res.writeHead(204).end();
      return true;
    }
    const [meta, buf] = await bakes.get(key);
    res.writeHead(200, { 'Content-Type': 'application/octet-stream', 'Content-Length': buf.length, 'x-bake': meta }).end(buf);
    return true;
  }
  if (url.pathname === '/record/h264' && req.method === 'POST') {  // a whole episode of one camera, Annex B
    const id = url.searchParams.get('id'), cam = url.searchParams.get('cam');
    const raw = join(out, `${id}_${cam}.h264`);
    await writeFile(raw, await body(req));
    const p = spawn('ffmpeg', ['-v', 'error', '-y', '-r', String(FPS), '-i', raw, '-c', 'copy', '-movflags', '+faststart', join(out, `${id}_${cam}.mp4`)], { stdio: 'inherit' });
    const [code] = await once(p, 'exit');
    if (code !== 0) throw new Error(`ffmpeg mux ${id} ${cam}: exit ${code}`);
    await rm(raw);
    res.writeHead(204).end();
    return true;
  }
  return false;
});
server.keepAliveTimeout = 600000;  // node closes idle connections after 5 s; a POST the browser sent on one as it closed failed ("Failed to fetch", at the start of an episode after a pause)

// In the page: record one episode. Returns timings.
async function recordEpisode({ id, count, bodies, params, lag, format, cams, W, H }) {
  const THREE = await import('three/webgpu');
  const sim = window.sim, R = sim.renderer, dev = R.backend.device, bytes = 4 * W * H;
  const rec = (window.rec ??= { pool: [], rts: cams.map(() => new THREE.RenderTarget(W, H, { type: THREE.UnsignedByteType, depthBuffer: false })) });
  if (JSON.stringify(bodies) !== JSON.stringify(sim.states.bodies)) throw new Error('the states file moves other bodies than the page was loaded with');
  const t0 = performance.now();
  const f32 = new Float32Array(await (await fetch(`/record/states?id=${id}`)).arrayBuffer());
  const n = 7 * bodies.length;
  sim.states = { bodies, frames: Array.from({ length: count }, (_, i) => f32.subarray(i * n, (i + 1) * n)) };
  sim.setParams({ ...params, renderer: 2 });
  const tb = performance.now();
  const B = sim.fast.bake, key = B.key(sim.params);
  if (!B.cache.has(key)) {
    const url = `/record/bake?key=${encodeURIComponent(key)}`, r = await fetch(url);
    if (r.status === 200) {
      const buf = await r.arrayBuffer();
      let o = 0;
      const volumes = sim.fast.lighting.volumes.map((v) => { const n = 72 * v.dims[0] * v.dims[1] * v.dims[2]; o += n; return { E: new Float32Array(buf, o - n, n / 4) }; });
      B.put({ key, volumes, env: new Uint16Array(buf, o), ...JSON.parse(r.headers.get('x-bake')) });
    } else {
      const b = await B.get();
      const w = await fetch(url, { method: 'POST', headers: { 'x-bake': JSON.stringify({ shadow: b.shadow, ms: b.ms }) }, body: new Blob([...b.volumes.map((v) => v.E), b.env]) });
      if (!w.ok) throw new Error(`POST bake: HTTP ${w.status}`);
    }
  }
  if (sim.fastDirty) await sim.prepareFast();
  const t1 = performance.now();
  let encoders = null;
  const chunks = cams.map(() => []);
  if (format === 'h264') {
    encoders = cams.map((_, i) => {
      const e = new VideoEncoder({ output: (c) => { const b = new Uint8Array(c.byteLength); c.copyTo(b); chunks[i].push(b); }, error: (err) => { throw err; } });
      e.configure({ codec: 'avc1.42001f', width: W, height: H, bitrate: 6e6, framerate: 20, avc: { format: 'annexb' } });
      return e;
    });
  }
  let last = Promise.resolve();
  const flying = [];  // steps drawn and not delivered yet
  const T = { poses: 0, shadow: 0, draw: 0, wait: 0 };  // CPU ms in the page, summed over the episode
  for (let t = 0; t < count; t++) {
    const a = performance.now();
    sim.setFrame(Math.max(t - lag, 0));
    sim.uniforms.frame.value = t % 1000;  // sensor noise seed: a function of the step, not of what was drawn before
    const b = performance.now();
    sim.fastStep();
    const c0 = performance.now();
    // One read-back per step: the 3 targets are copied into one buffer (rows of 4 W bytes need no padding: a multiple of 256).
    const buf = rec.pool.pop() ?? dev.createBuffer({ size: cams.length * bytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = dev.createCommandEncoder();
    cams.forEach((c, i) => {
      sim.fastDraw(c, rec.rts[i]);
      enc.copyTextureToBuffer({ texture: R.backend.get(rec.rts[i].texture).texture }, { buffer: buf, offset: i * bytes, bytesPerRow: 4 * W }, [W, H]);
    });
    dev.queue.submit([enc.finish()]);
    const read = buf.mapAsync(GPUMapMode.READ);
    const d = performance.now();
    T.poses += b - a; T.shadow += c0 - b; T.draw += d - c0;
    // Up to 6 steps wait for their read-back and their POST at once (one POST took 20 to 30 ms on Modal: one at a
    // time held a browser at 32 steps per second); the server puts them back in step order. H.264: encoded in order.
    const before = last;
    last = (async () => {
      await read;
      const px = new Uint8Array(buf.getMappedRange());
      if (format === 'h264') {
        await before;
        cams.forEach((_, i) => { const f = new VideoFrame(px.subarray(i * bytes, (i + 1) * bytes), { format: 'RGBA', codedWidth: W, codedHeight: H, timestamp: t * 50000 }); encoders[i].encode(f, { keyFrame: t % 2 === 0 }); f.close(); });
      } else {
        const r = await fetch(`/record/frames?id=${id}&t=${t}`, { method: 'POST', body: new Blob([px]) });  // a Blob: the bytes themselves upload 30 times slower
        if (!r.ok) throw new Error(`POST frames: HTTP ${r.status}`);
      }
      buf.unmap();
      rec.pool.push(buf);
    })();
    flying.push(last);
    if (t % 128 === 127) gc();  // frees the Blobs already posted: the loop makes too little garbage for Chrome to collect them itself, and its blob store filled within two episodes ("Failed to fetch")
    if (flying.length >= 6) { const w = performance.now(); await flying.shift(); T.wait += performance.now() - w; }
  }
  await Promise.all(flying);
  const t2 = performance.now();
  if (format === 'h264') {
    await Promise.all(encoders.map((e) => e.flush()));
    await Promise.all(cams.map(async (cam, i) => {
      const r = await fetch(`/record/h264?id=${id}&cam=${cam}`, { method: 'POST', body: new Blob(chunks[i]) });
      if (!r.ok) throw new Error(`POST h264: HTTP ${r.status}`);
      encoders[i].close();
    }));
  }
  return { loadMs: tb - t0, bakeMs: t1 - tb, renderMs: t2 - t1, flushMs: performance.now() - t2, bake: B.cache.get(key).ms,
    shadow: sim.fast.lighting.u.shadowStrength.value, phases: Object.fromEntries(Object.entries(T).map(([k, v]) => [k, +(v / count).toFixed(2)])) };
}

const queue = episodes.map((e, k) => ({ ...e, k }));
const results = [];
let variations = null, adapterName = null;
const tAll = Date.now();
async function instance(ii) {
  const browser = await chromium.launch({ channel: 'chromium', headless: true,
    args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan,WebGPU', '--ignore-gpu-blocklist', '--js-flags=--expose-gc', ...(process.env.CHROME_ARGS || '').split(' ').filter(Boolean)] });
  const page = await browser.newPage({ viewport: { width: W, height: H } });
  page.on('console', (m) => { if (m.type() !== 'debug' && !/404/.test(m.text())) console.log(`[page ${ii} ${m.type()}] ${m.text()}`); });
  page.on('pageerror', (e) => { throw new Error(`page error: ${e?.message} ${e?.stack ?? ''}`); });
  const tl = Date.now();
  await page.goto(`http://127.0.0.1:${port}/?headless=1&renderer=2&states=states.json`);
  await page.waitForFunction(() => window.simReady === true, null, { timeout: 180000 });
  const adapter = await page.evaluate(async () => { const a = await navigator.gpu.requestAdapter(); return `${a.info.vendor} ${a.info.architecture} ${a.info.description}`.trim(); });
  if (/swiftshader|llvmpipe|lavapipe/i.test(adapter)) throw new Error(`software WebGPU adapter (${adapter})`);
  adapterName = adapter;
  if (N_VAR && !variations) {
    variations = await page.evaluate(([n, seed]) => {
      let s = (seed * 2654435761) >>> 0 || 1;
      const r = () => ((s = (s ^ (s << 13)) >>> 0, s = (s ^ (s >>> 17)) >>> 0, s = (s ^ (s << 5)) >>> 0) / 4294967296);
      return Array.from({ length: n }, () => window.randomVariation(r));
    }, [N_VAR, Number(opt('seed', '1'))]);
  }
  console.log(`instance ${ii}: ${adapter}, page loaded in ${((Date.now() - tl) / 1000).toFixed(1)} s`);
  for (let e = queue.shift(); e; e = queue.shift()) {
    const params = { ...(variations ? variations[e.k % N_VAR] : {}), ...fixed, ...(e.params || {}) };
    if (FORMAT === 'delivery') openStreams(e.id);
    const ts = Date.now();
    // An episode that stalls (seen once on Modal: 2 browsers, no step after the pages loaded) stops the run
    // instead of holding the GPU: 3 minutes for load and bake plus 1 s per step.
    let timer;
    const limit = new Promise((_, no) => { timer = setTimeout(() => no(new Error(`episode ${e.id} (instance ${ii}) stalled`)), 180000 + 1000 * e.count); });
    const r = await Promise.race([limit, page.evaluate(recordEpisode, { id: String(e.id), count: e.count, bodies: header.bodies, params, lag: LAG, format: FORMAT, cams: CAMS, W, H })]);
    clearTimeout(timer);
    if (FORMAT === 'delivery') await closeStreams(e.id);
    const row = { id: e.id, steps: e.count, params, instance: ii, files: Object.fromEntries(CAMS.map((c) => [c, `${e.id}_${c}.mp4`])),
      ms_per_step: +(r.renderMs / e.count).toFixed(2), phases_ms: r.phases, bake_ms: Math.round(r.bakeMs), bake: r.bakeMs > 50 ? r.bake : 'cached', wall_s: +((Date.now() - ts) / 1000).toFixed(2) };
    results.push(row);
    console.log(`episode ${e.id}: ${e.count} steps, ${row.ms_per_step} ms per step ${JSON.stringify(r.phases)}, bake ${row.bake_ms} ms, wall ${row.wall_s} s (instance ${ii})`);
  }
  await browser.close();
}
await Promise.all(Array.from({ length: INSTANCES }, (_, i) => instance(i)));
const wall = (Date.now() - tAll) / 1000;
const steps = results.reduce((a, r) => a + r.steps, 0);
const summary = { adapter: adapterName, instances: INSTANCES, format: FORMAT, lag_frames: LAG, episodes: results.length, steps, wall_s: +wall.toFixed(1),
  steps_per_s: +(steps / wall).toFixed(2), render_ms_per_step_median: results.map((r) => r.ms_per_step).sort((a, b) => a - b)[results.length >> 1],
  bakes: results.filter((r) => r.bake !== 'cached').length, bake_ms_median: results.filter((r) => r.bake !== 'cached').map((r) => r.bake_ms).sort((a, b) => a - b)[results.filter((r) => r.bake !== 'cached').length >> 1] ?? null };
console.log(JSON.stringify(summary));
await writeFile(join(out, 'manifest.json'), JSON.stringify({ format_version: 1, fps: FPS, width: W, height: H, cameras: CAMS, states: statesArg,
  delivery: FORMAT === 'delivery' ? 'JPEG q80 4:2:2 then libx264 crf 18 g 2 (camera/deliver_stream.py)' : 'WebCodecs H.264 6 Mbit/s, key frame every 2 (not the delivery chain)',
  summary, episodes: results.sort((a, b) => String(a.id).localeCompare(String(b.id))) }, null, 1));
if (f32File) await f32File.close();
server.close();
