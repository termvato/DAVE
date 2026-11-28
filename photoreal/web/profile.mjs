// Renderer profile: load time, scene size per venue module, draw calls, GPU frame time per policy camera and the
// cost of each heavy feature (shadow maps, post-processing, venue), readback time, memory.
//   node profile.mjs [--states states_real.json] [--frames 40] [--set background=1,renderer=0] [--json out.json]
// Profiles the rasteriser (renderer=0) unless --set says otherwise; the knobs used are in the output.
// Frame time = render() submitted and the GPU queue drained (onSubmittedWorkDone), median of --frames frames.
import { chromium } from 'playwright';
import { writeFile } from 'node:fs/promises';
import { serve } from './serve.mjs';

const args = process.argv.slice(2);
const opt = (k, d) => { const i = args.indexOf(`--${k}`); return i < 0 ? d : args[i + 1]; };
const fixed = Object.fromEntries((opt('set', 'background=1,renderer=0') || '').split(',').filter(Boolean).map((kv) => kv.split('=')).map(([k, v]) => [k, Number(v)]));
const nFrames = Number(opt('frames', '40'));
const port = 8600 + Math.floor(Math.random() * 90);
const server = await serve(port);
const browser = await chromium.launch({
  channel: 'chromium', headless: true,
  args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan,WebGPU', '--ignore-gpu-blocklist', '--enable-precise-memory-info',
    ...(process.env.CHROME_ARGS || '').split(' ').filter(Boolean)],
});
const page = await browser.newPage({ viewport: { width: 640, height: 360 } });
const missing = [];
page.on('response', (r) => { if (r.status() >= 400) missing.push(`${r.status()} ${r.url()}`); });
page.on('pageerror', (e) => { console.log('[pageerror]', e.message ?? String(e), 'failed requests so far:', missing); });
const t0 = Date.now();
await page.goto(`http://127.0.0.1:${port}/?headless=1&states=${opt('states', 'states_real.json')}`);
await page.waitForFunction(() => window.simReady === true, null, { timeout: 60000 })
  .catch((e) => { console.log('page did not load; failed requests:', missing); throw e; });
const loadS = (Date.now() - t0) / 1000;

const r = await page.evaluate(async ([fixed, N]) => {
  const sim = window.sim, R = sim.renderer, device = R.backend.device;
  sim.setParams(fixed);
  const drain = () => device.queue.onSubmittedWorkDone();
  const median = (a) => a.slice().sort((x, y) => x - y)[a.length >> 1];
  async function frameMs(fn = () => sim.render()) {  // fn may return a promise (sim.render is async)
    for (let i = 0; i < 4; i++) { await fn(); await drain(); }  // compile and warm up
    const t = [];
    for (let i = 0; i < N; i++) { const s = performance.now(); await fn(); await drain(); t.push(performance.now() - s); }
    return +median(t).toFixed(1);
  }
  // Scene size: meshes, triangles, materials, textures (pixels) per venue module and for the rest.
  const size = {};
  const texSeen = new Set();
  const tally = (key, o) => {
    const s = size[key] ??= { meshes: 0, instances: 0, triangles: 0, materials: new Set(), texMPix: 0, shadowCasters: 0 };
    const g = o.geometry, n = o.isInstancedMesh ? o.count : 1;
    const tris = (g.index ? g.index.count : g.attributes.position.count) / 3;
    s.meshes++; s.instances += n; s.triangles += tris * n; s.materials.add(o.material.uuid);
    if (o.castShadow) s.shadowCasters++;
    for (const v of Object.values(o.material)) if (v?.isTexture && v.image && !texSeen.has(v.image)) {
      texSeen.add(v.image); s.texMPix += (v.image.width * v.image.height) / 1e6;
    }
  };
  sim.world.traverse((o) => {
    if (!o.isMesh) return;
    let key = 'robot+cell';
    for (let p = o.parent; p; p = p.parent) if (p.parent?.name === 'venue') { key = `venue/${p.name}`; break; }
    if (o.name.startsWith('room_')) key = 'organiser scans';
    tally(key, o);
  });
  for (const s of Object.values(size)) { s.materials = s.materials.size; s.texMPix = +s.texMPix.toFixed(1); }
  const lights = [];
  sim.scene.traverse((o) => { if (o.isLight) lights.push({ type: o.type, castShadow: o.castShadow, map: o.shadow?.mapSize?.x, on: o.intensity > 0 && o.visible }); });

  const a = await navigator.gpu.requestAdapter();
  const out = { adapter: `${a.info.vendor} ${a.info.architecture}`, size, lights, cameras: {}, features: {} };
  for (const cam of ['left', 'right', 'wrist']) {
    sim.setCamera(cam);
    await sim.render(); await drain();
    out.cameras[cam] = { ms: await frameMs() };
  }
  sim.setCamera('left');
  // Feature costs: baseline and variant alternated REPEATS times (the GPU may be shared); the saving is the median of
  // the paired differences (baseline k - variant k) with its range; a run whose baseline drifts by more than 30 %
  // is marked unreliable.
  const REPEATS = 5;
  async function ab(name, on, off, fn) {
    const base = [], variant = [];
    for (let k = 0; k < REPEATS; k++) {
      base.push(await frameMs());
      on(); variant.push(await frameMs(fn)); off();
    }
    const diff = base.map((b, k) => b - variant[k]);
    out.features[name] = { baseline_ms: +median(base).toFixed(1), variant_ms: +median(variant).toFixed(1),
      saving_ms: +median(diff).toFixed(1), saving_range_ms: [+Math.min(...diff).toFixed(1), +Math.max(...diff).toFixed(1)],
      reliable: Math.max(...base) < 1.3 * Math.min(...base) };
  }
  await ab('no_postprocessing', () => {}, () => {}, () => R.render(sim.scene, sim.active));
  const shadowLights = [];
  sim.scene.traverse((o) => { if (o.isLight && o.castShadow) shadowLights.push(o); });
  await ab(`shadows_off (${shadowLights.length} lights)`, () => shadowLights.forEach((l) => (l.castShadow = false)), () => shadowLights.forEach((l) => (l.castShadow = true)));
  // Shadow maps rendered once and reused (what a still image's later samples could do).
  await ab('shadows_cached', () => shadowLights.forEach((l) => { l.shadow.autoUpdate = false; }), () => shadowLights.forEach((l) => { l.shadow.autoUpdate = true; }));
  const rects = [];
  sim.scene.traverse((o) => { if (o.isRectAreaLight && o.visible) rects.push(o); });
  await ab(`rect_area_lights_off (${rects.length} lights)`, () => rects.forEach((l) => (l.visible = false)), () => rects.forEach((l) => (l.visible = true)));
  const half = rects.filter((_, i) => i % 2);
  await ab(`half_of_rect_area_lights_off (${half.length})`, () => half.forEach((l) => (l.visible = false)), () => half.forEach((l) => (l.visible = true)));
  await ab('venue_hidden', () => (sim.venue.group.visible = false), () => (sim.venue.group.visible = true));
  await ab('half_resolution', () => R.setPixelRatio(0.5), () => R.setPixelRatio(1));
  // Readback: PNG data URL (what capture() does) and raw pixels through a 2D canvas.
  let s = performance.now();
  for (let i = 0; i < 5; i++) sim.renderer.domElement.toDataURL('image/png');
  out.readback = { toDataURL_png_ms: +((performance.now() - s) / 5).toFixed(1) };
  s = performance.now();
  for (let i = 0; i < 5; i++) await new Promise((ok) => sim.renderer.domElement.toBlob(ok, 'image/png'));
  out.readback.toBlob_png_ms = +((performance.now() - s) / 5).toFixed(1);
  s = performance.now();
  for (let i = 0; i < 5; i++) sim.renderer.domElement.toDataURL('image/jpeg', 0.95);
  out.readback.toDataURL_jpeg95_ms = +((performance.now() - s) / 5).toFixed(1);
  // One 12-sample image: capture() (requestAnimationFrame between samples) against the GPU-queue wait that render.mjs
  // uses, alternately, REPEATS times each.
  const cap = [], drn = [];
  for (let k = 0; k < REPEATS; k++) {
    s = performance.now(); await sim.capture('left', 12); cap.push(performance.now() - s);
    s = performance.now();
    for (let i = 0; i < 12; i++) { await sim.render(); await drain(); }
    sim.renderer.domElement.toDataURL('image/png');
    drn.push(performance.now() - s);
  }
  out.readback.capture12_rAF_ms = cap.map((x) => Math.round(x));
  out.readback.render12_queue_wait_ms = drn.map((x) => Math.round(x));
  // Temporal convergence: images after n samples (written by node as conv_<cam>_<n>.png next to --json) for a
  // pixel comparison with the 48-sample one; the history before each comes from another robot pose.
  const shot = async (cam, n) => { sim.setCamera(cam); for (let i = 0; i < n; i++) { await sim.render(); await drain(); } return sim.renderer.domElement.toDataURL('image/png'); };
  sim.setParams({ noise: 0 });
  out.convergence = {};
  for (const cam of ['left', 'wrist']) {
    for (const n of [48, 2, 4, 6, 8, 12]) {
      sim.setFrame(6); await shot(cam, 12); sim.setFrame(0);
      out.convergence[`${cam}_${n}`] = await shot(cam, n);
    }
  }
  out.memory = { jsHeapMB: +(performance.memory.usedJSHeapSize / 1e6).toFixed(0), geometries: R.info.memory.geometries, textures: R.info.memory.textures };
  return out;
}, [fixed, nFrames]);

const metrics = await (await page.context().newCDPSession(page)).send('Performance.getMetrics').catch(() => null);
const conv = r.convergence;
delete r.convergence;
if (opt('json')) for (const [k, url] of Object.entries(conv)) await writeFile(opt('json').replace(/\.json$/, `_conv_${k}.png`), Buffer.from(url.split(',')[1], 'base64'));
const report = { loadS, knobs: fixed, adapter: r.adapter, missing, ...r, cdp: metrics };
console.log(JSON.stringify({ ...report, cdp: undefined }, null, 1));
if (opt('json')) await writeFile(opt('json'), JSON.stringify(report, null, 1));
await browser.close();
server.close();
