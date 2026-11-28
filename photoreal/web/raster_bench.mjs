// Throughput ceiling of the rasteriser for batch data: the 3 policy cameras per sim step, 640x360 each.
//   node raster_bench.mjs <out dir> [--steps 60] [--pages 1] [--states states_heldout.json]
// Measures, per step (3 images), median over --steps steps with the robot pose changing every step:
//   draw: renderer.render(scene, cam) into one 1920x360 target (3 viewports), nothing else, shadows off
//   +shadows, full pipeline (camera model, SSGI, TRAA) 1 sample, full pipeline 12 samples (today's batch);
//   readback raw RGBA of the 1920x360 target (readRenderTargetPixelsAsync), page->node transfer (base64), PNG and
//   JPEG encode in page (canvas), WebCodecs VP8/VP9/H.264/AV1 encoder availability and frames/s;
//   aggregate steps/s with --pages pages in one browser (each page runs the draw + readback loop).
// Writes <out>/raster_bench.json and a sample <out>/step.png (the 3 cameras side by side).
import { chromium } from 'playwright';
import { mkdir, writeFile } from 'node:fs/promises';
import { serve } from './serve.mjs';

const args = process.argv.slice(2);
const out = args[0];
const opt = (k, d) => { const i = args.indexOf(`--${k}`); return i < 0 ? d : args[i + 1]; };
const STEPS = Number(opt('steps', '60'));
const PAGES = Number(opt('pages', '1'));
const states = opt('states', 'states_heldout.json');
await mkdir(out, { recursive: true });
const port = 8200 + Math.floor(Math.random() * 190);
const server = await serve(port);
const browser = await chromium.launch({ channel: 'chromium', headless: true,
  args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan,WebGPU', '--ignore-gpu-blocklist', ...(process.env.CHROME_ARGS || '').split(' ').filter(Boolean)] });

async function openPage() {
  const page = await browser.newPage({ viewport: { width: 640, height: 360 } });
  page.on('pageerror', (e) => { throw new Error(`page error: ${e?.message} ${e?.stack ?? ''}`); });
  await page.goto(`http://127.0.0.1:${port}/?headless=1&states=${states}&renderer=0`);
  await page.waitForFunction(() => window.simReady === true, null, { timeout: 180000 });
  // One-time set-up in the page: a 1920x360 target, the three policy cameras, a step function.
  await page.evaluate(async () => {
    const THREE = await import('three/webgpu');
    const sim = window.sim, R = sim.renderer;
    sim.setParams({ renderer: 0 });
    const rt = new THREE.RenderTarget(1920, 360, { type: THREE.UnsignedByteType });
    const cams = ['left', 'right', 'wrist'].map((c) => sim.cameras[c]);
    for (const c of cams) { c.aspect = 16 / 9; c.updateProjectionMatrix(); }
    const drain = () => R.backend.device.queue.onSubmittedWorkDone();
    window.bench = {
      R, rt, cams, drain, frame: 0,
      // draw the 3 cameras into the target with the plain forward renderer (no post-processing)
      drawStep() {
        // A colour scene.background forces a clear of the whole target at every render (three's Background), so the
        // background goes to the clear colour instead and the target is cleared once.
        const bg = sim.scene.background;
        if (bg?.isColor) R.setClearColor(bg, 1);
        sim.scene.background = null;
        R.setRenderTarget(rt);
        R.autoClear = false;
        R.clear();
        cams.forEach((c, i) => { rt.viewport.set(640 * i, 0, 640, 360); rt.scissor.set(640 * i, 0, 640, 360); rt.scissorTest = true; R.render(sim.scene, c); });
        R.autoClear = true;
        R.setRenderTarget(null);
        sim.scene.background = bg;
      },
      async readRaw() { return R.readRenderTargetPixelsAsync(rt, 0, 0, 1920, 360); },
    };
  });
  return page;
}

const page = await openPage();
const adapter = await page.evaluate(async () => { const a = await navigator.gpu.requestAdapter(); return `${a.info.vendor} ${a.info.architecture}`; });
console.log(`adapter ${adapter}`);

const res = await page.evaluate(async (STEPS) => {
  const sim = window.sim, b = window.bench, R = b.R;
  const med = (a) => +a.slice().sort((x, y) => x - y)[a.length >> 1].toFixed(2);
  const nFrames = sim.states.frames.length;
  async function timeSteps(fn) {
    for (let i = 0; i < 3; i++) { sim.setFrame(b.frame++ % nFrames); await fn(); await b.drain(); }  // warm-up, compile
    const t = [];
    for (let i = 0; i < STEPS; i++) { sim.setFrame(b.frame++ % nFrames); const s = performance.now(); await fn(); await b.drain(); t.push(performance.now() - s); }
    return med(t);
  }
  const out = {};
  const shadowLights = [];
  sim.scene.traverse((o) => { if (o.isLight && o.castShadow) shadowLights.push(o); });
  shadowLights.forEach((l) => (l.castShadow = false));
  out.draw_3cams_no_shadows_ms = await timeSteps(() => b.drawStep());
  out.draw_readback_raw_ms = await timeSteps(async () => { b.drawStep(); await b.readRaw(); });
  // page -> node transfer cost is measured in node (below); here the in-page base64 of raw pixels
  const px = await b.readRaw();
  let s = performance.now();
  for (let i = 0; i < 5; i++) { let bin = ''; for (let j = 0; j < px.length; j += 0x8000) bin += String.fromCharCode(...px.subarray(j, j + 0x8000)); btoa(bin); }
  out.base64_raw_in_page_ms = +((performance.now() - s) / 5).toFixed(2);
  // PNG / JPEG / WebP encode of a 1920x360 image in the page
  const cv = new OffscreenCanvas(1920, 360), cx = cv.getContext('2d');
  cx.putImageData(new ImageData(new Uint8ClampedArray(px.buffer, px.byteOffset, px.length), 1920, 360), 0, 0);
  for (const type of ['image/png', 'image/jpeg', 'image/webp']) {
    s = performance.now();
    for (let i = 0; i < 5; i++) await cv.convertToBlob({ type, quality: 0.95 });
    out[`encode_${type.split('/')[1]}_1920x360_ms`] = +((performance.now() - s) / 5).toFixed(2);
  }
  shadowLights.forEach((l) => (l.castShadow = true));
  out.draw_3cams_with_shadows_ms = await timeSteps(() => b.drawStep());
  // full pipeline (camera model + post) per camera, 1 sample and 12 samples, canvas output
  const full = async (n) => { for (const c of ['left', 'right', 'wrist']) { sim.setCamera(c); for (let i = 0; i < n; i++) await sim.render(); } };
  out.full_pipeline_1_sample_3cams_ms = await timeSteps(() => full(1));
  out.full_pipeline_12_samples_3cams_ms = await timeSteps(() => full(12));
  // WebCodecs: which encoders exist, and frames/s for the 1920x360 strip
  out.webcodecs = {};
  for (const codec of ['vp8', 'vp09.00.10.08', 'avc1.42001f', 'av01.0.04M.08']) {
    const cfg = { codec, width: 1920, height: 360, bitrate: 8e6, framerate: 20 };
    const sup = await VideoEncoder.isConfigSupported(cfg).catch((e) => ({ supported: false, error: String(e) }));
    if (!sup.supported) { out.webcodecs[codec] = 'unsupported'; continue; }
    let bytes = 0;
    const enc = new VideoEncoder({ output: (chunk) => { bytes += chunk.byteLength; }, error: (e) => { throw e; } });
    enc.configure(cfg);
    s = performance.now();
    for (let i = 0; i < 40; i++) {
      const f = new VideoFrame(cv, { timestamp: i * 50000 });
      enc.encode(f, { keyFrame: i % 20 === 0 }); f.close();
    }
    await enc.flush(); enc.close();
    out.webcodecs[codec] = { ms_per_frame: +((performance.now() - s) / 40).toFixed(2), kB_per_frame: +(bytes / 40 / 1024).toFixed(1) };
  }
  return out;
}, STEPS);

// page -> node transfer of one raw step (1920x360 RGBA = 2.7 MB) as base64
let t = Date.now();
for (let i = 0; i < 5; i++) await page.evaluate(async () => { const px = await window.bench.readRaw(); let bin = ''; for (let j = 0; j < px.length; j += 0x8000) bin += String.fromCharCode(...px.subarray(j, j + 0x8000)); return btoa(bin); });
res.readback_base64_transfer_to_node_ms = (Date.now() - t) / 5;
const png = await page.evaluate(async () => { window.bench.drawStep(); const px = await window.bench.readRaw();
  const cv = new OffscreenCanvas(1920, 360); cv.getContext('2d').putImageData(new ImageData(new Uint8ClampedArray(px.buffer, px.byteOffset, px.length), 1920, 360), 0, 0);
  const blob = await cv.convertToBlob({ type: 'image/png' }); const buf = new Uint8Array(await blob.arrayBuffer());
  let bin = ''; for (let j = 0; j < buf.length; j += 0x8000) bin += String.fromCharCode(...buf.subarray(j, j + 0x8000)); return btoa(bin); });
await writeFile(`${out}/step.png`, Buffer.from(png, 'base64'));

// several pages in one browser: aggregate draw + raw readback steps per second
if (PAGES > 1) {
  const pages = [page, ...(await Promise.all(Array.from({ length: PAGES - 1 }, openPage)))];
  const loop = (p) => p.evaluate(async (STEPS) => {
    const sim = window.sim, b = window.bench, n = sim.states.frames.length;
    sim.scene.traverse((o) => { if (o.isLight && o.castShadow) o.castShadow = false; });
    for (let i = 0; i < 3; i++) { b.drawStep(); await b.readRaw(); }
    const s = performance.now();
    for (let i = 0; i < STEPS; i++) { sim.setFrame(b.frame++ % n); b.drawStep(); await b.readRaw(); }
    return performance.now() - s;
  }, STEPS);
  t = Date.now();
  await Promise.all(pages.map(loop));
  res[`pages_${PAGES}_steps_per_s_draw_readback`] = +((PAGES * STEPS) / ((Date.now() - t) / 1000)).toFixed(1);
}
res.adapter = adapter;
console.log(JSON.stringify(res, null, 1));
await writeFile(`${out}/raster_bench.json`, JSON.stringify(res, null, 1));
await browser.close();
server.close();
