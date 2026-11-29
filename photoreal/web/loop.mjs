// Closed-loop page server for ../closed_loop.py: one persistent viewer page, driven over HTTP by the Python loop
// that steps the organisers' engine and the policy.
//   node loop.mjs            prints "loop <port>" once it listens
//   POST /load?scene=<dir under web/>&<sim params>   loads the page on that exported scene (export_scene.write_scene)
//   POST /params            body {knob: value}: sim.setParams (lighting, camera jitter, exposure) without a reload
//   POST /frames?t=<step>    body {bodyId: [x y z qw qx qy qz], cameras?: {name: [x y z qw qx qy qz fovy]}}: draws that state and answers the left, right and
//                            wrist 640x360 RGBA frames, concatenated (renderer 2: fast path; 0 and 1: sim.capture)
import { chromium } from 'playwright';
import { serve } from './serve.mjs';

const CAMS = ['left', 'right', 'wrist'], W = 640, H = 360;
let page = null, pixels = null;
async function body(req) { const chunks = []; for await (const c of req) chunks.push(c); return Buffer.concat(chunks); }

// In the page: pose the bodies, draw the 3 cameras, post the pixels back.
async function draw({ poses, t, cams, W, H }) {
  const sim = window.sim;
  for (const [name, c] of Object.entries(poses.cameras || {})) {  // the engine's cameras instead of the calibrated ones
    const cam = sim.cameras[name];
    cam.position.set(c[0], c[1], c[2]);
    cam.quaternion.set(c[4], c[5], c[6], c[3]);
    cam.fov = c[7];
    cam.updateProjectionMatrix();
  }
  delete poses.cameras;
  sim.setPoses(poses);
  sim.uniforms.frame.value = t % 1000;  // sensor noise seed: a function of the step
  let px;
  if (sim.params.renderer === 2) {
    const THREE = await import('three/webgpu');
    const rts = (window.loopTargets ??= cams.map(() => new THREE.RenderTarget(W, H, { type: THREE.UnsignedByteType, depthBuffer: false })));
    if (sim.fastDirty) await sim.prepareFast();
    sim.fastStep();
    px = await Promise.all(cams.map((c, i) => { sim.fastDraw(c, rts[i]); return sim.renderer.readRenderTargetPixelsAsync(rts[i], 0, 0, W, H); }));
  } else {
    const ctx = (window.loopContext ??= new OffscreenCanvas(W, H).getContext('2d', { willReadFrequently: true }));
    px = [];
    for (const c of cams) { await sim.capture(c); ctx.drawImage(sim.renderer.domElement, 0, 0); px.push(ctx.getImageData(0, 0, W, H).data); }
  }
  const r = await fetch('/loop/pixels', { method: 'POST', body: new Blob(px) });
  if (!r.ok) throw new Error(`POST pixels: HTTP ${r.status}`);
}

const server = await serve(0, async (req, res, url) => {
  if (req.method !== 'POST') return false;
  if (url.pathname === '/loop/pixels') { pixels = await body(req); res.writeHead(204).end(); return true; }
  if (url.pathname === '/load') {
    await page.goto(`http://127.0.0.1:${server.address().port}/?headless=1&states=states.json&${url.searchParams}`);
    await page.waitForFunction(() => window.simReady === true, null, { timeout: 300000 });
    const adapter = await page.evaluate(async () => { const a = await navigator.gpu.requestAdapter(); return `${a.info.vendor} ${a.info.architecture} ${a.info.description}`.trim(); });
    if (/swiftshader|llvmpipe|lavapipe/i.test(adapter)) throw new Error(`software WebGPU adapter (${adapter})`);
    res.writeHead(200).end(adapter);
    return true;
  }
  if (url.pathname === '/params') {  // body {knob: value}: sim.setParams on the loaded page (per-episode variation)
    await page.evaluate((p) => window.sim.setParams(p), JSON.parse(await body(req)));
    res.writeHead(204).end();
    return true;
  }
  if (url.pathname === '/frames') {
    await page.evaluate(draw, { poses: JSON.parse(await body(req)), t: Number(url.searchParams.get('t')), cams: CAMS, W, H });
    if (pixels.length !== CAMS.length * W * H * 4) throw new Error(`${pixels.length} bytes of pixels`);
    res.writeHead(200, { 'Content-Type': 'application/octet-stream', 'Content-Length': pixels.length }).end(pixels);
    return true;
  }
  return false;
});
const browser = await chromium.launch({ channel: 'chromium', headless: true,
  args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan,WebGPU', '--ignore-gpu-blocklist', ...(process.env.CHROME_ARGS || '').split(' ').filter(Boolean)] });
page = await browser.newPage({ viewport: { width: W, height: H } });
page.on('console', (m) => { if (m.type() === 'error' && !/404/.test(m.text())) console.error(`[page] ${m.text()}`); });
page.on('pageerror', (e) => { console.error(`page error: ${e?.message} ${e?.stack ?? ''}`); process.exit(1); });
console.log(`loop ${server.address().port}`);
process.on('SIGTERM', async () => { await browser.close(); process.exit(0); });
