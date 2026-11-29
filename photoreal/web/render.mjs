// Headless batch renderer: same page as the viewer, driven by Playwright Chromium with WebGPU.
//   node render.mjs out/ [--frames 0,30,60] [--cameras left,right,wrist] [--random N] [--samples 12] [--set k=v,...]
// Writes out/<variation>_<frame>_<camera>.png and out/variations.json.
import { chromium } from 'playwright';
import { mkdir, writeFile } from 'node:fs/promises';
import { serve } from './serve.mjs';

const args = process.argv.slice(2);
const out = args[0];
if (!out) throw new Error('usage: node render.mjs <out dir> [options]');
const opt = (k, d) => { const i = args.indexOf(`--${k}`); return i < 0 ? d : args[i + 1]; };
const frames = opt('frames', '0').split(',').map(Number);
const cameras = opt('cameras', 'left,right,wrist').split(',');
const nRandom = Number(opt('random', '0'));
const samples = Number(opt('samples', '12'));
const fixed = Object.fromEntries((opt('set', '') || '').split(',').filter(Boolean).map((kv) => kv.split('=')).map(([k, v]) => [k, Number(v)]));

await mkdir(out, { recursive: true });
const port = 8700 + Math.floor(Math.random() * 200);
const server = await serve(port);
const browser = await chromium.launch({
  channel: 'chromium',  // the full build: the stripped headless shell raises spurious WebGPU texture errors and loses the device
  headless: true,
  // CHROME_ARGS adds platform flags (Linux NVIDIA: see modal_render.py).
  args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan,WebGPU', '--ignore-gpu-blocklist', ...(process.env.CHROME_ARGS || '').split(' ').filter(Boolean)],
});
const page = await browser.newPage({ viewport: { width: 640, height: 360 } });
page.on('console', (m) => { if (m.type() !== 'debug') console.log(`[page ${m.type()}] ${m.text()}`); });
page.on('response', (r) => { if (r.status() >= 400) console.log(`[http ${r.status()}] ${r.url()}`); });
page.on("pageerror", (e) => { throw new Error(`page error: ${e?.message} ${e?.stack ?? ""}`); });
const tl = Date.now();
await page.goto(`http://127.0.0.1:${port}/?headless=1&states=${opt('states', 'states.json')}`);
await page.waitForFunction(() => window.simReady === true, null, { timeout: 120000 });
if (fixed.background === 2) await page.evaluate(() => window.sim.useSplat());  // the splat loads on demand
const tLoad = Date.now() - tl;
const backend = await page.evaluate(() => window.sim.backend);
const adapter = await page.evaluate(async () => {
  const a = await navigator.gpu?.requestAdapter();
  return a ? `${a.info.vendor} ${a.info.architecture} ${a.info.device} ${a.info.description}`.trim() : 'none';
});
console.log(`backend: ${backend}, adapter: ${adapter}`);
// A software adapter (SwiftShader, llvmpipe) renders on the CPU, tens of times slower: refuse unless asked.
if (/swiftshader|llvmpipe|lavapipe/i.test(adapter) && !args.includes('--allow-cpu')) throw new Error(`software WebGPU adapter (${adapter}); pass --allow-cpu to accept it`);
if (backend !== 'webgpu' && !args.includes('--allow-webgl')) throw new Error('WebGPU unavailable in this browser; pass --allow-webgl to accept the WebGL2 backend');

const variations = [{ name: 'base', params: fixed }];
for (let i = 0; i < nRandom; i++) variations.push({ name: `rand${i}`, params: await page.evaluate((f) => ({ ...window.randomVariation(), ...f }), fixed) });

// One image: `samples` renders of the still scene (temporal filters converge), each followed by a wait for the GPU
// queue instead of capture()'s requestAnimationFrame wait. Same speed when rAF runs normally (profile_6: 2.4 to 3.4 s
// per 12-sample image both ways, alternated), but headless rAF was throttled to ~1 s per frame in some sessions
// (profile_before: 12 s per image); the queue wait never is. Same image: mean abs difference 0.3 to 0.9 levels of 255
// against --legacy, i.e. the sensor grain. The path tracer (renderer=1) keeps capture(), which has its own loop.
const legacy = args.includes('--legacy');
async function shot([cam, samples, legacy]) {
  const sim = window.sim;
  if (legacy || sim.params.renderer === 1) return sim.capture(cam, samples);  // the path tracer has its own loop
  if (sim.cameras[cam] !== sim.active) sim.setCamera(cam);
  for (let i = 0; i < samples; i++) { await sim.render(); await sim.renderer.backend.device.queue.onSubmittedWorkDone(); }
  return sim.renderer.domElement.toDataURL('image/png');
}
const t0 = Date.now();
let n = 0;
const writes = [], first = [], steady = [], seen = new Set();
for (const v of variations) {
  await page.evaluate((p) => window.sim.setParams(p), v.params);
  for (const f of frames) {
    await page.evaluate((i) => window.sim.setFrame(i), f);
    for (const cam of cameras) {
      const ts = Date.now();
      const url = await page.evaluate(shot, [cam, samples, legacy]);
      writes.push(writeFile(`${out}/${v.name}_${String(f).padStart(4, '0')}_${cam}.png`, Buffer.from(url.split(',')[1], 'base64')));
      (seen.has(cam) ? steady : first).push(Date.now() - ts);
      seen.add(cam);
      n++;
    }
  }
}
await Promise.all(writes);
const med = (a) => a.length ? a.slice().sort((x, y) => x - y)[a.length >> 1] : NaN;
console.log(`${n} images in ${((Date.now() - t0) / 1000).toFixed(1)} s (${samples} samples each; load ${(tLoad / 1000).toFixed(1)} s; `
  + `first image per camera ${med(first)} ms incl. shader compile, then ${med(steady)} ms per image)`);
await writeFile(`${out}/variations.json`, JSON.stringify(variations, null, 1));
await browser.close();
server.close();
