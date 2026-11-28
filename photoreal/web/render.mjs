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
page.on('pageerror', (e) => { throw e; });
await page.goto(`http://127.0.0.1:${port}/?headless=1&states=${opt('states', 'states.json')}`);
await page.waitForFunction(() => window.simReady === true, null, { timeout: 120000 });
const backend = await page.evaluate(() => window.sim.backend);
console.log(`backend: ${backend}`);
if (backend !== 'webgpu' && !args.includes('--allow-webgl')) throw new Error('WebGPU unavailable in this browser; pass --allow-webgl to accept the WebGL2 backend');

const variations = [{ name: 'base', params: fixed }];
for (let i = 0; i < nRandom; i++) variations.push({ name: `rand${i}`, params: await page.evaluate((f) => ({ ...window.randomVariation(), ...f }), fixed) });

const t0 = Date.now();
let n = 0;
for (const v of variations) {
  await page.evaluate((p) => window.sim.setParams(p), v.params);
  for (const f of frames) {
    await page.evaluate((i) => window.sim.setFrame(i), f);
    for (const cam of cameras) {
      const url = await page.evaluate(([c, s]) => window.sim.capture(c, s), [cam, samples]);
      await writeFile(`${out}/${v.name}_${String(f).padStart(4, '0')}_${cam}.png`, Buffer.from(url.split(',')[1], 'base64'));
      n++;
    }
  }
}
console.log(`${n} images in ${((Date.now() - t0) / 1000).toFixed(1)} s (${samples} samples each)`);
await writeFile(`${out}/variations.json`, JSON.stringify(variations, null, 1));
await browser.close();
server.close();
