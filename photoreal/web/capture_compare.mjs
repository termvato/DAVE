// Render the scene from the LiDAR capture's real camera poses, for side-by-side checks against its video.
//   node capture_compare.mjs <cameras json> <out dir> --frames 0,100,200 [--set background=1,...] [--scale 0.5]
// Writes <out>/sim_<frame>.png at (scale x 1920) x (scale x 1440).
import { chromium } from 'playwright';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { serve } from './serve.mjs';

const [camsPath, out, ...args] = process.argv.slice(2);
const opt = (k, d) => { const i = args.indexOf(`--${k}`); return i < 0 ? d : args[i + 1]; };
const frames = opt('frames', '0').split(',').map(Number);
const scale = Number(opt('scale', '0.5'));
const fixed = Object.fromEntries((opt('set', '') || '').split(',').filter(Boolean).map((kv) => kv.split('=')).map(([k, v]) => [k, Number(v)]));
const cams = JSON.parse(await readFile(camsPath, 'utf8'));
const w = Math.round(cams.width * scale), h = Math.round(cams.height * scale);
await mkdir(out, { recursive: true });
const port = 8900 + Math.floor(Math.random() * 90);
const server = await serve(port);
const browser = await chromium.launch({ channel: 'chromium', headless: true, args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan,WebGPU', '--ignore-gpu-blocklist', ...(process.env.CHROME_ARGS || '').split(' ').filter(Boolean)] });
const page = await browser.newPage({ viewport: { width: w, height: h } });
page.on('response', (r) => { if (r.status() >= 400) console.log(`[http ${r.status()}] ${r.url()}`); });
page.on("pageerror", (e) => { throw new Error(`page error: ${e?.message} ${e?.stack ?? ""}`); });
page.on('console', (m) => { if (m.type() === 'error') console.log('[page]', m.text()); });
await page.goto(`http://127.0.0.1:${port}/?headless=1`);
await page.waitForFunction(() => window.simReady === true, null, { timeout: 120000 });
if (fixed.background === 2) await page.evaluate(() => window.sim.useSplat());  // the splat loads on demand
await page.evaluate(([p, w, h]) => { window.sim.setParams(p); window.sim.resize(w, h); }, [fixed, w, h]);
for (const f of frames) {
  const c = cams.frames[f];
  const url = await page.evaluate(async ([m, k, s]) => {
    window.sim.setProbe(m, k[0] * s, k[1] * s, k[2] * s, k[3] * s, Math.round(1920 * s), Math.round(1440 * s));
    const sim = window.sim;  // as render.mjs: wait on the GPU queue, not requestAnimationFrame (throttled headless)
    if (sim.params.renderer === 1) return sim.capture('probe', 12);  // the path tracer has its own loop
    if (sim.active !== sim.cameras.probe) sim.setCamera('probe');
    for (let i = 0; i < 12; i++) { await sim.render(); await sim.renderer.backend.device.queue.onSubmittedWorkDone(); }
    return sim.renderer.domElement.toDataURL('image/png');
  }, [c.cam_to_world_opencv, [c.fx, c.fy, c.cx, c.cy], scale]);
  await writeFile(`${out}/sim_${String(f).padStart(4, '0')}.png`, Buffer.from(url.split(',')[1], 'base64'));
}
console.log(`${frames.length} views -> ${out}`);
await browser.close();
server.close();
