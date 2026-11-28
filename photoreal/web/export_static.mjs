// Export the model's static geometry (MuJoCo world frame) for the LiDAR score.
//   node export_static.mjs <out prefix> [--set background=1,...]   -> <out>.f32 (xyz per vertex), <out>.json (labels)
import { chromium } from 'playwright';
import { writeFile } from 'node:fs/promises';
import { serve } from './serve.mjs';

const [out, ...args] = process.argv.slice(2);
const i = args.indexOf('--set');
const fixed = Object.fromEntries((i < 0 ? '' : args[i + 1]).split(',').filter(Boolean).map((kv) => kv.split('=')).map(([k, v]) => [k, Number(v)]));
const port = 8990 + Math.floor(Math.random() * 9);
const server = await serve(port);
const browser = await chromium.launch({ channel: 'chromium', headless: true, args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan,WebGPU', ...(process.env.CHROME_ARGS || '').split(' ').filter(Boolean)] });
const page = await browser.newPage();
page.on('response', (r) => { if (r.status() >= 400) console.log(`[http ${r.status()}] ${r.url()}`); });
page.on("pageerror", (e) => { throw new Error(`page error: ${e?.message} ${e?.stack ?? ""}`); });
await page.goto(`http://127.0.0.1:${port}/?headless=1`);
await page.waitForFunction(() => window.simReady === true, null, { timeout: 120000 });
const r = await page.evaluate((p) => { window.sim.setParams(p); return window.sim.exportStatic(); }, fixed);
await writeFile(`${out}.f32`, Buffer.from(r.positions, 'base64'));
await writeFile(`${out}.json`, JSON.stringify({ labels: r.labels, pivots: r.pivots }));
console.log(`${r.labels.reduce((a, l) => a + l[1], 0)} triangles in ${r.labels.length} meshes -> ${out}.f32`);
await browser.close();
server.close();
