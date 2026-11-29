// Measure the viewer's loading steps and write their durations to assets/load_weights.json (the progress bar's
// weights). Re-run when assets or modules change:  node measure_load.mjs [runs=2]
import { chromium } from 'playwright';
import { writeFile } from 'node:fs/promises';
import { serve } from './serve.mjs';

const runs = Number(process.argv[2] || 2);
const port = 8960 + Math.floor(Math.random() * 30);
const server = await serve(port);
const browser = await chromium.launch({ channel: 'chromium', headless: true, args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan,WebGPU'] });
const sums = {};
for (let r = 0; r < runs; r++) {
  const page = await browser.newPage({ viewport: { width: 1280, height: 720 } });
  page.on('pageerror', (e) => { throw e; });
  await page.goto(`http://127.0.0.1:${port}/?measure=1&background=1`);
  await page.waitForFunction(() => window.loadTimes, null, { timeout: 300000 });
  const t = await page.evaluate(() => window.loadTimes);
  for (const [k, v] of Object.entries(t)) sums[k] = (sums[k] || 0) + v / runs;
  await page.close();
}
const weights = Object.fromEntries(Object.entries(sums).map(([k, v]) => [k, Math.round(v * 1000) / 1000]));
await writeFile(new URL('./assets/load_weights.json', import.meta.url), JSON.stringify(weights, null, 1));
console.log(weights);
await browser.close();
server.close();
