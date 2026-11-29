// Renders with the Gaussian-splat background (background 2), which render.mjs and capture_compare.mjs do not load
// (sim.useSplat() is only called by the viewer). Same page, same capture loop as render.mjs (raster renderer).
//   node render_splat.mjs <out dir> --policy --states states_real.json --frames 0,4 --cameras left,right,wrist
//   node render_splat.mjs <out dir> --capture <cameras json> --frames 210,592 --scale 0.4 [--raw]
// --raw: the splat alone on black, no tone mapping, trained colours (sRGB out), to compare with gsplat's render of the
// same PLY (modal_splat.py render_ply).
// Writes render.mjs names (base_<kkkk>_<cam>.png) or capture_compare.mjs names (sim_<kkkk>.png).
import { chromium } from '../web/node_modules/playwright/index.mjs';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { serve } from '../web/serve.mjs';

const args = process.argv.slice(2);
const out = args[0];
const opt = (k, d) => { const i = args.indexOf(`--${k}`); return i < 0 ? d : args[i + 1]; };
const frames = opt('frames', '0').split(',').map(Number);
const samples = Number(opt('samples', '12'));
const fixed = { background: 2, renderer: 0, ...Object.fromEntries((opt('set', '') || '').split(',').filter(Boolean).map((kv) => kv.split('=')).map(([k, v]) => [k, Number(v)])) };
const capture = opt('capture', null);
const cams = capture ? JSON.parse(await readFile(capture, 'utf8')) : null;
const scale = Number(opt('scale', '0.4'));
const [w, h] = cams ? [Math.round(cams.width * scale), Math.round(cams.height * scale)] : [640, 360];

await mkdir(out, { recursive: true });
const port = 8600 + Math.floor(Math.random() * 90);
const server = await serve(port);
const browser = await chromium.launch({ channel: 'chromium', headless: true,
  args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan,WebGPU', '--ignore-gpu-blocklist', ...(process.env.CHROME_ARGS || '').split(' ').filter(Boolean)] });
const page = await browser.newPage({ viewport: { width: w, height: h } });
page.on('pageerror', (e) => { throw new Error(`page error: ${e?.message} ${e?.stack ?? ''}`); });
page.on('console', (m) => { if (m.type() === 'error') console.log('[page]', m.text()); });
await page.goto(`http://127.0.0.1:${port}/?headless=1&states=${opt('states', 'states.json')}`);
await page.waitForFunction(() => window.simReady === true, null, { timeout: 120000 });
const tl = Date.now();
await page.evaluate(async ([p, w, h, raw]) => {
  const sim = window.sim;
  await sim.useSplat();
  sim.setParams(raw ? { ...p, splatRaw: 1 } : p);
  sim.resize(w, h);
  if (raw) {
    sim.scene.traverse((o) => { if ((o.isMesh || o.isPoints || o.isLine) && o !== sim.splat.object) o.visible = false; });
    sim.scene.background = null;
    sim.scene.environment = null;
    sim.renderer.toneMapping = 0;  // THREE.NoToneMapping
    sim.splat.object.material.mrtNode = null;  // its MRT override would replace the plain pass's output
    sim.splat.object.material.needsUpdate = true;
  }
}, [fixed, w, h, args.includes('--raw')]);
console.log(`splat loaded in ${((Date.now() - tl) / 1000).toFixed(1)} s`);
if (!(await page.evaluate(() => window.sim.splat !== null))) throw new Error('no splat (assets/scene/venue_splat.json missing)');

async function shot([cam, samples, raw]) {
  const sim = window.sim;
  if (raw) {  // the scene pass alone (no screen-space GI, temporal AA or camera model), as gsplat composites
    await sim.renderer.renderAsync(sim.scene, sim.cameras[cam]);
    return sim.renderer.domElement.toDataURL('image/png');
  }
  if (sim.cameras[cam] !== sim.active) sim.setCamera(cam);
  for (let i = 0; i < samples; i++) { await sim.render(); await sim.renderer.backend.device.queue.onSubmittedWorkDone(); }
  return sim.renderer.domElement.toDataURL('image/png');
}
const t0 = Date.now();
let n = 0;
for (const f of frames) {
  if (cams) {
    const c = cams.frames[f];
    await page.evaluate(([m, k, s]) => window.sim.setProbe(m, k[0] * s, k[1] * s, k[2] * s, k[3] * s, Math.round(1920 * s), Math.round(1440 * s)),
      [c.cam_to_world_opencv, [c.fx, c.fy, c.cx, c.cy], scale]);
    const url = await page.evaluate(shot, ['probe', samples, args.includes('--raw')]);
    await writeFile(`${out}/sim_${String(f).padStart(4, '0')}.png`, Buffer.from(url.split(',')[1], 'base64'));
    n++;
  } else {
    await page.evaluate((i) => window.sim.setFrame(i), f);
    for (const cam of opt('cameras', 'left,right,wrist').split(',')) {
      const url = await page.evaluate(shot, [cam, samples, args.includes('--raw')]);
      await writeFile(`${out}/base_${String(f).padStart(4, '0')}_${cam}.png`, Buffer.from(url.split(',')[1], 'base64'));
      n++;
    }
  }
}
console.log(`${n} images in ${((Date.now() - t0) / 1000).toFixed(1)} s (${((Date.now() - t0) / n).toFixed(0)} ms per image, ${samples} samples)`);
await browser.close();
server.close();
