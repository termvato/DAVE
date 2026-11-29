// Path tracer benchmark and sample-count study: timings per stage and same-pose images at several sample counts.
//   node pt_bench.mjs <out dir> [--states states_heldout.json] [--frames 0,20] [--cameras left,right,wrist]
//        [--configs 512:0,64:0.5,32:0.5,24:0.5,16:1] [--set hour=15.7] [--size 320x180]
// configs: spp:adaptive[:bounces]. Writes <out>/pt_<frame>_<camera>_<spp>_<adaptive>[_<bounces>].png and <out>/pt_bench.json: per camera, prepare ms (first and
// after a robot move), ms per sample (trace + GPU drain), denoise ms, viewer frame ms (render() + drain), and the
// capture ms of each config. Compare the images with ../pt_quality.py.
import { chromium } from 'playwright';
import { mkdir, writeFile } from 'node:fs/promises';
import { serve } from './serve.mjs';

const args = process.argv.slice(2);
const out = args[0];
const opt = (k, d) => { const i = args.indexOf(`--${k}`); return i < 0 ? d : args[i + 1]; };
const frames = opt('frames', '0,20').split(',').map(Number);
const cameras = opt('cameras', 'left,right,wrist').split(',');
const configs = opt('configs', '512:0,64:0.5,32:0.5,24:0.5,16:1').split(',').map((c) => c.split(':').map(Number));
const fixed = Object.fromEntries((opt('set', '') || '').split(',').filter(Boolean).map((kv) => kv.split('=')).map(([k, v]) => [k, Number(v)]));
await mkdir(out, { recursive: true });
const port = 8400 + Math.floor(Math.random() * 190);
const server = await serve(port);
const browser = await chromium.launch({ channel: 'chromium', headless: true,
  args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan,WebGPU', '--ignore-gpu-blocklist', ...(process.env.CHROME_ARGS || '').split(' ').filter(Boolean)] });
const [W, H] = opt('size', '640x360').split('x').map(Number);
const page = await browser.newPage({ viewport: { width: W, height: H } });
page.on('response', (r) => { if (r.status() >= 400) console.log(`[http ${r.status()}] ${r.url()}`); });
page.on('pageerror', (e) => { throw new Error(`page error: ${e?.message} ${e?.stack ?? ''}`); });
const t0 = Date.now();
await page.goto(`http://127.0.0.1:${port}/?headless=1&size=${W}x${H}&states=${opt('states', 'states_heldout.json')}`);
await page.waitForFunction(() => window.simReady === true, null, { timeout: 180000 });
const loadS = (Date.now() - t0) / 1000;
const adapter = await page.evaluate(async () => { const a = await navigator.gpu.requestAdapter(); return `${a.info.vendor} ${a.info.architecture}`; });
console.log(`load ${loadS.toFixed(1)} s, adapter ${adapter}`);
if (args.includes('--dump-rects')) {
  console.log(await page.evaluate(() => {
    const out = [];
    window.sim.scene.traverse((l) => { if (l.isRectAreaLight && out.length < 6) { l.updateMatrixWorld(true); const e = l.matrixWorld.elements; out.push([l.width, l.height, l.intensity, l.color.getHexString(), e.map((v) => +v.toFixed(3))]); } });
    return JSON.stringify(out);
  }));
}

const result = { loadS, adapter, knobs: fixed, cameras: {} };
for (const f of frames) {
  for (const cam of cameras) {
    const r = await page.evaluate(async ([f, cam, configs, fixed]) => {
      const sim = window.sim, pt = sim.pt, dev = sim.renderer.backend.device;
      const drain = () => dev.queue.onSubmittedWorkDone();
      sim.setParams({ ...fixed, renderer: 1 });
      sim.setFrame(f);
      sim.setCamera(cam);
      let t = performance.now();
      await pt.prepare(sim.active); await drain();
      const prepareFirst = performance.now() - t;
      const rebuildStats = { texUploadMs: pt.stats.texUploadMs, bakeMs: pt.stats.bakeMs };
      // The same after a parameter change (setParams invalidates: what a slider move or a batch variation costs)
      sim.setParams({});
      t = performance.now();
      await pt.prepare(sim.active); await drain();
      rebuildStats.afterSetParamsMs = Math.round(performance.now() - t);
      rebuildStats.afterSetParams = { texUploadMs: pt.stats.texUploadMs, bakeMs: pt.stats.bakeMs };
      pt.samples = 0; pt.lastKey = null; await pt.prepare(sim.active);
      t = performance.now();
      pt.trace(sim.active, 16); await drain();
      const perSampleClean = (performance.now() - t) / 16;
      sim.setFrame(f + 1); sim.setFrame(f);  // a robot move: instances change
      t = performance.now();
      await pt.prepare(sim.active); await drain();
      const prepareMove = performance.now() - t;
      // Breakdown of the per-frame CPU work in prepare()
      const tm = (fn) => { const s = performance.now(); for (let i = 0; i < 5; i++) fn(); return (performance.now() - s) / 5; };
      const breakdown = {
        updateMatrixWorld: tm(() => sim.scene.updateMatrixWorld(true)),
        updateInstances: tm(() => pt.updateInstances()),
        lightsData: tm(() => pt.lightsData()),
        key: tm(() => { const { inst } = pt.updateInstances(); const { data: ld, count } = pt.lightsData();
          [Array.from(sim.active.matrixWorld.elements), Array.from(inst), Array.from(ld.subarray(0, 20 * count))].join(','); }),
      };
      // Per-sample cost by path depth (alternated, 3 repeats): bounces 0 = camera ray + direct light only.
      const depth = {};
      for (let rep = 0; rep < 3; rep++) for (const b of [0, 1, 2, 3]) {
        sim.params.ptBounces = b; pt.lastKey = null;
        await pt.prepare(sim.active); pt.samples = 0;
        const s0 = performance.now(); pt.trace(sim.active, 8); await drain();
        (depth[b] ??= []).push((performance.now() - s0) / 8);
      }
      // Light-loop cost: bounces 1 with every light against only the first light (each still casts a shadow ray).
      const lights = {};
      for (let rep = 0; rep < 3; rep++) for (const one of [false, true]) {
        sim.params.ptBounces = 1; pt.lastKey = null;
        await pt.prepare(sim.active); pt.samples = 0;
        const nL = pt.lightCount;
        if (one) pt.lightCount = 1;
        const s0 = performance.now(); pt.trace(sim.active, 8); await drain();
        pt.lightCount = nL;
        (lights[one ? 'one_light' : `all_${nL}_lights`] ??= []).push((performance.now() - s0) / 8);
      }
      // Instances in the top-level BVH, by mesh name, and the per-sample cost with the many-instance meshes hidden.
      const byMesh = {};
      for (const b of pt.instances) { const n = b.mesh ? (b.mesh.name || b.mesh.parent?.name || 'unnamed') : 'static'; byMesh[n] = (byMesh[n] || 0) + 1; }
      breakdown.instances = Object.fromEntries(Object.entries(byMesh).sort((a, b) => b[1] - a[1]).slice(0, 8));
      const many = new Set(pt.instances.filter((b) => b.mesh && b.mesh.isInstancedMesh && b.mesh.count > 8).map((b) => b.mesh));
      const inst = {};
      for (let rep = 0; rep < 3; rep++) for (const hide of [false, true]) {
        many.forEach((m) => (m.visible = !hide)); pt.invalidate(); pt.lastKey = null;
        await pt.prepare(sim.active); pt.samples = 0;
        const s0 = performance.now(); pt.trace(sim.active, 8); await drain();
        (inst[hide ? `hidden_${many.size}_instanced_meshes` : `all_${pt.instances.length}_instances`] ??= []).push((performance.now() - s0) / 8);
      }
      many.forEach((m) => (m.visible = true)); pt.invalidate(); pt.lastKey = null; await pt.prepare(sim.active);
      breakdown.ms_per_sample_by_instances = Object.fromEntries(Object.entries(inst).map(([k, v]) => [k, v.sort((a, b) => a - b)[1]]));
      breakdown.bounces1_ms_by_lights = Object.fromEntries(Object.entries(lights).map(([k, v]) => [k, v.sort((a, b) => a - b)[1]]));
      sim.params.ptBounces = fixed.ptBounces ?? 3; pt.lastKey = null; await pt.prepare(sim.active);
      breakdown.ms_per_sample_by_bounces = Object.fromEntries(Object.entries(depth).map(([k, v]) => [k, v.sort((a, b) => a - b)[1]]));
      pt.samples = 0;
      t = performance.now();
      pt.trace(sim.active, 16); await drain();
      const perSample = (performance.now() - t) / 16;
      t = performance.now();
      pt.resolve(sim.params.ptDenoise); await drain();
      const denoise = performance.now() - t;
      // Viewer: one progressive frame (prepare + 1 sample + denoise + camera model), steady state.
      for (let i = 0; i < 3; i++) { await sim.render(); await drain(); }
      const vt = [];
      for (let i = 0; i < 10; i++) { t = performance.now(); await sim.render(); await drain(); vt.push(performance.now() - t); }
      vt.sort((a, b) => a - b);
      const caps = {};
      for (const [spp, ad, bounces] of configs) {
        sim.setParams({ ptSamples: spp, ptAdaptive: ad, ptBounces: bounces ?? fixed.ptBounces ?? 3 });
        t = performance.now();
        const url = await sim.capture(cam);
        caps[`${spp}:${ad}${bounces === undefined ? '' : ':' + bounces}`] = { ms: Math.round(performance.now() - t), url };
      }
      return { prepareFirst, prepareMove, perSample: perSampleClean, denoise, viewerFrame: vt[5], caps, breakdown: { ...breakdown, lights: pt.lightCount, rectLights: pt.stats.rectLights, rebuild: rebuildStats } };
    }, [f, cam, configs, fixed]);
    const caps = {};
    for (const [k, v] of Object.entries(r.caps)) {
      await writeFile(`${out}/pt_${f}_${cam}_${k.replaceAll(':', '_')}.png`, Buffer.from(v.url.split(',')[1], 'base64'));
      caps[k] = v.ms;
    }
    const row = { prepare_first_ms: Math.round(r.prepareFirst), prepare_after_move_ms: +r.prepareMove.toFixed(1),
      ms_per_sample: +r.perSample.toFixed(2), prepare_breakdown_ms: r.breakdown, denoise_ms: +r.denoise.toFixed(2), viewer_frame_ms: +r.viewerFrame.toFixed(1), capture_ms: caps };
    result.cameras[`${f}_${cam}`] = row;
    console.log(f, cam, JSON.stringify(row));
  }
}
await writeFile(`${out}/pt_bench.json`, JSON.stringify(result, null, 1));
await browser.close();
server.close();
