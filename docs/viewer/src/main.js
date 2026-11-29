// Interactive viewer: orbit or policy cameras, every variation knob, demo motion. URL parameters set
// any knob (e.g. ?camera=left&hour=17&lamps=3) so the headless renderer and the viewer share one page.
import { GUI } from 'three/addons/libs/lil-gui.module.min.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { CellSim, DEFAULTS } from './sim.js';
import { LoadProgress } from './progress.js';
import { MODULES } from './venue.js';

const q = new URLSearchParams(location.search);
const headless = q.has('headless');
const status = document.getElementById('status');
// Headless image size: 640x360 (the policy cameras), or ?size=WxH (e.g. 320x180 for fast batch data: the policy
// resizes to 224 px anyway). The path tracer's buffers take this size at creation.
const [qw, qh] = (q.get('size') || '640x360').split('x').map(Number);
const size = headless ? { width: qw, height: qh } : { width: innerWidth, height: innerHeight };
const bar = document.getElementById('bar');
const show = (f, label) => { bar.style.width = `${(100 * f).toFixed(0)}%`; status.textContent = `loading ${label} ${(100 * f).toFixed(0)}%`; };
const weights = q.has('measure') ? null : await fetch('./assets/load_weights.json').then((r) => {
  if (!r.ok) throw new Error('assets/load_weights.json missing: run node measure_load.mjs');
  return r.json();
});
const STEPS = ['scene', 'tape and cameras', 'lights', 'robot extras', 'shaders',
  ...MODULES.map((m) => `venue: ${m}`)];
const progress = new LoadProgress(weights || Object.fromEntries(STEPS.map((k) => [k, 1])), show);
const sim = await new CellSim(document.getElementById('view'), size).init(q.get('scene') || './assets/scene/', q.get('states') || 'states.json', progress);
document.getElementById('progress').remove();
window.sim = sim;
const params = {};
for (const k of Object.keys(DEFAULTS)) if (q.has(k)) params[k] = Number(q.get(k));
if (params.background === 2) await sim.useSplat();
sim.setParams(params);
status.textContent = `${sim.backend} | ${sim.meta.task}`;

const view = { camera: q.get('camera') || 'orbit', play: !headless && q.get('play') === '1', frame: 0 };
const controls = new OrbitControls(sim.cameras.orbit, sim.renderer.domElement);
controls.target.set(0.6, 0.1, 0);  // three.js frame: table centre
// Start at three quarters of the default distance from the table centre (user: half was too close, 1.5x that)
// and cap zooming out there: further out, the orbit swings the camera into walls, furniture and plants.
const orbitCam = sim.cameras.orbit;
orbitCam.position.lerp(controls.target, 0.25);
controls.maxDistance = orbitCam.position.distanceTo(controls.target);
controls.update();

function useCamera(name) {
  sim.setCamera(name);
  if (headless) return;
  // Policy cameras keep their 16:9 frame, letterboxed in the window.
  const policy = name !== 'orbit';
  const w = policy ? Math.min(innerWidth, innerHeight * 16 / 9) : innerWidth;
  const h = policy ? w * 9 / 16 : innerHeight;
  sim.resize(Math.round(w), Math.round(h));
  controls.enabled = !policy;
}
useCamera(view.camera);
addEventListener('resize', () => useCamera(view.camera));

if (!headless) {
  const gui = new GUI({ title: 'Cell variation' });
  gui.add(view, 'camera', ['orbit', 'left', 'right', 'wrist']).onChange(useCamera);
  gui.add(view, 'play');
  const groups = {
    'Time and weather': { hour: [0, 24, 0.1], sunAzimuth: [0, 360, 1], cloud: [0, 1, 0.01], rain: [0, 1, 0.01] },
    'Interior lights': { ceiling: [0, 2, 0.01], ceilingKelvin: [2700, 6500, 50], roomGain: [0.2, 2, 0.01] },
    'Added lamps': { lamps: [0, 6, 1], lampSeed: [0, 100, 1], lampPower: [0, 4, 0.01], lampKelvin: [2200, 6500, 50] },
    'Robot and cameras': { robotDx: [-0.1, 0.1, 0.001], robotDy: [-0.1, 0.1, 0.001], robotYaw: [-5, 5, 0.1], camJitter: [0, 0.05, 0.001], camSeed: [0, 100, 1] },
    'Background and renderer': { background: [0, 2, 1], renderer: [0, 2, 1] },  // renderer: 0 raster, 1 path tracer, 2 fast (baked)
    'Sensor and materials': { exposure: [0.2, 3, 0.01], whiteBalance: [-1, 1, 0.01], noise: [0, 0.05, 0.001], vignette: [0, 1, 0.01], tableGloss: [0, 1, 0.01] },
  };
  for (const [title, knobs] of Object.entries(groups)) {
    const f = gui.addFolder(title);
    for (const [k, [lo, hi, step]] of Object.entries(knobs)) f.add(sim.params, k, lo, hi, step).onChange(async (v) => {
      if (k === 'background' && v === 2) await sim.useSplat();
      sim.setParams({ [k]: v });
    });
  }
  // Hour: the default slider spans the two calibrated real states, capture 2 (14:42, overcast day) to capture 3
  // (16:41, after dark); the real-arm run is at 15:30..16:00. The full day stays in a closed folder.
  const tw = gui.folders.find((f) => f._title === 'Time and weather');
  const hourCtl = tw.controllers.find((c) => c.property === 'hour');
  hourCtl.min(14.7).max(16.7).step(0.01).name('hour (14:42 .. 16:41)');
  tw.addFolder('Full day').close().add(sim.params, 'hour', 0, 24, 0.1).onChange((v) => { sim.setParams({ hour: v }); hourCtl.updateDisplay(); });
  gui.add({ randomize: () => { sim.setParams(randomVariation()); gui.controllersRecursive().forEach((c) => c.updateDisplay()); } }, 'randomize');
}

export function randomVariation(r = Math.random) {
  return {
    hour: 7 + 12 * r(), sunAzimuth: 360 * r(), cloud: r(), rain: r() < 0.3 ? r() : 0,
    ceiling: r() < 0.15 ? 0 : 0.5 + r(), ceilingKelvin: 3000 + 3000 * r(), roomGain: 0.7 + 0.6 * r(),
    lamps: Math.floor(4 * r()), lampSeed: Math.floor(1000 * r()), lampPower: 0.5 + 1.5 * r(), lampKelvin: 2400 + 3500 * r(),
    robotDx: 0.02 * (r() - 0.5), robotDy: 0.02 * (r() - 0.5), robotYaw: 1 * (r() - 0.5),
    camJitter: 0.015 * r(), camSeed: Math.floor(1000 * r()),
    exposure: 0.7 + 0.6 * r(), whiteBalance: r() - 0.5, noise: 0.005 + 0.02 * r(), vignette: 0.1 + 0.3 * r(),
    tableGloss: 0.3 + 0.5 * r(),
  };
}
window.randomVariation = randomVariation;

if (!headless) {
  sim.renderer.setAnimationLoop(() => {
    if (window.simPaused && window.simDrawn > 5) return;  // the deck pauses the renderer while its slide is not shown (after a few frames, so shaders are compiled)
    window.simDrawn = (window.simDrawn || 0) + 1;
    if (view.play) sim.setFrame(view.frame++);
    // Fast renderer: the first image of a lighting waits for its bake (about 5 s on an H100, 20 to 60 s on a laptop).
    status.textContent = sim.fastBusy ? `baking the lighting: ${sim.fast.bake.stage}` : `${sim.backend} | ${sim.meta.task}`;
    sim.render();
  });
}
window.simReady = true;
