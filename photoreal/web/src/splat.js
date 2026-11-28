// Gaussian-splat background of the venue (owned by the splatting work; pipeline in photoreal/splat/).
// loadSplat adds the splat to sim.world (MuJoCo frame) and returns { object, setParams(p) }, or null when
// assets/scene/venue_splat.json is absent.
//
// The splat is trained on Modal (photoreal/splat/modal_splat.py, gsplat 3DGS-MCMC) directly in the metric world
// frame (MuJoCo: z up, metres, table top z = 0), from LiDAR captures 1 and 2 (ARKit poses registered to the world)
// and the venue video (COLMAP, aligned on posed capture frames), so it is drawn with an identity transform. The
// robot, table, fixture and parts volume is cropped out at export (they are MuJoCo meshes).
//
// A splat carries the capture's baked light: it is not relit. Its colours are the phone's sRGB pixels. The camera
// model (src/camera_model.js, the last stage) multiplies scene-linear radiance by renderer_calibration.exposure_rgb,
// the camera's relative gain and its auto exposure / white balance, then clips and encodes sRGB (no tone curve). So
// the splat emits the phone's linear colour divided by exposure_rgb: under the reference (right) camera at unit auto
// gains it reproduces the phone's pixels; the other cameras apply their own measured gains to the same radiance, and
// the exposure / white-balance knobs act on it as on the meshes. Time-of-day knobs scale it by how bright the room
// is relative to the defaults: interior light gain and ceiling colour temperature on most pixels, sky gain on bright
// (window) pixels, times splatGain.
import * as THREE from 'three/webgpu';
import { Fn, vec3, vec4, uniform, dot, mix, smoothstep, sRGBTransferEOTF } from 'three/tsl';
import { GaussianSplatPLYLoader } from 'three/addons/loaders/GaussianSplatPLYLoader.js';
import { DEFAULTS, kelvin } from './sim.js';
import { MEASURED } from './camera_model.js';

// three.js r187 GaussianSplat, patched at load time (its source text, two edits) to draw like gsplat,
// the trainer: a +-3 sigma kernel instead of +-2 (the cut tails left gaps between the MCMC fit's overlapping splats,
// through which far splats showed as discs and shards). Checked against gsplat renders of the same PLY at the same
// capture poses (photoreal/splat/modal_splat.py render_ply). Widening its off-screen culling (CLIP_XY 1.4) as well was
// tried and made it worse: without gsplat's clamp of the projection Jacobian, near off-screen splats blow up.
// Remaining gap to gsplat: some large near-camera splats still draw with visible edges.
async function patchedGaussianSplat() {
  const url = new URL('../node_modules/three/examples/jsm/objects/GaussianSplat.js', import.meta.url);
  let src = await (await fetch(url)).text();
  const edits = [
    ["'../gpgpu/CountingSort.js'", "'three/addons/gpgpu/CountingSort.js'"],
    ["'../utils/GaussianSplatUtils.js'", "'three/addons/utils/GaussianSplatUtils.js'"],
    ['r2.greaterThan( 4 )', 'r2.greaterThan( 9 )'],
    ['- 2, - 2, 0,\n\t\t2, - 2, 0,\n\t\t2, 2, 0,\n\t\t- 2, 2, 0', '- 3, - 3, 0,\n\t\t3, - 3, 0,\n\t\t3, 3, 0,\n\t\t- 3, 3, 0'],
  ];
  for (const [a, b] of edits) {
    if (!src.includes(a)) throw new Error(`GaussianSplat.js patch: '${a}' not found (three.js version changed?)`);
    src = src.replace(a, b);
  }
  const mod = await import(URL.createObjectURL(new Blob([src], { type: 'text/javascript' })));
  return mod.GaussianSplat;
}

export async function loadSplat(sim) {
  const base = './assets/scene/';
  const r = await fetch(base + 'venue_splat.json');
  if (r.status === 404) return null;
  if (!r.ok) throw new Error(`venue_splat.json: HTTP ${r.status}`);
  const meta = await r.json();
  const geometry = await new GaussianSplatPLYLoader().loadAsync(base + meta.ply);
  const GaussianSplat = await patchedGaussianSplat();
  const splat = new GaussianSplat(geometry);
  splat.name = 'venue_splat';
  splat.frustumCulled = false;
  splat.renderOrder = 10;  // after the opaque cell, which occludes it through the depth test

  if (meta.frame !== 'world') throw new Error(`venue_splat.json: frame ${meta.frame}, expected world`);
  sim.world.add(splat);

  const calib = MEASURED.renderer_calibration.exposure_rgb;
  const u = {
    sensor: uniform(new THREE.Vector3(1 / calib[0], 1 / calib[1], 1 / calib[2])),
    interior: uniform(new THREE.Vector3(1, 1, 1)),
    sky: uniform(1.0),
  };
  const raw = splat.material.colorNode;
  splat.material.colorNode = Fn(() => {
    const y = sRGBTransferEOTF(raw.rgb.clamp(0, 1));
    const lum = dot(y, vec3(0.2126, 0.7152, 0.0722));
    const gain = mix(u.interior, vec3(u.sky), smoothstep(0.55, 0.85, lum));
    return vec4(y.mul(u.sensor).mul(gain), raw.a);
  })();

  // Room gains under the default variation (the capture's light): set the defaults once, read, restore.
  const saved = { ...sim.params };
  sim.setParams({ ...DEFAULTS });
  const ref = { interior: sim.uniforms.interiorGain.value, sky: sim.uniforms.skyGain.value, kelvin: DEFAULTS.ceilingKelvin };
  sim.setParams(saved);
  return {
    object: splat,
    setParams(p) {
      const g = sim.uniforms;
      const k = kelvin(p.ceilingKelvin), k0 = kelvin(ref.kelvin);
      const gain = (p.splatGain ?? 1) * p.roomGain;
      const gi = gain * g.interiorGain.value / ref.interior;
      u.interior.value.set(gi * k.r / k0.r, gi * k.g / k0.g, gi * k.b / k0.b);
      u.sky.value = gain * g.skyGain.value / ref.sky;
    },
  };
}
