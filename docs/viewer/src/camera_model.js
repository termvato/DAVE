// Camera model: everything from the lens to the stored pixel, per policy camera (owned by the camera-model work).
// Input: the scene-linear HDR colour node the lighting pipeline produces (radiance, 1.0 = 159 cd/m2; a white
// diffuse surface under pi units reads 1.0), and the camera name ('left' | 'right' | 'wrist' | other). Output:
// the display colour node written to the 8-bit image. sim.js buildPipeline calls it as the last stage.
//
// The parameters and the formula in words are data: photoreal/measured/camera_model.json (served as
// assets/camera_model.json, a link). photoreal/camera/apply_camera.py is the numpy reference of the same
// stages. In order:
//  1. gains on linear light: renderer calibration x per-camera relative gain x per-frame jitter x partial auto
//     exposure and auto white balance from the frame's mean radiance, times the
//     randomisation knobs params.exposure and params.whiteBalance relative to their DEFAULTS;
//  2. lens shading (params.camVignette, 0 by default: not separable from the lighting, see the JSON);
//  3. sensor clipping at 1 (hard, as the real highlights clip), sRGB encoding at the end;
//  4. black lift and saturation about the luma, on linear values;
//  5. optics PSF (3x3 Gaussian) then ISP unsharp mask (3x3 Gaussian);
//  6. sensor noise: level-dependent table, luma and chroma parts, 3x3 correlated, fresh per frame;
// then 8-bit quantisation. Lens distortion: none measurable, pinhole kept. The delivery chain (JPEG q80 4:2:2,
// the dataset's H.264) is an offline pass: photoreal/camera/codec.py.
// Knobs in sim.params (added here if absent): camNoise, camSharpen multiply the measured values; camVignette is
// the shading k; camRaw = 1 outputs the plain tone-mapped radiance (calibration renders).
import * as THREE from 'three/webgpu';
import {
  Fn, vec2, vec3, vec4, float, uniform, screenUV, hash, convertToTexture, renderOutput, sRGBTransferOETF, uint, sqrt, log, cos, max, dot,
} from 'three/tsl';
import { kelvin, DEFAULTS } from './sim.js';

export const MEASURED = await (await fetch(new URL('../assets/camera_model.json', import.meta.url))).json();
export const CAMERA_PARAM_DEFAULTS = { camNoise: 1, camSharpen: 1, camVignette: 0, camRaw: 0 };

// Standard normal from two PCG hashes (Box-Muller); seed is a uint.
const gauss = (seed) => {
  const u1 = max(hash(seed.mul(2)), float(1e-7));
  const u2 = hash(seed.mul(2).add(1));
  return sqrt(log(u1).mul(-2)).mul(cos(u2.mul(2 * Math.PI)));
};

// 3x3 Gaussian weights (row-major, dy then dx), normalised to unit sum or to unit output variance.
const gauss3 = (b, unitVariance) => {
  const w = [];
  for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) w.push(b > 0 ? Math.exp(-(dx * dx + dy * dy) / (2 * b * b)) : (dx === 0 && dy === 0 ? 1 : 0));
  const norm = unitVariance ? Math.sqrt(w.reduce((a, x) => a + x * x, 0)) : w.reduce((a, x) => a + x, 0);
  return w.map((x) => x / norm);
};

export function cameraModel(hdrColor, cameraName, sim) {
  for (const [k, v] of Object.entries(CAMERA_PARAM_DEFAULTS)) if (!(k in sim.params)) sim.params[k] = v;
  const cam = MEASURED.cameras[cameraName];
  if (!cam || sim.params.camRaw) return renderOutput(vec4(hdrColor.rgb, 1)).rgb;  // viewer cameras, calibration

  // Randomisation knobs relative to their defaults (the defaults give unit gains).
  const wbGains = (w) => { const c = kelvin(6500 - 2500 * w); return new THREE.Vector3(c.r, c.g, c.b).multiplyScalar(3 / (c.r + c.g + c.b)); };
  const wb0 = wbGains(DEFAULTS.whiteBalance);
  const knobs = uniform(new THREE.Vector3(1, 1, 1)).onRenderUpdate(() => wbGains(sim.params.whiteBalance).divide(wb0).multiplyScalar(sim.params.exposure / DEFAULTS.exposure));
  const frame = sim.uniforms.frame;
  const noiseK = uniform(0).onRenderUpdate(() => sim.params.camNoise);
  const fseed = uint(frame).mul(8).add(3000000000);
  const jitter = vec3(gauss(fseed), gauss(fseed.add(1)), gauss(fseed.add(2))).mul(noiseK.mul(cam.jitter)).add(1);
  const calib = MEASURED.renderer_calibration.exposure_rgb;
  const tex = convertToTexture(hdrColor);
  // Partial auto exposure and grey-world auto white balance from the frame's mean radiance on a 12 x 7 grid
  // (as auto_gains() in camera/apply_camera.py).
  let mean = vec3(0);
  for (let j = 0; j < 7; j++) for (let i = 0; i < 12; i++) mean = mean.add(tex.sample(vec2((i + 0.5) / 12, (j + 0.5) / 7)).rgb);
  mean = max(mean.div(84), vec3(1e-6)).toVertexStage();  // the same for every pixel: 84 taps per vertex, not per pixel
  const a = cam.auto;
  const M = max(dot(mean, vec3(0.2126, 0.7152, 0.0722)), float(1e-6));
  const ae = float(a.ref_luma).div(M).pow(a.alpha);
  const awb = vec3(float(a.ref_rg).div(mean.x.div(mean.y)).pow(a.beta_r), 1, float(a.ref_bg).div(mean.z.div(mean.y)).pow(a.beta_b));
  const gains = knobs.mul(jitter).mul(vec3(...calib.map((g, i) => g * cam.relative_gain[i]))).mul(awb.mul(ae));

  const size = vec2(sim.size.width, sim.size.height);
  const texel = vec2(1 / sim.size.width, 1 / sim.size.height);
  const vigK = uniform(0).onRenderUpdate(() => sim.params.camVignette);
  const sharpK = uniform(0).onRenderUpdate(() => cam.sharpen.amount * sim.params.camSharpen);

  // Display value at a pixel offset (dx, dy): gains, shading, sensor clip, black lift, saturation, sRGB.
  const display = (dx, dy) => {
    const uv = screenUV.add(texel.mul(vec2(dx, dy)));
    const d = uv.sub(0.5).mul(vec2(16 / 9, 1)).div(Math.hypot(16 / 9, 1) / 2);  // 0 centre, 1 corner
    const shade = float(1).sub(vigK.mul(dot(d, d)));
    const lin = tex.sample(uv).rgb.mul(gains).mul(shade).clamp(0, 1);  // the sensor clips: no soft shoulder
    const lifted = lin.mul(1 - cam.black).add(cam.black);
    const Y = vec3(dot(lifted, vec3(0.2126, 0.7152, 0.0722)));
    return sRGBTransferOETF(Y.add(lifted.sub(Y).mul(cam.saturation)).clamp(0, 1));
  };

  return Fn(() => {
    // 5x5 display taps -> PSF at the 3x3 centre positions -> unsharp mask at the centre.
    const taps = {};
    const R = cam.psf > 0 ? 2 : 1;
    for (let dy = -R; dy <= R; dy++) for (let dx = -R; dx <= R; dx++) taps[`${dx},${dy}`] = display(dx, dy);
    const kp = gauss3(cam.psf, false), ku = gauss3(cam.sharpen.radius, false);
    const psfAt = (x, y) => {
      if (cam.psf <= 0) return taps[`${x},${y}`];
      let s = vec3(0), i = 0;
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++, i++) s = s.add(taps[`${x + dx},${y + dy}`].mul(kp[i]));
      return s;
    };
    const P = {};
    for (let y = -1; y <= 1; y++) for (let x = -1; x <= 1; x++) P[`${x},${y}`] = psfAt(x, y);
    let blur = vec3(0), i = 0;
    for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++, i++) blur = blur.add(P[`${dx},${dy}`].mul(ku[i]));
    const c = P['0,0'];
    const sharp = c.add(c.sub(blur).mul(sharpK)).clamp(0, 1);

    // Noise: sigma(luma) piecewise linear over the knots, in 8-bit levels.
    const n = cam.noise;
    const Yl = dot(sharp, vec3(0.299, 0.587, 0.114)).mul(255);
    let sigma = float(n.sigma[0]);
    for (let k = 0; k < n.knots.length - 1; k++) {
      const t = Yl.sub(n.knots[k]).div(n.knots[k + 1] - n.knots[k]).clamp(0, 1);
      sigma = sigma.add(t.mul(n.sigma[k + 1] - n.sigma[k]));
    }
    const px = screenUV.mul(size).floor();
    const kl = gauss3(n.blur_l, true), kc = gauss3(n.blur_c, true);
    let luma = float(0), chroma = vec3(0);
    i = 0;
    for (let dy = -1; dy <= 1; dy++) {
      for (let dx = -1; dx <= 1; dx++, i++) {
        const p = px.add(vec2(dx + 2, dy + 2));
        const base = uint(p.x).add(uint(p.y).mul(1024)).add(uint(frame).mul(524288)).mul(4);
        luma = luma.add(gauss(base).mul(kl[i]));
        chroma = chroma.add(vec3(gauss(base.add(1)), gauss(base.add(2)), gauss(base.add(3))).mul(kc[i]));
      }
    }
    const field = vec3(luma).add(chroma.mul(n.chroma)).div(Math.sqrt(1 + n.chroma * n.chroma)).mul(vec3(1, 1, n.kb));
    return sharp.add(field.mul(sigma).mul(noiseK).div(255)).clamp(0, 1);
  })();
}
