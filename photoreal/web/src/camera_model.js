// Camera model: everything from the lens to the stored pixel, per policy camera (owned by the camera-model work).
// Input: the scene-linear HDR colour node the lighting pipeline produces (before tone mapping), and the camera
// name ('left' | 'right' | 'wrist' | other). Output: the display colour node written to the 8-bit image.
// The lighting pipeline (sim.js buildPipeline) calls cameraModel() as its last stage.
//
// Stages, in the order the real camera applies them:
//  1. exposure and white balance gains on linear light (params.exposure, params.whiteBalance; same semantics as
//     before, splat.js inverts them);
//  2. lens shading (vignetting), measured per camera;
//  3. tone curve: three.js NeutralToneMapping + sRGB (the lighting calibration is made against it; the real
//     camera's own curve is not separable from the scene without a chart, see photoreal/camera/README notes in
//     the report);
//  4. ISP sharpening: unsharp mask in display space, measured on real edges (camera/edge_stats.py);
//  5. sensor noise: a measured level-dependent table, a shared luma part and a per-channel (chroma) part, each
//     correlated over a 3x3 neighbourhood (demosaicing), a fresh draw per frame (camera/noise_fit.py);
// then the canvas quantises to 8 bits. Lens distortion: none measurable (camera/distortion_fit.py: |k1| below its
// bootstrap uncertainty on all three cameras), so the pinhole projection stays.
// The delivery chain (JPEG q80 4:2:2, then the dataset's H.264) is an offline pass: photoreal/camera/codec.py.
import * as THREE from 'three/webgpu';
import {
  Fn, vec2, vec3, vec4, float, uniform, screenUV, hash, convertToTexture, renderOutput, sRGBTransferEOTF, sRGBTransferOETF, uint, sqrt, log, cos, max, dot,
} from 'three/tsl';
import { kelvin } from './sim.js';

// Measured per camera. Sources: photoreal/camera/*.py on dataset episode 0 raw JPEGs (tmp/camera/ep0) and the
// dataset policy frames web/out/real; numbers and uncertainties in photoreal/measured/camera_model.json.
// noise.sigma: pre-JPEG noise std in 8-bit display levels at luma KNOTS (camera/noise_fit.py); chroma: weight of
// the per-channel part against the shared luma part; blurL / blurC: 3x3 Gaussian sigma (px) of those parts; kb:
// blue-channel noise factor. sharpen: unsharp mask (camera/sharpen_fit.py). Lens shading: not separable from the
// lighting (camera/vignette_fit.py, see the report), so none by default; params.camVignette is k in 1 - k d^2
// (d = 1 at the corner, linear light) for randomisation.
const KNOTS = [32, 64, 96, 128, 160, 192, 224];
export const CAMERAS = {
  left: {
    noise: { sigma: [1.44, 2.64, 1.62, 1.10, 0.92, 1.14, 0.80], chroma: 5.46, blurL: 0.43, blurC: 1.2, kb: 1.58 },
    // colour: c' = gain (Y + saturation (c - Y)) on sRGB-decoded display values, relative to the right camera
    // (camera/colour_fit.py, 12 same-pose frames per camera; absolute fit: left gains 0.525 0.581 0.562 sat 0.843,
    // right 0.783 0.873 0.805 sat 0.888, wrist 0.784 0.872 0.712 sat 1.544; the common part is a lighting level).
    colour: { gain: [0.670, 0.666, 0.698], saturation: 0.95 },
    // black: veiling glare / black-level lift, lin' = black + (1 - black) lin (luma 1st percentile, 12 same-pose
    // frames: real 15, render 1 before the lift).
    black: 0.0045,
    jitter: 0.0055,  // per-frame, per-channel gain std (auto exposure micro-steps; ep 0 static pixels)
    sharpen: { amount: 0.8, radius: 1.0 },
  },
  right: {
    noise: { sigma: [1.52, 2.68, 1.96, 1.57, 1.56, 1.32, 1.69], chroma: 1.27, blurL: 0.30, blurC: 1.2, kb: 1.64 },
    colour: { gain: [1, 1, 1], saturation: 1 },
    black: 0.0035,  // luma 1st percentile: real 17, render 7 before the lift
    jitter: 0.0011,
    sharpen: { amount: 0.8, radius: 0.7 },
  },
  wrist: {
    noise: { sigma: [2.78, 2.08, 2.69, 2.58, 0.79, 1.43, 0.65], chroma: 1.43, blurL: 0.41, blurC: 1.2, kb: 1.60 },
    // Saturation: the fixture-and-frame fit gives 1.74 +- 0.18 but clips the render's fixture red to 0; the mean
    // frame saturation ratio wrist / right (real 0.200 / 0.146 against render 0.306 / 0.189 at 1.74) gives 1.47.
    colour: { gain: [1.0, 1.0, 0.884], saturation: 1.47 },
    black: 0.016,  // luma 1st percentile: real 39, render 14 before the lift (close bright table: veiling glare)
    jitter: 0.0004,
    sharpen: { amount: 0.8, radius: 1.5 },
  },
};
// Knobs in sim.params, added here if absent: camNoise and camSharpen multiply the measured values (1 = as
// measured), camVignette is the shading k itself (0 = none).
export const CAMERA_PARAM_DEFAULTS = { camNoise: 1, camSharpen: 1, camVignette: 0 };

// Standard normal from two PCG hashes (Box-Muller); seed is a uint.
const gauss = (seed) => {
  const u1 = max(hash(seed.mul(2)), float(1e-7));
  const u2 = hash(seed.mul(2).add(1));
  return sqrt(log(u1).mul(-2)).mul(cos(u2.mul(2 * Math.PI)));
};

export function cameraModel(hdrColor, cameraName, sim) {
  for (const [k, v] of Object.entries(CAMERA_PARAM_DEFAULTS)) if (!(k in sim.params)) sim.params[k] = v;
  const exposure = uniform(1).onRenderUpdate(() => sim.params.exposure);
  const wb = uniform(new THREE.Vector3(1, 1, 1)).onRenderUpdate(() => {
    const c = kelvin(6500 - 2500 * sim.params.whiteBalance);
    return new THREE.Vector3(c.r, c.g, c.b).multiplyScalar(3 / (c.r + c.g + c.b));
  });
  const cam = CAMERAS[cameraName];
  if (!cam) return renderOutput(vec4(hdrColor.rgb.mul(wb.mul(exposure)), 1)).rgb;  // viewer cameras: no sensor
  const frame = sim.uniforms.frame;
  const noiseK = uniform(0).onRenderUpdate(() => sim.params.camNoise);
  // Auto-exposure micro-steps: an independent gain draw per frame and channel.
  const fseed = uint(frame).mul(8).add(3000000000);
  const jitter = vec3(gauss(fseed), gauss(fseed.add(1)), gauss(fseed.add(2))).mul(noiseK.mul(cam.jitter)).add(1);
  const gains = wb.mul(exposure).mul(jitter);

  const tex = convertToTexture(hdrColor);
  const size = vec2(sim.size.width, sim.size.height);
  const texel = vec2(1 / sim.size.width, 1 / sim.size.height);
  const vigK = uniform(0).onRenderUpdate(() => sim.params.camVignette);
  const sharpK = uniform(0).onRenderUpdate(() => cam.sharpen.amount * sim.params.camSharpen);

  // Display colour at a uv: gains, lens shading, tone curve, then the camera's own colour processing.
  const colourGain = vec3(...cam.colour.gain);
  const display = (uv) => {
    const d = uv.sub(0.5).mul(vec2(16 / 9, 1)).div(Math.hypot(16 / 9, 1) / 2);  // 0 centre, 1 corner
    const shade = float(1).sub(vigK.mul(dot(d, d)));
    const lin = sRGBTransferEOTF(renderOutput(vec4(tex.sample(uv).rgb.mul(gains).mul(shade), 1)).rgb.clamp(0, 1));
    const lifted = lin.mul(1 - cam.black).add(cam.black);
    const Y = vec3(dot(lifted, vec3(0.2126, 0.7152, 0.0722)));
    return sRGBTransferOETF(Y.add(lifted.sub(Y).mul(cam.colour.saturation)).mul(colourGain).clamp(0, 1));
  };

  // 3x3 Gaussian weights normalised to unit output variance for white input (as kernel3 in noise_fit.py).
  const kernel3 = (b) => {
    const w = [];
    for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) w.push(Math.exp(-(dx * dx + dy * dy) / (2 * b * b)));
    const norm = Math.sqrt(w.reduce((a, x) => a + x * x, 0));
    return w.map((x) => x / norm);
  };

  return Fn(() => {
    const uv = screenUV;
    const c = display(uv);
    // Unsharp mask: centre minus a 3x3 Gaussian of `radius` px (as unsharp() in camera/sharpen_fit.py).
    const r = cam.sharpen.radius;
    const w1 = Math.exp(-1 / (2 * r * r)), w2 = Math.exp(-2 / (2 * r * r)), wsum = 1 + 4 * w1 + 4 * w2;
    const o = texel;
    const ring1 = display(uv.add(vec2(o.x, 0))).add(display(uv.sub(vec2(o.x, 0))))
      .add(display(uv.add(vec2(0, o.y)))).add(display(uv.sub(vec2(0, o.y))));
    const ring2 = display(uv.add(o)).add(display(uv.sub(o)))
      .add(display(uv.add(vec2(o.x, o.y.negate())))).add(display(uv.add(vec2(o.x.negate(), o.y))));
    const blur = c.add(ring1.mul(w1)).add(ring2.mul(w2)).div(wsum);
    const sharp = c.add(c.sub(blur).mul(sharpK)).clamp(0, 1);

    // Noise (as make_noise() in camera/noise_fit.py): sigma(Y) piecewise linear over KNOTS, in 8-bit levels.
    const n = cam.noise;
    const Y = dot(sharp, vec3(0.299, 0.587, 0.114)).mul(255);
    let sigma = float(n.sigma[0]);
    for (let i = 0; i < KNOTS.length - 1; i++) {
      const t = Y.sub(KNOTS[i]).div(KNOTS[i + 1] - KNOTS[i]).clamp(0, 1);
      sigma = sigma.add(t.mul(n.sigma[i + 1] - n.sigma[i]));
    }
    const px = uv.mul(size).floor();
    const kl = kernel3(n.blurL), kc = kernel3(n.blurC);
    let luma = float(0), chroma = vec3(0);
    let i = 0;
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
