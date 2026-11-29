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
import {
  Fn, If, Discard, instanceIndex, positionGeometry, highpModelViewMatrix, cameraProjectionMatrix, cameraViewport, storage,
  varyingProperty, vec2, vec3, vec4, float, uniform, dot, sqrt, max, min, exp, atan, cos, sin, mix, smoothstep, select,
  sRGBTransferEOTF, mrt,
} from 'three/tsl';
import { GaussianSplat } from 'three/addons/objects/GaussianSplat.js';
import { GaussianSplatPLYLoader } from 'three/addons/loaders/GaussianSplatPLYLoader.js';
import { PLYLoader } from 'three/addons/loaders/PLYLoader.js';
import { DEFAULTS, kelvin } from './sim.js';
import { MEASURED } from './camera_model.js';

// three.js r187 GaussianSplat keeps its loading, buffers, spherical-harmonics pass and depth sort; its vertex and
// fragment stages are replaced to draw as gsplat (the trainer, gsplat 1.5.3 persp_proj + rasterize, antialiased
// mode) does. Differences found by rendering the same PLY with both at the same poses:
//  - projection Jacobian: gsplat clamps the mean's tangent to 1.6x the half field of view (lim = (W/2 + 0.3 W) / fx),
//    so splats near the camera and off screen keep a bounded footprint; three.js does not and culls centres beyond
//    1.4x the clip box instead (which left holes, through which far splats showed as discs and shards);
//  - culling: gsplat draws a splat whenever its 3-sigma box touches the image (and its depth is beyond 0.01 m);
//  - kernel: gsplat 3 sigma (three.js 2 sigma) with alpha = min(0.999, o * comp * exp(-r2 / 2)), skipped below 1/255;
//  - colour: three.js stores the base colour (SH degree 0) as clamped bytes; 36 % of the fitted splats have a base
//    colour outside [0, 1] (the higher bands bring them back), so the base colour and opacity are read as floats.
// Same 0.3 px low-pass and opacity compensation sqrt(det / det_blurred) as the antialiased training.
function gsplatNodes(splat, base) {
  const B = splat._buffers, sort = splat._sort;
  const uv = varyingProperty('vec2', 'vGsUv'), col = varyingProperty('vec4', 'vGsColor');
  const vertex = Fn(() => {
    const i = sort.orderRead.element(instanceIndex).toVar();
    const center = B.centerRead.element(i).xyz.toVar();
    const cA = B.covarianceARead.element(i).toVar(), cB = B.covarianceBRead.element(i).toVar();
    const b0 = base.element(i).toVar();
    const rgb = b0.rgb.toVar();
    if (B.sphericalHarmonicsDegree > 0) rgb.addAssign(B.sphericalHarmonicsContributionRead.element(i).rgb);
    uv.assign(positionGeometry.xy);
    const v4 = highpModelViewMatrix.mul(vec4(center, 1)).toVar();
    const clipC = cameraProjectionMatrix.mul(v4).toVar();
    const m = highpModelViewMatrix;
    const r0 = vec3(m[0].x, m[1].x, m[2].x), r1 = vec3(m[0].y, m[1].y, m[2].y), r2 = vec3(m[0].z, m[1].z, m[2].z);
    const s0 = vec3(cA.x, cA.y, cA.z), s1 = vec3(cA.y, cA.w, cB.x), s2 = vec3(cA.z, cB.x, cB.y);
    const w0 = vec3(dot(r0, s0), dot(r0, s1), dot(r0, s2)).toVar();
    const w1 = vec3(dot(r1, s0), dot(r1, s1), dot(r1, s2)).toVar();
    const w2 = vec3(dot(r2, s0), dot(r2, s1), dot(r2, s2)).toVar();
    const tz = max(v4.z.negate(), 0.01).toVar();  // depth in front of the camera (three.js cameras look along -z)
    const size = cameraViewport.zw;
    const f = size.mul(0.5).mul(vec2(cameraProjectionMatrix[0].x, cameraProjectionMatrix[1].y)).toVar();
    const lim = size.mul(0.8).div(f).toVar();  // gsplat: (W - cx) / fx + 0.3 W / fx with cx = W / 2
    const tx = v4.x.div(tz).clamp(lim.x.negate(), lim.x).mul(tz), ty = v4.y.div(tz).clamp(lim.y.negate(), lim.y).mul(tz);
    const j00 = f.x.div(tz), j11 = f.y.div(tz), j02 = f.x.mul(tx).div(tz.mul(tz)), j12 = f.y.mul(ty).div(tz.mul(tz));
    const a0 = j00.mul(j00).mul(dot(w0, r0)).add(j00.mul(j02).mul(dot(w0, r2)).mul(2)).add(j02.mul(j02).mul(dot(w2, r2))).toVar();
    const bb = j00.mul(j11).mul(dot(w0, r1)).add(j00.mul(j12).mul(dot(w0, r2))).add(j02.mul(j11).mul(dot(w1, r2)))
      .add(j02.mul(j12).mul(dot(w2, r2))).toVar();
    const c0 = j11.mul(j11).mul(dot(w1, r1)).add(j11.mul(j12).mul(dot(w1, r2)).mul(2)).add(j12.mul(j12).mul(dot(w2, r2))).toVar();
    const a = a0.add(0.3), c = c0.add(0.3);
    const det = max(a.mul(c).sub(bb.mul(bb)), 1e-12).toVar();
    const comp = sqrt(max(a0.mul(c0).sub(bb.mul(bb)).div(det), 0));
    col.assign(vec4(max(rgb, vec3(0)), b0.a.mul(comp)));
    const half = a.add(c).mul(0.5), rad = sqrt(max(a.sub(c).mul(0.5).pow2().add(bb.mul(bb)), 1e-12));
    const l1 = max(half.add(rad), 1e-12).toVar(), l2 = max(half.sub(rad), 1e-12).toVar();
    const ang = select(rad.greaterThan(1e-5), atan(bb.mul(2), a.sub(c)).mul(0.5), float(0)).toVar();
    const e1 = vec2(cos(ang), sin(ang)).toVar(), e2 = vec2(e1.y.negate(), e1.x);
    const off = e1.mul(positionGeometry.x.mul(sqrt(l1))).add(e2.mul(positionGeometry.y.mul(sqrt(l2))));
    const clip = clipC.add(vec4(off.mul(2).div(size).mul(clipC.w), 0, 0)).toVar();
    const px = clipC.xy.div(clipC.w).mul(0.5).add(0.5).mul(size), R = sqrt(l1).mul(3);
    If(v4.z.negate().lessThan(0.01).or(clipC.z.greaterThan(clipC.w))
      .or(px.x.add(R).lessThanEqual(0)).or(px.x.sub(R).greaterThanEqual(size.x))
      .or(px.y.add(R).lessThanEqual(0)).or(px.y.sub(R).greaterThanEqual(size.y)), () => { clip.assign(vec4(2, 2, 2, 1)); });
    return clip;
  })();
  const fragment = Fn(() => {
    const r2 = dot(uv, uv);
    const alpha = min(col.a.mul(exp(r2.mul(-0.5))), 0.999).toVar();
    If(r2.greaterThan(9).or(alpha.lessThan(1 / 255)), () => { Discard(); });
    return vec4(col.rgb, alpha);
  })();
  return { vertex, fragment };
}

export async function loadSplat(sim) {
  const dir = './assets/scene/';
  const r = await fetch(dir + 'venue_splat.json');
  if (r.status === 404) return null;
  if (!r.ok) throw new Error(`venue_splat.json: HTTP ${r.status}`);
  const meta = await r.json();
  if (meta.frame !== 'world') throw new Error(`venue_splat.json: frame ${meta.frame}, expected world`);
  const buf = await (await fetch(dir + meta.ply)).arrayBuffer();
  const geometry = new GaussianSplatPLYLoader().parse(buf);
  const ply = new PLYLoader();
  ply.setCustomPropertyNameMapping({ dc: ['f_dc_0', 'f_dc_1', 'f_dc_2'], op: ['opacity'] });
  const raw = ply.parse(buf);
  const dc = raw.getAttribute('dc'), op = raw.getAttribute('op');
  const n = dc.count, baseArr = new Float32Array(4 * n);
  for (let k = 0; k < n; k++) {
    for (let c = 0; c < 3; c++) baseArr[4 * k + c] = dc.getComponent(k, c) * 0.28209479177387814 + 0.5;
    baseArr[4 * k + 3] = 1 / (1 + Math.exp(-op.getX(k)));
  }
  const splat = new GaussianSplat(geometry);
  splat.name = 'venue_splat';
  splat.frustumCulled = false;
  splat.renderOrder = 10;  // after the opaque cell, which occludes it through the depth test
  splat.geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array([-3, -3, 0, 3, -3, 0, 3, 3, 0, -3, 3, 0]), 3));
  const nodes = gsplatNodes(splat, storage(new THREE.StorageBufferAttribute(baseArr, 4), 'vec4', n).toReadOnly());
  splat._precomputedSphericalHarmonicsVertexNode = splat._sphericalHarmonicsVertexNode = nodes.vertex;
  splat.material.vertexNode = nodes.vertex;
  sim.world.add(splat);

  const calib = MEASURED.renderer_calibration.exposure_rgb;
  const u = {
    sensor: uniform(new THREE.Vector3(1 / calib[0], 1 / calib[1], 1 / calib[2])),
    interior: uniform(new THREE.Vector3(1, 1, 1)),
    sky: uniform(1.0),
  };
  splat.material.colorNode = Fn(() => {
    const c = nodes.fragment;
    // Splats trained with linear-light compositing (modal_splat.py linear=1, venue_splat.json colour "linear") blend
    // in the scene pass exactly as in training; older sRGB-trained ones blend in a different space than trained.
    const y = meta.colour === 'linear' ? c.rgb : sRGBTransferEOTF(c.rgb);
    const lum = dot(y, vec3(0.2126, 0.7152, 0.0722));
    const gain = mix(u.interior, vec3(u.sky), smoothstep(0.55, 0.85, lum));
    return vec4(y.mul(u.sensor).mul(gain), c.a);
  })();

  // The raster pipeline's scene pass also writes diffuse colour, normals and velocity for its screen-space GI and
  // temporal AA (sim.js). Without depth, the splat's entries there are wrong: its diffuse colour, multiplied by the GI
  // and added back, drew each splat as an opaque hard-edged shard. The splat is baked light: it adds nothing to them.
  splat.material.mrtNode = mrt({ diffuseColor: vec4(0), normal: vec4(0), velocity: vec4(0) });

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
      if (p.splatRaw) {  // check mode (photoreal/splat/render_splat.mjs --raw): the trained colour, no gains
        u.sensor.value.set(1, 1, 1); u.interior.value.set(1, 1, 1); u.sky.value = 1;
      } else u.sensor.value.set(1 / calib[0], 1 / calib[1], 1 / calib[2]);
    },
  };
}
