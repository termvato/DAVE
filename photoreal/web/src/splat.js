// Gaussian-splat background of the venue (owned by the splatting work; pipeline in photoreal/splat/).
// loadSplat adds the splat to sim.world (MuJoCo frame) and returns { object, setParams(p) }, or null when
// assets/scene/venue_splat.json is absent.
//
// The splat is trained in the LiDAR scan's ARKit frame (y up, metres) and placed with the similarity
// arkit_to_world from venue_splat.json; its uniform scale is the one free parameter (param splatScale,
// default the registered value, applied about the table centre). The robot, table, fixture and parts volume is cropped out at export.
//
// A splat carries the capture's baked light: it is not relit. Its colours are the phone's sRGB pixels,
// brought back through the sensor model so a default render reproduces them (inverse of the neutral tone
// map at the default exposure and white balance), then scaled by how bright the room is under the current
// variation relative to the defaults: interior light gain and ceiling colour temperature on most pixels,
// sky gain on bright (window) pixels, times splatGain. Exposure and white-balance knobs act on it as on
// the meshes.
import * as THREE from 'three/webgpu';
import { Fn, vec3, vec4, float, uniform, dot, max, min, mix, select, smoothstep, sqrt, sRGBTransferEOTF } from 'three/tsl';
import { GaussianSplat } from 'three/addons/objects/GaussianSplat.js';
import { GaussianSplatPLYLoader } from 'three/addons/loaders/GaussianSplatPLYLoader.js';
import { DEFAULTS, kelvin } from './sim.js';

// Inverse of three.js NeutralToneMapping (exposure already folded out), ignoring its small desaturation
// of highlights. y: display-linear colour in 0..1.
const inverseNeutral = Fn(([y]) => {
  const peakY = min(max(y.r, max(y.g, y.b)), 0.98).toVar();
  const peak = select(peakY.lessThan(0.76), peakY, float(0.52).add(float(0.0576).div(float(1).sub(peakY))));
  const c = y.mul(peak.div(max(peakY, 1e-4))).toVar();
  const m = min(c.r, min(c.g, c.b));
  const x = select(m.lessThan(0.04), sqrt(max(m, 0).div(6.25)), m.add(0.04));
  return c.add(x.sub(m));
});

export async function loadSplat(sim) {
  const base = './assets/scene/';
  const r = await fetch(base + 'venue_splat.json');
  if (r.status === 404) return null;
  if (!r.ok) throw new Error(`venue_splat.json: HTTP ${r.status}`);
  const meta = await r.json();
  const geometry = await new GaussianSplatPLYLoader().loadAsync(base + meta.ply);
  const splat = new GaussianSplat(geometry);
  splat.name = 'venue_splat';
  splat.frustumCulled = false;
  splat.renderOrder = 10;  // after the opaque cell, which occludes it through the depth test

  // arkit_to_world = [s R | t], row-major.
  const A = new THREE.Matrix4().set(...meta.arkit_to_world.flat());
  const t = new THREE.Vector3(), q = new THREE.Quaternion(), s = new THREE.Vector3();
  A.decompose(t, q, s);
  splat.matrixAutoUpdate = false;
  sim.world.add(splat);

  const wb0 = kelvin(6500 - 2500 * DEFAULTS.whiteBalance);
  const wbNorm = 3 / (wb0.r + wb0.g + wb0.b);
  const u = {
    sensor: uniform(new THREE.Vector3(1 / (DEFAULTS.exposure * wb0.r * wbNorm), 1 / (DEFAULTS.exposure * wb0.g * wbNorm),
      1 / (DEFAULTS.exposure * wb0.b * wbNorm))),
    interior: uniform(new THREE.Vector3(1, 1, 1)),
    sky: uniform(1.0),
  };
  const raw = splat.material.colorNode;
  splat.material.colorNode = Fn(() => {
    const y = sRGBTransferEOTF(raw.rgb.clamp(0, 1));
    const lum = dot(y, vec3(0.2126, 0.7152, 0.0722));
    const gain = mix(u.interior, vec3(u.sky), smoothstep(0.55, 0.85, lum));
    return vec4(inverseNeutral(y).mul(u.sensor).mul(gain), raw.a);
  })();

  let ref = null;  // room gains under the default variation: sim.init calls setParams({}) with DEFAULTS first
  return {
    object: splat,
    setParams(p) {
      const g = sim.uniforms;
      ref ??= { interior: g.interiorGain.value, sky: g.skyGain.value, kelvin: p.ceilingKelvin };
      const k = kelvin(p.ceilingKelvin), k0 = kelvin(ref.kelvin);
      const gain = (p.splatGain ?? 1) * p.roomGain;
      const gi = gain * g.interiorGain.value / ref.interior;
      u.interior.value.set(gi * k.r / k0.r, gi * k.g / k0.g, gi * k.b / k0.b);
      u.sky.value = gain * g.skyGain.value / ref.sky;
      // Scale about the table centre (scale_pivot_world), where the registration anchored the scan.
      const scale = p.splatScale ?? s.x;
      const pivot = new THREE.Vector3().fromArray(meta.scale_pivot_world);
      const tt = t.clone().sub(pivot).multiplyScalar(scale / s.x).add(pivot);
      splat.matrix.compose(tt, q, new THREE.Vector3(scale, scale, scale));
      splat.matrixWorldNeedsUpdate = true;
    },
  };
}
