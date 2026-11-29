// Lighting of the fast renderer (renderer 2): one "light" that gives every lit material
//  - its diffuse light from the baked irradiance volumes (bake.js), sampled at the surface point pushed along its
//    normal, cell volume inside the cell and room volume elsewhere;
//  - a dynamic shadow: one orthographic depth map over the cell, drawn each frame with the moving objects only
//    (robot, gripper, cables, fixture, parts), filtered with a penumbra that widens with the distance to the
//    occluder; it removes the share of the irradiance that comes straight from the lights (measured by the bake);
//  - glossy reflections from the baked environment map (pre-filtered by roughness), with the reflected ray
//    intersected with the room's box so that ceiling lights land where they should on the table.
// The real lights are not evaluated at all. What this approximates: static objects cast only the shadows the probes
// resolve (12 cm in the cell), moving objects are not seen in reflections, the dynamic shadow has one direction.
import * as THREE from 'three/webgpu';
import {
  Fn, vec2, vec3, vec4, float, uniform, texture, texture3D, positionWorld, normalWorld, normalView, clearcoatNormalView,
  If, positionViewDirection, positionView, cameraWorldMatrix, roughness, clearcoatRoughness, pmremTexture, screenCoordinate, smoothstep, min, max, step, mix, renderGroup,
} from 'three/tsl';
import { VOLUMES, ENV } from './bake.js';
import { DYNAMIC } from './merge.js';

// Shadow map: square of SHADOW_SIZE metres centred on the cell (MuJoCo (0.55, -0.15, 0): table x 0.07 .. 1.07,
// y -1.61 .. 1.29, robot reach about 1.3 m from (0, 0)); 2048 px = 1.7 mm per texel.
const SHADOW_SIZE = 3.4, SHADOW_PX = 2048, SHADOW_DIST = 3, SHADOW_NEAR = 0.1, SHADOW_FAR = 6;
const SHADOW_CENTRE = new THREE.Vector3(0.55, 0, 0.15);  // three.js frame
// Room box for the reflections (three.js frame): floor, the LED battens' plane (MuJoCo z 1.94, venue/ceiling.js),
// the shell's walls (venue/shell.js extents).
const BOX_MIN = [-1.62, -0.738, -11.4], BOX_MAX = [10.0, 1.94, 10.4];
// Vogel (golden angle) discs: n points spread evenly over the unit disc.
const disc = (n) => Array.from({ length: n }, (_, i) => { const r = Math.sqrt((i + 0.5) / n), a = i * 2.39996323; return [r * Math.cos(a), r * Math.sin(a)]; });
const SEARCH = disc(20), FILTER = disc(32);

class BakedLight extends THREE.Light {
  constructor(lighting) { super(0xffffff, 1); this.type = 'BakedLight'; this.isBakedLight = true; this.lighting = lighting; }
}

class BakedLightNode extends THREE.LightingNode {
  static get type() { return 'BakedLightNode'; }
  constructor(light) { super(); this.light = light; }
  setup(builder) {
    const L = this.light.lighting;
    builder.context.irradiance.addAssign(L.irradiance());
    builder.context.radiance.addAssign(L.reflection(roughness, normalView));
    const cc = builder.context.lightingModel.clearcoatRadiance;
    if (cc) cc.addAssign(L.reflection(clearcoatRoughness, clearcoatNormalView));
  }
}
BakedLight.registerNode(BakedLightNode);

export class FastLighting {
  constructor(sim) {
    this.sim = sim;
    this.volumes = VOLUMES.map((v) => {
      const t = new THREE.Data3DTexture(new Uint16Array(4 * 6 * v.dims[0] * v.dims[1] * v.dims[2]), 6 * v.dims[0], v.dims[1], v.dims[2]);
      t.format = THREE.RGBAFormat; t.type = THREE.HalfFloatType;
      t.minFilter = t.magFilter = THREE.LinearFilter;
      t.wrapS = t.wrapT = t.wrapR = THREE.ClampToEdgeWrapping;
      t.colorSpace = THREE.NoColorSpace;
      t.needsUpdate = true;
      return { ...v, tex: t };
    });
    this.env = new THREE.DataTexture(new Uint16Array(4 * ENV.width * ENV.height), ENV.width, ENV.height, THREE.RGBAFormat, THREE.HalfFloatType);
    this.env.mapping = THREE.EquirectangularReflectionMapping;
    this.env.minFilter = this.env.magFilter = THREE.LinearFilter;
    this.env.colorSpace = THREE.LinearSRGBColorSpace;
    this.env.needsUpdate = true;
    // Uniforms of the render group: uploaded at every render. (Per-object uniforms are only uploaded when three.js
    // sees the object change, so a new bake would not reach the static meshes.)
    const U = (v) => uniform(v).setGroup(renderGroup);
    this.u = {
      shadowMatrix: U(new THREE.Matrix4()), shadowStrength: U(0),
      shadowSoft: U(0.35),  // tan of the half angle the lights span seen from the table (penumbra per metre)
      shadowBias: U(0.0008),  // of the depth range (5.9 m): 5 mm
      shadowDir: U(new THREE.Vector3(0, 1, 0)),  // towards the light
      debug: U(0),
    };
    this.pmremGenerator = new THREE.PMREMGenerator(sim.renderer);
    this.pmrem = this.pmremGenerator.fromEquirectangular(this.env);  // pre-filtered environment, redone in place per bake
    // The map stores the occluders' distance along the light, 0 (near plane) .. 1 (far plane), as colour.
    this.shadowRT = new THREE.RenderTarget(SHADOW_PX, SHADOW_PX, { type: THREE.HalfFloatType, depthBuffer: true, format: THREE.RedFormat,
      minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter });
    const h = SHADOW_SIZE / 2;
    this.shadowCam = new THREE.OrthographicCamera(-h, h, h, -h, SHADOW_NEAR, SHADOW_FAR);
    this.shadowCam.layers.set(DYNAMIC);
    this.shadowCam.coordinateSystem = THREE.WebGPUCoordinateSystem;
    this.shadowCam.updateProjectionMatrix();
    this.depthMaterial = new THREE.MeshBasicNodeMaterial({ side: THREE.DoubleSide, blending: THREE.NoBlending });
    this.depthMaterial.colorNode = vec4(vec3(positionView.z.negate().sub(SHADOW_NEAR).div(SHADOW_FAR - SHADOW_NEAR)), 1);
    this.light = new BakedLight(this);
    this.light.name = 'bakedLight';
    sim.scene.add(this.light);
    this.setShadowDirection([0, 1, 0]);
  }

  setShadowDirection(d) {
    const dir = new THREE.Vector3(...d);
    if (dir.y < 0.5) dir.set(dir.x, 0.5, dir.z).normalize();  // light from the side: keep the map looking down
    const cam = this.shadowCam;
    this.u.shadowDir.value.copy(dir);
    cam.position.copy(SHADOW_CENTRE).addScaledVector(dir, SHADOW_DIST);
    cam.up.set(0, 0, -1);
    cam.lookAt(SHADOW_CENTRE);
    cam.updateMatrixWorld(true);
    // World -> (u, v, depth): NDC x, y in -1 .. 1 to texture coordinates, v down as the map is stored (with v up
    // every shadow fell mirrored about the map's centre line: the fixture's on parts 0.3 m away, a bolt's inside
    // the fixture's pockets), depth 0 .. 1 as stored.
    const toUV = new THREE.Matrix4().set(0.5, 0, 0, 0.5, 0, -0.5, 0, 0.5, 0, 0, 1, 0, 0, 0, 0, 1);
    this.u.shadowMatrix.value.copy(toUV).multiply(cam.projectionMatrix).multiply(cam.matrixWorldInverse);
  }

  // Load a bake (bake.js) into the textures and uniforms.
  apply(bake) {
    if (this.applied === bake.key) return;
    this.applied = bake.key;
    bake.volumes.forEach((b, vi) => {
      const v = this.volumes[vi], [nx, ny, nz] = v.dims, n = nx * ny * nz, out = v.tex.image.data;
      for (let k = 0; k < 6; k++) for (let i = 0; i < n; i++) {
        const o = 4 * ((i % nx) + k * nx + 6 * nx * Math.floor(i / nx));
        for (let c = 0; c < 3; c++) out[o + c] = THREE.DataUtils.toHalfFloat(Math.min(b.E[3 * (k * n + i) + c], 60000));
      }
      v.tex.needsUpdate = true;
      this.sim.renderer.initTexture(v.tex);  // upload now: three.js would wait for an object that changes
    });
    this.env.image.data.set(bake.env);
    this.env.needsUpdate = true;
    this.pmremGenerator.fromEquirectangular(this.env, this.pmrem);
    this.u.shadowStrength.value = bake.shadow.strength;
    this.setShadowDirection(bake.shadow.direction);
  }

  // Irradiance from one volume at world point p for the normal n: sum of n_k^2 x the face the normal looks at.
  sampleVolume(v, p, n) {
    const f = p.sub(vec3(...v.origin)).div(vec3(...v.step)).add(0.5).div(vec3(...v.dims));
    const lo = vec3(...v.dims.map((d) => 0.5 / d));
    const fc = f.clamp(lo, lo.oneMinus()).toVar();
    const n2 = n.mul(n);
    let E = vec3(0);
    ['x', 'y', 'z'].forEach((a, k) => {
      const slot = float(2 * k).add(step(n[a], 0));  // 2k: +axis, 2k + 1: -axis
      E = E.add(texture3D(v.tex, vec3(fc.x.add(slot).div(6), fc.y, fc.z)).rgb.mul(n2[a]));
    });
    return E;
  }

  shadow() {
    return (this._shadow ??= Fn(() => {
      const u = this.u;
      const sp = u.shadowMatrix.mul(vec4(positionWorld.add(normalWorld.mul(0.004)), 1)).xyz.toVar();
      const cosL = normalWorld.dot(u.shadowDir).toVar();
      // Faces turned away from the light get none of it directly (their probes already say so): no shadow there.
      const w = step(0, sp.x).mul(step(sp.x, 1)).mul(step(0, sp.y)).mul(step(sp.y, 1)).mul(step(sp.z, 1)).mul(smoothstep(0.3, 0.7, cosL)).toVar();
      const out = float(1).toVar();
      If(w.greaterThan(0), () => {
        // Interleaved gradient noise: a rotation of the tap pattern per pixel.
        const a = screenCoordinate.x.mul(0.06711056).add(screenCoordinate.y.mul(0.00583715)).fract().mul(52.9829189).fract().mul(2 * Math.PI).toVar();
        const ca = a.cos().toVar(), sa = a.sin().toVar();
        const rot = (t) => vec2(ca.mul(t[0]).sub(sa.mul(t[1])), sa.mul(t[0]).add(ca.mul(t[1])));
        const depth = (uv) => texture(this.shadowRT.texture, uv).level(0).r;  // explicit level: sampled inside branches
        // A surface tilted from the light changes depth across the filter: its own slope is allowed for, per tap.
        const slope = cosL.mul(cosL).oneMinus().max(0).sqrt().div(cosL.max(0.2)).mul(SHADOW_SIZE / (SHADOW_FAR - SHADOW_NEAR)).toVar();  // depth per uv
        const zr = sp.z.sub(u.shadowBias).toVar();
        // Mean depth of the occluders within the widest penumbra.
        const searchR = u.shadowSoft.mul(0.4 / SHADOW_SIZE);  // penumbra radius of an occluder 0.4 m above the receiver, in uv
        let sum = float(0), cnt = float(0);
        for (const t of SEARCH) {
          const d = depth(sp.xy.add(rot(t).mul(searchR)));
          const b = step(d, zr.sub(slope.mul(searchR)));
          sum = sum.add(d.mul(b)); cnt = cnt.add(b);
        }
        cnt = cnt.toVar();
        If(cnt.greaterThan(0.5), () => {  // no occluder in reach: lit, and the filter's taps are not needed
          const gap = zr.sub(sum.div(cnt)).mul(SHADOW_FAR - SHADOW_NEAR);  // metres between occluder and receiver
          const r = gap.mul(u.shadowSoft).div(SHADOW_SIZE).clamp(1.5 / SHADOW_PX, 0.08).toVar();
          let vis = float(0);
          for (const t of FILTER) vis = vis.add(step(zr.sub(slope.mul(r)), depth(sp.xy.add(rot(t).mul(r)))));
          out.assign(mix(float(1), vis.div(FILTER.length), w));
        });
      });
      return out;
    })());
  }

  irradiance() {
    return (this._irradiance ??= Fn(() => {
      const [room, cell] = this.volumes;
      const n = normalWorld;
      const Er = this.sampleVolume(room, positionWorld.add(n.mul(room.step[0])), n);
      const pc = positionWorld.add(n.mul(0.5 * cell.step[0])).toVar();
      const Ec = this.sampleVolume(cell, pc, n);
      // Weight of the cell volume: 1 inside, fading to 0 over its outer 0.25 m.
      const lo = vec3(...cell.origin), hi = vec3(...cell.origin.map((o, k) => o + (cell.dims[k] - 1) * cell.step[k]));
      const e = min(pc.sub(lo), hi.sub(pc));
      const w = smoothstep(0, 0.25, min(e.x, min(e.y, e.z)));
      const E = mix(Er, Ec, w);
      const lit = E.mul(float(1).sub(this.u.shadowStrength.mul(float(1).sub(this.shadow()))));
      return mix(lit, vec3(this.shadow().mul(2)), this.u.debug);  // debug 1: the shadow term alone, on every surface
    })());
  }

  reflection(rough, nView) {
    let r = positionViewDirection.negate().reflect(nView);
    r = rough.pow4().mix(r, nView).normalize().transformDirection(cameraWorldMatrix).toVar();
    // Parallax: where the reflected ray meets the room's box, seen from the environment map's centre.
    const safe = r.abs().max(1e-5).mul(r.sign().add(step(r.abs(), 0)));  // no division by zero
    const t1 = vec3(...BOX_MAX).sub(positionWorld).div(safe), t0 = vec3(...BOX_MIN).sub(positionWorld).div(safe);
    const tm = max(t1, t0);
    const t = max(min(tm.x, min(tm.y, tm.z)), 0);
    const dir = positionWorld.add(r.mul(t)).sub(vec3(...ENV.origin)).normalize();
    return pmremTexture(this.pmrem.texture, dir, rough);
  }

  // Draw the moving objects into the shadow map. The caller has updated the world matrices.
  renderShadow() {
    const R = this.sim.renderer, scene = this.sim.scene;
    const bg = scene.background, target = R.getRenderTarget(), clear = R.getClearColor(new THREE.Color()), alpha = R.getClearAlpha();
    scene.background = null;
    R.setClearColor(0xffffff, 1);  // nothing: the far plane
    scene.overrideMaterial = this.depthMaterial;
    R.setRenderTarget(this.shadowRT);
    R.render(scene, this.shadowCam);
    R.setRenderTarget(target);
    R.setClearColor(clear, alpha);
    scene.overrideMaterial = null;
    scene.background = bg;
  }
}
