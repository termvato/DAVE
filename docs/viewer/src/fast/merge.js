// Static draw-call merge for the rasterisers (renderer 0 and 2). The scene has about 1,000 static meshes sharing
// about 140 materials; the rasteriser's cost is CPU time per drawn object, so every static mesh that shares a
// material (and shadow flags) with others is drawn as one merged mesh in the frame of sim.world.
//
// The original meshes stay in the scene graph, untouched except for their layer: while the merge is on they sit
// on layer HIDDEN, which no camera draws. The path tracer and exportStatic() (LiDAR score labels) walk the graph
// by visibility, not by layer, and skip the merged group, so they still see the original, labelled meshes.
// The merged set follows visibility: build() is called again when the set of visible static meshes changes
// (background switch), as the path tracer does for its BVH.
import * as THREE from 'three/webgpu';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';

export const HIDDEN = 1;   // layer of the originals that a merged mesh replaces
export const DYNAMIC = 6;  // extra layer of everything that moves (casters of the fast renderer's shadow map)

export class StaticMerge {
  constructor(sim) {
    this.sim = sim;
    this.group = new THREE.Group();
    this.group.name = 'mergedStatic';
    this.group.visible = false;
    this.group.userData.rasterOnly = true;  // the path tracer and exportStatic() skip it
    this.group.matrixAutoUpdate = false;
    sim.world.add(this.group);
    this.replaced = [];
    this.signature = null;
    this.moving = new Set(sim.states.bodies.map(String));
    this.bodyOf = new Map(Object.entries(sim.bodies).map(([id, g]) => [g, id]));
  }

  // Same definition as the path tracer: under the robot root, or under a body the states file moves.
  isDynamic(o) {
    for (let p = o; p; p = p.parent) if (p === this.sim.robotRoot || this.moving.has(this.bodyOf.get(p))) return true;
    return false;
  }

  // Visible meshes outside the merged group, with whether each one can be merged.
  candidates() {
    const out = [];
    const walk = (o) => {
      if (!o.visible || o === this.group || o === this.sim.splat?.object) return;
      if (o.isMesh) {
        const m = o.material;
        const ok = !o.isInstancedMesh && !o.isSkinnedMesh && !Array.isArray(m) && !m.positionNode && !m.vertexNode
          && !o.geometry.morphAttributes.position && o.geometry.attributes.position && !this.isDynamic(o);
        out.push({ mesh: o, ok });
      }
      for (const c of o.children) walk(c);
    };
    walk(this.sim.scene);
    return out;
  }

  // Turn the merge on (rebuilding it if the visible static set changed) or off.
  set(on) {
    if (!on) { this.restore(); this.group.visible = false; return; }
    this.sim.scene.updateMatrixWorld(true);
    this.restore();  // back on layer 0, so that visibility alone decides the candidates
    const cands = this.candidates();
    const sig = cands.filter((c) => c.ok).map((c) => c.mesh.uuid).join();
    if (sig !== this.signature) { this.build(cands.filter((c) => c.ok).map((c) => c.mesh)); this.signature = sig; }
    for (const { mesh, ok } of cands) {
      if (ok && mesh.userData.mergedInto) { mesh.layers.set(HIDDEN); this.replaced.push(mesh); }
      else if (this.isDynamic(mesh)) mesh.layers.enable(DYNAMIC);
    }
    this.group.visible = true;
  }

  restore() {
    for (const m of this.replaced) m.layers.set(0);
    this.replaced = [];
  }

  build(meshes) {
    const t0 = performance.now();
    for (const c of [...this.group.children]) { this.group.remove(c); c.geometry.dispose(); }
    const toWorld = new THREE.Matrix4().copy(this.sim.world.matrixWorld).invert();
    const buckets = new Map();
    for (const mesh of meshes) {
      delete mesh.userData.mergedInto;
      const a = mesh.geometry.attributes;
      const key = [mesh.material.uuid, mesh.castShadow, mesh.receiveShadow, mesh.renderOrder, !!a.normal, !!a.uv].join('|');
      if (!buckets.has(key)) buckets.set(key, []);
      buckets.get(key).push(mesh);
    }
    let merged = 0, triangles = 0;
    const m = new THREE.Matrix4();
    for (const list of buckets.values()) {
      if (list.length < 2) continue;  // a lone mesh gains nothing
      const geos = list.map((mesh) => {
        const src = mesh.geometry;
        const g = new THREE.BufferGeometry();
        for (const name of ['position', 'normal', 'uv']) if (src.attributes[name]) g.setAttribute(name, src.attributes[name].clone());
        if (src.index) g.setIndex(src.index.clone());
        const flat = g.index ? g.toNonIndexed() : g;
        m.multiplyMatrices(toWorld, mesh.matrixWorld);
        flat.applyMatrix4(m);
        if (m.determinant() < 0) {  // mirrored mesh: three.js flips its front face; here the winding is flipped instead
          for (const attr of Object.values(flat.attributes)) {
            const arr = attr.array, n = attr.itemSize;
            for (let i = 0; i < attr.count; i += 3) for (let k = 0; k < n; k++) { const t = arr[(i + 1) * n + k]; arr[(i + 1) * n + k] = arr[(i + 2) * n + k]; arr[(i + 2) * n + k] = t; }
          }
        }
        return flat;
      });
      const geo = mergeGeometries(geos, false);
      if (!geo) throw new Error(`static merge failed for material ${list[0].material.name || list[0].material.uuid}`);
      const out = new THREE.Mesh(geo, list[0].material);
      out.name = `merged:${list[0].name || list[0].parent?.name || ''}`;
      out.castShadow = list[0].castShadow;
      out.receiveShadow = list[0].receiveShadow;
      out.renderOrder = list[0].renderOrder;
      out.matrixAutoUpdate = false;
      this.group.add(out);
      // Depth first: the same geometry without colour, drawn before everything, so that the lit shader (the cost of
      // the fast renderer's draw) runs once per pixel and not once per surface behind it.
      const mat = out.material;
      if (!mat.transparent && !mat.alphaTest && mat.depthWrite && !mat.alphaTestNode && !mat.opacityNode) {
        this.depthOnly ??= new Map();
        if (!this.depthOnly.has(mat.side)) this.depthOnly.set(mat.side, new THREE.MeshBasicNodeMaterial({ colorWrite: false, side: mat.side }));
        const pre = new THREE.Mesh(geo, this.depthOnly.get(mat.side));
        pre.renderOrder = -1e6;
        pre.matrixAutoUpdate = false;
        this.group.add(pre);
      }
      for (const mesh of list) mesh.userData.mergedInto = out;
      merged += list.length;
      triangles += geo.attributes.position.count / 3;
    }
    this.stats = { meshesIn: merged, meshesOut: this.group.children.length, triangles, ms: Math.round(performance.now() - t0) };
    console.log(`static merge: ${JSON.stringify(this.stats)}`);
  }
}
