import * as THREE from 'three/webgpu';
import { texture, uv, vec2, vec3 } from 'three/tsl';
import { ORG, o, METRIC_FLOOR, ROOM, box, OAK, placed, cyl, mulberry } from './common.js';

// Ceiling services: ducts, LED fittings and their area lights, diffusers, cable trays, baffles.
export async function build({ group }) {
  const F = ROOM.floor, C = ROOM.ceiling;
  const ductMat = new THREE.MeshStandardNodeMaterial({ color: 0x3a3b3e, roughness: 0.5, metalness: 0.6 });
  for (const dx of [0.4, 3.6]) {
    const d = new THREE.Mesh(new THREE.CylinderGeometry(0.22, 0.22, ROOM.y1 - ROOM.y0, 24), ductMat);
    d.position.set(dx, (ROOM.y0 + ROOM.y1) / 2, C - 0.4);
    d.name = 'duct';
    group.add(d);
  }
  const ledMat = new THREE.MeshStandardNodeMaterial({ color: 0x111111, emissive: 0xffffff, emissiveIntensity: 6 });
  const housing = new THREE.MeshStandardNodeMaterial({ color: 0x1a1a1b, roughness: 0.4, metalness: 0.5 });
  const spots = [];
  for (let lx = -1.0; lx < ROOM.x1 - 0.5; lx += 1.6) {
    for (let ly = ROOM.y0 + 0.5; ly < ROOM.y1 - 0.5; ly += 1.8) {
      const g = new THREE.Group();
      g.name = 'ledFitting';
      g.add(box(0.07, 1.4, 0.05, housing, 0, 0, 0, 'ledFitting'));
      const tube = new THREE.Mesh(new THREE.BoxGeometry(0.05, 1.36, 0.004), ledMat);
      tube.position.z = -0.026;
      g.add(tube);
      g.position.set(lx, ly + ((Math.round(lx * 10) % 2) * 0.6), 2.27);  // capture 2: pendant undersides at 2.27 above the table
      group.add(g);
      if (Math.abs(lx - 0.6) > 1.0 || Math.abs(g.position.y) > 2.0) spots.push([lx, g.position.y]);
    }
  }
  const roomLights = spots.filter((_, i) => i % 3 === 0).map(([x, y]) => {
    const l = new THREE.RectAreaLight(0xfff4e6, 10, 0.08, 1.36);
    l.position.set(x, y, 2.24);
    group.add(l);
    group.updateMatrixWorld(true);
    l.lookAt(new THREE.Vector3(x + 1e-4, y, F).applyMatrix4(group.matrixWorld));
    return l;
  });
  group.add(ceilingKit(C));
  return {
    setParams(p) {
      ledMat.emissiveIntensity = 6 * p.ceiling;
      for (const l of roomLights) { l.intensity = 10 * p.ceiling; l.visible = p.background === 1 && p.ceiling > 0; }
    },
  };
}

// Exposed ceiling services: round black diffusers, grey cable trays, pale acoustic baffles (video).
function ceilingKit(C) {
  const g = new THREE.Group();
  g.name = 'ceilingKit';
  const black = new THREE.MeshStandardNodeMaterial({ color: 0x18191b, roughness: 0.6, metalness: 0.3 });
  const grille = new THREE.MeshStandardNodeMaterial({ color: 0x0d0d0e, roughness: 0.8 });
  for (const [x, y] of [[1.2, 1.9], [1.2, -1.9], [4.2, 1.9], [4.2, -1.9], [2.6, 4.6], [2.6, -4.3]]) {
    const body = cyl(0.36, 0.36, 0.35, black, 40);
    body.position.set(x, y, C - 0.25);
    g.add(body);
    for (let k = 1; k <= 6; k++) {
      const ring = new THREE.Mesh(new THREE.TorusGeometry(0.055 * k, 0.008, 6, 40), grille);
      ring.position.set(x, y, C - 0.43);
      g.add(ring);
    }
  }
  const tray = new THREE.MeshStandardNodeMaterial({ color: 0x8a8d90, roughness: 0.45, metalness: 0.7 });
  for (const x of [-0.6, 2.1, 5.0]) g.add(box(0.3, ROOM.y1 - ROOM.y0, 0.06, tray, x, (ROOM.y0 + ROOM.y1) / 2, C - 0.6));
  const baffle = new THREE.MeshStandardNodeMaterial({ color: 0xbdb6aa, roughness: 0.95 });
  const r = mulberry(5);
  for (let i = 0; i < 5; i++) {
    const shape = new THREE.Shape();
    const n = 9, R = 0.38 + 0.2 * r();
    for (let k = 0; k <= n; k++) {
      const a = 2 * Math.PI * k / n, rr = R * (0.75 + 0.35 * r());
      k ? shape.lineTo(rr * Math.cos(a) * 1.6, rr * Math.sin(a)) : shape.moveTo(rr * 1.6, 0);
    }
    const b = new THREE.Mesh(new THREE.ExtrudeGeometry(shape, { depth: 0.05, bevelEnabled: true, bevelThickness: 0.015, bevelSize: 0.03, curveSegments: 24 }), baffle);
    b.position.set(1.5 + 3.5 * r(), ROOM.y0 + 1 + (ROOM.y1 - ROOM.y0 - 2) * r(), C - 0.35 - 0.1 * r());  // away from the cell
    b.rotation.z = Math.PI * r();
    g.add(b);
  }
  g.traverse((o) => { if (o.isMesh) o.castShadow = o.receiveShadow = true; });
  return g;
}
