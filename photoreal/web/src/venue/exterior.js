import * as THREE from 'three/webgpu';
import { texture, uv, vec2, vec3 } from 'three/tsl';
import { ORG, o, METRIC_FLOOR, ROOM, box, OAK, placed, cyl, mulberry } from './common.js';

// Outside the windows: terrace, skyline, sky (photoreal, time of day).
export async function build({ sim, group }) {
  // Placeholder exterior: one photo billboard per window (real view cropped from the venue video).
  const F = ROOM.floor;
  for (const [a, b] of ROOM.windows) {
    const w = b - a, h = ROOM.head - ROOM.sill, yc = (a + b) / 2, zc = F + (ROOM.sill + ROOM.head) / 2;
    const tex = new THREE.TextureLoader().load('./assets/venue/exterior_view.jpg');
    tex.colorSpace = THREE.SRGBColorSpace;
    const ext = new THREE.MeshBasicNodeMaterial();
    ext.colorNode = texture(tex, uv()).rgb.mul(sim.uniforms.skyGain).mul(1.6);
    const view = new THREE.Mesh(new THREE.PlaneGeometry(w * 2.2, h * 1.9), ext);
    view.rotation.set(Math.PI / 2, Math.PI / 2, 0);
    view.position.set(ROOM.wallX - 1.8, yc, zc + 0.2);
    view.name = 'exteriorView';
    group.add(view);
  }
  return {};
}


