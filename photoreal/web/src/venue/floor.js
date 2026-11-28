import * as THREE from 'three/webgpu';
import { texture, uv, vec2, vec3 } from 'three/tsl';
import { ORG, o, METRIC_FLOOR, ROOM, box, OAK, placed, cyl, mulberry } from './common.js';

// Floor (owned by the surfaces and textures work).
export async function build({ group, load }) {
  const F = ROOM.floor;
  // Pale oak planks (video), Poly Haven laminate_floor_02 tinted towards the real boards, with the dark bow-tie inserts.
  const fr = [10, 10];  // 2 m per texture tile over 20 m
  const floorMap = await load('laminate_floor_02_diffuse.jpg', true, fr);
  const floorMat = new THREE.MeshPhysicalNodeMaterial({
    normalMap: await load('laminate_floor_02_nor_gl.jpg', false, fr),
    roughnessMap: await load('laminate_floor_02_rough.jpg', false, fr), roughness: 0.75,
  });
  const fc = texture(floorMap, uv().mul(10)).rgb;
  floorMat.colorNode = fc.mul(vec3(1.25, 1.08, 0.86)).min(1.0);  // saturated honey oak (capture frames)
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(20, 20), floorMat);
  floor.position.set(2.5, 0, F);
  floor.receiveShadow = true;
  floor.name = 'floor';
  group.add(floor);
  const ties = new THREE.InstancedMesh(new THREE.BoxGeometry(0.09, 0.03, 0.002),
    new THREE.MeshStandardNodeMaterial({ color: 0x4a4d52, roughness: 0.6 }), 420);
  const r = mulberry(7), mtx = new THREE.Matrix4(), q = new THREE.Quaternion();
  for (let i = 0; i < ties.count; i++) {
    q.setFromAxisAngle(new THREE.Vector3(0, 0, 1), r() < 0.5 ? 0 : Math.PI / 2);
    mtx.compose(new THREE.Vector3(-1.6 + 8.5 * r(), -7.5 + 15 * r(), F + 0.001), q, new THREE.Vector3(1, 1, 1));
    ties.setMatrixAt(i, mtx);
  }
  ties.receiveShadow = true;
  ties.name = 'floorInserts';
  group.add(ties);
  return {};
}


