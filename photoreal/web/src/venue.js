// Finely modelled venue around the cell (owned by the venue-modelling work). buildVenue adds its objects to
// sim.world (MuJoCo frame: z up, metres, table top z = 0) and returns { group, setParams(p) }.
import * as THREE from 'three/webgpu';

export async function buildVenue(sim) {
  const group = new THREE.Group();
  group.name = 'venue';
  sim.world.add(group);
  return { group, setParams() {} };
}
