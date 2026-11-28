// The venue around the cell, assembled from one module per area (src/venue/*.js), each built by hand from
// measurements: LiDAR captures 1 and 2 (metric), the organisers' scans (scaled to metric), video and dataset frames.
// MuJoCo world frame: z up, metres, table top z = 0. Module contract: `build(ctx)` adds named objects to
// ctx.group and returns { setParams?(p) }. Instance ids are `<module>/<name>#k`.
import * as THREE from 'three/webgpu';

export const MODULES = ['shell', 'floor', 'ceiling', 'exterior', 'cellTable', 'cellProps', 'plants', 'furniture'];

export async function buildVenue(sim, progress) {
  const venue = new THREE.Group();
  venue.name = 'venue';
  sim.world.add(venue);
  const loader = new THREE.TextureLoader();
  const load = async (name, srgb, repeat) => {
    const t = await loader.loadAsync(`./assets/venue/${name}`);
    t.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
    t.wrapS = t.wrapT = THREE.RepeatWrapping;
    t.repeat.set(...repeat);
    t.anisotropy = 8;
    return t;
  };
  const parts = [];
  for (const name of MODULES) {
    progress.step(`venue: ${name}`);
    const mod = await import(`./venue/${name}.js`);
    const group = new THREE.Group();
    group.name = name;
    venue.add(group);
    parts.push(await mod.build({ sim, group, load }));
    const counts = {};
    for (const c of group.children) {
      const n = c.name || 'unnamed';
      counts[n] = (counts[n] || 0) + 1;
      c.userData.instance = `${name}/${n}#${counts[n] - 1}`;
    }
  }
  return {
    group: venue,
    setParams(p) { for (const part of parts) part.setParams?.(p); },
  };
}
