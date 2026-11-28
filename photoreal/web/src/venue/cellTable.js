import * as THREE from 'three/webgpu';
import { ROOM, box, placed } from './common.js';

// The bake holds the phone's exposure and the capture's light; TOP_GAIN (linear, per channel) maps it to the albedo
// that, under the default lights, gives the table colour the policy cameras see: dataset frames 0 and 6, table
// median sRGB left 72..84, right 97, wrist 114..127, neutral grey-brown (a dark top under a reflection veil) against
// 146..185 warm in the render at gain 1 (28 Nov lights) and 133..171 at 0.35, 0.45, 0.55; gain = (real / sim) ^ 2.2
// per channel, averaged over the three cameras, rounded. Path tracer (renderer=1), texture from frame 610, gain
// 0.2, 0.26, 0.32: right camera 100, 96, 92 vs real 97, 92, 90, but judge round 3 saw it too warm in the capture and
// wrist views (real 111, 128, 127 vs 90, 94, 84 at capture 1 frame 300): red down, blue up.
// Region measure (capture 2 frames 200..1200, hour 14.7, relative to the wall): real top 0.29, 0.23, 0.23 vs
// render 0.27, 0.21, 0.16 at 0.18, 0.26, 0.36: gain x real / render (blue x 1.25 only, the policy cameras matched).
// Second pass 0.21, 0.31, 0.6 gave 0.27, 0.21, 0.19 but judge round 4 saw the top blue-purple (the blue gain lit the
// grain's light speckle): blue back down; the real blue is in the reflections, not the wood.
// Judge round 5: under the wrist camera still lighter and greyer than the real near black-brown: x 0.85, warmer.
const TOP_GAIN = [0.18, 0.24, 0.31];
// Board edge colour: median of bake_plane.py plane table_side_x1 (captures 1 and 2), sRGB 101, 81, 63.
const EDGE_SRGB = [101, 81, 63];

// The robot cell table at its LiDAR size (top, apron, corner legs) and the side table at its near end.
export async function build({ sim, group, load }) {
  const F = ROOM.floor;
  // LiDAR top surface (normals up, metric): x 0.07..1.07, y -1.04..1.29 (2.33 m, as the LiDAR fit).
  const TOP = { x0: 0.07, x1: 1.07, len: 2.33, cy: 0.125, thick: 0.05 };
  const simTable = sim.scene.getObjectByName('table');
  // Top face: the real top baked from the captures (bake_plane.py table_top over exactly x0..x1, y -1.04..1.29,
  // so the box's +z face UVs map it 1:1); objects and tape removed, grain sharpened (assets/venue/real/surfaces).
  const map = await load('real/surfaces/table_top.jpg', true, [1, 1]);
  map.wrapS = map.wrapT = THREE.ClampToEdgeWrapping;
  map.anisotropy = 16;
  const topMat = new THREE.MeshPhysicalNodeMaterial({ map, color: new THREE.Color(...TOP_GAIN),
    // Varnish: real reflections of the ceiling lights and windows are large soft blobs (policy frames 0, 6 right and
    // wrist), so the clearcoat is a little rougher than the organisers' 0.18 (judge round 1: sharp dashed streaks at 0.18;
    // round 2: no gloss at 0.35; round 3, path tracer: diffuse swirly sheen at 0.22; round 5: crisp mirror-like blobs at 0.15).
    roughness: simTable.material.roughness, clearcoat: simTable.material.clearcoat, clearcoatRoughness: 0.24 });
  sim.tableMaterial = topMat;  // so sim's tableGloss parameter drives the real top's varnish
  const edge = new THREE.Color().setRGB(...EDGE_SRGB.map((c) => c / 255), THREE.SRGBColorSpace).multiply(new THREE.Color(...TOP_GAIN));
  const edgeMat = new THREE.MeshPhysicalNodeMaterial({ color: edge, roughness: 0.45, clearcoat: 0.4 });
  // BoxGeometry face order: +x, -x, +y, -y, +z (top), -z.
  const top = new THREE.Mesh(new THREE.BoxGeometry(TOP.x1 - TOP.x0, TOP.len, TOP.thick), [edgeMat, edgeMat, edgeMat, edgeMat, topMat, edgeMat]);
  top.position.set((TOP.x0 + TOP.x1) / 2, TOP.cy, -TOP.thick / 2);
  top.castShadow = top.receiveShadow = true;
  top.name = 'table';
  group.add(top);
  // Apron and legs: not baked (too little seen in the captures); the board edge colour, a shade darker in shadow.
  const apronMat = edgeMat;
  group.add(box(TOP.x1 - TOP.x0 - 0.12, TOP.len - 0.12, 0.09, apronMat, (TOP.x0 + TOP.x1) / 2, TOP.cy, -TOP.thick - 0.045, 'table'));
  const legMat = edgeMat;
  const lx = (TOP.x1 - TOP.x0) / 2, ly = TOP.len / 2, legH = -TOP.thick - F, s = 0.09;
  for (const sx of [-1, 1]) for (const sy of [-1, 1])
    group.add(box(s, s, legH, legMat, (TOP.x0 + TOP.x1) / 2 + sx * (lx - s / 2), TOP.cy + sy * (ly - s / 2), F + legH / 2, 'table'));
  const organiserLegs = [0, 1, 2, 3].map((i) => sim.scene.getObjectByName(`table_leg${i}`));
  group.add(sideTable(0.68, -1.33, F, edgeMat));  // LiDAR: laptop at table height at x 0.44..0.94, y -1.54..-1.27
  return {
    setParams(p) {
      const on = p.background === 1;
      for (const l of organiserLegs) l.visible = !on;
      simTable.visible = !on;
    },
  };
}

// Small table pushed against the robot table's near end (LiDAR + capture frame 0); what stands on it is in cellProps.
function sideTable(x, y, F, wood) {
  const g = new THREE.Group();
  g.name = 'sideTable';
  const h = -F;  // top flush with the robot table
  const top = new THREE.Mesh(new THREE.BoxGeometry(0.7, 0.55, 0.04), wood);
  top.position.z = h - 0.02;
  g.add(top);
  for (const [lx, ly] of [[-0.31, -0.24], [0.31, -0.24], [-0.31, 0.24], [0.31, 0.24]]) {
    const leg = new THREE.Mesh(new THREE.BoxGeometry(0.05, 0.05, h - 0.04), wood);
    leg.position.set(lx, ly, (h - 0.04) / 2);
    g.add(leg);
  }
  return placed(g, x, y, F);
}
