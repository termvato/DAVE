// The venue around the cell, modelled by hand from measurements. MuJoCo world frame: z up, metres, table
// top z = 0. Sources for each number are noted where it is set:
//   LiDAR = our capture (capture/lidar/out), org = organisers' scans and cell.json, video = our venue video.
import * as THREE from 'three/webgpu';
import { texture, uv, vec2, vec3, mix, dot } from 'three/tsl';

// Metric frame. The organisers' room scans are about 8 % oversized (audit: table, fixture footprint and board all
// 4 to 9 % over; our LiDAR is metric), so every position read off their scans is scaled by ORG about the world
// origin. Positions from our LiDAR use its metric registration (measured/lidar_registration_metric.json).
const ORG = 1 / 1.0842;
const o = (v) => v * ORG;
export const METRIC_FLOOR = -0.738;   // LiDAR: floor 0.738 m below the table top (median of floor points)
const FLOOR_TO_CEILING = o(2.77) - METRIC_FLOOR;  // org scans: highest surface 2.77 (scan units) above the table
const WALL_X = -1.64;                 // LiDAR (metric): wall-facing surfaces 0.6..1.5 m up peak at -1.63..-1.65, floor ends at -1.66
const WALL_T = 0.25;
const SILL = 0.42, HEAD = 2.42;  // video: window from about bar-stool seat height to just under the ceiling
// org scans (elevation renders): openings at y -2.86..-1.67 and 0.24..1.36, repeating every 3.1 m
const WINDOWS = [[-4.8, -3.85], [-2.86, -1.67], [0.24, 1.36], [3.34, 4.46]].map(([a, b]) => [o(a), o(b)]);
const ROOM = { x1: o(5.85), y0: o(-5.3), y1: o(6.6) };  // org floor plan (photoreal/floorplan.py): far wall x 5.8, room y -5.3..6.6
// org floor plan: black-clothed work tables (centre x, centre y, length along x, depth along y)
const WORK_TABLES = [[0.75, 3.05, 1.7, 0.75], [3.65, 3.0, 1.6, 0.8], [3.85, 0.75, 1.6, 0.85], [3.95, -1.1, 1.7, 0.9], [0.95, -3.0, 1.8, 0.8], [3.95, -3.0, 1.7, 0.8]].map((t) => t.map(o));

function box(w, d, h, mat, x, y, z, name = 'wall') {
  const m = new THREE.Mesh(new THREE.BoxGeometry(w, d, h), mat);
  m.name = name;
  m.position.set(x, y, z);
  m.castShadow = m.receiveShadow = true;
  return m;
}

export async function buildVenue(sim) {
  const group = new THREE.Group();
  group.name = 'venue';
  sim.world.add(group);
  const F = METRIC_FLOOR, C = F + FLOOR_TO_CEILING;
  const loader = new THREE.TextureLoader();
  const load = async (name, srgb, repeat) => {
    const t = await loader.loadAsync(`./assets/venue/${name}`);
    t.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
    t.wrapS = t.wrapT = THREE.RepeatWrapping;
    t.repeat.set(...repeat);
    t.anisotropy = 8;
    return t;
  };

  // Floor: pale oak planks (video), Poly Haven laminate_floor_02 lightened and desaturated towards the real
  // boards, with the dark bow-tie inserts across the joints.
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
  ties.name = 'floor';
  group.add(ties);

  // Walls: warm cream plaster (video), Poly Haven painted_plaster_wall tinted.
  const wr = [4, 2];
  const wallMat = new THREE.MeshPhysicalNodeMaterial({
    color: 0xf1e4cf,
    map: await load('painted_plaster_wall_diffuse.jpg', true, wr),
    normalMap: await load('painted_plaster_wall_nor_gl.jpg', false, wr), normalScale: new THREE.Vector2(0.3, 0.3),
    roughness: 0.9,
  });
  wallMat.colorNode = texture(wallMat.map, uv().mul(vec2(4, 2))).rgb.mul(0.18).add(vec3(0.92, 0.86, 0.76).mul(0.62));  // warm cream, not paper white
  const H = FLOOR_TO_CEILING, wx = WALL_X - WALL_T / 2;
  let y = ROOM.y0;
  for (const [a, b] of WINDOWS) {
    group.add(box(WALL_T, a - y, H, wallMat, wx, (y + a) / 2, F + H / 2));                 // pier
    group.add(box(WALL_T, b - a, SILL, wallMat, wx, (a + b) / 2, F + SILL / 2));          // below the sill
    group.add(box(WALL_T, b - a, H - HEAD, wallMat, wx, (a + b) / 2, F + (H + HEAD) / 2)); // above the head
    group.add(windowUnit(a, b, F, sim));
    y = b;
  }
  group.add(box(WALL_T, ROOM.y1 - y, H, wallMat, wx, (y + ROOM.y1) / 2, F + H / 2));
  group.add(box(0.2, ROOM.y1 - ROOM.y0, H, wallMat, ROOM.x1, 0, F + H / 2));
  for (const sy of [ROOM.y0, ROOM.y1]) group.add(box(ROOM.x1 - WALL_X, 0.2, H, wallMat, (ROOM.x1 + WALL_X) / 2, sy, F + H / 2));

  // Exposed ceiling: dark slab, ducts, linear LED panels in rows (video).
  const cr = [6, 6];
  const ceilMat = new THREE.MeshStandardNodeMaterial({ color: 0x2b2c2f, roughness: 0.9,
    normalMap: await load('concrete_floor_painted_nor_gl.jpg', false, cr) });
  const ceiling = new THREE.Mesh(new THREE.PlaneGeometry(ROOM.x1 - WALL_X, ROOM.y1 - ROOM.y0), ceilMat);
  ceiling.rotation.x = Math.PI;  // faces down
  ceiling.position.set((ROOM.x1 + WALL_X) / 2, 0, C);
  ceiling.receiveShadow = true;
  ceiling.name = 'ceiling';
  group.add(ceiling);
  const ductMat = new THREE.MeshStandardNodeMaterial({ color: 0x3a3b3e, roughness: 0.5, metalness: 0.6 });
  for (const dx of [0.4, 3.6]) {
    const d = new THREE.Mesh(new THREE.CylinderGeometry(0.22, 0.22, ROOM.y1 - ROOM.y0, 24), ductMat);
    d.position.set(dx, 0, C - 0.45);  // CylinderGeometry runs along y already
    group.add(d);
  }
  const ledMat = new THREE.MeshStandardNodeMaterial({ color: 0x111111, emissive: 0xffffff, emissiveIntensity: 6 });
  const housing = new THREE.MeshStandardNodeMaterial({ color: 0x1a1a1b, roughness: 0.4, metalness: 0.5 });
  const leds = [];
  const roomLightSpots = [];
  for (let lx = -1.0; lx < ROOM.x1 - 0.5; lx += 1.6) {
    for (let ly = -7.2; ly < 7.5; ly += 1.8) {
      const g = new THREE.Group();
      g.add(box(0.07, 1.4, 0.05, housing, 0, 0, 0));
      const tube = new THREE.Mesh(new THREE.BoxGeometry(0.05, 1.36, 0.004), ledMat);
      tube.position.z = -0.026;
      g.add(tube);
      g.position.set(lx, ly + ((Math.round(lx * 10) % 2) * 0.6), C - 0.9);
      group.add(g);
      leds.push(tube);
      if (Math.abs(lx - 0.6) > 1.0 || Math.abs(g.position.y) > 2.0) roomLightSpots.push([lx, g.position.y]);
    }
  }
  // Room LED rows as area lights (every other fitting), so the whole room is lit by its own fittings.
  const roomLights = roomLightSpots.filter((_, i) => i % 3 === 0).map(([x, y]) => {
    const l = new THREE.RectAreaLight(0xfff4e6, 10, 0.08, 1.36);
    l.position.set(x, y, C - 0.93);
    group.add(l);
    group.updateMatrixWorld(true);
    l.lookAt(new THREE.Vector3(x + 1e-4, y, F).applyMatrix4(group.matrixWorld));
    return l;
  });

  // The "dawn." sign: brushed gold disc on the wall behind the robot (video; position from org scans).
  group.add(sign(WALL_X, -0.87, 1.12));  // LiDAR elevation: gold disc at y -1.05..-0.7, 1.0..1.25 above the table

  // Table legs: square posts flush with the corners (video), replacing the organisers' thin inset legs.
  const t = sim.meta.cell.table;
  // Table at its LiDAR size (metric): near edge x 0.065, far edge 1.07, 2.33 m long (LiDAR fit), centred like the sim's.
  // LiDAR top surface (normals up, metric): x 0.07..1.07, y -1.04..1.29 (2.33 m, as the LiDAR fit).
  const TOP = { x0: 0.07, x1: 1.07, len: 2.33, cy: 0.125, thick: 0.05 };
  const simTable = sim.scene.getObjectByName('table');
  const top = new THREE.Mesh(new THREE.BoxGeometry(TOP.x1 - TOP.x0, TOP.len, TOP.thick), simTable.material);
  top.position.set((TOP.x0 + TOP.x1) / 2, TOP.cy, -TOP.thick / 2);
  top.castShadow = top.receiveShadow = true;
  top.name = 'table';
  group.add(top);
  const apronMat = new THREE.MeshPhysicalNodeMaterial({ color: 0x2a1f19, roughness: 0.5, clearcoat: 0.3 });
  group.add(box(TOP.x1 - TOP.x0 - 0.12, TOP.len - 0.12, 0.09, apronMat, (TOP.x0 + TOP.x1) / 2, TOP.cy, -TOP.thick - 0.045, 'table'));
  const legMat = new THREE.MeshPhysicalNodeMaterial({ color: 0x2a1f19, roughness: 0.45, clearcoat: 0.4 });
  const lx = (TOP.x1 - TOP.x0) / 2, ly = TOP.len / 2, legH = -TOP.thick - F, s = 0.09;
  for (const sx of [-1, 1]) for (const sy of [-1, 1])
    group.add(box(s, s, legH, legMat, (TOP.x0 + TOP.x1) / 2 + sx * (lx - s / 2), TOP.cy + sy * (ly - s / 2), F + legH / 2, 'table'));
  const organiserLegs = [0, 1, 2, 3].map((i) => sim.scene.getObjectByName(`table_leg${i}`));

  // Camera tripods at the calibrated camera poses: right on a tall floor tripod, left on a mini tripod
  // standing on the table (video, and cell.json: left camera 0.19 m above the table top).
  const farEdge = TOP.x1;
  for (const name of ['left', 'right']) group.add(tripod(sim.cameras[name], name === 'left' ? 0 : F, farEdge));

  // Furniture, placed by ray-casting real left/right frame pixels onto the organisers' scans (photoreal/pick.py)
  // and from the venue video.
  group.add(tvOnEasel(-1.18, -3.1, F, 0.28, 0.70 - F));  // LiDAR: screen from (-1.35, -2.5) to (-1.0, -3.7), 0.35..1.05 above the table                                 // left frame u 90..230
  const tree = christmasTree(-0.35, -4.2, F);  // LiDAR: tall foliage x -1.1..0.27, y -4.47..-3.92, up past 1.6 m above the table                                   // org floor plan: green at x -0.2..0.6, y -4..-5
  group.add(tree.group);
  group.add(chair(o(-0.25), o(-2.8), F, 2.6));                                        // left frame u 70..110, v 140..180
  const rw = mulberry(21);
  for (const [tx, ty, tl, td] of WORK_TABLES) {
    group.add(workTable(tx, ty, tl, td, F, rw));
    for (const side of [-1, 1]) for (let k = 0; k < 2; k++)
      group.add(darkChair(tx + (k - 0.5) * tl * 0.5 + 0.1 * (rw() - 0.5), ty + side * (td / 2 + 0.3 + 0.1 * rw()), F, side > 0 ? -Math.PI / 2 + 0.3 * (rw() - 0.5) : Math.PI / 2 + 0.3 * (rw() - 0.5)));
  }
  group.add(ceilingKit(F + FLOOR_TO_CEILING));
  group.add(panelledWall(F));
  // Zone behind the robot (LiDAR layers at pot, seat and stool height + capture frames 560..700):
  group.add(barStool(-1.5, -1.6, F));                 // left frame u 300..325; LiDAR leg cluster (-1.42, -1.70)
  group.add(barStool(-1.40, 2.28, F));                // LiDAR: round seat r 0.14 at 0.75 m, (-1.40, 2.28)
  group.add(palm(-1.24, 1.77, F, 3, 1.9, 0.75));      // LiDAR: beige pot r 0.2 at (-1.24, 1.77); frames: kentia about 1.9 m tall
  group.add(palm(-1.45, 2.75, F, 9, 1.8, 0.7));       // frames: second kentia right of the speaker, by the window
  group.add(birdOfParadise(-1.3, 3.15, F));           // frames: large banana-like leaves beyond the second palm
  group.add(palm(o(-1.4), o(5.6), F, 4));             // org floor plan: plant near the far window
  group.add(speaker(-0.98, 2.15, F, -0.91, 2.22));    // LiDAR: black box x -1.25..-0.79, y 2.03..2.33; column at (-0.91, 2.22)
  group.add(chair(-1.03, -0.33, F, 0));               // LiDAR: oak seat 0.45 m high at x -1.12..-0.92, y -0.56..-0.10
  group.add(sideTable(0.68, -1.33, F));               // LiDAR: laptop at table height at x 0.44..0.94, y -1.54..-1.27, beyond the main table's end

  // Instance ids (name#k in build order) and the per-object pose corrections fitted to the LiDAR score.
  const counts = {};
  for (const c of group.children) if (c.name) { counts[c.name] = (counts[c.name] || 0) + 1; c.userData.instance = `${c.name}#${counts[c.name] - 1}`; }
  const fitRes = await fetch('./assets/venue/pose_fit.json');  // written by photoreal/fit_poses.py (copy in measured/)
  if (!fitRes.ok) throw new Error('assets/venue/pose_fit.json missing: run photoreal/fit_poses.py or copy measured/pose_fit.json');
  const fit = await fitRes.json();
  for (const c of [...group.children]) {
    const f = fit.objects[c.userData.instance];
    if (!f) continue;
    if (f.remove) { group.remove(c); continue; }
    c.position.x += f.dx; c.position.y += f.dy; c.rotation.z += f.dyaw;
  }

  return {
    group,
    setParams(p) {
      tree.lights.emissiveIntensity = 3;
      const on = p.background === 1;
      for (const l of organiserLegs) l.visible = !on;
      simTable.visible = !on;
      ledMat.emissiveIntensity = 6 * p.ceiling;
      for (const l of roomLights) { l.intensity = 10 * p.ceiling; l.visible = on && p.ceiling > 0; }
    },
  };
}

const OAK = () => new THREE.MeshPhysicalNodeMaterial({ color: 0xc8955c, roughness: 0.5, clearcoat: 0.25 });

function placed(g, x, y, z, yaw = 0) {
  g.position.set(x, y, z);
  g.rotation.z = yaw;
  g.traverse((o) => { if (o.isMesh) o.castShadow = o.receiveShadow = true; });
  return g;
}

function cyl(r0, r1, h, mat, seg = 24) {
  const m = new THREE.Mesh(new THREE.CylinderGeometry(r1, r0, h, seg), mat);
  m.rotation.x = Math.PI / 2;  // along z
  return m;
}

// Black 65 inch display on a wooden easel stand (video frame at 16 s).
function tvOnEasel(x, y, F, yaw, screenZ) {
  const g = new THREE.Group();
  g.name = 'tvOnEasel';
  const black = new THREE.MeshPhysicalNodeMaterial({ color: 0x08080a, roughness: 0.3, metalness: 0.2 });  // switched-off screen
  const wood = OAK();
  const screen = new THREE.Mesh(new THREE.BoxGeometry(0.04, 1.40, 0.72), black);
  screen.position.set(0, 0, screenZ);
  g.add(screen);
  for (const sy of [-0.45, 0.45]) {
    const leg = new THREE.Mesh(new THREE.BoxGeometry(0.035, 0.05, 2.0), wood);
    leg.position.set(-0.08, sy, (screenZ + 0.45) / 2);
    leg.scale.z = (screenZ + 0.45) / 2.0;
    leg.rotation.y = -0.08;
    g.add(leg);
  }
  const back = new THREE.Mesh(new THREE.BoxGeometry(0.035, 0.05, 1.9), wood);
  back.position.set(0.35, 0, 0.93);
  back.rotation.y = 0.35;
  g.add(back);
  const shelf = new THREE.Mesh(new THREE.BoxGeometry(0.22, 1.0, 0.025), wood);
  shelf.position.set(-0.02, 0, screenZ - 0.42);
  g.add(shelf);
  return placed(g, x, y, F, yaw);
}

// Christmas tree: tiers of instanced branch cards, red and gold baubles, warm fairy lights (video).
function christmasTree(x, y, F) {
  const g = new THREE.Group();
  g.name = 'christmasTree';
  const r = mulberry(11);
  const needles = new THREE.MeshStandardNodeMaterial({ color: 0x1f3a22, roughness: 0.85, side: THREE.DoubleSide });
  const branchGeo = new THREE.ConeGeometry(0.06, 0.5, 5, 1, true).rotateZ(-Math.PI / 2).translate(0.25, 0, 0);
  const N = 2600, H = 2.3;
  const branches = new THREE.InstancedMesh(branchGeo, needles, N);
  const m = new THREE.Matrix4(), q = new THREE.Quaternion(), e = new THREE.Euler();
  for (let i = 0; i < N; i++) {
    const h = 0.35 + (H - 0.35) * Math.pow(r(), 0.8);
    const reach = 0.78 * (1 - (h - 0.35) / (H - 0.2)) + 0.05;
    e.set(0, -0.25 - 0.3 * r(), 2 * Math.PI * r());
    q.setFromEuler(e);
    m.compose(new THREE.Vector3(0, 0, h), q, new THREE.Vector3(reach / 0.5 * (0.7 + 0.3 * r()), 1, 1));
    branches.setMatrixAt(i, m);
  }
  g.add(branches);
  // Dense inner foliage: the real tree stops LiDAR rays at its outer branches (no gaps through to the wall).
  const core = new THREE.Mesh(new THREE.ConeGeometry(0.62, H - 0.5, 24, 1).rotateX(Math.PI / 2), new THREE.MeshStandardNodeMaterial({ color: 0x14281a, roughness: 0.95 }));
  core.position.z = 0.35 + (H - 0.5) / 2;
  g.add(core);
  const trunk = cyl(0.05, 0.03, H, new THREE.MeshStandardNodeMaterial({ color: 0x3b2a1c, roughness: 0.9 }));
  trunk.position.z = H / 2;
  g.add(trunk);
  const pot = cyl(0.28, 0.32, 0.35, new THREE.MeshStandardNodeMaterial({ color: 0xd9d2c5, roughness: 0.8 }));
  pot.position.z = 0.175;
  g.add(pot);
  const bauble = (color) => new THREE.MeshPhysicalNodeMaterial({ color, metalness: 0.8, roughness: 0.2 });
  const mats = [bauble(0xa01822), bauble(0xc9a24a)];
  const lights = new THREE.MeshStandardNodeMaterial({ color: 0x221100, emissive: 0xffc070, emissiveIntensity: 3 });
  const surface = (k) => { const h = 0.45 + (H - 0.6) * r(); const a = 2 * Math.PI * r(); const rad = (0.8 * (1 - (h - 0.35) / (H - 0.2)) + 0.03) * k; return [rad * Math.cos(a), rad * Math.sin(a), h]; };
  for (let i = 0; i < 40; i++) {
    const b = new THREE.Mesh(new THREE.SphereGeometry(0.035 + 0.02 * r(), 16, 12), mats[i % 2]);
    b.position.set(...surface(0.9));
    g.add(b);
  }
  const bulbs = new THREE.InstancedMesh(new THREE.SphereGeometry(0.008, 6, 4), lights, 260);
  for (let i = 0; i < bulbs.count; i++) { m.makeTranslation(...surface(0.95)); bulbs.setMatrixAt(i, m); }
  g.add(bulbs);
  return { group: placed(g, x, y, F), lights };
}

// Oak dining chair: tapered legs, rear legs continuing up as back posts, a curved top rail (video, left frame).
function chair(x, y, F, yaw) {
  const g = new THREE.Group();
  g.name = 'chair';
  const wood = OAK();
  const rod = (from, to, r) => {
    const d = new THREE.Vector3().subVectors(to, from);
    const m = new THREE.Mesh(new THREE.CylinderGeometry(r * 0.85, r, d.length(), 10), wood);
    m.position.copy(from).addScaledVector(d, 0.5);
    m.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), d.normalize());
    return m;
  };
  for (const ly of [-0.2, 0.2]) {
    g.add(rod(new THREE.Vector3(0.21, ly, 0), new THREE.Vector3(0.2, ly, 0.45), 0.016));            // front leg
    g.add(rod(new THREE.Vector3(-0.23, ly * 1.05, 0), new THREE.Vector3(-0.2, ly, 0.85), 0.016));  // rear leg and post
  }
  const seat = new THREE.Mesh(new THREE.BoxGeometry(0.45, 0.44, 0.022), wood);
  seat.position.z = 0.46;
  g.add(seat);
  const arc = new THREE.CatmullRomCurve3([[-0.2, -0.21, 0.8], [-0.25, -0.1, 0.82], [-0.26, 0, 0.82], [-0.25, 0.1, 0.82], [-0.2, 0.21, 0.8]].map((v) => new THREE.Vector3(...v)));
  g.add(new THREE.Mesh(new THREE.TubeGeometry(arc, 20, 0.022, 8), wood));
  return placed(g, x, y, F, yaw);
}

// Work table with a black tablecloth to the floor; laptops, cups and cans on it (video).
function workTable(x, y, l, d, F, r) {
  const g = new THREE.Group();
  g.name = 'workTable';
  const cloth = new THREE.MeshPhysicalNodeMaterial({ color: 0x0c0c0d, roughness: 0.95, sheen: 0.6, sheenRoughness: 0.5, sheenColor: 0x444444 });
  const h = 0.75;
  const top = new THREE.Mesh(new THREE.BoxGeometry(l + 0.04, d + 0.04, 0.02), cloth);
  top.position.z = h;
  g.add(top);
  // Skirt: a slightly flared, gently wavy drape.
  const skirt = new THREE.CylinderGeometry(1, 1.04, h - 0.01, 4, 6, true, Math.PI / 4).rotateX(Math.PI / 2);
  const sp = skirt.attributes.position;
  for (let i = 0; i < sp.count; i++) {
    const a = Math.atan2(sp.getY(i), sp.getX(i)), z = sp.getZ(i);
    const wave = 1 + 0.012 * Math.sin(a * 23) * (0.5 - z / h);
    sp.setXYZ(i, sp.getX(i) * wave, sp.getY(i) * wave, z);
  }
  skirt.computeVertexNormals();
  const sk = new THREE.Mesh(skirt, cloth);
  sk.material.side = THREE.DoubleSide;
  sk.scale.set((l + 0.04) / Math.SQRT2, (d + 0.04) / Math.SQRT2, 1);
  sk.position.z = h / 2;
  g.add(sk);
  const n = 1 + Math.floor(3 * r());
  for (let i = 0; i < n; i++) {
    const lx = (i + 0.5) / n * l - l / 2, side = r() < 0.5 ? -1 : 1;
    g.add(laptop(lx, side * d * 0.22, h + 0.01, side > 0 ? Math.PI : 0, r));
    const cup = cyl(0.035, 0.04, 0.1, new THREE.MeshStandardNodeMaterial({ color: r() < 0.5 ? 0xf2f0ea : 0xc33b2b, roughness: 0.5 }), 16);
    cup.position.set(lx + 0.3, side * d * 0.3, h + 0.06);
    g.add(cup);
  }
  return placed(g, x, y, F);
}

function laptop(x, y, z, yaw, r) {
  const g = new THREE.Group();
  g.name = 'laptop';
  const alu = new THREE.MeshPhysicalNodeMaterial({ color: r() < 0.6 ? 0xb9bcc1 : 0x3a3b3f, metalness: 0.9, roughness: 0.35 });
  const base = new THREE.Mesh(new THREE.BoxGeometry(0.31, 0.22, 0.012), alu);
  base.position.z = 0.006;
  const lid = new THREE.Group();
  const shell = new THREE.Mesh(new THREE.BoxGeometry(0.31, 0.008, 0.21), alu);
  shell.position.set(0, 0, 0.105);
  const screen = new THREE.Mesh(new THREE.PlaneGeometry(0.28, 0.18), new THREE.MeshStandardNodeMaterial({ color: 0x0a0a0a, emissive: [0x8fb4ff, 0xf3f3f3, 0x2a3140][Math.floor(3 * r())], emissiveIntensity: 0.6 }));
  screen.rotation.x = Math.PI / 2;
  screen.position.set(0, -0.0045, 0.105);
  lid.add(shell, screen);
  lid.position.y = 0.11;
  lid.rotation.x = -0.25;
  g.add(base, lid);
  return placed(g, x, y, z, yaw);
}

// Walnut chair with a dark grey upholstered seat, at the work tables (video).
function darkChair(x, y, F, yaw) {
  const g = new THREE.Group();
  g.name = 'darkChair';
  const walnut = new THREE.MeshPhysicalNodeMaterial({ color: 0x3b2618, roughness: 0.5, clearcoat: 0.3 });
  const fabric = new THREE.MeshPhysicalNodeMaterial({ color: 0x3d3e40, roughness: 0.95, sheen: 0.5, sheenColor: 0x777777 });
  for (const [lx, ly] of [[0.19, -0.19], [0.19, 0.19]]) {
    const leg = cyl(0.018, 0.014, 0.45, walnut, 10);
    leg.position.set(lx, ly, 0.225);
    g.add(leg);
  }
  for (const ly of [-0.19, 0.19]) {
    const post = new THREE.Mesh(new THREE.CylinderGeometry(0.014, 0.018, 0.82, 10), walnut);
    post.position.set(-0.2, ly, 0.41);
    post.rotation.set(Math.PI / 2, 0, 0);
    post.rotation.y = 0.12;
    g.add(post);
  }
  const seat = new THREE.Mesh(new THREE.BoxGeometry(0.44, 0.44, 0.05), fabric);
  seat.position.z = 0.47;
  const back = new THREE.Mesh(new THREE.BoxGeometry(0.03, 0.4, 0.16), walnut);
  back.position.set(-0.24, 0, 0.74);
  back.rotation.y = 0.12;
  g.add(seat, back);
  return placed(g, x, y, F, yaw);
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

// The far walls are lined with tall pale acoustic panels with dark joints (video).
function panelledWall(F) {
  const g = new THREE.Group();
  g.name = 'panelledWall';
  const panel = new THREE.MeshStandardNodeMaterial({ color: 0xb9ae9c, roughness: 0.9 });
  const joint = new THREE.MeshStandardNodeMaterial({ color: 0x6e675d, roughness: 0.9 });
  const H = FLOOR_TO_CEILING - 0.6;
  for (let y = ROOM.y0 + 0.3; y < ROOM.y1 - 0.3; y += 0.6) {
    g.add(box(0.03, 0.59, H, panel, ROOM.x1 - 0.115, y + 0.3, F + H / 2));
    g.add(box(0.035, 0.012, H, joint, ROOM.x1 - 0.11, y, F + H / 2));
  }
  for (let x = WALL_X + 0.3; x < ROOM.x1 - 0.3; x += 0.6) {
    for (const [sy, dir] of [[ROOM.y0 + 0.115, 1], [ROOM.y1 - 0.115, -1]]) {
      g.add(box(0.59, 0.03, H, panel, x + 0.3, sy, F + H / 2));
      g.add(box(0.012, 0.035, H, joint, x, sy + dir * 0.005, F + H / 2));
    }
  }
  g.traverse((o) => { if (o.isMesh) o.receiveShadow = true; });
  return g;
}

// Bird of paradise (Strelitzia): long stems with large paddle leaves (capture frames 640..700).
function birdOfParadise(x, y, F) {
  const g = new THREE.Group();
  g.name = 'birdOfParadise';
  const r = mulberry(17);
  const pot = cyl(0.22, 0.27, 0.45, new THREE.MeshStandardNodeMaterial({ color: 0xcdbca5, roughness: 0.85 }), 32);
  pot.position.z = 0.225;
  g.add(pot);
  const leafMat = new THREE.MeshPhysicalNodeMaterial({ color: 0x3e6b34, roughness: 0.5, sheen: 0.2, side: THREE.DoubleSide });
  const stemMat = new THREE.MeshStandardNodeMaterial({ color: 0x55703e, roughness: 0.7 });
  for (let i = 0; i < 9; i++) {
    const az = 2 * Math.PI * i / 9 + 0.4 * r(), h = 1.0 + 0.8 * r(), lean = 0.15 + 0.25 * r();
    const tip = new THREE.Vector3(lean * Math.cos(az), lean * Math.sin(az), 0.45 + h);
    const stem = new THREE.Mesh(new THREE.TubeGeometry(new THREE.LineCurve3(new THREE.Vector3(0, 0, 0.45), tip), 2, 0.012, 6), stemMat);
    g.add(stem);
    // Paddle leaf: an ellipse blade, slightly folded along its midrib, hanging off the stem tip.
    const L = 0.55 + 0.3 * r(), W = 0.16 + 0.06 * r();
    const blade = new THREE.PlaneGeometry(W, L, 4, 10);
    const bp = blade.attributes.position;
    for (let k = 0; k < bp.count; k++) {
      const u = bp.getX(k) / (W / 2), v = bp.getY(k) / L + 0.5;
      const width = Math.sin(Math.PI * Math.min(Math.max(v, 0), 1));
      bp.setXYZ(k, bp.getX(k) * width, bp.getY(k) + L / 2, 0.04 * Math.abs(u) * width - 0.12 * v * v);
    }
    blade.computeVertexNormals();
    const leaf = new THREE.Mesh(blade, leafMat);
    leaf.position.copy(tip);
    leaf.rotation.set(0.3 + 0.5 * r(), 0, az - Math.PI / 2);
    g.add(leaf);
  }
  return placed(g, x, y, F);
}

// Small table pushed against the robot table's near end, carrying the laptop (LiDAR + capture frame 0).
function sideTable(x, y, F) {
  const g = new THREE.Group();
  g.name = 'sideTable';
  const wood = new THREE.MeshPhysicalNodeMaterial({ color: 0x2a1f19, roughness: 0.45, clearcoat: 0.4 });
  const h = -F;  // top flush with the robot table
  const top = new THREE.Mesh(new THREE.BoxGeometry(0.7, 0.55, 0.04), wood);
  top.position.z = h - 0.02;
  g.add(top);
  for (const [lx, ly] of [[-0.31, -0.24], [0.31, -0.24], [-0.31, 0.24], [0.31, 0.24]]) {
    const leg = new THREE.Mesh(new THREE.BoxGeometry(0.05, 0.05, h - 0.04), wood);
    leg.position.set(lx, ly, (h - 0.04) / 2);
    g.add(leg);
  }
  g.add(laptop(0.0, 0.02, h, Math.PI / 2, mulberry(3)));
  const cup = cyl(0.035, 0.042, 0.1, new THREE.MeshStandardNodeMaterial({ color: 0xf4f2ec, roughness: 0.6 }), 16);
  cup.position.set(-0.22, 0.18, h + 0.05);
  g.add(cup);
  return placed(g, x, y, F);
}

// Bar stool: oak legs, round seat, black footring (video, in front of the windows).
function barStool(x, y, F) {
  const g = new THREE.Group();
  g.name = 'barStool';
  const wood = OAK();
  for (let i = 0; i < 4; i++) {
    const a = i * Math.PI / 2 + Math.PI / 4;
    const leg = cyl(0.015, 0.013, 0.75, wood, 10);
    leg.position.set(0.15 * Math.cos(a), 0.15 * Math.sin(a), 0.375);
    leg.rotation.set(Math.PI / 2 + 0.08 * Math.sin(a), 0, 0);
    g.add(leg);
  }
  const seat = cyl(0.18, 0.18, 0.03, wood, 32);
  seat.position.z = 0.75;
  g.add(seat);
  const ring = new THREE.Mesh(new THREE.TorusGeometry(0.17, 0.007, 8, 32), new THREE.MeshStandardNodeMaterial({ color: 0x111111, metalness: 0.7, roughness: 0.4 }));
  ring.position.z = 0.28;
  g.add(ring);
  return placed(g, x, y, F);
}

// Kentia palm in a round beige pot: arching fronds of instanced leaflets (video).
function palm(x, y, F, seed, top = 1.9, spread = 0.8) {  // top: canopy height above the floor; spread: canopy radius
  const g = new THREE.Group();
  g.name = 'palm';
  const r = mulberry(seed);
  const pot = cyl(0.2, 0.26, 0.42, new THREE.MeshStandardNodeMaterial({ color: 0xcdbca5, roughness: 0.85 }), 32);
  pot.position.z = 0.21;
  g.add(pot);
  const leafMat = new THREE.MeshPhysicalNodeMaterial({ color: 0x4a7a36, roughness: 0.45, sheen: 0.3, side: THREE.DoubleSide });
  const leafGeo = new THREE.PlaneGeometry(0.42, 0.018, 8, 1).translate(0.21, 0, 0);
  const lp = leafGeo.attributes.position;
  for (let i = 0; i < lp.count; i++) lp.setZ(i, -0.55 * lp.getX(i) * lp.getX(i));  // droop along the leaflet
  leafGeo.computeVertexNormals();
  const stemMat = new THREE.MeshStandardNodeMaterial({ color: 0x4a6a35, roughness: 0.7 });
  const fronds = 14, perSide = 30;
  const leaves = new THREE.InstancedMesh(leafGeo, leafMat, fronds * perSide * 2);
  const m = new THREE.Matrix4(), q = new THREE.Quaternion(), e = new THREE.Euler();
  let k = 0;
  for (let f = 0; f < fronds; f++) {
    const az = 2 * Math.PI * f / fronds + 0.3 * r(), lift = 1.3 + 1.0 * r(), len = (0.75 + 0.45 * r()) * spread / 0.8;
    const base = new THREE.Vector3(0, 0, 0.4);
    const pts = [];
    for (let i = 0; i <= 12; i++) {
      const t = i / 12, outward = 0.55 * len * t * t + 0.1 * len * t, up = (top - 0.42) * (1.6 * t - 0.5 * t * t) / 1.1 * (lift / 1.8);
      pts.push(new THREE.Vector3(base.x + outward * Math.cos(az), base.y + outward * Math.sin(az), base.z + 0.02 + up));  // stems rise from the pot
    }
    const curve = new THREE.CatmullRomCurve3(pts);
    g.add(new THREE.Mesh(new THREE.TubeGeometry(curve, 16, 0.006, 5), stemMat));
    for (let i = 0; i < perSide; i++) {
      const t = 0.45 + 0.55 * i / perSide;  // leaflets on the outer part of each frond
      const p = curve.getPoint(t), d = curve.getTangent(t);
      for (const side of [-1, 1]) {
        const yaw = Math.atan2(d.y, d.x) + side * (1.1 - 0.4 * t);
        e.set(0.35 * side + 0.3 * (r() - 0.5), 0.35 + 0.3 * t + 0.25 * (r() - 0.5), yaw + 0.25 * (r() - 0.5));
        q.setFromEuler(e);
        const sc = 0.45 + 0.75 * Math.sin(Math.PI * t) * (0.85 + 0.3 * r());
        m.compose(p, q, new THREE.Vector3(sc, 1, 1));
        leaves.setMatrixAt(k++, m);
      }
    }
  }
  g.add(leaves);
  return placed(g, x, y, F);
}

// Black column speaker on a subwoofer base (video).
function speaker(x, y, F, colX = x, colY = y) {
  const g = new THREE.Group();
  g.name = 'speaker';
  const mat = new THREE.MeshStandardNodeMaterial({ color: 0x151516, roughness: 0.6 });
  const sub = new THREE.Mesh(new THREE.BoxGeometry(0.33, 0.33, 0.6), mat);
  sub.scale.set(1.35, 1.0, 1.0);  // LiDAR: 0.46 m across
  sub.position.z = 0.3;
  const col = new THREE.Mesh(new THREE.BoxGeometry(0.07, 0.09, 1.3), mat);
  col.position.set(colX - x, colY - y, 1.25);  // column to about 1.9 m (frames)
  g.add(sub, col);
  return placed(g, x, y, F);
}

function windowUnit(a, b, F, sim) {
  const g = new THREE.Group();
  g.name = 'windowUnit';
  const w = b - a, h = HEAD - SILL, yc = (a + b) / 2, zc = F + (SILL + HEAD) / 2;
  const frame = new THREE.MeshStandardNodeMaterial({ color: 0xe9e9e6, roughness: 0.4, metalness: 0.2 });
  const t = 0.045;
  const x = WALL_X - 0.02;
  g.add(box(0.06, w, t, frame, x, yc, F + SILL + t / 2), box(0.06, w, t, frame, x, yc, F + HEAD - t / 2),
    box(0.06, t, h, frame, x, a + t / 2, zc), box(0.06, t, h, frame, x, b - t / 2, zc));
  // Reveal sides (wall thickness).
  const reveal = new THREE.MeshStandardNodeMaterial({ color: 0xece0cc, roughness: 0.9 });
  g.add(box(WALL_T, 0.01, h, reveal, WALL_X - WALL_T / 2, a + 0.005, zc), box(WALL_T, 0.01, h, reveal, WALL_X - WALL_T / 2, b - 0.005, zc));
  // Glass: thin, reflective (the real panes mirror the ceiling LEDs).
  const glass = new THREE.Mesh(new THREE.PlaneGeometry(h, w - 2 * t),
    new THREE.MeshPhysicalNodeMaterial({ color: 0xdfe8ea, roughness: 0.03, metalness: 0, transparent: true, opacity: 0.12 }));
  glass.rotation.y = Math.PI / 2;
  glass.position.set(WALL_X - 0.05, yc, zc);
  g.add(glass);
  // Exterior: the real view through these windows (video frame), lit by the sky level.
  const tex = new THREE.TextureLoader().load('./assets/venue/exterior_view.jpg');
  tex.colorSpace = THREE.SRGBColorSpace;
  const ext = new THREE.MeshBasicNodeMaterial();
  ext.colorNode = texture(tex, uv()).rgb.mul(sim.uniforms.skyGain).mul(1.6);
  const view = new THREE.Mesh(new THREE.PlaneGeometry(w * 2.2, h * 1.9), ext);
  view.rotation.set(Math.PI / 2, Math.PI / 2, 0);  // faces +x, up = +z
  view.position.set(WALL_X - 1.8, yc, zc + 0.2);
  g.add(view);
  return g;
}

function sign(x, y, z) {
  const c = document.createElement('canvas');
  c.width = c.height = 512;
  const k = c.getContext('2d');
  k.fillStyle = '#ffffff'; k.fillRect(0, 0, 512, 512);
  k.fillStyle = '#3a3428'; k.font = 'bold 120px Helvetica, Arial, sans-serif'; k.textAlign = 'center';
  k.fillText('dawn.', 256, 370);
  const label = new THREE.CanvasTexture(c);
  label.colorSpace = THREE.SRGBColorSpace;
  label.center.set(0.5, 0.5);
  label.rotation = -Math.PI / 2;
  const disc = new THREE.Mesh(new THREE.CylinderGeometry(0.37, 0.37, 0.02, 96),
    new THREE.MeshPhysicalNodeMaterial({ color: 0xd9a93a, metalness: 1, roughness: 0.28, map: label, emissive: 0x6b4a10, emissiveIntensity: 0.6 }));
  disc.rotation.z = Math.PI / 2;  // axis along x, face towards the room
  disc.position.set(x + 0.02, y, z);
  return disc;
}

// Tall tripods stand on the floor beyond the table's far edge with the camera on a short arm reaching over
// the table (capture frames); mini tripods stand on the table under the camera.
function tripod(cam, baseZ, tableEdgeX) {
  const g = new THREE.Group();
  g.name = 'tripod';
  const black = new THREE.MeshStandardNodeMaterial({ color: 0x141415, roughness: 0.45, metalness: 0.4 });
  const p = cam.position.clone();
  const tall = baseZ < -0.1;
  const rod = (from, to, r) => {
    const d = new THREE.Vector3().subVectors(to, from);
    const m = new THREE.Mesh(new THREE.CylinderGeometry(r, r, d.length(), 10), black);
    m.position.copy(from).addScaledVector(d, 0.5);
    m.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), d.clone().normalize());
    m.castShadow = true;
    return m;
  };
  const head = new THREE.Vector3(p.x, p.y, p.z - 0.035);  // ball head under the camera
  // Tall tripod: apex and feet triangulated in LiDAR capture frames 0 and 120 (3 to 4 mm ray agreement);
  // the column rises from the apex to the camera head. Mini tripod: a small three-leg stand under the head.
  // (values from the first registration, converted to the metric one: /1.0842 about the origin, +0.08 m in y)
  const m = (x, y, z) => new THREE.Vector3(x / 1.0842, y / 1.0842 + 0.08, z / 1.0842);
  const apex = tall ? m(1.225, -0.334, 0.07) : new THREE.Vector3(head.x, head.y, baseZ + 0.06);
  const feet = tall ? [[1.566, -0.357], [1.072, -0.635], [1.062, -0.006]].map(([x, y]) => { const v = m(x, y, 0); v.z = baseZ; return v; })
    : [0, 1, 2].map((i) => new THREE.Vector3(head.x + 0.08 * Math.cos(i * 2.094 + 0.4), head.y + 0.08 * Math.sin(i * 2.094 + 0.4), baseZ));
  const rad = tall ? 0.011 : 0.005;
  g.add(rod(apex, head, rad * 1.6));
  for (const f of feet) g.add(rod(apex, f, rad));
  // Orbbec Gemini 336 body: 124 x 29 x 26 mm bar, long axis along the camera x.
  const body = new THREE.Mesh(new THREE.BoxGeometry(0.124, 0.029, 0.026), new THREE.MeshPhysicalNodeMaterial({ color: 0x2d2e31, roughness: 0.35, clearcoat: 0.5 }));
  body.position.copy(p).add(new THREE.Vector3(0, 0, 0.014).applyQuaternion(cam.quaternion));
  body.quaternion.copy(cam.quaternion);
  body.castShadow = true;
  g.add(body);
  return g;
}

function mulberry(a) {
  return () => { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
}
