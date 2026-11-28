import * as THREE from 'three/webgpu';
import { texture, uv, vec2, vec3 } from 'three/tsl';
import { ORG, o, METRIC_FLOOR, ROOM, box, OAK, placed, cyl, mulberry } from './common.js';

// Room shell: window wall with windows and reveals, side and far walls, ceiling slab, the "dawn." sign.
export async function build({ sim, group, load }) {
  const F = ROOM.floor, C = ROOM.ceiling, H = C - F;
  const wr = [4, 2];
  const wallMat = new THREE.MeshPhysicalNodeMaterial({
    color: 0xf1e4cf,
    map: await load('painted_plaster_wall_diffuse.jpg', true, wr),
    normalMap: await load('painted_plaster_wall_nor_gl.jpg', false, wr), normalScale: new THREE.Vector2(0.3, 0.3),
    roughness: 0.9,
  });
  wallMat.colorNode = texture(wallMat.map, uv().mul(vec2(4, 2))).rgb.mul(0.18).add(vec3(0.92, 0.86, 0.76).mul(0.62));  // warm cream
  const wx = ROOM.wallX - ROOM.wallT / 2;
  let y = ROOM.y0;
  for (const [a, b] of ROOM.windows) {
    group.add(box(ROOM.wallT, a - y, H, wallMat, wx, (y + a) / 2, F + H / 2));
    group.add(box(ROOM.wallT, b - a, ROOM.sill, wallMat, wx, (a + b) / 2, F + ROOM.sill / 2));
    group.add(box(ROOM.wallT, b - a, H - ROOM.head, wallMat, wx, (a + b) / 2, F + (H + ROOM.head) / 2));
    group.add(windowUnit(a, b, F));
    y = b;
  }
  group.add(box(ROOM.wallT, ROOM.y1 - y, H, wallMat, wx, (y + ROOM.y1) / 2, F + H / 2));
  group.add(box(0.2, ROOM.y1 - ROOM.y0, H, wallMat, ROOM.x1, (ROOM.y0 + ROOM.y1) / 2, F + H / 2));
  for (const sy of [ROOM.y0, ROOM.y1]) group.add(box(ROOM.x1 - ROOM.wallX, 0.2, H, wallMat, (ROOM.x1 + ROOM.wallX) / 2, sy, F + H / 2));
  const cr = [6, 6];
  const ceilMat = new THREE.MeshStandardNodeMaterial({ color: 0x2b2c2f, roughness: 0.9,
    normalMap: await load('concrete_floor_painted_nor_gl.jpg', false, cr) });
  const ceiling = new THREE.Mesh(new THREE.PlaneGeometry(ROOM.x1 - ROOM.wallX, ROOM.y1 - ROOM.y0), ceilMat);
  ceiling.rotation.x = Math.PI;
  ceiling.position.set((ROOM.x1 + ROOM.wallX) / 2, (ROOM.y0 + ROOM.y1) / 2, C);
  ceiling.receiveShadow = true;
  ceiling.name = 'ceiling';
  group.add(ceiling);
  group.add(sign(ROOM.wallX, -0.87, 1.12));  // LiDAR elevation: gold disc at y -1.05..-0.7, 1.0..1.25 above the table
  group.add(panelledWall(F));
  return {};
}

function windowUnit(a, b, F) {
  const g = new THREE.Group();
  g.name = 'windowUnit';
  const w = b - a, h = ROOM.head - ROOM.sill, yc = (a + b) / 2, zc = F + (ROOM.sill + ROOM.head) / 2;
  const frame = new THREE.MeshStandardNodeMaterial({ color: 0xe9e9e6, roughness: 0.4, metalness: 0.2 });
  const t = 0.045;
  const x = ROOM.wallX - 0.02;
  g.add(box(0.06, w, t, frame, x, yc, F + ROOM.sill + t / 2), box(0.06, w, t, frame, x, yc, F + ROOM.head - t / 2),
    box(0.06, t, h, frame, x, a + t / 2, zc), box(0.06, t, h, frame, x, b - t / 2, zc));
  // Reveal sides (wall thickness).
  const reveal = new THREE.MeshStandardNodeMaterial({ color: 0xece0cc, roughness: 0.9 });
  g.add(box(ROOM.wallT, 0.01, h, reveal, ROOM.wallX - ROOM.wallT / 2, a + 0.005, zc), box(ROOM.wallT, 0.01, h, reveal, ROOM.wallX - ROOM.wallT / 2, b - 0.005, zc));
  // Glass: thin, reflective (the real panes mirror the ceiling LEDs).
  const glass = new THREE.Mesh(new THREE.PlaneGeometry(h, w - 2 * t),
    new THREE.MeshPhysicalNodeMaterial({ color: 0xdfe8ea, roughness: 0.03, metalness: 0, transparent: true, opacity: 0.12 }));
  glass.rotation.y = Math.PI / 2;
  glass.position.set(ROOM.wallX - 0.05, yc, zc);
  g.add(glass);
  g.name = 'windowUnit';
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

// The far walls are lined with tall pale acoustic panels with dark joints (video).
function panelledWall(F) {
  const g = new THREE.Group();
  g.name = 'panelledWall';
  const panel = new THREE.MeshStandardNodeMaterial({ color: 0xb9ae9c, roughness: 0.9 });
  const joint = new THREE.MeshStandardNodeMaterial({ color: 0x6e675d, roughness: 0.9 });
  const H = (ROOM.ceiling - ROOM.floor) - 0.6;
  for (let y = ROOM.y0 + 0.3; y < ROOM.y1 - 0.3; y += 0.6) {
    g.add(box(0.03, 0.59, H, panel, ROOM.x1 - 0.115, y + 0.3, F + H / 2));
    g.add(box(0.035, 0.012, H, joint, ROOM.x1 - 0.11, y, F + H / 2));
  }
  for (let x = ROOM.wallX + 0.3; x < ROOM.x1 - 0.3; x += 0.6) {
    for (const [sy, dir] of [[ROOM.y0 + 0.115, 1], [ROOM.y1 - 0.115, -1]]) {
      g.add(box(0.59, 0.03, H, panel, x + 0.3, sy, F + H / 2));
      g.add(box(0.012, 0.035, H, joint, x, sy + dir * 0.005, F + H / 2));
    }
  }
  g.traverse((o) => { if (o.isMesh) o.receiveShadow = true; });
  return g;
}
