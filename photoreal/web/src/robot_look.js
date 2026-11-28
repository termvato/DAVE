// Appearance of the robot, gripper, wrist mount, fixture and parts (owned by the robot-appearance work).
// Called by CellSim.material() for every MuJoCo geom that is not the room, the table or the pedestal.
// g: exported geom, body: its MuJoCo body name, rgb: the organisers' colour, std(o): MeshPhysicalNodeMaterial.
import * as THREE from 'three/webgpu';

export function robotMaterial(g, body, rgb, std, meta) {
    if (g.name.startsWith('fixture_body')) return std({ color: rgb, roughness: 0.62, sheen: 0.2 });
    if (g.name.startsWith('fixture_text')) {  // engraved in the body's cyan on the real print (dataset frames), not white
      const body = meta.geoms.find((x) => x.name === 'fixture_body_visual').rgba;
      return std({ color: new THREE.Color().setRGB(body[0] * 0.85, body[1] * 0.85, body[2] * 0.85, THREE.SRGBColorSpace), roughness: 0.75 });
    }
    if (g.name.startsWith('part_')) return std({ color: 0x9c9ea2, roughness: 0.68 });  // grey PLA prints
    if (g.name.startsWith('wrist_')) return std({ color: rgb, roughness: 0.5, metalness: 0.3 });
    if (body.startsWith('gripper') || (g.material || '').startsWith('gripper')) {
      if (g.rgba[0] > 0.4 && g.material) return std({ color: 0x737579, roughness: 0.35, metalness: 0.8 });
      if (!g.material) return std({ color: 0x2a2a2c, roughness: 0.8 });  // pads
      return std({ color: 0x1b1b1d, roughness: 0.42, metalness: 0.4 });
    }
    // UR12e: rgba picks the part. Purple wraps on the upper arm and forearm tubes (venue video).
    const r = g.rgba[0];
    if (r < 0.1) return std({ color: 0x0e0e0f, roughness: 0.55 });                       // black rings
    if (r < 0.35) return std({ color: 0x8e9297, roughness: 0.38, metalness: 0.4 });      // joint housings
    if (g.rgba[2] > 0.75 && g.rgba[0] < 0.6) return std({ color: 0xa4a8ad, roughness: 0.3, clearcoat: 0.3 });  // caps
    if (body === 'upper_arm_link' || body === 'forearm_link')
      return std({ color: 0x6f55c0, roughness: 0.32, clearcoat: 0.6, clearcoatRoughness: 0.25 });  // wrap
    return std({ color: 0x9a9ea3, roughness: 0.35, metalness: 0.5 });                    // bare aluminium
}

// Extra geometry carried by the robot's bodies (cables, the red-button handle on the wrist, wrap logos).
// sim.bodies[id] are THREE.Groups posed from MuJoCo each frame; sim.meta.bodies maps id -> MuJoCo body name.
export async function addRobotExtras(sim) {}
