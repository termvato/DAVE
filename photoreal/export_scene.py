"""Export the organisers' MuJoCo scene (robot, gripper, table, fixture, parts, real_cell room) for the WebGPU renderer.

MuJoCo stays the source of truth for geometry and poses; the browser only draws. Writes into <out>/:
  scene.json   bodies, geoms (body-relative pose, shape, material, texture), cameras, cell constants
  meshes.bin   per mesh: float32 positions, normals, uvs (unindexed triangles)
  tex_<i>.png  2D textures from the compiled model
  states.json  per frame: body world positions and quaternions (wxyz) for the moving bodies

    uv run python export_scene.py web/assets/scene [--task ID] [--seed 0] [--frames 120]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

ENGINE = Path(__file__).resolve().parent.parent / "reality-check-contestant-pack/reality-check-practice/engine"
sys.path.insert(0, str(ENGINE))

from rc_engine import cell  # noqa: E402
from rc_engine.embodiment import ARM_JOINTS, GRIPPER_JOINT, HOME_Q  # noqa: E402
from rc_engine.tasks import builtin_catalog  # noqa: E402
from rc_engine.tasks.rooms import PREFIX  # noqa: E402
from rc_engine.tasks.tabletop import PUBLIC_IDS  # noqa: E402

ROOM = "real_cell"
SHAPES = {mujoco.mjtGeom.mjGEOM_PLANE: "plane", mujoco.mjtGeom.mjGEOM_SPHERE: "sphere",
          mujoco.mjtGeom.mjGEOM_CAPSULE: "capsule", mujoco.mjtGeom.mjGEOM_ELLIPSOID: "ellipsoid",
          mujoco.mjtGeom.mjGEOM_CYLINDER: "cylinder", mujoco.mjtGeom.mjGEOM_BOX: "box",
          mujoco.mjtGeom.mjGEOM_MESH: "mesh"}


def visible(m: mujoco.MjModel, g: int) -> bool:
    name = m.geom(g).name
    if name.startswith(PREFIX):
        return name.startswith(f"{PREFIX}{ROOM}_")
    rgba = m.mat_rgba[m.geom_matid[g]] if m.geom_matid[g] >= 0 else m.geom_rgba[g]
    return int(m.geom_group[g]) <= 2 and rgba[3] > 0.0


def mesh_arrays(m: mujoco.MjModel, mid: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unindexed triangles: positions, normals, uvs (zeros when the mesh has none)."""
    fa, fn = int(m.mesh_faceadr[mid]), int(m.mesh_facenum[mid])
    face = m.mesh_face[fa:fa + fn]
    pos = m.mesh_vert[int(m.mesh_vertadr[mid]) + face].reshape(-1, 3)
    nrm = m.mesh_normal[int(m.mesh_normaladr[mid]) + m.mesh_facenormal[fa:fa + fn]].reshape(-1, 3)
    if m.mesh_texcoordnum[mid] > 0:
        uv = m.mesh_texcoord[int(m.mesh_texcoordadr[mid]) + m.mesh_facetexcoord[fa:fa + fn]].reshape(-1, 2)
    else:
        uv = np.zeros((len(pos), 2))
    return pos.astype("<f4"), nrm.astype("<f4"), uv.astype("<f4")


def export(out: Path, task_id: str, seed: int, frames: int) -> None:
    env = builtin_catalog().make(task_id)
    env.reset(seed, {"room": ROOM})
    moving = write_scene(out, env, task_id, seed)
    m, d = env.model, env.data

    # A demo motion around home so the arm and gripper move; replay real episodes with replay_states.py.
    qadr = [int(m.jnt_qposadr[m.joint(j).id]) for j in ARM_JOINTS]
    gadr = int(m.jnt_qposadr[m.joint(GRIPPER_JOINT).id])
    glo, ghi = m.jnt_range[m.joint(GRIPPER_JOINT).id]
    states = []
    for t in range(frames):
        phase = 2 * np.pi * t / frames
        d.qpos[qadr] = np.array(HOME_Q) + 0.35 * np.sin(phase + np.arange(6))
        d.qpos[gadr] = glo + (ghi - glo) * 0.5 * (1 + np.sin(2 * phase))
        mujoco.mj_kinematics(m, d)
        states.append([round(v, 6) for b in moving for v in (*d.xpos[b], *d.xquat[b])])
    (out / "states.json").write_text(json.dumps({"bodies": moving, "frames": states}))
    print(f"{frames} demo frames, {len(moving)} moving bodies -> {out}")


def write_scene(out: Path, env, task_id: str, seed: int) -> list[int]:
    """scene.json, meshes.bin and textures of a reset env (any task: closed_loop.py exports each episode's own
    model); returns the moving body ids."""
    out.mkdir(parents=True, exist_ok=True)
    m, d = env.model, env.data

    geoms = [g for g in range(m.ngeom) if visible(m, g)]
    blob = bytearray()
    meshes: dict[int, dict] = {}
    textures: dict[int, str] = {}
    geom_out = []
    for g in geoms:
        mat = int(m.geom_matid[g])
        entry = {"name": m.geom(g).name, "body": int(m.geom_bodyid[g]), "shape": SHAPES[mujoco.mjtGeom(int(m.geom_type[g]))],
                 "size": m.geom_size[g].tolist(), "pos": m.geom_pos[g].tolist(), "quat": m.geom_quat[g].tolist(),
                 "rgba": (m.mat_rgba[mat] if mat >= 0 else m.geom_rgba[g]).tolist()}
        if mat >= 0:
            entry["material"] = m.material(mat).name
            entry["specular"] = float(m.mat_specular[mat])
            entry["shininess"] = float(m.mat_shininess[mat])
            entry["reflectance"] = float(m.mat_reflectance[mat])
            tex = int(m.mat_texid[mat, mujoco.mjtTextureRole.mjTEXROLE_RGB])
            if tex >= 0 and m.tex_type[tex] == mujoco.mjtTexture.mjTEXTURE_2D:
                if tex not in textures:
                    w, h, c = int(m.tex_width[tex]), int(m.tex_height[tex]), int(m.tex_nchannel[tex])
                    adr = int(m.tex_adr[tex])
                    img = m.tex_data[adr:adr + w * h * c].reshape(h, w, c)
                    textures[tex] = f"tex_{tex}.png"
                    Image.fromarray(np.ascontiguousarray(img[..., :3])).save(out / textures[tex])
                entry["texture"] = textures[tex]
                entry["texrepeat"] = m.mat_texrepeat[mat].tolist()
                entry["texuniform"] = bool(m.mat_texuniform[mat])
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = int(m.geom_dataid[g])
            if mid not in meshes:
                pos, nrm, uv = mesh_arrays(m, mid)
                info = {"name": m.mesh(mid).name, "count": len(pos), "offset": len(blob)}
                for arr in (pos, nrm, uv):
                    blob += arr.tobytes()
                meshes[mid] = info
            entry["mesh"] = mid
        geom_out.append(entry)
    (out / "meshes.bin").write_bytes(bytes(blob))

    bodies = sorted({e["body"] for e in geom_out})
    moving = [b for b in bodies if b != 0 and (m.body_mocapid[b] >= 0 or m.body_weldid[b] != 0)]
    cams = {}
    for name in ("left", "right", "wrist"):
        c = m.camera(name)
        cams[name] = {"id": c.id, "body": int(m.cam_bodyid[c.id]), "fovy": float(m.cam_fovy[c.id]),
                      "pos": m.cam_pos[c.id].tolist(), "quat": m.cam_quat[c.id].tolist(), "size": [640, 360]}
    scene = {
        "task": task_id, "seed": seed, "room": ROOM,
        "bodies": {str(b): m.body(b).name for b in bodies}, "moving": moving,
        "robot_bodies": [b for b in bodies if m.body_rootid[b] == m.body_rootid[m.body("base_link").id]],
        "nominal_cameras": {name: {"pos": pos, "xyaxes": axes, "fovy": fovy}
                            for name, (pos, axes, fovy) in cell.side_cameras().items()},
        "meshes": {str(k): v for k, v in meshes.items()}, "geoms": geom_out, "cameras": cams,
        "cell": {"base_z": cell.BASE_Z, "floor_z": cell.FLOOR_Z, "table": cell.TABLE},
        "static_pose": {str(b): [*d.xpos[b].tolist(), *d.xquat[b].tolist()] for b in bodies},
    }
    (out / "scene.json").write_text(json.dumps(scene))

    print(f"{len(geom_out)} geoms, {len(meshes)} meshes ({len(blob) / 1e6:.1f} MB), {len(textures)} textures -> {out}")
    return moving


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--task", default=PUBLIC_IDS[0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--frames", type=int, default=120)
    a = ap.parse_args()
    export(a.out, a.task, a.seed, a.frames)
