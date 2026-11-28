"""Top-down floor plan of the whole room from the organisers' scans: a 2 cm grid of rays cast straight down
from 1.9 m above the floor gives, per cell, the height of the first surface and its real texture colour.

    cd photoreal/lidar && uv run python ../floorplan.py ../../tmp/plan   (open3d lives in the lidar env)

Writes <out>_colour.png, <out>_height.png (grey = height above the floor) and <out>.json (grid origin, step).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image

SCENE = Path(__file__).resolve().parent / "web/assets/scene"
STEP, X0, X1, Y0, Y1 = 0.02, -6.0, 8.0, -8.0, 8.5
FLOOR, CUT = -0.802, 1.1  # world z of the floor; rays start 1.9 m above it, under the beams and pendants


def main() -> None:
    s = json.loads((SCENE / "scene.json").read_text())
    blob = (SCENE / "meshes.bin").read_bytes()
    verts, uvs, texs, owner = [], [], [], []
    for g in s["geoms"]:
        if not g["name"].startswith("room_real_cell_") or g["name"].endswith("pano"):
            continue
        m = s["meshes"][str(g["mesh"])]
        n = m["count"]
        p = np.frombuffer(blob, "<f4", n * 3, m["offset"]).reshape(-1, 3).astype(float)
        w, x, y, z = g["quat"]
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                      [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                      [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
        verts.append(p @ R.T + g["pos"])
        uvs.append(np.frombuffer(blob, "<f4", n * 2, m["offset"] + n * 24).reshape(-1, 2))
        tex = np.asarray(Image.open(SCENE / g["texture"]).convert("RGB")) if "texture" in g else None
        owner += [len(texs)] * (n // 3)
        texs.append((tex, g["rgba"]))
    v = np.concatenate(verts).astype(np.float32)
    uv = np.concatenate(uvs)
    owner = np.asarray(owner)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(v), o3d.core.Tensor(np.arange(len(v), dtype=np.uint32).reshape(-1, 3)))
    xs, ys = np.arange(X0, X1, STEP), np.arange(Y0, Y1, STEP)
    gx, gy = np.meshgrid(xs, ys)
    rays = np.stack([gx, gy, np.full_like(gx, CUT), 0 * gx, 0 * gx, -np.ones_like(gx)], -1).reshape(-1, 6)
    hit = scene.cast_rays(o3d.core.Tensor(rays.astype(np.float32)))
    t = hit["t_hit"].numpy()
    prim = hit["primitive_ids"].numpy()
    bary = hit["primitive_uvs"].numpy()
    ok = np.isfinite(t)
    height = np.where(ok, CUT - t - FLOOR, -1)
    colour = np.zeros((len(t), 3), np.uint8)
    for k, (tex, rgba) in enumerate(texs):
        sel = ok & (owner[np.where(ok, prim, 0)] == k)
        if tex is None:
            colour[sel] = (np.asarray(rgba[:3]) * 255).astype(np.uint8)
            continue
        i = prim[sel] * 3
        b1, b2 = bary[sel, 0:1], bary[sel, 1:2]
        q = uv[i] * (1 - b1 - b2) + uv[i + 1] * b1 + uv[i + 2] * b2
        h, w = tex.shape[:2]
        colour[sel] = tex[np.clip((q[:, 1] * h).astype(int), 0, h - 1), np.clip((q[:, 0] * w).astype(int), 0, w - 1)]
    shape = gx.shape
    out = sys.argv[1]
    Image.fromarray(colour.reshape(*shape, 3)[::-1]).save(out + "_colour.png")
    hg = np.clip(height.reshape(shape) / 3.2 * 255, 0, 255).astype(np.uint8)
    Image.fromarray(hg[::-1]).save(out + "_height.png")
    np.save(out + "_height.npy", height.reshape(shape))
    Path(out + ".json").write_text(json.dumps({"x0": X0, "y0": Y0, "step": STEP, "rows_flipped": True, "floor_z": FLOOR}))
    print(f"{ok.mean():.0%} of cells hit; grid {shape[1]} x {shape[0]}")


if __name__ == "__main__":
    main()
