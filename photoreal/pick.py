"""3D positions of pixels in a policy camera's real frame, by ray-casting onto the organisers' room scans.

    cd photoreal/lidar && uv run python ../pick.py left 150:80 400:20   (open3d lives in the lidar env)

Prints, per pixel, the world hit point (MuJoCo frame) and the distance. Used to place modelled objects.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import open3d as o3d

SCENE = Path(__file__).resolve().parent / "web/assets/scene"
W, H = 640, 360


def room_mesh() -> o3d.t.geometry.RaycastingScene:
    s = json.loads((SCENE / "scene.json").read_text())
    blob = (SCENE / "meshes.bin").read_bytes()
    parts = []
    for g in s["geoms"]:
        if not g["name"].startswith("room_real_cell_") or g["name"].endswith("pano"):
            continue
        m = s["meshes"][str(g["mesh"])]
        p = np.frombuffer(blob, "<f4", m["count"] * 3, m["offset"]).reshape(-1, 3).astype(float)
        w, x, y, z = g["quat"]
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                      [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                      [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
        q = p @ R.T + g["pos"]
        parts.append(q)
    v = np.concatenate(parts).astype(np.float32)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(v), o3d.core.Tensor(np.arange(len(v), dtype=np.uint32).reshape(-1, 3)))
    return scene


def main() -> None:
    cam = json.loads((SCENE / "scene.json").read_text())["nominal_cameras"][sys.argv[1]]
    x, y = np.asarray(cam["xyaxes"][:3]), np.asarray(cam["xyaxes"][3:])
    R = np.stack([x, y, np.cross(x, y)], 1)
    f = (H / 2) / np.tan(np.radians(cam["fovy"]) / 2)
    mesh = room_mesh()
    for arg in sys.argv[2:]:
        u, v = (float(t) for t in arg.split(":"))
        d = R @ np.array([(u + 0.5 - W / 2) / f, -(v + 0.5 - H / 2) / f, -1.0])
        d /= np.linalg.norm(d)
        t = mesh.cast_rays(o3d.core.Tensor([[*cam["pos"], *d]], dtype=o3d.core.Dtype.Float32))["t_hit"].numpy()[0]
        if not np.isfinite(t):
            print(f"{arg}: no hit (direction {d.round(3)})")
            continue
        h = np.asarray(cam["pos"]) + t * d
        print(f"{arg}: world {h.round(3).tolist()}  distance {t:.2f} m")


if __name__ == "__main__":
    main()
