"""Sanity renders of the registered capture (green or own colours) over the organisers' room scans (magenta) and
cell.json's table (yellow), in world, plus re-renders of our mesh from capture viewpoints beside rgb.mp4 frames.

usage: python -I render_check.py <capture folder> <out folder> <engine folder> <image folder>
writes check_slice.png, check_top_colour.png, check_oblique.png, check_side.png (top views: world +x up, +y
left) and check_view_<frame>.png (left: rgb.mp4 frame, right: our mesh from scan_cameras_world.json)
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parent))
from register import load_cell, table_box  # noqa: E402
from stray import read_frames  # noqa: E402

def look_at(eye, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """World -> OpenCV camera 4x4."""
    f = np.asarray(target, float) - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    d = np.cross(f, r)
    R = np.stack([r, d, f])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, -R @ eye
    return T


def splat(layers: list[tuple[np.ndarray, np.ndarray]], view: np.ndarray, size: tuple[int, int],
          K: tuple | None = None, ortho: float | None = None, dot: int = 2) -> np.ndarray:
    """Depth-sorted point splat of (points, rgb uint8) layers through an OpenCV view: pinhole K = (fx, fy, cx,
    cy), or orthographic at `ortho` metres per pixel centred on the view axis."""
    w, h = size
    pts = np.concatenate([p for p, _ in layers])
    rgb = np.concatenate([c for _, c in layers])
    p = (view[:3, :3] @ pts.T).T + view[:3, 3]
    if K:
        ok = p[:, 2] > 0.05
        p, rgb = p[ok], rgb[ok]
        u, v = K[0] * p[:, 0] / p[:, 2] + K[2], K[1] * p[:, 1] / p[:, 2] + K[3]
    else:
        u, v = p[:, 0] / ortho + w / 2, p[:, 1] / ortho + h / 2
    u, v = u.astype(int), v.astype(int)
    ok = (u >= 0) & (v >= 0) & (u < w - dot) & (v < h - dot)
    order = np.argsort(-p[ok, 2])  # far first, near overwrites
    u, v, rgb = u[ok][order], v[ok][order], rgb[ok][order]
    img = np.full((h, w, 3), 30, np.uint8)
    for du in range(dot):
        for dv in range(dot):
            img[v + dv, u + du] = rgb
    return img


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("capture", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("engine", type=Path)
    ap.add_argument("images", type=Path)
    args = ap.parse_args()
    args.images.mkdir(parents=True, exist_ok=True)

    ref = o3d.io.read_triangle_mesh(str(args.out / "reference_world.ply"))
    rp = np.asarray(ref.sample_points_uniformly(1_500_000).points)
    mag = np.tile(np.array([[230, 60, 200]], np.uint8), (len(rp), 1))
    tp = np.asarray(table_box(load_cell(args.engine)).points)
    yel = np.tile(np.array([[255, 220, 0]], np.uint8), (len(tp), 1))
    ours = trimesh.load(str(args.out / "venue_scan_world.glb"), force="mesh")
    op = np.asarray(ours.vertices)
    oc = np.asarray(ours.visual.vertex_colors)[:, :3].astype(np.uint8)
    green = ((0.35 + 0.65 * oc.mean(1, keepdims=True) / 255.0) * [60, 230, 90]).astype(np.uint8)

    def band(p, c, lo, hi):
        k = (p[:, 2] > lo) & (p[:, 2] < hi)
        return p[k], c[k]
    # the sim table drawn 1.5 cm low so our table top (noise about 5 mm) covers it where they overlap
    table = (tp - [0, 0, 0.015], yel)
    top = look_at(np.array([0.6, 0.0, 10.0]), np.array([0.6, 0.0, 0.0]), up=(1.0, 0.0, 0.0))
    size = (1400, 1000)
    K = (700.0, 700.0, 700.0, 500.0)
    for name, layers, view, k, ortho in [
        # walls and furniture only (0.1 to 1.5 m above the table): the floor and table do not hide them
        ("check_slice.png", [band(rp, mag, 0.1, 1.5), band(op, green, 0.1, 1.5)], top, None, 0.008),
        ("check_top_colour.png", [band(rp, mag, -2, 1.2), table, band(op, oc, -2, 1.2)], top, None, 0.008),
        ("check_oblique.png", [(rp, mag), table, (op, green)],
         look_at(np.array([4.2, 3.0, 1.6]), np.array([0.6, 0.0, -0.3])), K, None),
        ("check_side.png", [(rp, mag), table, (op, green)],
         look_at(np.array([0.6, -6.0, 0.0]), np.array([0.6, 0.0, -0.2])), K, None),
    ]:
        img = splat(layers, view, size, k, ortho)
        cv2.imwrite(str(args.images / name), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        print(args.images / name)

    # dense colour samples on our triangles so close-up views have no gaps between vertices
    dense = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(op), o3d.utility.Vector3iVector(np.asarray(ours.faces)))
    dense.vertex_colors = o3d.utility.Vector3dVector(oc / 255.0)
    dense = dense.sample_points_uniformly(8_000_000)
    dp, dc = np.asarray(dense.points), (np.asarray(dense.colors) * 255).astype(np.uint8)
    cams = json.loads((args.out / "scan_cameras_world.json").read_text())["frames"]
    picks = {150, 400, 650}
    for i, rgb in enumerate(read_frames(args.capture)):
        if i not in picks:
            continue
        c = cams[i]
        view = np.linalg.inv(np.array(c["cam_to_world_opencv"]))
        s = 0.5
        ren = splat([(dp, dc)], view, (960, 720), (c["fx"] * s, c["fy"] * s, c["cx"] * s, c["cy"] * s), dot=2)
        frame = cv2.resize(rgb, (960, 720), interpolation=cv2.INTER_AREA)
        path = args.images / f"check_view_{i:03d}.png"
        cv2.imwrite(str(path), cv2.cvtColor(np.hstack([frame, ren]), cv2.COLOR_RGB2BGR))
        print(path)


if __name__ == "__main__":
    main()
