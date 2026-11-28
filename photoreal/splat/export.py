"""Crop a trained splat for the renderer and write the files splat.js reads.

Removes the cell volume (table, robot pedestal and reach, fixture and parts: drawn as MuJoCo meshes), faint
splats and far outliers. Positions stay in the ARKit frame; venue_splat.json carries arkit_to_world.

    uv run python export.py ../../capture/splat/train/export_30000.ply ../../capture/lidar/out/venue_scan_world_transform.json \
        ../../capture/splat/export
"""
import argparse
import json
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement

# Cell volume in the world frame (MuJoCo: z up, table top z = 0). The table (cell.json: centre (0.621, 0.036),
# yaw 90 deg, 2.547 x 1.064 m) spans x 0.09..1.15, y -1.24..1.31; the robot pedestal stands at x = y = 0 and
# the arm reaches over the table. Floor at z = -0.802 stays.
CROP_MIN = np.array([-0.65, -1.32, -0.74])
CROP_MAX = np.array([1.22, 1.38, 1.60])
TABLE_CENTRE = [0.621, 0.0361, 0.0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ply", type=Path)
    ap.add_argument("transform", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--min-opacity", type=float, default=0.05)
    ap.add_argument("--max-dist", type=float, default=12.0, help="metres from the table centre")
    args = ap.parse_args()

    T = np.array(json.loads(args.transform.read_text())["arkit_to_world"])
    ply = PlyData.read(str(args.ply))
    v = ply["vertex"].data
    p = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
    w = p @ T[:3, :3].T + T[:3, 3]
    inside = np.all((w > CROP_MIN) & (w < CROP_MAX), 1)
    faint = 1 / (1 + np.exp(-v["opacity"])) < args.min_opacity
    far = np.linalg.norm(w - TABLE_CENTRE, axis=1) > args.max_dist
    keep = ~(inside | faint | far)
    print(f"{len(v)} splats: cell volume {inside.sum()}, faint {faint.sum()}, far {far.sum()} -> kept {keep.sum()}")

    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / "venue_splat.ply"
    PlyData([PlyElement.describe(v[keep], "vertex")], byte_order="<").write(str(out))
    meta = {"ply": "venue_splat.ply", "arkit_to_world": T.tolist(), "scale_pivot_world": TABLE_CENTRE,
            "crop_world": {"min": CROP_MIN.tolist(), "max": CROP_MAX.tolist()}, "source": str(args.ply),
            "splats": int(keep.sum())}
    (args.out / "venue_splat.json").write_text(json.dumps(meta, indent=1))
    print(f"{out}: {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
