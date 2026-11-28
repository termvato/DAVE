"""Register the phone video into the LiDAR scan's ARKit frame with COLMAP (Homebrew build, CPU SIFT).

One reconstruction holds every other selected scan frame (known pinhole intrinsics) and the selected video
frames (one OPENCV camera, intrinsics estimated). COLMAP's model_aligner then fits a similarity from the
scan frames' COLMAP centres to their ARKit centres, which puts the video cameras in the ARKit frame. The
video frames are undistorted to pinhole and appended to transforms_scan.json as transforms.json.

    uv run python register_video.py ../../capture/splat
"""
import argparse
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np

CV_TO_GL = np.diag([1.0, -1.0, -1.0, 1.0])


def colmap(*args: str) -> None:
    print("colmap", " ".join(args), flush=True)
    subprocess.run(["colmap", *args], check=True)


def qvec_to_rot(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def read_text_model(folder: Path) -> tuple[dict, dict]:
    """cameras {id: (model, w, h, params)}, images {name: (cam id, cam-to-world 4x4 OpenCV)}."""
    cams = {}
    for line in (folder / "cameras.txt").read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        f = line.split()
        cams[int(f[0])] = (f[1], int(f[2]), int(f[3]), list(map(float, f[4:])))
    images = {}
    lines = [l for l in (folder / "images.txt").read_text().splitlines() if not l.startswith("#")]
    for line in lines[0::2]:
        f = line.split()
        R = qvec_to_rot(np.array(list(map(float, f[1:5]))))
        t = np.array(list(map(float, f[5:8])))
        c2w = np.eye(4)
        c2w[:3, :3] = R.T
        c2w[:3, 3] = -R.T @ t
        images[f[9]] = (int(f[8]), c2w)
    return cams, images


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--scan-step", type=int, default=2, help="use every n-th selected scan frame as an anchor")
    ap.add_argument("--features", type=int, default=4096)
    args = ap.parse_args()

    data = args.out / "data"
    scan = json.loads((data / "transforms_scan.json").read_text())
    ws = args.out / "video" / "colmap"
    if ws.exists():
        shutil.rmtree(ws)
    (ws / "images").mkdir(parents=True)
    anchors = scan["frames"][:: args.scan_step]
    for fr in anchors:
        (ws / "images" / Path(fr["file_path"]).name).symlink_to((data / fr["file_path"]).resolve())
    videos = sorted((args.out / "video" / "raw").glob("vid_*.jpg"))
    for p in videos:
        (ws / "images" / p.name).symlink_to(p.resolve())
    (ws / "scan.txt").write_text("\n".join(Path(f["file_path"]).name for f in anchors) + "\n")
    (ws / "video.txt").write_text("\n".join(p.name for p in videos) + "\n")

    db, img = str(ws / "database.db"), str(ws / "images")
    a0 = anchors[0]
    colmap("feature_extractor", "--database_path", db, "--image_path", img, "--image_list_path", str(ws / "scan.txt"),
           "--ImageReader.camera_model", "PINHOLE", "--ImageReader.single_camera", "1",
           "--ImageReader.camera_params", f"{a0['fl_x']},{a0['fl_y']},{a0['cx']},{a0['cy']}",
           "--FeatureExtraction.use_gpu", "0", "--SiftExtraction.max_num_features", str(args.features))
    colmap("feature_extractor", "--database_path", db, "--image_path", img, "--image_list_path", str(ws / "video.txt"),
           "--ImageReader.camera_model", "OPENCV", "--ImageReader.single_camera", "1",
           "--FeatureExtraction.use_gpu", "0", "--SiftExtraction.max_num_features", str(args.features))
    colmap("exhaustive_matcher", "--database_path", db, "--FeatureMatching.use_gpu", "0")
    (ws / "sparse").mkdir()
    colmap("global_mapper", "--database_path", db, "--image_path", img, "--output_path", str(ws / "sparse"))

    # Similarity onto the ARKit centres of the anchor frames.
    ref = ws / "ref.txt"
    ref.write_text("".join(f"{Path(f['file_path']).name} {f['transform_matrix'][0][3]} {f['transform_matrix'][1][3]} "
                           f"{f['transform_matrix'][2][3]}\n" for f in anchors))
    models = sorted(p for p in (ws / "sparse").iterdir() if p.is_dir())
    sizes = []
    for m in models:
        colmap("model_converter", "--input_path", str(m), "--output_path", str(m), "--output_type", "TXT")
        sizes.append(len(read_text_model(m)[1]))
    best = models[int(np.argmax(sizes))]
    print(f"models: {dict(zip([m.name for m in models], sizes))}, using {best.name}")
    aligned = ws / "aligned"
    aligned.mkdir()
    colmap("model_aligner", "--input_path", str(best), "--output_path", str(aligned), "--ref_images_path", str(ref),
           "--ref_is_gps", "0", "--alignment_type", "custom", "--alignment_max_error", "0.05")
    colmap("model_converter", "--input_path", str(aligned), "--output_path", str(aligned), "--output_type", "TXT")
    cams, images = read_text_model(aligned)

    # How well the reconstruction agrees with ARKit on the anchors.
    by_name = {Path(f["file_path"]).name: f for f in anchors}
    dpos, drot = [], []
    for name, (_, c2w) in images.items():
        if name in by_name:
            T = np.array(by_name[name]["transform_matrix"]) @ CV_TO_GL  # ARKit, OpenCV axes
            dpos.append(np.linalg.norm(T[:3, 3] - c2w[:3, 3]))
            c = np.clip((np.trace(T[:3, :3].T @ c2w[:3, :3]) - 1) / 2, -1, 1)
            drot.append(np.degrees(np.arccos(c)))
    nvid = sum(n.startswith("vid_") for n in images)
    report = {"anchors_registered": len(dpos), "anchors_total": len(anchors), "video_registered": nvid,
              "video_total": len(videos), "anchor_position_error_m": {"median": float(np.median(dpos)), "p90": float(np.percentile(dpos, 90))},
              "anchor_rotation_error_deg": {"median": float(np.median(drot)), "p90": float(np.percentile(drot, 90))}}
    print(json.dumps(report, indent=1))
    if len(dpos) < 10 or nvid < 20:
        raise RuntimeError("video did not register with the scan: too few anchors or video frames in one model")

    # Undistort the video frames to pinhole.
    und = ws / "undistorted"
    colmap("image_undistorter", "--image_path", img, "--input_path", str(aligned), "--output_path", str(und),
           "--output_type", "COLMAP")
    colmap("model_converter", "--input_path", str(und / "sparse"), "--output_path", str(und / "sparse"), "--output_type", "TXT")
    ucams, uimages = read_text_model(und / "sparse")
    frames = list(scan["frames"])
    for name, (cid, c2w) in sorted(uimages.items()):
        if not name.startswith("vid_"):
            continue
        model, w, h, (fx, fy, cx, cy) = ucams[cid]
        if model != "PINHOLE":
            raise ValueError(f"undistorted camera is {model}")
        shutil.copy(und / "images" / name, data / "images" / name)
        frames.append({"file_path": f"images/{name}", "transform_matrix": (c2w @ CV_TO_GL).tolist(),
                       "fl_x": fx, "fl_y": fy, "cx": cx, "cy": cy, "w": w, "h": h})
    (data / "transforms.json").write_text(json.dumps(
        {"description": "LiDAR scan frames (ARKit poses) and phone video frames (COLMAP, aligned to the ARKit "
                        "frame on the scan frames), camera-to-world OpenGL, ARKit world (y up, metres)",
         "ply_file_path": "init.ply", "registration": report, "frames": frames}, indent=1))
    print(f"transforms.json: {len(frames)} frames ({len(frames) - len(scan['frames'])} from the video)")


if __name__ == "__main__":
    main()
