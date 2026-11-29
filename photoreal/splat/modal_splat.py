# /// script
# requires-python = ">=3.11"
# dependencies = ["modal>=1.0"]
# ///
"""Gaussian-splat background of the venue, trained on Modal (CUDA gsplat), in the metric world frame.

Sources: LiDAR capture 2 (wide room), LiDAR capture 1 (cell close-up), both with ARKit poses already in the
metric world frame (capture/lidar/*/out_metric/scan_cameras_world.json) and people masks; the phone walk-around
video, registered into the same frame with COLMAP using posed capture frames as anchors.

Stages (each reads and writes /splat/ on the Modal Volume rc-photoreal-lidar, which already holds the captures):
    cd photoreal/splat
    uv run modal_splat.py upload                 # the venue video -> volume
    uv run modal_splat.py prep                   # CPU: frame selection, masks, LiDAR depth, init points
    uv run modal_splat.py register               # GPU COLMAP: register the video frames
    uv run modal_splat.py train <name> [k=v ...] # GPU gsplat: train, held-out eval, export, crop
    uv run modal_splat.py fetch <name>           # results -> capture/splat/modal/<name>/

Training: 3DGS-MCMC (gsplat MCMCStrategy), anti-aliased rasterisation (mip-splatting 2D filter), L1 + SSIM on
unmasked pixels, LiDAR depth loss (confidence 2, people removed), a per-frame colour affine for the phone's
auto exposure (identity at render time and in the raw held-out metrics). Held-out: every 8th selected frame of
each source.

Credentials: MODAL_TOKEN_ID / MODAL_TOKEN_SECRET from the repository's .env (never printed).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2] if __name__ == "__main__" else Path("/")  # container: unused
VOLUME = "rc-photoreal-lidar"
CAP = {  # source tag -> (capture dir, metric cameras + masks dir), paths inside the volume's /repo
    "c1": ("capture/lidar/fe57344849", "capture/lidar/out_metric"),
    "c2": ("capture/lidar/cap2/257f4ff57c", "capture/lidar/cap2/out_metric"),
}
WINDOW = {"c1": 4, "c2": 4, "v": 4}  # keep the sharpest frame of each run of this many (masked frames only for LiDAR)
TRAIN_W = 1600  # long side of the stored training frames (LiDAR 1600 x 1200, video 900 x 1600)
# Cell volume drawn as MuJoCo meshes (robot, pedestal, table, fixture, parts), world frame: table (cell.json centre
# (0.621, 0.036), yaw 90 deg; metric top about 2.33 x 1.00 m) spans x 0.12..1.12, y -1.13..1.20; robot pedestal at
# x = y = 0, arm reach over the table. Floor (z = -0.738, AGENTS_BRIEF) stays.
CROP_MIN, CROP_MAX = [-0.65, -1.32, -0.70], [1.22, 1.38, 1.60]

if __name__ == "__main__":
    env = dict(l.split("=", 1) for l in (REPO / ".env").read_text().splitlines() if "=" in l and not l.startswith("#"))
    for k in ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "MODAL_PROFILE"):
        if env.get(k):
            os.environ[k] = env[k].strip().strip('"').strip("'")
import modal  # noqa: E402

vol = modal.Volume.from_name(VOLUME)
app = modal.App("rc-splat")
cpu_image = (modal.Image.debian_slim(python_version="3.11").apt_install("libgl1", "libglib2.0-0")
             .pip_install("numpy<2", "opencv-python-headless", "trimesh", "scipy"))
# gsplat v1.5.3 compiled from its GitHub tag (prebuilt wheels exist only for Python 3.10, which this Modal image
# builder no longer offers) for Ampere and Ada GPUs (A100 8.0, L40S 8.9).
gs_image = (modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
            .apt_install("git", "libgl1", "libglib2.0-0", "build-essential", "ninja-build")
            .pip_install("torch==2.4.1", "torchvision==0.19.1", index_url="https://download.pytorch.org/whl/cu124")
            .pip_install("numpy<2", "opencv-python-headless", "lpips==0.1.4", "plyfile", "ninja", "jaxtyping", "rich", "setuptools", "wheel")
            .env({"TORCH_CUDA_ARCH_LIST": "8.0;8.9", "MAX_JOBS": "16", "CC": "gcc", "CXX": "g++"})
            .run_commands("pip install --no-build-isolation git+https://github.com/nerfstudio-project/gsplat.git@v1.5.3"))
colmap_image = modal.Image.from_registry("colmap/colmap:latest", add_python="3.11").pip_install("numpy<2", "opencv-python-headless")
V = Path("/vol")
CALLS = REPO / "tmp/splat/calls.json"  # detached training call ids (local)
S = V / "splat"


def sharpness(img) -> float:
    import cv2
    g = cv2.cvtColor(cv2.resize(img, (img.shape[1] // 4, img.shape[0] // 4), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_32F).var())


def frames_of(path: Path):
    import cv2
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"cannot open {path}")
    k = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            return
        yield k, bgr
        k += 1


# ------------------------------------------------------------------ prep (CPU)
@app.function(image=cpu_image, cpu=16, memory=32768, volumes={"/vol": vol}, timeout=3600)
def prep(parts: str = "lidar,video,init") -> dict:
    import cv2
    import numpy as np
    import trimesh
    from scipy.spatial import cKDTree

    data = S / "data"
    for d in ("images", "masks", "depth"):
        (data / d).mkdir(parents=True, exist_ok=True)
    frames, report = [], {}
    for tag, (cdir, mdir) in CAP.items() if "lidar" in parts else []:
        cams = {c["frame"]: c for c in json.loads((V / "repo" / mdir / "scan_cameras_world.json").read_text())["frames"]}
        m = np.load(V / "repo" / mdir / "people_masks.npz")
        masks = dict(zip(m["frames"].tolist(), m["masks"]))
        best = {}
        for k, bgr in frames_of(V / "repo" / cdir / "rgb.mp4"):
            if k not in masks or k not in cams:
                continue
            w = k // WINDOW[tag]
            s = sharpness(bgr)
            if w not in best or s > best[w][0]:
                best[w] = (s, k, bgr)
        for _, k, bgr in best.values():
            name = f"{tag}_{k:06d}"
            H, W = bgr.shape[:2]
            sc = TRAIN_W / W
            h = round(H * sc)
            cv2.imwrite(str(data / "images" / f"{name}.jpg"), cv2.resize(bgr, (TRAIN_W, h), interpolation=cv2.INTER_AREA),
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            person = cv2.resize(masks[k].astype(np.uint8), (TRAIN_W, h), interpolation=cv2.INTER_NEAREST)
            person = cv2.dilate(person, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
            cv2.imwrite(str(data / "masks" / f"{name}.png"), np.where(person > 0, 0, 255).astype(np.uint8))
            depth = cv2.imread(str(V / "repo" / cdir / "depth" / f"{k:06d}.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000
            conf = cv2.imread(str(V / "repo" / cdir / "confidence" / f"{k:06d}.png"), cv2.IMREAD_UNCHANGED)
            depth[(conf < 2) | masks[k]] = 0
            np.save(data / "depth" / f"{name}.npy", depth.astype(np.float16))
            c = cams[k]
            frames.append({"name": name, "source": tag, "c2w": c["cam_to_world_opencv"], "w": TRAIN_W, "h": h,
                           "fx": c["fx"] * sc, "fy": c["fy"] * sc, "cx": c["cx"] * sc, "cy": c["cy"] * sc, "depth": True})
        report[tag] = len(best)
        (data / "frames_lidar.json").write_text(json.dumps(frames))
        vol.commit()

    # Venue video: sharpest frames, raw (registered later).
    if "video" in parts:
        report.update(prep_video())
    if "init" in parts:
        report.update(prep_init())
    vol.commit()
    return report


def prep_video() -> dict:
    import cv2
    report = {}
    raw = S / "video" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    best = {}
    for k, bgr in frames_of(S / "video" / "robotics_hackathon.mp4"):
        w = k // WINDOW["v"]
        s = sharpness(bgr)
        if w not in best or s > best[w][0]:
            best[w] = (s, k, bgr)
    for _, k, bgr in best.values():
        if bgr.shape[0] < bgr.shape[1]:  # stream rotation tag -90 (ffprobe): display = 90 deg clockwise
            bgr = cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE)
        cv2.imwrite(str(raw / f"v_{k:06d}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
    report["video_raw"] = len(best)
    return report


def prep_init() -> dict:
    import numpy as np
    import trimesh
    from scipy.spatial import cKDTree
    data, report = S / "data", {}
    # Initial points: vertices of both fused LiDAR meshes (world frame), 2 cm voxel, colours from the meshes.
    pts, cols = [], []
    for _, mdir in CAP.values():
        sc = trimesh.load(V / "repo" / mdir / "venue_scan_world.glb", force="scene")
        for g in sc.dump():
            pts.append(np.asarray(g.vertices))
            vis = g.visual if isinstance(g.visual, trimesh.visual.ColorVisuals) else g.visual.to_color()
            cols.append(np.asarray(vis.vertex_colors)[:, :3])
    pts, cols = np.concatenate(pts), np.concatenate(cols)
    key = np.floor(pts / 0.02).astype(np.int64)
    _, idx = np.unique(key, axis=0, return_index=True)
    pts, cols = pts[idx], cols[idx]
    d, _ = cKDTree(pts).query(pts, k=4)
    np.savez(data / "init.npz", xyz=pts.astype(np.float32), rgb=cols.astype(np.uint8), knn=d[:, 1:].mean(1).astype(np.float32))
    report["init_points"] = len(pts)
    return report


# ------------------------------------------------------------------ register the video (COLMAP, GPU SIFT)
def qvec_to_rot(q):
    import numpy as np
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def read_model(folder: Path):
    import numpy as np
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
        c2w = np.eye(4)
        c2w[:3, :3] = R.T
        c2w[:3, 3] = -R.T @ np.array(list(map(float, f[5:8])))
        images[f[9]] = (int(f[8]), c2w)
    return cams, images


@app.function(image=colmap_image, gpu="L40S", cpu=16, memory=65536, volumes={"/vol": vol}, timeout=7200)
def register(anchor_step: int = 2) -> dict:
    import shutil
    import subprocess

    import cv2
    import numpy as np

    def colmap(*a):
        print("colmap", " ".join(a), flush=True)
        subprocess.run(["colmap", *a], check=True)

    vol.reload()
    lidar = json.loads((S / "data" / "frames_lidar.json").read_text())
    ws = Path("/tmp/colmap")
    (ws / "images").mkdir(parents=True)
    anchors = [f for f in lidar if f["source"] == "c2"][::anchor_step] + [f for f in lidar if f["source"] == "c1"][::2 * anchor_step]
    for f in anchors:
        shutil.copy(S / "data" / "images" / f"{f['name']}.jpg", ws / "images")
    videos = sorted((S / "video" / "raw").glob("v_*.jpg"))
    for p in videos:
        shutil.copy(p, ws / "images")
    db, img = str(ws / "db.db"), str(ws / "images")
    for tag in ("c2", "c1"):
        group = [f for f in anchors if f["source"] == tag]
        (ws / f"{tag}.txt").write_text("".join(f"{f['name']}.jpg\n" for f in group))
        a = group[0]
        colmap("feature_extractor", "--database_path", db, "--image_path", img, "--image_list_path", str(ws / f"{tag}.txt"),
               "--ImageReader.camera_model", "PINHOLE", "--ImageReader.single_camera", "1",
               "--ImageReader.camera_params", f"{a['fx']},{a['fy']},{a['cx']},{a['cy']}")
    (ws / "v.txt").write_text("".join(f"{p.name}\n" for p in videos))
    colmap("feature_extractor", "--database_path", db, "--image_path", img, "--image_list_path", str(ws / "v.txt"),
           "--ImageReader.camera_model", "OPENCV", "--ImageReader.single_camera", "1")
    colmap("exhaustive_matcher", "--database_path", db)
    (ws / "sparse").mkdir()
    colmap("mapper", "--database_path", db, "--image_path", img, "--output_path", str(ws / "sparse"))
    models = sorted(p for p in (ws / "sparse").iterdir() if p.is_dir())
    sizes = []
    for m in models:
        colmap("model_converter", "--input_path", str(m), "--output_path", str(m), "--output_type", "TXT")
        sizes.append(len(read_model(m)[1]))
    best = models[int(np.argmax(sizes))]
    ref = ws / "ref.txt"
    ref.write_text("".join(f"{f['name']}.jpg {f['c2w'][0][3]} {f['c2w'][1][3]} {f['c2w'][2][3]}\n" for f in anchors))
    (ws / "aligned").mkdir()
    colmap("model_aligner", "--input_path", str(best), "--output_path", str(ws / "aligned"), "--ref_images_path", str(ref),
           "--ref_is_gps", "0", "--alignment_type", "custom", "--alignment_max_error", "0.1")
    colmap("model_converter", "--input_path", str(ws / "aligned"), "--output_path", str(ws / "aligned"), "--output_type", "TXT")
    _, images = read_model(ws / "aligned")
    by = {f"{f['name']}.jpg": f for f in anchors}
    dpos, drot = [], []
    for n, (_, c2w) in images.items():
        if n in by:
            T = np.array(by[n]["c2w"])
            dpos.append(float(np.linalg.norm(T[:3, 3] - c2w[:3, 3])))
            drot.append(float(np.degrees(np.arccos(np.clip((np.trace(T[:3, :3].T @ c2w[:3, :3]) - 1) / 2, -1, 1)))))
    nvid = sum(n.startswith("v_") for n in images)
    report = {"models": sizes, "anchors_registered": len(dpos), "anchors": len(anchors), "video_registered": nvid,
              "video": len(videos), "anchor_pos_err_m_median": float(np.median(dpos)), "anchor_pos_err_m_p90": float(np.percentile(dpos, 90)),
              "anchor_rot_err_deg_median": float(np.median(drot)), "anchor_rot_err_deg_p90": float(np.percentile(drot, 90))}
    print(json.dumps(report), flush=True)
    if len(dpos) < 10 or nvid < 20:
        raise RuntimeError(f"video did not register with the anchors: {report}")
    colmap("image_undistorter", "--image_path", img, "--input_path", str(ws / "aligned"), "--output_path", str(ws / "und"),
           "--output_type", "COLMAP")
    colmap("model_converter", "--input_path", str(ws / "und/sparse"), "--output_path", str(ws / "und/sparse"), "--output_type", "TXT")
    ucams, uimages = read_model(ws / "und/sparse")
    frames = []
    for n, (cid, c2w) in sorted(uimages.items()):
        if not n.startswith("v_"):
            continue
        model, w, h, (fx, fy, cx, cy) = ucams[cid]
        if model != "PINHOLE":
            raise ValueError(model)
        im = cv2.imread(str(ws / "und/images" / n))
        sc = TRAIN_W / max(w, h)
        W, H = round(w * sc), round(h * sc)
        cv2.imwrite(str(S / "data/images" / n), cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 95])
        frames.append({"name": n[:-4], "source": "v", "c2w": c2w.tolist(), "w": W, "h": H, "fx": fx * W / w, "fy": fy * H / h,
                       "cx": cx * W / w, "cy": cy * H / h, "depth": False})
    (S / "data" / "frames_video.json").write_text(json.dumps(frames))
    (S / "data" / "registration.json").write_text(json.dumps(report, indent=1))
    vol.commit()
    return report


# ------------------------------------------------------------------ train (GPU gsplat)
DEFAULT_CFG = {"steps": 30000, "cap_max": 1_500_000, "sh_degree": 2, "depth_w": 0.1, "depth_until": 1.0,
               "appearance": 1, "antialiased": 1, "ssim_w": 0.2, "opacity_reg": 0.01, "scale_reg": 0.01,
               "video": 1, "lidar_sources": "c1,c2", "max_side": 1600, "eval_every": 8, "noise_lr": 5e5, "pose_opt": 1, "pose_lr": 1e-5,
               "linear": 1}


@app.function(image=gs_image, gpu="L40S", cpu=8, memory=65536, volumes={"/vol": vol}, timeout=6 * 3600)
def train(name: str, overrides: dict) -> dict:
    import math

    import cv2
    import lpips
    import numpy as np
    import torch
    import torch.nn.functional as F
    from gsplat import rasterization
    from gsplat.strategy import MCMCStrategy
    from plyfile import PlyData, PlyElement

    cfg = {**DEFAULT_CFG, **overrides}
    vol.reload()
    out = S / "out" / name
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda"
    torch.manual_seed(0)
    data = S / "data"
    frames = json.loads((data / "frames_lidar.json").read_text())
    frames = [f for f in frames if f["source"] in cfg["lidar_sources"].split(",")]
    if cfg["video"]:
        frames += json.loads((data / "frames_video.json").read_text())
        video_masks(data, [f["name"] for f in frames if f["source"] == "v"])
    # Held-out split: every n-th frame of each source.
    by_src: dict[str, list] = {}
    for f in frames:
        by_src.setdefault(f["source"], []).append(f)
    train_f, test_f = [], []
    for fs in by_src.values():
        for i, f in enumerate(sorted(fs, key=lambda f: f["name"])):
            (test_f if i % cfg["eval_every"] == cfg["eval_every"] // 2 else train_f).append(f)

    def load(f):
        im = cv2.imread(str(data / "images" / f"{f['name']}.jpg"))[:, :, ::-1]
        mk = cv2.imread(str(data / "masks" / f"{f['name']}.png"), 0)
        sc = min(1.0, cfg["max_side"] / max(f["w"], f["h"]))
        W, H = round(f["w"] * sc), round(f["h"] * sc)
        if sc < 1:
            im = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)
            mk = cv2.resize(mk, (W, H), interpolation=cv2.INTER_NEAREST)
        K = torch.tensor([[f["fx"] * sc, 0, f["cx"] * sc], [0, f["fy"] * sc, f["cy"] * sc], [0, 0, 1]], dtype=torch.float32)
        d = torch.from_numpy(np.load(data / "depth" / f"{f['name']}.npy").astype(np.float32)) if f["depth"] else None
        return {"img": torch.from_numpy(np.ascontiguousarray(im)).to(dev), "mask": torch.from_numpy(mk > 0).to(dev),
                "K": K.to(dev), "viewmat": torch.linalg.inv(torch.tensor(f["c2w"], dtype=torch.float32)).to(dev),
                "depth": None if d is None else d.to(dev), "W": W, "H": H, "f": f}

    tr = [load(f) for f in train_f]
    te = [load(f) for f in test_f]
    centres = torch.stack([torch.tensor(f["c2w"])[:3, 3] for f in train_f])
    scene_scale = float((centres - centres.mean(0)).norm(dim=1).max()) * 1.1

    init = np.load(data / "init.npz")
    xyz = torch.from_numpy(init["xyz"]).to(dev)
    if len(xyz) > cfg["cap_max"]:
        keep = torch.randperm(len(xyz), device=dev)[: cfg["cap_max"]]
    else:
        keep = torch.arange(len(xyz), device=dev)
    xyz = xyz[keep]
    rgb = torch.from_numpy(init["rgb"]).to(dev)[keep].float() / 255
    knn = torch.from_numpy(init["knn"]).to(dev)[keep].clamp_min(1e-4)
    N = len(xyz)
    K_sh = (cfg["sh_degree"] + 1) ** 2
    C0 = 0.28209479177387814
    params = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(xyz),
        "scales": torch.nn.Parameter(torch.log(knn)[:, None].repeat(1, 3)),
        "quats": torch.nn.Parameter(F.normalize(torch.rand(N, 4, device=dev), dim=-1)),
        "opacities": torch.nn.Parameter(torch.logit(torch.full((N,), 0.5, device=dev))),
        "sh0": torch.nn.Parameter((((torch.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
                                     if cfg["linear"] else rgb) - 0.5) / C0)[:, None, :]),
        "shN": torch.nn.Parameter(torch.zeros(N, K_sh - 1, 3, device=dev)),
    })
    lrs = {"means": 1.6e-4 * scene_scale, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "sh0": 2.5e-3, "shN": 2.5e-3 / 20}
    opt = {k: torch.optim.Adam([{"params": params[k], "lr": lrs[k], "name": k}], eps=1e-15) for k in params}
    mean_decay = 0.01 ** (1 / cfg["steps"])
    # Per-frame colour affine (exposure / white balance of the phone): 3x3 + bias, identity at start.
    # Sparse rows: a dense Adam would keep moving every frame's affine on its momentum (the first run drifted).
    app = torch.nn.Embedding(len(tr), 12, sparse=True).to(dev)
    with torch.no_grad():
        app.weight.copy_(torch.cat([torch.eye(3).flatten(), torch.zeros(3)]).repeat(len(tr), 1))
    app_opt = torch.optim.SparseAdam(app.parameters(), lr=5e-4)
    # gsplat's noise_lr (5e5) assumes its normalised world (camera extent about 1): the injected noise scales with
    # covariance (length^2) times the means lr (length), so in metres it must be divided by scene_scale^2, or the
    # noise is about 13x too strong here (the first runs collapsed to a few blurry blobs without the depth loss).
    strategy = MCMCStrategy(cap_max=cfg["cap_max"], noise_lr=cfg["noise_lr"] / scene_scale ** 2, refine_start_iter=500,
                            refine_stop_iter=int(0.8 * cfg["steps"]), refine_every=100, min_opacity=0.005)
    strategy.check_sanity(params, opt)
    state = strategy.initialize_state()
    mode = "antialiased" if cfg["antialiased"] else "classic"

    # Per-frame pose correction (the Stray Scanner poses jitter by a few mm and tenths of a degree: blur without it):
    # a translation and a 6D rotation delta applied on the camera side, sparse rows as for the appearance.
    pose = torch.nn.Embedding(len(tr), 9, sparse=True).to(dev)
    torch.nn.init.zeros_(pose.weight)
    pose_opt = torch.optim.SparseAdam(pose.parameters(), lr=cfg["pose_lr"])
    eye6 = torch.tensor([1.0, 0, 0, 0, 1, 0], device=dev)

    def corrected(view, i):
        d = pose(torch.tensor([i], device=dev))[0]
        a1, a2 = (eye6 + d[3:]).split(3)
        b1 = F.normalize(a1, dim=0)
        b2 = F.normalize(a2 - (b1 @ a2) * b1, dim=0)
        D = torch.eye(4, device=dev)
        D[:3, :3] = torch.stack([b1, b2, torch.cross(b1, b2, dim=0)], 0)
        D[:3, 3] = d[:3]
        return D @ view["viewmat"]

    def render(view, sh_deg, i=None):
        colors = torch.cat([params["sh0"], params["shN"]], 1)
        vm = view["viewmat"] if i is None or not cfg["pose_opt"] else corrected(view, i)
        r, a, info = rasterization(params["means"], F.normalize(params["quats"], dim=-1), torch.exp(params["scales"]),
                                   torch.sigmoid(params["opacities"]), colors, vm[None], view["K"][None],
                                   view["W"], view["H"], sh_degree=sh_deg, render_mode="RGB+ED", rasterize_mode=mode,
                                   packed=False)
        rgb = r[0, ..., :3]
        if cfg["linear"]:  # composited in linear light (as the browser's scene pass), compared in sRGB
            x = rgb.clamp_min(0)
            rgb = torch.where(x <= 0.0031308, 12.92 * x, 1.055 * x.clamp_min(1e-8) ** (1 / 2.4) - 0.055)
        return rgb, r[0, ..., 3], info

    def ssim(x, y):  # x, y: 1x3xHxW in 0..1, 11 px Gaussian window
        g = torch.exp(-(torch.arange(11, device=dev) - 5.0) ** 2 / (2 * 1.5 ** 2))
        g = (g / g.sum())
        w = (g[:, None] * g[None, :])[None, None].repeat(3, 1, 1, 1)
        f = lambda z: F.conv2d(z, w, padding=5, groups=3)
        mx, my = f(x), f(y)
        sxx, syy, sxy = f(x * x) - mx ** 2, f(y * y) - my ** 2, f(x * y) - mx * my
        c1, c2 = 0.01 ** 2, 0.03 ** 2
        return (((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx ** 2 + my ** 2 + c1) * (sxx + syy + c2))).mean()

    t0 = time.time()
    log = []
    for step in range(cfg["steps"]):
        i = int(torch.randint(len(tr), (1,)))
        v = tr[i]
        sh_deg = min(step // 1000, cfg["sh_degree"])
        img, depth, info = render(v, sh_deg, i)
        gt = v["img"].float() / 255
        if cfg["appearance"] and step >= 1000:
            e = app(torch.tensor([i], device=dev))[0]
            A, b = e[:9].view(3, 3), e[9:]
            img = img @ A.T + b
        m = v["mask"][..., None].float()
        l1 = ((img - gt).abs() * m).sum() / (m.sum() * 3)
        mixed = img * m + gt * (1 - m)
        loss = (1 - cfg["ssim_w"]) * l1 + cfg["ssim_w"] * (1 - ssim(mixed.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None]))
        if v["depth"] is not None and cfg["depth_w"] > 0 and step < cfg["depth_until"] * cfg["steps"]:
            d = F.adaptive_avg_pool2d(depth[None, None], v["depth"].shape)[0, 0]
            ok = v["depth"] > 0
            if ok.any():
                loss = loss + cfg["depth_w"] * ((d[ok] - v["depth"][ok]).abs() / v["depth"][ok]).mean()
        loss = loss + cfg["opacity_reg"] * torch.sigmoid(params["opacities"]).mean() + cfg["scale_reg"] * torch.exp(params["scales"]).mean()
        if cfg["appearance"] and step >= 1000:
            loss = loss + 1e-2 * ((A - torch.eye(3, device=dev)) ** 2).sum()
        strategy.step_pre_backward(params, opt, state, step, info)
        loss.backward()
        for o in opt.values():
            o.step(); o.zero_grad(set_to_none=True)
        if cfg["appearance"] and step >= 1000:
            app_opt.step(); app_opt.zero_grad(set_to_none=True)
        if cfg["pose_opt"]:
            pose_opt.step(); pose_opt.zero_grad(set_to_none=True)
        for g in opt["means"].param_groups:
            g["lr"] *= mean_decay
        strategy.step_post_backward(params, opt, state, step, info, lr=opt["means"].param_groups[0]["lr"])
        if step % 1000 == 0:
            log.append({"step": step, "loss": float(loss), "n": len(params["means"]), "s": time.time() - t0})
            print(log[-1], flush=True)
    train_s = time.time() - t0

    # Held-out metrics: raw (identity appearance), and after a least-squares colour affine fitted on the frame
    # itself (the usual allowance for unknown exposure on held-out views).
    lp = lpips.LPIPS(net="vgg").to(dev)
    res = []
    (out / "eval").mkdir(exist_ok=True)
    for p_ in params.values():
        p_.requires_grad_(False)
    for v in te:
        gt = v["img"].float() / 255
        m = v["mask"]
        # Test-time pose refinement (scene frozen), as the training frames get: 150 Adam steps on the masked L1.
        d = torch.zeros(9, device=dev, requires_grad=True)
        o = torch.optim.Adam([d], lr=2e-4)
        for _ in range(150 if cfg["pose_opt"] else 0):
            a1, a2 = (eye6 + d[3:]).split(3)
            b1 = F.normalize(a1, dim=0)
            b2 = F.normalize(a2 - (b1 @ a2) * b1, dim=0)
            D = torch.eye(4, device=dev)
            D[:3, :3] = torch.stack([b1, b2, torch.cross(b1, b2, dim=0)], 0)
            D[:3, 3] = d[:3]
            x, _, _ = render({**v, "viewmat": D @ v["viewmat"]}, cfg["sh_degree"])
            l = ((x - gt).abs() * m[..., None]).mean()
            o.zero_grad(); l.backward(); o.step()
        with torch.no_grad():
            a1, a2 = (eye6 + d[3:]).split(3)
            b1 = F.normalize(a1, dim=0)
            b2 = F.normalize(a2 - (b1 @ a2) * b1, dim=0)
            D = torch.eye(4, device=dev)
            D[:3, :3] = torch.stack([b1, b2, torch.cross(b1, b2, dim=0)], 0)
            D[:3, 3] = d[:3]
            img, _, _ = render({**v, "viewmat": D @ v["viewmat"]}, cfg["sh_degree"])
            img = img.clamp(0, 1)
            X = torch.cat([img[m], torch.ones(int(m.sum()), 1, device=dev)], 1)
            sol = torch.linalg.lstsq(X, gt[m]).solution
            fit = (torch.cat([img, torch.ones(*img.shape[:2], 1, device=dev)], -1) @ sol).clamp(0, 1)
            row = {"name": v["f"]["name"], "source": v["f"]["source"]}
            for tag, x in (("raw", img), ("fit", fit)):
                mse = ((x - gt) ** 2)[m].mean()
                xm = x * m[..., None] + gt * (~m[..., None])
                row[f"psnr_{tag}"] = float(-10 * torch.log10(mse))
                row[f"ssim_{tag}"] = float(ssim(xm.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None]))
                row[f"lpips_{tag}"] = float(lp(xm.permute(2, 0, 1)[None] * 2 - 1, gt.permute(2, 0, 1)[None] * 2 - 1))
            res.append(row)
            side = torch.cat([gt, img], 1).cpu().numpy()[:, :, ::-1] * 255
            cv2.imwrite(str(out / "eval" / f"{v['f']['name']}.jpg"), side.astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 90])
    summary = {}
    for src in sorted({r["source"] for r in res}) + ["all"]:
        rs = [r for r in res if src in ("all", r["source"])]
        summary[src] = {"n": len(rs), **{k: float(np.mean([r[k] for r in rs])) for k in rs[0] if k not in ("name", "source")}}

    # Export (INRIA 3DGS PLY, SH degree cfg), full and cropped to outside the cell volume.
    with torch.no_grad():
        means = params["means"].cpu().numpy()
        cols = {"x": means[:, 0], "y": means[:, 1], "z": means[:, 2]}
        sh0 = params["sh0"][:, 0].cpu().numpy()
        for c in range(3):
            cols[f"f_dc_{c}"] = sh0[:, c]
        shN = params["shN"].permute(0, 2, 1).reshape(len(means), -1).cpu().numpy()
        for j in range(shN.shape[1]):
            cols[f"f_rest_{j}"] = shN[:, j]
        cols["opacity"] = params["opacities"].cpu().numpy()
        sc = params["scales"].cpu().numpy()
        q = F.normalize(params["quats"], dim=-1).cpu().numpy()
        for c in range(3):
            cols[f"scale_{c}"] = sc[:, c]
        for c in range(4):
            cols[f"rot_{c}"] = q[:, c]
    arr = np.empty(len(means), dtype=[(k, "f4") for k in cols])
    for k, v in cols.items():
        arr[k] = v
    PlyData([PlyElement.describe(arr, "vertex")]).write(str(out / "full.ply"))
    cropped = crop(out)
    result = {"name": name, "cfg": cfg, "scene_scale": scene_scale, "train_frames": {s: sum(f["source"] == s for f in train_f) for s in by_src},
              "test_frames": {s: sum(f["source"] == s for f in test_f) for s in by_src}, "train_seconds": train_s,
              "splats": len(means), **cropped,
              "ply_mb": (out / "venue_splat.ply").stat().st_size / 1e6, "heldout": summary, "per_frame": res, "log": log}
    (out / "result.json").write_text(json.dumps(result, indent=1))
    vol.commit()
    return {k: v for k, v in result.items() if k not in ("per_frame", "log")}


TABLE_CENTRE = [0.621, 0.036, 0.0]  # cell.json
MAX_DIST = 10.0  # m from the table centre: the room is about 13 x 9 m (organisers' scan); beyond are window floaters,
# and a long depth range coarsens the browser renderer's 4096-bin depth sort (three.js GaussianSplat)


def crop(out: Path) -> dict:
    """full.ply -> venue_splat.ply without the cell volume (MuJoCo meshes) and the dead splats (opacity below
    MCMC's 0.005 relocation threshold). Faint splats stay: MCMC builds surfaces from many of them, and dropping
    those under 0.02 left holes that showed as large discs in the browser."""
    import numpy as np
    from plyfile import PlyData, PlyElement
    arr = PlyData.read(str(out / "full.ply"))["vertex"].data
    means = np.stack([arr["x"], arr["y"], arr["z"]], 1)
    inside = np.all((means > np.array(CROP_MIN)) & (means < np.array(CROP_MAX)), 1)
    dead = 1 / (1 + np.exp(-arr["opacity"])) < 0.005
    far = np.linalg.norm(means - np.array(TABLE_CENTRE), axis=1) > MAX_DIST
    keep = ~(inside | dead | far)
    PlyData([PlyElement.describe(arr[keep], "vertex")]).write(str(out / "venue_splat.ply"))
    return {"kept": int(keep.sum()), "cropped": {"cell": int(inside.sum()), "dead": int(dead.sum()), "far": int(far.sum())},
            "ply_mb": (out / "venue_splat.ply").stat().st_size / 1e6}


@app.function(image=gs_image, cpu=4, memory=16384, volumes={"/vol": vol}, timeout=1800)
def recrop(name: str) -> dict:
    vol.reload()
    r = crop(S / "out" / name)
    res = json.loads((S / "out" / name / "result.json").read_text())
    res.update(r)
    (S / "out" / name / "result.json").write_text(json.dumps(res, indent=1))
    vol.commit()
    return r


@app.function(image=gs_image, gpu="L4", cpu=4, memory=32768, volumes={"/vol": vol}, timeout=1800)
def render_ply(name: str, ply: str, cams_rel: str, frames: list[int], scale: float, mode: str, cams: list | None = None) -> dict[str, bytes]:
    """Render an exported PLY with gsplat at capture poses (to check the browser renderer against gsplat)."""
    import cv2
    import numpy as np
    import torch
    from gsplat import rasterization
    from plyfile import PlyData
    vol.reload()
    v = PlyData.read(str(S / "out" / name / ply))["vertex"].data
    g = lambda *k: torch.tensor(np.stack([v[x] for x in k], 1), device="cuda")
    nrest = len([n for n in v.dtype.names if n.startswith("f_rest_")])
    deg = int(round((nrest // 3 + 1) ** 0.5)) - 1
    sh = g("f_dc_0", "f_dc_1", "f_dc_2")[:, None]
    if nrest:
        sh = torch.cat([sh, g(*[f"f_rest_{j}" for j in range(nrest)]).view(-1, 3, nrest // 3).permute(0, 2, 1)], 1)
    cams = cams or json.loads((V / "repo" / cams_rel).read_text())["frames"]
    out = {}
    for f in frames:
        c = cams[f]
        W, H = round(c.get("width", 1920) * scale), round(c.get("height", 1440) * scale)
        K = torch.tensor([[c["fx"] * scale, 0, c["cx"] * scale], [0, c["fy"] * scale, c["cy"] * scale], [0, 0, 1]], device="cuda")
        vm = torch.linalg.inv(torch.tensor(c["cam_to_world_opencv"], device="cuda"))
        r, _, _ = rasterization(g("x", "y", "z"), g("rot_0", "rot_1", "rot_2", "rot_3"), torch.exp(g("scale_0", "scale_1", "scale_2")),
                                torch.sigmoid(torch.tensor(v["opacity"], device="cuda")), sh, vm[None], K[None], W, H, sh_degree=deg,
                                rasterize_mode=mode)
        x = r[0].clamp(0, 1)
        res = S / "out" / name / "result.json"
        if res.exists() and json.loads(res.read_text())["cfg"].get("linear"):  # linear-light splat -> sRGB
            x = torch.where(x <= 0.0031308, 12.92 * x, 1.055 * x.clamp_min(1e-8) ** (1 / 2.4) - 0.055)
        im = (x.cpu().numpy()[:, :, ::-1] * 255).astype(np.uint8)
        out[f"gsplat_{f:04d}.png"] = cv2.imencode(".png", im)[1].tobytes()
    return out


def video_masks(data: Path, names: list[str]) -> None:
    """People masks for video frames (torchvision Mask R-CNN, COCO), dilated; black = person."""
    import cv2
    import numpy as np
    import torch
    from torchvision.models.detection import MaskRCNN_ResNet50_FPN_V2_Weights, maskrcnn_resnet50_fpn_v2

    todo = [n for n in names if not (data / "masks" / f"{n}.png").exists()]
    if not todo:
        return
    model = maskrcnn_resnet50_fpn_v2(weights=MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1).eval().cuda()
    for n in todo:
        bgr = cv2.imread(str(data / "images" / f"{n}.jpg"))
        x = torch.from_numpy(bgr[:, :, ::-1].copy()).permute(2, 0, 1).float().div(255).cuda()
        with torch.no_grad():
            r = model([x])[0]
        keep = (r["labels"] == 1) & (r["scores"] > 0.5)
        person = (r["masks"][keep, 0] > 0.5).any(0).cpu().numpy() if keep.any() else np.zeros(bgr.shape[:2], bool)
        person = cv2.dilate(person.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
        cv2.imwrite(str(data / "masks" / f"{n}.png"), np.where(person > 0, 0, 255).astype(np.uint8))
    vol.commit()


# ------------------------------------------------------------------ local entry
def main() -> None:
    cmd, rest = sys.argv[1], sys.argv[2:]
    if cmd == "upload":  # upload [<local ply> <run name>]: the venue video, or a PLY for render_ply checks
        with vol.batch_upload(force=True) as b:
            if rest:
                b.put_file(rest[0], f"/splat/out/{rest[1]}/{Path(rest[0]).name}")
            else:
                b.put_file(str(REPO / "capture/video/robotics_hackathon.mp4"), "/splat/video/robotics_hackathon.mp4")
        print("uploaded the venue video to /splat/video/")
        return
    if cmd == "fetch":
        name = rest[0]
        dst = REPO / "capture/splat/modal" / name
        (dst / "eval").mkdir(parents=True, exist_ok=True)
        for e in vol.listdir(f"/splat/out/{name}", recursive=True):
            if e.type.name == "FILE" and not e.path.endswith("full.ply"):
                p = dst / Path(e.path).relative_to(f"splat/out/{name}")
                p.parent.mkdir(parents=True, exist_ok=True)
                with p.open("wb") as fh:
                    for chunk in vol.read_file(e.path):
                        fh.write(chunk)
        print(f"fetched to {dst}")
        return
    t0 = time.time()
    if cmd == "cancel":  # cancel <name ...>: detached trainings
        calls = json.loads(CALLS.read_text())
        for n in rest:
            modal.FunctionCall.from_id(calls.pop(n)).cancel()
            print("cancelled", n)
        CALLS.write_text(json.dumps(calls, indent=1))
        return
    if cmd == "poll":  # results of detached trainings (ids in tmp/splat/calls.json); prints those finished
        calls = json.loads(CALLS.read_text())
        for n, cid in calls.items():
            try:  # the only way Modal reports "not finished yet" on a non-blocking get
                r = modal.FunctionCall.from_id(cid).get(timeout=0)
            except TimeoutError:
                print(n, "running")
                continue
            print(n, json.dumps({k: r[k] for k in ("train_seconds", "kept", "ply_mb", "heldout")}, indent=1))
        return
    with modal.enable_output(), app.run(detach=cmd == "train"):
        if cmd == "prep":
            print(prep.remote(*rest))
        elif cmd == "render_ply":  # render_ply <name> <ply> <cams json rel to repo> <frames> <out dir> [mode]
            files = render_ply.remote(rest[0], rest[1], rest[2], [int(x) for x in rest[3].split(",")], 0.4, rest[5] if len(rest) > 5 else "antialiased")
            Path(rest[4]).mkdir(parents=True, exist_ok=True)
            for n, b in files.items():
                (Path(rest[4]) / n).write_bytes(b)
        elif cmd == "render_policy":  # render_policy <name> <ply> <out dir>: the nominal left/right policy cameras
            import math
            sc = json.loads((REPO / "photoreal/web/assets/scene/scene.json").read_text())["nominal_cameras"]
            cams = []
            for c in sc.values():
                x, y = c["xyaxes"][:3], c["xyaxes"][3:]
                z = [x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0]]
                f = 180 / math.tan(math.radians(c["fovy"]) / 2)
                cams.append({"cam_to_world_opencv": [[x[i], -y[i], -z[i], c["pos"][i]] for i in range(3)] + [[0, 0, 0, 1]],
                             "fx": f, "fy": f, "cx": 320, "cy": 180, "width": 640, "height": 360})
            files = render_ply.remote(rest[0], rest[1], "", list(range(len(cams))), 1.0, "antialiased", cams)
            Path(rest[2]).mkdir(parents=True, exist_ok=True)
            for n, b in files.items():
                (Path(rest[2]) / n.replace("gsplat_", "policy_")).write_bytes(b)
        elif cmd == "recrop":
            for n in rest:
                print(n, recrop.remote(n))
        elif cmd == "register":
            print(register.remote())
        elif cmd == "train":
            runs = []  # train A k=v ... B k=v ...: one GPU per name
            for a in rest:
                if "=" in a:
                    k, v = a.split("=")
                    runs[-1][1][k] = v if isinstance(DEFAULT_CFG[k], str) else type(DEFAULT_CFG[k])(float(v))
                else:
                    runs.append((a, {}))
            # Detached: the runs survive a dropped connection (an outage killed three before); poll for results.
            calls = {n: train.spawn(n, o).object_id for n, o in runs}
            CALLS.parent.mkdir(parents=True, exist_ok=True)
            CALLS.write_text(json.dumps({**(json.loads(CALLS.read_text()) if CALLS.exists() else {}), **calls}, indent=1))
            print(f"spawned {list(calls)}; poll with: uv run modal_splat.py poll")
        else:
            raise SystemExit(__doc__)
    print(f"wall {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
