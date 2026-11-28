"""One command for the model's score: LiDAR geometry against both captures (people masked) and, with --visual,
same-pose image metrics and a per-object colour check against the real frames.

    cd photoreal/lidar && uv run python ../scoreboard.py --out ../../tmp/<you>/sb [--quick] [--visual] [--model <prefix>] --note "..."

Runs nothing heavy on the Mac: the static model export and the same-pose renders run in ONE Modal L4 container
(one snapshot of photoreal/web; remote.py steps), the LiDAR and image metrics on a Modal CPU container (remote.py
run scoreboard.py --stage compute). --model <prefix> reuses an export (geometry only).

Geometry: casts the cached LiDAR rays of capture 1 and capture 2 (lidar_score.capture_rays; --quick = every 18th
frame, every 2nd pixel, else every 6th frame, all pixels) and prints per-capture totals, a per-module and a
per-object table (error share = the object's part of the summed capped error, model misses count as 100 %; signed
= median model - LiDAR distance), with the rays through the window openings and in the arm's box reported apart.
Writes <out>/score.json, report.txt, <cap>_missing.npy / _extra.npy, coverage.png (error map per capture | coverage:
red capture 1, green capture 2, blue capture 3 (mixed where several see a cell), white = over 30 % of the rays landing
there miss the model or see through it to the exterior) and appends one line per capture to measured/lidar_score_history.jsonl.

Visual (--visual, renderer from --renderer, default 1 = path tracer): the real-arm policy frames (full: the 45 held-out frames
of capture/eval_frames/manifest.json; quick: 2 fixed frames; left/right/wrist, 640 x 360) and fixed capture frames (480 x 360, principal point corrected) at the same poses;
per camera SSIM (luminance, Gaussian 11 px), the colour difference of the image means (CIE76 delta E in Lab) and
the sim/real ratios of luminance spread and gradient energy (diagnostics, not targets: sensor noise and video
compression move them). Per object (object_colours): tone-binned colour of the object's pixels, real against sim
after an exposure and white-balance gain fitted on the other objects, from label images raycast into the exported
model; at capture poses only pixels where the LiDAR depth agrees with the model within 5 % and no person is
masked; at the fixed left/right policy cameras all labelled pixels (not people-masked). Writes policy_sheet.jpg,
capture_sheet.jpg and appends to measured/visual_score_history.jsonl.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import lidar_score as ls

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"
CAP = ROOT.parent / "capture" / "lidar"
CAPTURES = {
    "cap1": (CAP / "fe57344849", CAP / "out_metric"),
    "cap2": (CAP / "cap2" / "257f4ff57c", CAP / "cap2" / "out_metric"),
    "cap3": (CAP / "cap3" / "71b3f7e736", CAP / "cap3" / "out_metric"),  # recorded 16:41, after dark
}
VISUAL_CAPTURES = ("cap1", "cap2")  # daylight; capture 3 (night) is geometry only until the renders take its lighting
# Capture frames for the visual check: spread over each walk, even (people masks exist every 2nd frame).
CAPTURE_FRAMES = {"cap1": [60, 180, 300, 420, 540, 660], "cap2": [100, 300, 500, 700, 900, 1100]}
# Policy-camera frames. Full mode: the 45 held-out frames of the shared sim-vs-real split (capture/eval_frames/
# manifest.json, format 1: episodes < 59 with episode % 4 == 1, 3 frames each), posed by replay_real.py into
# web/assets/scene/states_heldout.json with the real images in web/out/real_heldout/. Quick mode: frames 0 and 6 of
# the fixed set states_real.json / web/out/real. Note: every frame is rendered in the default scene's object layout,
# while the real episodes come from several tasks (the parts on the table differ).
POLICY_SETS = {"held_out": ("states_heldout.json", "real_heldout", list(range(45))), "quick": ("states_real.json", "real", [0, 6])}
POLICY_CAMERAS = ("left", "right", "wrist")
VISUAL_HISTORY = ROOT / "measured" / "visual_score_history.jsonl"
CAPTURE_W, CAPTURE_H = 480, 360
MIN_OBJECT_PX = 1000
VISUAL_DEFINITION = 2  # 2: leave-one-out median-of-objects linear-light exposure gain, tone-binned dE, poses counted per camera


def module_of(label: str) -> str:
    return label.split("/")[0] if "/" in label else "core"  # core = MuJoCo scene meshes (fixture, table, tape)


def table(rows: list[list], head: list[str]) -> str:
    cells = [head] + [[str(c) for c in r] for r in rows]
    w = [max(len(r[i]) for r in cells) for i in range(len(head))]
    return "\n".join("  ".join(c.ljust(w[i]) if i == 0 else c.rjust(w[i]) for i, c in enumerate(r)) for r in cells)


def breakdown(e_capped: np.ndarray, signed: np.ndarray, keys: np.ndarray, misses: int, min_rays: int) -> list[dict]:
    """Per key: rays, median, mean capped, median signed distance (model - LiDAR, cm: + = model surface too far,
    i.e. missing or recessed; - = model in front), share of the summed capped error (misses = 1 each)."""
    total = float(e_capped.sum()) + misses
    order = np.argsort(keys, kind="stable")
    k, ec, sg = keys[order], e_capped[order], signed[order]
    starts = np.r_[0, np.nonzero(k[1:] != k[:-1])[0] + 1]
    out = [{"name": "(model miss)", "rays": misses, "median_error_pct": 100.0, "mean_error_pct_capped_100": 100.0,
            "signed_cm": None, "error_share_pct": round(100 * misses / total, 2)}] if misses else []
    for s, t in zip(starts, np.r_[starts[1:], len(k)]):
        if t - s < min_rays:
            continue
        seg = ec[s:t]
        out.append({"name": str(k[s]), "rays": int(t - s), "median_error_pct": round(100 * float(np.median(seg)), 2),
                    "mean_error_pct_capped_100": round(100 * float(seg.mean()), 2),
                    "signed_cm": round(100 * float(np.median(sg[s:t])), 1),
                    "error_share_pct": round(100 * float(seg.sum()) / total, 2)})
    return sorted(out, key=lambda r: -r["error_share_pct"])


def geometry(model: str, quick: bool, note: str, out: Path, git: str) -> dict:
    run = json.loads((out / "gpu_run.json").read_text()) if (out / "gpu_run.json").exists() else {}
    src_sha, gpu = run.get("src_sha"), run.get("gpu")  # the export's code snapshot (None: --model from elsewhere)
    every, stride = (18, 2) if quick else (6, 1)
    scene, tri_label, names = ls.load_model(model)
    x0, x1, y0, y1, cell = ls.MAP
    W, H = int((x1 - x0) / cell), int((y1 - y0) / cell)
    result, panels, cover = {}, [], {}
    for cap, (cdir, meta) in CAPTURES.items():
        t0 = time.time()
        all_rays = ls.capture_rays(cdir, meta / "scan_cameras_world.json", every, ls.CONFIDENCE, meta / "people_masks.npz", stride)
        parts = ls.score_parts(all_rays, scene, tri_label)
        rays, r = parts["scored"]
        e, lab = r["e"], names[r["lab"]]
        misses = int((~r["hit"]).sum())
        summary = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "note": note, "model": model, "tool": "scoreboard",
                   "definition": ls.DEFINITION, "scorer_sha": ls.scorer_sha(), "model_sha1": ls.model_sha1(model), "git": git,
                   "capture": cdir.name, "mode": "quick" if quick else "full", "every": every, "stride": stride,
                   "confidence": ls.CONFIDENCE, "max_range_m": ls.MAX_RANGE,
                   "people_masked": True, "people_rays_dropped": int(all_rays["masked"]),
                   "arm_box": ls.arm_box_one_sided(*parts["arm_box"], names), "window": ls.side_stats(*parts["window"]),
                   "see_through_rate": ls.see_through_rate(r, names), "src_sha": src_sha, "gpu": gpu,
                   "rays": len(rays["t"]), "miss_rate": round(misses / len(rays["t"]), 4), **ls.stats(e, misses)}
        ec = np.minimum(e, 1)
        mods = breakdown(ec, r["s"], np.array([module_of(n) for n in names])[r["lab"]], misses, 1)
        objs = breakdown(ec, r["s"], lab, misses, 200 // (stride * stride))
        summary["by_module_median_pct"] = {m["name"]: m["median_error_pct"] for m in mods if m["name"] != "(model miss)"}
        with ls.HISTORY.open("a") as fh:
            fh.write(json.dumps(summary) + "\n")
        result[cap] = {**summary, "by_module": mods, "by_object": objs, "seconds": round(time.time() - t0, 1)}
        # Residual points as lidar_score.py writes them, and the map: missing geometry (LiDAR surface in front of the
        # model) at the LiDAR point, extra or misplaced geometry (model in front) at the model point.
        S, big = r["s"], (e > 0.05) & (np.abs(r["s"]) > 0.05)
        np.save(out / f"{cap}_missing.npy", np.concatenate([r["p"][big & (S > 0)], r["frame"][big & (S > 0)][:, None]], 1).astype(np.float32))
        np.save(out / f"{cap}_extra.npy", np.concatenate([r["q"][big & (S < 0)], r["lab"][big & (S < 0)][:, None]], 1).astype(np.float32))
        panels.append(ls.map_image(ls.error_rgb(ls.error_map(np.where((S < 0)[:, None], r["q"], r["p"]), e)), 2))
        P = rays["o"] + rays["d"] * rays["t"][:, None]  # every LiDAR point, hit or missed by the model
        ix, iy = ((P[:, 0] - x0) / cell).astype(int), ((P[:, 1] - y0) / cell).astype(int)
        inside = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
        cid = iy[inside] * W + ix[inside]
        lost = ~r["hit"]  # missed outright, or seen through to the exterior where the LiDAR saw the room
        lost[r["hit"]] = np.array([n.startswith("exterior/") for n in names])[r["lab"]]
        cover[cap] = (np.bincount(cid, None, H * W).reshape(H, W),
                      np.bincount(cid, lost[inside].astype(float), H * W).reshape(H, W))
    rgb = np.zeros((H, W, 3), np.uint8)
    for ch, cap in enumerate(CAPTURES):  # red capture 1, green capture 2, blue capture 3
        rgb[cover[cap][0] > 0, ch] = 220
    seen, missed = sum(c for c, _ in cover.values()), sum(m for _, m in cover.values())
    rgb[missed > 0.3 * np.maximum(seen, 1)] = (255, 255, 255)
    panels.append(ls.map_image(rgb, 2))
    sheet = Image.new("RGB", (sum(p.width for p in panels) + 20, panels[0].height))
    for i, p in enumerate(panels):
        sheet.paste(p, (i * (p.width + 10), 0))
    sheet.save(out / "coverage.png")
    return result


def print_geometry(g: dict) -> str:
    lines = [f"geometry (definition {ls.DEFINITION}, scorer {ls.scorer_sha()}): per-ray distance error, LiDAR confidence >= "
             f"{ls.CONFIDENCE}, people masked, rays over {ls.MAX_RANGE} m dropped; rays through the window openings and in "
             f"the arm's box {ls.ARM_BOX} (robot, fixture, parts on the table) are chosen from the LiDAR side and reported "
             "apart. Leaf and blade cards export as solid quads, so plants read as 'model in front' (signed < 0)."]
    for cap, r in g.items():
        lines.append(f"\n== {cap} ({r['capture']}, {r['mode']}, {r['rays']} rays, {r['people_rays_dropped']} on people "
                     f"dropped, rays over {r['max_range_m']} m not scored, {r['seconds']} s): mean with misses as 100 % "
                     f"{r['mean_error_pct_with_misses']} %; hit rays: median {r['median_error_pct']} %, mean capped "
                     f"{r['mean_error_pct_capped_100']} %, within 5 % {100 * r['within_5pct']:.1f} %; miss {100 * r['miss_rate']:.2f} %")
        w, b = r["window"], r["arm_box"]
        lines.append(f"   apart, through the window openings or beyond the outer wall (glass): {w['rays']} rays")
        lines.append(f"   see-through rate (model hits exterior/* where the LiDAR saw an in-room surface: missing "
                     f"geometry): {100 * r['see_through_rate']:.2f} %")
        lines.append(f"   arm's box, one-sided (the real arm is in these rays; only model-in-front counts): {b['rays']} rays, "
                     f"model in front on {100 * b.get('model_in_front_rate', 0):.1f} %: "
                     + ", ".join(f"{n} {v['rays']} rays {100 * v['in_front_rate']:.0f} % by {v['median_in_front_cm']} cm"
                                 for n, v in b.get("by_object", {}).items()))
        head = ["module", "rays", "median %", "mean %", "signed cm", "error share %"]
        row = lambda m: [m["name"], m["rays"], m["median_error_pct"], m["mean_error_pct_capped_100"], m["signed_cm"], m["error_share_pct"]]
        lines.append(table([row(m) for m in r["by_module"]], head))
        lines.append("top objects by error share (the place to work; the headline is dominated by near surfaces):")
        lines.append(table([row(m) for m in r["by_object"][:20]], ["object"] + head[1:]))
    return "\n".join(lines)


# ---------------------------------------------------------------- visual

def video_frames(capture: Path, frames: list[int], n_poses: int) -> dict[int, np.ndarray]:
    """RGB frames of the capture video at CAPTURE_W x CAPTURE_H, cached as PNG next to the ray cache."""
    cache = ls.CACHE / "frames" / f"{capture.name}_{CAPTURE_W}x{CAPTURE_H}"
    want = {k: cache / f"{k:06d}.png" for k in frames}
    if not all(p.exists() for p in want.values()):
        cache.mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(str(capture / "rgb.mp4"))
        if not cap.isOpened():
            raise OSError(f"cannot open {capture / 'rgb.mp4'}")
        if int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != n_poses:  # video frame k must be pose k
            raise ValueError(f"{capture / 'rgb.mp4'}: {int(cap.get(cv2.CAP_PROP_FRAME_COUNT))} frames for {n_poses} poses")
        for k in range(max(frames) + 1):
            ok, bgr = cap.read()
            if not ok:
                raise OSError(f"{capture / 'rgb.mp4'} ends before frame {k}")
            if k in want:
                cv2.imwrite(str(want[k]), cv2.resize(bgr, (CAPTURE_W, CAPTURE_H), interpolation=cv2.INTER_AREA))
    return {k: cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB) for k, p in want.items()}


def ssim(a: np.ndarray, b: np.ndarray, valid: np.ndarray | None = None) -> float:
    """Mean SSIM of two RGB uint8 images on luminance (Wang et al. 2004 constants, Gaussian sigma 1.5)."""
    x, y = (cv2.cvtColor(i, cv2.COLOR_RGB2GRAY).astype(np.float64) for i in (a, b))
    blur = lambda z: cv2.GaussianBlur(z, (11, 11), 1.5)
    mx, my = blur(x), blur(y)
    vx, vy, cxy = blur(x * x) - mx * mx, blur(y * y) - my * my, blur(x * y) - mx * my
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    m = ((2 * mx * my + c1) * (2 * cxy + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2))
    return float(m[valid].mean() if valid is not None else m.mean())


def lab(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb.reshape(-1, 1, 3).astype(np.float32) / 255, cv2.COLOR_RGB2Lab).reshape(-1, 3)


def image_metrics(real: np.ndarray, sim: np.ndarray, valid: np.ndarray) -> dict[str, float]:
    gr, gs = (cv2.cvtColor(i, cv2.COLOR_RGB2GRAY).astype(np.float32) for i in (real, sim))
    grad = lambda g: np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))[valid].mean()
    lr, ls_ = lab(real[valid]), lab(sim[valid])
    return {"ssim": ssim(real, sim, valid), "delta_e_of_means": float(np.linalg.norm(lr.mean(0) - ls_.mean(0))),
            "lum_std_ratio": float(gs[valid].std() / gr[valid].std()), "gradient_ratio": float(grad(gs) / grad(gr)),
            "real_mean_rgb": real[valid].mean(0).round(1).tolist(), "sim_mean_rgb": sim[valid].mean(0).round(1).tolist()}


def cast_labels(scene, tri_label: np.ndarray, o: np.ndarray, d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    import open3d as o3d
    hit = scene.cast_rays(o3d.core.Tensor(np.concatenate([np.broadcast_to(o, d.shape), d], 1).astype(np.float32)))
    t, prim = hit["t_hit"].numpy(), hit["primitive_ids"].numpy()
    ok = np.isfinite(t)
    return np.where(ok, tri_label[np.minimum(prim, len(tri_label) - 1)], -1), t


def capture_labels(scene, tri_label, cams: dict, reg_scale: float, capture: Path, people: dict, k: int) -> np.ndarray:
    """Per-pixel label at CAPTURE_W x CAPTURE_H where the LiDAR depth agrees with the model within 5 %, else -1."""
    f = cams["frames"][k]
    s = CAPTURE_W / cams["width"]
    v, u = np.mgrid[0:CAPTURE_H, 0:CAPTURE_W]
    ray = np.stack([(u + 0.5 - f["cx"] * s) / (f["fx"] * s), (v + 0.5 - f["cy"] * s) / (f["fy"] * s), np.ones(u.shape)], -1).reshape(-1, 3)
    norm = np.linalg.norm(ray, axis=1)
    M = np.asarray(f["cam_to_world_opencv"])
    lab_, t = cast_labels(scene, tri_label, M[:3, 3], (ray / norm[:, None]) @ M[:3, :3].T)
    depth = cv2.imread(str(capture / "depth" / f"{k:06d}.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000
    conf = cv2.imread(str(capture / "confidence" / f"{k:06d}.png"), cv2.IMREAD_UNCHANGED)
    up = lambda z: cv2.resize(z, (CAPTURE_W, CAPTURE_H), interpolation=cv2.INTER_NEAREST).reshape(-1)
    t_lidar = reg_scale * up(depth) * norm
    good = (up(conf) >= 1) & (up(depth) > 0.1) & ~up(people[k].astype(np.uint8)).astype(bool)
    good &= np.isfinite(t) & (np.abs(t - t_lidar) < 0.05 * t_lidar)
    return interior(np.where(good, lab_, -1).reshape(CAPTURE_H, CAPTURE_W))


def policy_labels(scene, tri_label, cam: dict, w: int = 640, h: int = 360) -> np.ndarray:
    """Per-pixel label for a fixed MuJoCo camera (pos, xyaxes, fovy; looks along -z of x cross y)."""
    x, y = np.array(cam["xyaxes"][:3]), np.array(cam["xyaxes"][3:])
    R = np.stack([x, y, np.cross(x, y)], 1)
    f = (h / 2) / np.tan(np.radians(cam["fovy"]) / 2)
    v, u = np.mgrid[0:h, 0:w]
    ray = np.stack([(u + 0.5 - w / 2) / f, -(v + 0.5 - h / 2) / f, -np.ones(u.shape)], -1).reshape(-1, 3)
    d = (ray / np.linalg.norm(ray, axis=1)[:, None]) @ R.T
    # The modelled camera housing (cellProps/orbbec) encloses the optical centre: rays that hit something within
    # 15 cm are cast again from just past that hit, until they leave the housing.
    o = np.broadcast_to(np.array(cam["pos"], np.float64), d.shape).copy()
    lab_, t = cast_labels(scene, tri_label, o, d)
    for _ in range(4):
        near = np.isfinite(t) & (t < 0.15) & (np.linalg.norm(o - np.array(cam["pos"]), axis=1) < 0.15)
        if not near.any():
            break
        o[near] += d[near] * (t[near, None] + 1e-3)
        lab_[near], t[near] = cast_labels(scene, tri_label, o[near], d[near])
    labels = interior(lab_.reshape(h, w))
    top = np.bincount(labels[labels >= 0]).max() / labels.size if (labels >= 0).any() else 0
    if top > 0.8:
        raise RuntimeError(f"one label covers {100 * top:.0f} % of a policy camera image: the label raycast is wrong")
    return labels


def interior(labels: np.ndarray, r: int = 2) -> np.ndarray:
    """Keep a label only where its whole (2r+1)^2 neighbourhood has it: a pose error of a pixel or two at object edges
    and on thin objects (tape, cables) then cannot mix neighbouring colours into an object's statistic."""
    f = labels.astype(np.float32)
    k = np.ones((2 * r + 1, 2 * r + 1), np.uint8)
    return np.where((cv2.erode(f, k) == f) & (cv2.dilate(f, k) == f), labels, -1)


def sheet(rows: list[list[np.ndarray]], tile_w: int) -> Image.Image:
    tiles = [[Image.fromarray(t).resize((tile_w, tile_w * t.shape[0] // t.shape[1])) for t in r] for r in rows]
    W, H = max(sum(t.width for t in r) for r in tiles), sum(r[0].height for r in tiles)
    im, y = Image.new("RGB", (W, H)), 0
    for r in tiles:
        x = 0
        for t in r:
            im.paste(t, (x, y)); x += t.width
        y += r[0].height
    return im


def linear(srgb: np.ndarray) -> np.ndarray:
    x = srgb.astype(np.float64) / 255
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def to_srgb(lin: np.ndarray) -> np.ndarray:
    x = np.clip(lin, 0, 1)
    return np.round(255 * np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)).astype(np.uint8)


def tone_bins(px: np.ndarray, n: int = 3) -> np.ndarray:
    """Mean Lab colour of the darkest, middle and brightest thirds of an object's pixels: a striped or two-tone object
    (hazard tape) compares bin by bin instead of through one median that flips between its colours."""
    L = lab(px)
    order = np.argsort(L[:, 0])
    return np.stack([L[order[i * len(order) // n:(i + 1) * len(order) // n]].mean(0) for i in range(n)])


def object_colours(images: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]]) -> list[dict]:
    """Per object: colour of the real pixels against the sim pixels after the image's exposure and white balance gain.
    The gain is the per-channel median, over the OTHER objects of the same image (at least 3 with 200 unclipped
    pixels), of each object's real/sim ratio of mean linear light: an object cannot correct its own error away, and
    one wrongly coloured object does not shift everyone else's gain. dE = mean CIE76 distance of the three tone bins."""
    real_px, sim_px, sim_raw, views = {}, {}, {}, {}
    for view, named, real, sim in images:
        ok = (real.max(1) < 250) & (sim.max(1) < 250)
        R, S = linear(real), linear(sim)
        ratios = {}
        for n in np.unique(named):
            m = (named == n) & ok
            if m.sum() >= 200:
                ratios[n] = R[m].mean(0) / np.maximum(S[m].mean(0), 1e-6)
        for n in np.unique(named):
            m = named == n
            others = [g for k, g in ratios.items() if k != n]
            if len(others) < 3:
                continue  # too few other objects to fit the exposure on
            gain = np.median(others, 0)
            real_px.setdefault(n, []).append(real[m])
            sim_px.setdefault(n, []).append(to_srgb(S[m] * gain))
            sim_raw.setdefault(n, []).append(sim[m])
            views.setdefault(n, set()).add(view)
    out = []
    for n, parts in real_px.items():
        r, sx, sr = np.concatenate(parts), np.concatenate(sim_px[n]), np.concatenate(sim_raw[n])
        if len(r) < MIN_OBJECT_PX or len(views[n]) < 2:  # too few pixels or one camera pose only
            continue
        br, bs, braw = tone_bins(r), tone_bins(sx), tone_bins(sr)
        out.append({"name": str(n), "px": len(r), "frames": len(parts), "poses": len(views[n]),
                    "real_rgb": np.median(r, 0).round().astype(int).tolist(),
                    "sim_rgb_exposure_matched": np.median(sx, 0).round().astype(int).tolist(),
                    "delta_e": round(float(np.linalg.norm(br - bs, axis=1).mean()), 1),
                    "dL": round(float((bs[:, 0] - br[:, 0]).mean()), 1),
                    "delta_e_raw": round(float(np.linalg.norm(br - braw, axis=1).mean()), 1)})
    # Worst first by delta E x sqrt(pixels): large, clearly wrong objects before small ones.
    return sorted(out, key=lambda o: -o["delta_e"] * np.sqrt(o["px"]))


def gpu_export_and_render(quick: bool, out: Path, renderer: int, visual: bool) -> None:
    """Export the static model and (with visual) render the same-pose frames in ONE Modal L4 container from one
    snapshot of photoreal/web (many agents edit web/src: local export and renders minutes apart would mix versions).
    Writes <out>/model.f32/.json, policy/, cap1/, cap2/ and render_s.json (renderer, model hash, web/src hash)."""
    knobs = f"background=1,renderer={renderer}"
    steps = [["export_static.mjs", "@OUT/model", "--set", "background=1"]]
    if visual:
        states, _, pframes = POLICY_SETS["quick" if quick else "held_out"]
        steps.append(["render.mjs", "@OUT/policy", "--states", states, "--frames",
                      ",".join(map(str, pframes)), "--cameras", ",".join(POLICY_CAMERAS), "--set", knobs])
        for cap, (_, mdir) in ((c, CAPTURES[c]) for c in VISUAL_CAPTURES):
            steps.append(["capture_compare.mjs", "@REPO/" + str((mdir / "scan_cameras_world.json").relative_to(ROOT.parent)),
                          f"@OUT/{cap}", "--frames", ",".join(map(str, CAPTURE_FRAMES[cap][::3] if quick else CAPTURE_FRAMES[cap])),
                          "--scale", str(CAPTURE_W / 1920), "--set", knobs])
    subprocess.run(["uv", "run", str(ROOT / "remote.py"), "steps", str(out), json.dumps(steps)], cwd=ROOT / "lidar", check=True)
    run = json.loads((out / "gpu_run.json").read_text())
    (out / "render_s.json").write_text(json.dumps({"gpu_seconds": run["seconds"], "renderer": renderer if visual else None,
                                                   "model_sha1": ls.model_sha1(str(out / "model")), "src_sha": run["src_sha"]}))


def visual(model: str, quick: bool, note: str, out: Path, git: str) -> dict:
    meta_r = json.loads((out / "render_s.json").read_text())
    if meta_r.get("model_sha1") != ls.model_sha1(model):
        raise RuntimeError(f"{out}/render_s.json: the renders were not made with this model export (stale renders); "
                           "run scoreboard.py --visual without --stage and --model: it exports and renders together")
    scene, tri_label, names = ls.load_model(model)
    policy_set = "quick" if quick else "held_out"
    _, real_dir, pframes = POLICY_SETS[policy_set]
    # People (operators' hands and arms, people in the background) in the real policy frames: people_masks_images.py
    z = np.load(WEB / "out" / real_dir / "people_masks.npz")
    people = dict(zip(z["names"].tolist(), z["masks"]))
    images: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []  # (view, object names, real px, sim px)

    def add(view: str, labels: np.ndarray, real: np.ndarray, sim: np.ndarray) -> list[float]:
        """Keep each labelled pixel for the per-object colour check; return this image's overall exposure and white
        balance gain (linear light, unclipped pixels) as a diagnostic."""
        sel = labels >= 0
        images.append((view, names[labels[sel]], real[sel], sim[sel]))
        ok = (real[sel].max(1) < 250) & (sim[sel].max(1) < 250)
        return (linear(real[sel][ok]).mean(0) / np.maximum(linear(sim[sel][ok]).mean(0), 1e-6)).round(3).tolist()

    meta = json.loads((WEB / "assets" / "scene" / "scene.json").read_text())
    plabels = {c: policy_labels(scene, tri_label, meta["nominal_cameras"][c]) for c in ("left", "right")}
    per_cam, rows = {c: [] for c in POLICY_CAMERAS}, []
    for k in pframes:
        row = []
        for cam in POLICY_CAMERAS:
            real = np.asarray(Image.open(WEB / "out" / real_dir / f"real_{k}_{cam}.png").convert("RGB").resize((640, 360)))
            sim = np.asarray(Image.open(out / "policy" / f"base_{k:04d}_{cam}.png").convert("RGB"))
            person = people[f"real_{k}_{cam}.png"]
            per_cam[cam].append(image_metrics(real, sim, ~person))
            if cam in plabels:
                per_cam[cam][-1]["exposure_gain_rgb"] = add(f"policy {cam}", np.where(person, -1, plabels[cam]), real, sim)
            row += [real, sim]
        rows.append(row)
    sheet(rows[::max(1, len(rows) // 8)][:8], 320).save(out / "policy_sheet.jpg", quality=88)  # up to 8 rows, spread

    per_capture, crows = {}, []
    for cap, (cdir, mdir) in ((c, CAPTURES[c]) for c in VISUAL_CAPTURES):
        frames = CAPTURE_FRAMES[cap][::3] if quick else CAPTURE_FRAMES[cap]
        cams = json.loads((mdir / "scan_cameras_world.json").read_text())
        scale = float(json.loads((mdir / "venue_scan_world_transform.json").read_text())["scale"])
        z = np.load(mdir / "people_masks.npz")
        people = dict(zip(z["frames"].tolist(), z["masks"]))
        reals = video_frames(cdir, frames, len(cams["frames"]))
        per_capture[cap] = []
        for k in frames:
            sim = np.asarray(Image.open(out / cap / f"sim_{k:04d}.png").convert("RGB").resize((CAPTURE_W, CAPTURE_H)))
            # capture_compare.mjs renders with the principal point at the image centre; the real frame has it at
            # (cx, cy) (2.8 to 6.2 px off at 1920 wide): shift the render to match.
            f = cams["frames"][k]
            dx, dy = f["cx"] * CAPTURE_W / cams["width"] - CAPTURE_W / 2, f["cy"] * CAPTURE_H / cams["height"] - CAPTURE_H / 2
            sim = cv2.warpAffine(sim, np.float32([[1, 0, dx], [0, 1, dy]]), (CAPTURE_W, CAPTURE_H), borderMode=cv2.BORDER_REPLICATE)
            labels = capture_labels(scene, tri_label, cams, scale, cdir, people, k)
            notperson = ~cv2.resize(people[k].astype(np.uint8), (CAPTURE_W, CAPTURE_H), interpolation=cv2.INTER_NEAREST).astype(bool)
            per_capture[cap].append({"frame": k, "labelled_px": int((labels >= 0).sum()),
                                     **image_metrics(reals[k], sim, notperson)})
            per_capture[cap][-1]["exposure_gain_rgb"] = add(f"{cap} frame {k}", labels, reals[k], sim)
            crows.append([reals[k], sim, ((reals[k].astype(np.uint16) + sim) // 2).astype(np.uint8)])
    sheet(crows, 400).save(out / "capture_sheet.jpg", quality=88)

    objects = object_colours(images)
    def stat(rs: list[dict], k: str) -> list[float]:
        """Mean over frames and a 90 % bootstrap interval over frames (frames are the unit of sampling noise)."""
        x = np.array([r[k] for r in rs])
        boot = np.random.default_rng(0).choice(x, (2000, len(x))).mean(1)
        return [round(float(x.mean()), 3), round(float(np.percentile(boot, 5)), 3), round(float(np.percentile(boot, 95)), 3)]

    keys = ("ssim", "delta_e_of_means", "lum_std_ratio", "gradient_ratio")
    summary = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"), "note": note, "model": model, "mode": "quick" if quick else "full",
        # wrist kept out of the summary: its arm pose is not verified against the real frames (judge round 3)
        "policy": {c: {k: stat(v, k) for k in keys} for c, v in per_cam.items() if c != "wrist"},
        "wrist_unverified": {k: stat(per_cam["wrist"], k) for k in keys},
        "capture": {c: {k: stat(v, k) for k in keys} for c, v in per_capture.items()},
        # weighted by frames, not pixels: a big object seen in many frames of one fixed camera does not dominate
        "objects_delta_e_frame_weighted": round(float(np.average([o["delta_e"] for o in objects], weights=[o["frames"] for o in objects])), 1) if objects else None,
        "objects_n": len(objects), "model_sha1": ls.model_sha1(model), "git": git,
        "policy_set": policy_set, "policy_frames_n": len(pframes), "gpu_seconds": meta_r["gpu_seconds"],
        "renderer": meta_r["renderer"], "src_sha": meta_r["src_sha"], "gpu": json.loads((out / "gpu_run.json").read_text())["gpu"],
        "definition": VISUAL_DEFINITION, "scorer_sha": ls.scorer_sha(),
    }
    with VISUAL_HISTORY.open("a") as fh:
        fh.write(json.dumps(summary) + "\n")
    return {**summary, "policy_frames": per_cam, "capture_frames": per_capture, "objects": objects}


def print_visual(v: dict) -> str:
    f = lambda m: f"{m[0]} [{m[1]}..{m[2]}]"
    rows = [[f"policy {c}", *(f(m[k]) for k in ("ssim", "delta_e_of_means", "lum_std_ratio", "gradient_ratio"))] for c, m in v["policy"].items()]
    rows += [["policy wrist (pose unverified)", *(f(v["wrist_unverified"][k]) for k in ("ssim", "delta_e_of_means", "lum_std_ratio", "gradient_ratio"))]]
    rows += [[f"capture {c}", *(f(m[k]) for k in ("ssim", "delta_e_of_means", "lum_std_ratio", "gradient_ratio"))] for c, m in v["capture"].items()]
    lines = [f"\n== visual, renderer {v['renderer']} (0 rasteriser, 1 path tracer) on {v['gpu']}, policy frames: {v['policy_set']} "
             f"({v['policy_frames_n']}); mean [90 % bootstrap interval over frames]; 1 = identical for SSIM and ratios, 0 for dE. "
             "SSIM is low for any render (noise, small misalignments): read changes against the interval, not the value. "
             "Capture-frame 'dE means' mostly measures the phone's auto exposure; the ratios are diagnostics, not targets.",
             table(rows, ["view", "SSIM", "dE means", "lum std sim/real", "gradient sim/real"]),
             f"objects ({v['objects_n']} with >= {MIN_OBJECT_PX} px from >= 2 camera poses): frame-weighted delta E "
             f"{v['objects_delta_e_frame_weighted']} (tone-binned, after each image's exposure gain = median over the other "
             "objects, so a renderer-wide exposure or white-balance error shows only in 'dE raw' and 'dE means'); worst "
             "first (dE x sqrt(px)). People are masked in the policy frames (people_masks_images.py); the arm still covers part of the labelled pixels; "
             "wrist frames are not used for objects.",
             table([[o["name"], o["px"], o["frames"], o["poses"], o["real_rgb"], o["sim_rgb_exposure_matched"], o["delta_e"], o["dL"], o["delta_e_raw"]]
                    for o in v["objects"][:25]], ["object", "px", "frames", "poses", "real RGB", "sim RGB (gain)", "dE", "dL sim-real", "dE raw"])]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", help="export_static prefix; default: export now to <out>/model")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--visual", action="store_true")
    ap.add_argument("--note", default="")
    ap.add_argument("--renderer", type=int, default=1, help="sim.js renderer for the visual renders: 0 rasteriser, 1 path tracer")
    ap.add_argument("--git", default="", help="set by --stage all: git commit and dirty flag of the local tree")
    ap.add_argument("--stage", choices=("all", "compute"), default="all",
                    help="all: export and render here, then compute on Modal (remote.py); compute: the Modal side")
    a = ap.parse_args()
    a.out = a.out.resolve()
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if a.stage == "all":
        if a.model and a.visual:
            raise SystemExit("--visual exports and renders together (one code snapshot); leave out --model")
        model = a.model or str(a.out / "model")
        if not a.model:
            gpu_export_and_render(a.quick, a.out, a.renderer, a.visual)
        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "photoreal"], cwd=ROOT.parent, capture_output=True, text=True, check=True).stdout
        cmd = ["uv", "run", str(ROOT / "remote.py"), "run", "scoreboard.py", "--stage", "compute", "--out", str(a.out),
               "--model", str(Path(model).resolve()), "--note", a.note, "--git", rev + ("+dirty" if dirty else "")] + ["--quick"] * a.quick + ["--visual"] * a.visual
        subprocess.run(cmd, cwd=ROOT / "lidar", check=True)
        print((a.out / "report.txt").read_text())
        print(f"{time.time() - t0:.0f} s; {a.out}/report.txt, score.json, coverage.png"
              + (", policy_sheet.jpg, capture_sheet.jpg" if a.visual else ""))
        return
    res = {"geometry": geometry(a.model, a.quick, a.note, a.out, a.git)}
    report = print_geometry(res["geometry"])
    if a.visual:
        res["visual"] = visual(a.model, a.quick, a.note, a.out, a.git)
        report += "\n" + print_visual(res["visual"])
    (a.out / "score.json").write_text(json.dumps(res, indent=1))
    (a.out / "report.txt").write_text(report + "\n")


if __name__ == "__main__":
    main()
