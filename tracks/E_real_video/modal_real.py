"""Real-video clean-up on Modal: download the organisers' dataset, look at it, remove people, write derived datasets.

No training here. Everything lives on the Modal volume `rc-real` (in the workspace of whoever runs it):
  /vol/src      the LeRobot part of w3joe/reality-check-dataset@v3.0, untouched
  /vol/sheets   contact sheets for looking at episodes
  /vol/out/<name>  derived datasets (same layout as /vol/src, videos replaced frame for frame)

Run from the repo root:
  modal run tracks/E_real_video/modal_real.py::download
  modal run tracks/E_real_video/modal_real.py::look --out /tmp/sheets     # contact sheets, copied to a local folder
"""
from __future__ import annotations

import io
from pathlib import Path

import modal

DATASET, REV = "w3joe/reality-check-dataset", "v3.0"
CAMS = ("left", "right", "wrist")
FPS = 20
VOL = modal.Volume.from_name("rc-real", create_if_missing=True)
SRC = Path("/vol/src")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "libgl1", "libglib2.0-0")
    .pip_install("numpy<3", "pandas", "pyarrow", "av", "opencv-python-headless", "pillow", "huggingface_hub",
                 "torch", "torchvision", "ultralytics", "transformers")
    .add_local_python_source("rv_lib")
)
app = modal.App("rc-real-video", image=image)


@app.function(volumes={"/vol": VOL}, cpu=4, timeout=3600)
def download() -> str:
    from huggingface_hub import snapshot_download

    snapshot_download(DATASET, repo_type="dataset", revision=REV, local_dir=str(SRC),
                      allow_patterns=["meta/**", "data/**", "videos/**", "README.md", "annotations/**",
                                      "curation/**", "conversion_config.json", "manifest.json"])
    VOL.commit()
    files = sorted(p for p in SRC.rglob("*.mp4"))
    return f"{len(files)} video files, {sum(p.stat().st_size for p in files) / 2**30:.2f} GiB"


@app.function(volumes={"/vol": VOL}, cpu=16, memory=32768, timeout=3600)
def look(positions: tuple = (0.0, 0.25, 0.5, 0.75, 1.0)) -> dict:
    """One contact sheet per episode: rows = cameras, columns = points through the episode. Returns JPEG bytes."""
    import numpy as np
    from PIL import Image, ImageDraw

    import rv_lib as rv

    eps = rv.records(SRC)
    want: dict[tuple[str, int], dict[int, tuple[int, int]]] = {}
    for e in eps:
        for cam in CAMS:
            f0, f1 = rv.frame_range(e, cam)
            for j, p in enumerate(positions):
                want.setdefault((cam, rv.file_index(e, cam)), {})[f0 + int(round(p * (f1 - f0 - 1)))] = (int(e["episode_index"]), j)
    thumbs: dict[tuple[int, str, int], np.ndarray] = {}
    counts = {}
    for (cam, fi), picks in sorted(want.items()):
        n = 0
        for i, frame in enumerate(rv.decode(rv.video_path(SRC, cam, fi))):
            n += 1
            if i in picks:
                ep, j = picks[i]
                thumbs[(ep, cam, j)] = np.asarray(Image.fromarray(frame).resize((320, 180)))
        counts[f"{cam}/{fi}"] = n
    out = {}
    for e in eps:
        sheet = Image.new("RGB", (320 * len(positions), 180 * len(CAMS)))
        for r, cam in enumerate(CAMS):
            for j in range(len(positions)):
                t = thumbs.get((int(e["episode_index"]), cam, j))
                if t is not None:
                    sheet.paste(Image.fromarray(t), (320 * j, 180 * r))
        ImageDraw.Draw(sheet).text((4, 4), f"ep {e['episode_index']}  len {e['length']}  {e['tasks'][0][:40]}", fill=(255, 255, 0))
        buf = io.BytesIO()
        sheet.save(buf, "JPEG", quality=80)
        out[int(e["episode_index"])] = buf.getvalue()
    return {"sheets": out, "frames_per_file": counts, "expected_frames": int(sum(e["length"] for e in eps))}


@app.local_entrypoint()
def main(out: str = "/tmp/sheets"):
    r = look.remote()
    Path(out).mkdir(parents=True, exist_ok=True)
    for ep, data in r["sheets"].items():
        (Path(out) / f"ep_{ep:03d}.jpg").write_bytes(data)
    print("frames per file:", r["frames_per_file"], "| expected per camera:", r["expected_frames"])
    print(f"{len(r['sheets'])} sheets in {out}")


@app.function(volumes={"/vol": VOL}, gpu="L4", cpu=8, memory=32768, timeout=1800)
def probe(picks: list) -> dict:
    """Try the candidate people-segmenters on a few frames. picks = [(episode, camera, fraction through), ...]."""
    import cv2
    import numpy as np
    import torch

    import rv_lib as rv

    eps = {int(e["episode_index"]): e for e in rv.records(SRC)}
    need: dict[tuple[str, int], dict[int, str]] = {}
    for ep, cam, frac in picks:
        f0, f1 = rv.frame_range(eps[ep], cam)
        need.setdefault((cam, rv.file_index(eps[ep], cam)), {})[f0 + int(frac * (f1 - f0 - 1))] = f"ep{ep:03d}_{cam}_{int(frac * 100):02d}"
    frames = {}
    for (cam, fi), want in need.items():
        last = max(want)
        for i, fr in enumerate(rv.decode(rv.video_path(SRC, cam, fi))):
            if i in want:
                frames[want[i]] = fr
            if i >= last:
                break
    names = sorted(frames)
    imgs = [frames[n] for n in names]
    masks: dict[str, list] = {}
    notes = {}
    try:
        from ultralytics import YOLO

        m = YOLO("yolo11x-seg.pt")
        res = m.predict([cv2.cvtColor(i, cv2.COLOR_RGB2BGR) for i in imgs], classes=[0], conf=0.10, imgsz=640, retina_masks=True, verbose=False)
        masks["yolo11x_person"] = [(r.masks.data.any(0).cpu().numpy() if r.masks is not None else np.zeros(i.shape[:2], bool)) for r, i in zip(res, imgs)]
    except Exception as e:  # noqa: BLE001
        notes["yolo"] = repr(e)[:300]
    try:
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        from ultralytics import SAM
        from PIL import Image

        proc = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-base")
        gd = AutoModelForZeroShotObjectDetection.from_pretrained("IDEA-Research/grounding-dino-base").cuda().eval()
        sam = SAM("sam2.1_l.pt")
        out = []
        for im in imgs:
            inp = proc(images=Image.fromarray(im), text="a person. a human hand. a human arm.", return_tensors="pt").to("cuda")
            with torch.no_grad():
                o = gd(**inp)
            try:
                det = proc.post_process_grounded_object_detection(o, inp.input_ids, threshold=0.25, text_threshold=0.2, target_sizes=[im.shape[:2]])[0]
            except TypeError:
                det = proc.post_process_grounded_object_detection(o, inp.input_ids, box_threshold=0.25, text_threshold=0.2, target_sizes=[im.shape[:2]])[0]
            boxes = det["boxes"].cpu().numpy()
            mk = np.zeros(im.shape[:2], bool)
            if len(boxes):
                r = sam(cv2.cvtColor(im, cv2.COLOR_RGB2BGR), bboxes=boxes.tolist(), verbose=False)[0]
                if r.masks is not None:
                    mk = r.masks.data.any(0).cpu().numpy()
            out.append(mk)
        masks["gdino_sam2"] = out
    except Exception as e:  # noqa: BLE001
        notes["gdino_sam2"] = repr(e)[:300]
    sheets = {}
    for k, n in enumerate(names):
        row = [imgs[k]]
        for name, ms in masks.items():
            v = imgs[k].copy()
            mk = cv2.resize(ms[k].astype(np.uint8), (v.shape[1], v.shape[0])).astype(bool)
            v[mk] = (0.4 * v[mk] + 0.6 * np.array([255, 0, 255])).astype(np.uint8)
            cv2.putText(v, name, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            row.append(v)
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(np.hstack(row), cv2.COLOR_RGB2BGR))
        sheets[n] = buf.tobytes()
    return {"sheets": sheets, "notes": notes, "methods": list(masks)}


@app.local_entrypoint()
def probe_main(out: str = "/tmp/probe"):
    picks = [(5, "left", 0.5), (5, "right", 0.5), (5, "left", 0.75), (45, "left", 0.5), (45, "right", 0.75),
             (45, "right", 1.0), (45, "wrist", 0.25), (75, "left", 0.75), (5, "right", 0.25), (45, "wrist", 0.75)]
    r = probe.remote(picks)
    Path(out).mkdir(parents=True, exist_ok=True)
    for n, data in r["sheets"].items():
        (Path(out) / f"{n}.jpg").write_bytes(data)
    print("methods:", r["methods"], "notes:", r["notes"])


# ---------------------------------------------------------------------------------------------- remove people
# Three steps so the scarce resource (GPUs) only does detection:
#   find_people   GPU, 1,200-frame chunks: a person mask per frame            -> /vol/masks/<cam>_<file>_<start>.npz
#   make_plates   CPU, per fixed-camera file: per-episode background plates    -> /vol/plates/<cam>/ep_<n>.npy
#   paint_out     CPU, per file: replace person pixels, write the new video    -> /vol/out/nopeople/videos/...
OUT = Path("/vol/out")
MASKS = Path("/vol/masks")
PLATES = Path("/vol/plates")
TRIPOD = ("left", "right")
CHUNK = 1200
FILE_FRAMES = {"left": (6704, 7626, 308, 7379, 393), "right": (6180, 6717, 1741, 6423, 1349),
               "wrist": (5662, 5990, 2986, 5961, 1811)}


def _ranges(rv, cam, fi):
    return {int(e["episode_index"]): rv.frame_range(e, cam) for e in rv.records(SRC) if rv.file_index(e, cam) == fi}


def _load_masks(np, cv2, cam, fi, n):
    """Person masks of one file, grown by 6 px and by one frame either side (a person does not vanish for a frame)."""
    m = np.zeros((n, 360, 640), bool)
    for start in range(0, n, CHUNK):
        z = np.load(MASKS / f"{cam}_{fi:03d}_{start:06d}.npz")
        k = int(z["count"])
        m[start:start + k] = np.unpackbits(z["bits"], count=k * 360 * 640).reshape(k, 360, 640).astype(bool)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    for i in range(n):
        if m[i].any():
            m[i] = cv2.dilate(m[i].astype(np.uint8), kernel).astype(bool)
    return m


def _spread(masks, ranges):
    for a, b in ranges.values():
        seg = masks[a:b]
        sm = seg.copy()
        sm[1:] |= seg[:-1]
        sm[:-1] |= seg[1:]
        masks[a:b] = sm
    return masks


@app.function(volumes={"/vol": VOL}, gpu=["L4", "A10G", "T4", "L40S", "A100"], cpu=4, memory=16384, timeout=1800, max_containers=60)
def find_people(job: tuple) -> dict:
    import time

    import cv2
    import numpy as np
    from ultralytics import YOLO

    import rv_lib as rv

    cam, fi, start = job
    t0 = time.time()
    frames = []
    for i, f in enumerate(rv.decode(rv.video_path(SRC, cam, fi))):
        if i >= start + CHUNK:
            break
        if i >= start:
            frames.append(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    model = YOLO("yolo11x-seg.pt")
    masks = np.zeros((len(frames), 360, 640), bool)
    t1 = time.time()
    for s in range(0, len(frames), 32):
        for k, r in enumerate(model.predict(frames[s:s + 32], classes=[0], conf=0.10, imgsz=640, retina_masks=True, verbose=False)):
            if r.masks is not None:
                masks[s + k] = r.masks.data.any(0).cpu().numpy()
    MASKS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(MASKS / f"{cam}_{fi:03d}_{start:06d}.npz", bits=np.packbits(masks, axis=None), count=len(frames))
    VOL.commit()
    return {"job": job, "frames": len(frames), "decode_s": round(t1 - t0, 1), "detect_s": round(time.time() - t1, 1),
            "frac": masks.reshape(len(frames), -1).mean(1).astype(np.float16).tolist()}


@app.function(volumes={"/vol": VOL}, cpu=8, memory=49152, timeout=1800, max_containers=20)
def make_plates(job: tuple) -> dict:
    """Per episode of a fixed camera: each pixel's median over the frames where no person covers it (NaN if a person
    covers it all episode)."""
    import cv2
    import numpy as np

    import rv_lib as rv

    cam, fi = job
    VOL.reload()
    ranges = _ranges(rv, cam, fi)
    n = FILE_FRAMES[cam][fi]
    masks = _spread(_load_masks(np, cv2, cam, fi, n), ranges)
    want = {}
    for ep, (a, b) in ranges.items():
        for i in np.linspace(a, b - 1, min(40, b - a)).astype(int):
            want[int(i)] = ep
    stacks: dict[int, list] = {}
    for i, f in enumerate(rv.decode(rv.video_path(SRC, cam, fi))):
        if i in want:
            x = f.astype(np.float32)
            x[masks[i]] = np.nan
            stacks.setdefault(want[i], []).append(x)
    (PLATES / cam).mkdir(parents=True, exist_ok=True)
    holes = {}
    for ep, st in stacks.items():
        with np.errstate(all="ignore"):
            p = np.nanmedian(np.stack(st), axis=0)
        holes[ep] = float(np.isnan(p).any(-1).mean())
        np.save(PLATES / cam / f"ep_{ep:03d}.npy", p.astype(np.float16))
        a, b = ranges[ep]
        np.save(PLATES / cam / f"cover_{ep:03d}.npy", masks[a:b].mean(0).astype(np.float16))
    VOL.commit()
    return {"job": job, "episodes": len(stacks), "worst_hole": max(holes.values()) if holes else 0.0}


def _room_plate(np, cv2, cam, ep, all_eps):
    """What the fixed camera sees behind people in this episode, built from OTHER episodes: for each pixel the
    median over the nearest episodes in which a person almost never covered it, brightness-matched to this episode.
    Using several episodes keeps out anything that only one of them had there (an arm, a part held to the lens)."""
    own = np.load(PLATES / cam / f"ep_{ep:03d}.npy").astype(np.float32)
    own_ok = (np.load(PLATES / cam / f"cover_{ep:03d}.npy").astype(np.float32) < 0.10) & ~np.isnan(own).any(-1)
    cands = []
    for other in sorted(all_eps, key=lambda o: abs(o - ep))[1:13]:
        q = np.load(PLATES / cam / f"ep_{other:03d}.npy").astype(np.float32)
        qok = (np.load(PLATES / cam / f"cover_{other:03d}.npy").astype(np.float32) < 0.10) & ~np.isnan(q).any(-1)
        both = qok & own_ok
        gain = np.clip(np.median(own[both] / np.maximum(q[both], 1.0), axis=0), 0.6, 1.6) if both.sum() > 2000 else 1.0
        q = np.clip(q * gain, 0, 255)
        q[~qok] = np.nan
        cands.append(q)
    with np.errstate(all="ignore"):
        room = np.nanmedian(np.stack(cands), axis=0)
    miss = np.isnan(room).any(-1)
    room[miss & own_ok] = own[miss & own_ok]
    miss = np.isnan(room).any(-1)
    out = np.nan_to_num(room).astype(np.uint8)
    if miss.any():
        out = cv2.inpaint(out, miss.astype(np.uint8), 5, cv2.INPAINT_TELEA)
    return out


def _fill_episode(np, cv2, cam, ep, frames, masks, room, cover):
    """Paint people out of one episode of a fixed camera with ONE background image for the whole episode:
    - where a person rarely is (the demonstrator's arm passing): this episode's own median of the unmasked frames;
    - where a person is for a quarter of the episode or more (a bystander): the room plate from other episodes.
    (Tried and dropped: filling each pixel from the nearest unmasked moment. It left trails of the gripper.)"""
    own = np.load(PLATES / cam / f"ep_{ep:03d}.npy").astype(np.float32)
    use_own = (cover < 0.25) & ~np.isnan(own).any(-1)
    plate = np.where(use_own[..., None], np.nan_to_num(own), room.astype(np.float32))
    out = []
    for f, m in zip(frames, masks):
        if not m.any():
            out.append(f)
            continue
        alpha = cv2.GaussianBlur(m.astype(np.float32), (9, 9), 0)[..., None]
        out.append((alpha * plate + (1 - alpha) * f).astype(np.uint8))
    return out


@app.function(volumes={"/vol": VOL}, cpu=8, memory=49152, timeout=1800, max_containers=20)
def paint_out(job: tuple) -> dict:
    import cv2
    import numpy as np

    import rv_lib as rv

    cam, fi = job
    VOL.reload()
    ranges = _ranges(rv, cam, fi)
    n = FILE_FRAMES[cam][fi]
    masks = _spread(_load_masks(np, cv2, cam, fi, n), ranges)
    by_start = {a: (ep, b) for ep, (a, b) in ranges.items()}
    all_eps = sorted(int(p.stem.split("_")[1]) for p in (PLATES / cam).glob("ep_*.npy")) if cam in TRIPOD else []
    previews = {}

    def wrist_fill(f, m):  # moving camera: fill from the surrounding pixels (a blur that ignores the masked area)
        keep = (~m).astype(np.float32)
        num = cv2.blur(f.astype(np.float32) * keep[..., None], (81, 81))
        den = cv2.blur(keep, (81, 81))[..., None]
        fill = np.where(den > 0.02, num / np.maximum(den, 1e-3), cv2.blur(f, (81, 81)).astype(np.float32))
        alpha = cv2.GaussianBlur(m.astype(np.float32), (9, 9), 0)[..., None]
        return (alpha * fill + (1 - alpha) * f).astype(np.uint8)

    def cleaned():
        buf, ep, a, b = [], None, 0, 0
        for i, f in enumerate(rv.decode(rv.video_path(SRC, cam, fi))):
            if i in by_start:
                ep, b = by_start[i]
                a, buf = i, []
            buf.append(f)
            if i == b - 1:
                if cam in TRIPOD:
                    cover = np.load(PLATES / cam / f"cover_{ep:03d}.npy").astype(np.float32)
                    done = _fill_episode(np, cv2, cam, ep, buf, masks[a:b], _room_plate(np, cv2, cam, ep, all_eps), cover)
                else:
                    done = [wrist_fill(g, m) if m.any() else g for g, m in zip(buf, masks[a:b])]
                for fr in (0.3, 0.5, 0.75):
                    k = int(fr * (b - a - 1))
                    pair = cv2.resize(np.hstack([buf[k], done[k]]), (640, 180))
                    previews[f"ep{ep:03d}_{cam}_{int(fr * 100)}"] = cv2.imencode(".jpg", cv2.cvtColor(pair, cv2.COLOR_RGB2BGR))[1].tobytes()
                yield from done
                buf = []

    count = rv.encode(rv.video_path(OUT / "nopeople", cam, fi), cleaned())
    VOL.commit()
    return {"cam": cam, "file": fi, "frames": n, "written": count, "previews": previews}


@app.local_entrypoint()
def nopeople(out: str = "/tmp/nopeople", skip_masks: bool = False, skip_plates: bool = False):
    import json

    files = [(c, i) for c in CAMS for i in range(5)]
    Path(out).mkdir(parents=True, exist_ok=True)
    if not skip_masks:
        chunks = [(c, i, s) for c, i in files for s in range(0, FILE_FRAMES[c][i], CHUNK)]
        frac: dict = {}
        for r in find_people.map(chunks, order_outputs=False):
            c, i, s = r["job"]
            frac[f"{c}/{i}/{s}"] = r["frac"]
            print("masks", r["job"], r["frames"], "frames, decode", r["decode_s"], "s, detect", r["detect_s"], "s", flush=True)
        (Path(out) / "person_fraction.json").write_text(json.dumps(frac))
    if not skip_plates:
        for r in make_plates.map([f for f in files if f[0] in TRIPOD], order_outputs=False):
            print("plates", r, flush=True)
    for r in paint_out.map(files, order_outputs=False):
        print("painted", r["cam"], r["file"], "frames", r["frames"], "written", r["written"], flush=True)
        for name, data in r["previews"].items():
            (Path(out) / f"{name}.jpg").write_bytes(data)


# ------------------------------------------------------------------------------------------------- variations
def _draws(seed: int, ep: int, cam: str):
    """Lighting is one draw per episode shared by all three cameras (it is a property of the room). The small
    shift, turn and zoom is one draw per episode and camera, tripod cameras only (the wrist camera is bolted on)."""
    import numpy as np

    light = np.random.default_rng([seed, ep])
    L = {"gain": light.uniform(0.80, 1.20), "contrast": light.uniform(0.85, 1.15), "sat": light.uniform(0.80, 1.20),
         "temp": light.uniform(-0.08, 0.08), "gamma": light.uniform(0.85, 1.18)}
    g = np.random.default_rng([seed, ep, CAMS.index(cam)])
    G = ({"rot": g.uniform(-1.5, 1.5), "zoom": g.uniform(0.97, 1.03), "dx": g.uniform(-10, 10), "dy": g.uniform(-6, 6)}
         if cam in TRIPOD else {"rot": 0.0, "zoom": 1.0, "dx": 0.0, "dy": 0.0})
    return L, G


@app.function(volumes={"/vol": VOL}, cpu=8, memory=32768, timeout=3600, max_containers=50)
def vary(job: tuple) -> dict:
    """One video file of one camera of an existing derived dataset -> the same file with new lighting and framing."""
    import cv2
    import numpy as np

    import rv_lib as rv

    base, name, seed, cam, fi = job
    VOL.reload()
    ranges = {int(e["episode_index"]): rv.frame_range(e, cam) for e in rv.records(SRC) if rv.file_index(e, cam) == fi}
    src = rv.video_path(OUT / base, cam, fi)
    lut_x = np.arange(256, dtype=np.float32) / 255.0
    plan = {}
    for ep, (a, b) in ranges.items():
        L, G = _draws(seed, ep, cam)
        M = cv2.getRotationMatrix2D((320, 180), G["rot"], G["zoom"])
        M[:, 2] += (G["dx"], G["dy"])
        for i in range(a, b):
            plan[i] = (L, M)

    def frames():
        for i, f in enumerate(rv.decode(src)):
            if i not in plan:
                yield f
                continue
            L, M = plan[i]
            x = f.astype(np.float32) / 255.0
            x = x * L["gain"] * np.array([1 + L["temp"], 1.0, 1 - L["temp"]], np.float32)
            mean = x.mean()
            x = (x - mean) * L["contrast"] + mean
            grey = x.mean(-1, keepdims=True)
            x = grey + (x - grey) * L["sat"]
            x = np.clip(x, 0, 1) ** L["gamma"]
            x = (x * 255).astype(np.uint8)
            yield cv2.warpAffine(x, M, (640, 360), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    n = rv.encode(rv.video_path(OUT / name, cam, fi), frames())
    VOL.commit()
    return {"name": name, "cam": cam, "file": fi, "written": n}


CARD = """---
license: mit
task_categories: [robotics]
tags: [LeRobot, reality-check]
---
# {repo}

Derived from [w3joe/reality-check-dataset](https://huggingface.co/datasets/w3joe/reality-check-dataset) at `v3.0`
(MIT) by team DAVE, Sat 28 Nov 2026. Same 90 episodes, same order, same frame counts, LeRobot v3 layout.

**This copy:** {what}

**Changed in every DAVE copy (tables, not pixels):**
- Gripper: reading and command divided by 0.8 and clipped to 1, so open = 1.0 as in the simulator. If your policy
  code already rescales real data (Track A: `DAVE_GRIP_IN_SCALE=0.8`), set that to 1 for this dataset.
- Instructions: reworded per episode in the simulator's phrasing, naming the part in the episode (22 sentences).
- Statistics for state, action and task index recomputed.
- `meta/dave_episodes.csv`: per episode the source recording, human demo or policy rollout, part, seat, and whether
  it starts at the simulator's home pose. `meta/dave_keep_episodes.json` lists the 80 that do.

**Not changed:** joint states and actions (action = next measured joint position), episode order, timing.
No goal images are added and no idle frames are trimmed: `pre_event/training_patches.py` does both at training time.
"""
WHAT = {
    "clean": "original pixels.",
    "nopeople": "people painted out. Fixed cameras (left, right): each person pixel is replaced by that pixel's "
                "median over the frames of the same episode where nobody covers it. Wrist camera: inpainted. Where a "
                "hand covered part of the gripper, that part of the gripper is missing from the image.",
}


@app.function(volumes={"/vol": VOL}, cpu=8, memory=32768, timeout=3600)
def finalize(name: str, repo: str, what: str = "") -> dict:
    """Give a derived dataset its tables, card and (for `clean`) the original videos; check every video's frame count."""
    import shutil

    import rv_lib as rv

    VOL.reload()
    dst = OUT / name
    if name == "clean":
        if (dst / "videos").exists():
            shutil.rmtree(dst / "videos")
        shutil.copytree(SRC / "videos", dst / "videos")
    summary = rv.edit_tables(SRC, dst)
    (dst / "README.md").write_text(CARD.format(repo=repo, what=what or WHAT.get(name, name)))
    counts = {}
    for cam in CAMS:
        for fi in range(5):
            a = sum(1 for _ in rv.decode(rv.video_path(SRC, cam, fi)))
            p = rv.video_path(dst, cam, fi)
            b = sum(1 for _ in rv.decode(p)) if p.exists() else -1
            if a != b:
                counts[f"{cam}/{fi}"] = (a, b)
    VOL.commit()
    size = sum(p.stat().st_size for p in dst.rglob("*") if p.is_file()) / 2**30
    return {"name": name, "frame_count_mismatches": counts, "size_gib": round(size, 2), **summary}


@app.local_entrypoint()
def variants(base: str = "nopeople", n: int = 3):
    jobs = [(base, f"{base}_var{v}", 1000 + v, c, i) for v in range(1, n + 1) for c in CAMS for i in range(5)]
    for r in vary.map(jobs, order_outputs=False):
        print(r, flush=True)


@app.local_entrypoint()
def finish(names: str = "clean,nopeople"):
    for name in names.split(","):
        what = ""
        if "_var" in name:
            base, v = name.split("_var")
            what = (WHAT.get(base, base) + f" Then variation {v}: one lighting change per episode shared by all three "
                    "cameras (brightness, contrast, saturation, colour temperature, gamma), and for the two fixed "
                    "cameras one small turn (up to 1.5 degrees), zoom (3 %) and shift (10 px) per episode.")
        print(finalize.remote(name, f"DAVE-realityhack/rc-real-{name.replace('_', '-')}-v1", what), flush=True)


# ---------------------------------------------------------------------------------------------------- publish
@app.function(volumes={"/vol": VOL}, cpu=4, timeout=3600, max_containers=10,
              secrets=[modal.Secret.from_name("hf-write", required_keys=["HF_TOKEN"])])
def publish(name: str, repo: str, private: bool = True) -> str:
    """Upload /vol/out/<name> to a Hugging Face dataset repo, straight from Modal (the venue Wi-Fi is about 1 MB/s)."""
    from huggingface_hub import HfApi

    VOL.reload()
    api = HfApi()
    api.create_repo(repo, repo_type="dataset", private=private, exist_ok=True)
    api.upload_folder(folder_path=str(OUT / name), repo_id=repo, repo_type="dataset",
                      commit_message=f"{name}: derived from w3joe/reality-check-dataset@v3.0")
    # LeRobot loads the codebase-version tag, so it must follow every upload (a stale tag served an incomplete copy).
    try:
        api.delete_tag(repo, tag="v3.0", repo_type="dataset")
    except Exception:  # noqa: BLE001 - no tag yet
        pass
    api.create_tag(repo, tag="v3.0", repo_type="dataset")
    return f"https://huggingface.co/datasets/{repo}"


@app.local_entrypoint()
def push(names: str = "clean"):
    jobs = [(n, f"DAVE-realityhack/rc-real-{n.replace('_', '-')}-v1") for n in names.split(",")]
    for url in publish.starmap(jobs):
        print(url, flush=True)


# -------------------------------------------------------------------------------------------------- load test
lerobot_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "git")
    .pip_install("lerobot[dataset]")
)


@app.function(image=lerobot_image, cpu=4, memory=16384, timeout=1800, max_containers=6,
              secrets=[modal.Secret.from_name("hf-write", required_keys=["HF_TOKEN"])])
def load_test(repo: str) -> dict:
    """Open a derived dataset with the real LeRobot loader and decode frames from the start, middle and end."""
    import importlib.metadata as md

    out = {"repo": repo, "lerobot": md.version("lerobot")}
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        ds = LeRobotDataset(repo, revision="v3.0")
        out.update(episodes=ds.meta.total_episodes, frames=len(ds), fps=ds.fps, tasks=len(ds.meta.tasks),
                   cameras=sorted(k for k in ds.meta.features if k.startswith("observation.images")))
        samples = {}
        for i in (0, len(ds) // 2, len(ds) - 1):
            item = ds[i]
            samples[i] = {"task": item["task"], "gripper_state": round(float(item["observation.state"][6]), 3),
                          "image": {k.split(".")[-1]: [tuple(item[k].shape), round(float(item[k].mean()), 3)]
                                    for k in item if k.startswith("observation.images")}}
        out["samples"] = samples
        st = ds.meta.stats
        out["stats_gripper_max"] = [float(st["observation.state"]["max"][6]), float(st["action"]["max"][6])]
        out["ok"] = True
    except Exception as e:  # noqa: BLE001
        import traceback

        out.update(ok=False, error=repr(e)[:400], trace=traceback.format_exc()[-900:])
    return out


@app.local_entrypoint()
def loadtest(names: str = "clean,nopeople,nopeople_var1,nopeople_var2,nopeople_var3"):
    repos = [f"DAVE-realityhack/rc-real-{n.replace('_', '-')}-v1" for n in names.split(",")]
    for r in load_test.map(repos, order_outputs=False):
        print(r, flush=True)


# ------------------------------------------------------------------------ wrist-camera calibration data (item 8)
@app.function(volumes={"/vol": VOL}, cpu=8, memory=32768, timeout=1800, max_containers=6)
def wrist_cyan(fi: int, every: int = 5) -> dict:
    """Wrist frames of one video file, every Nth: the fixture's cyan mask at half size with the joints at that frame.
    Uses the same colour threshold as the policy's perception (rcpolicy.perception.cyan_mask)."""
    import cv2
    import numpy as np
    import pandas as pd

    import rv_lib as rv

    VOL.reload()
    data = pd.concat([pd.read_parquet(f) for f in sorted((SRC / "data").rglob("*.parquet"))]).sort_values("index")
    by_ep = {int(e): g for e, g in data.groupby("episode_index")}
    ranges = _ranges(rv, "wrist", fi)
    at = {}
    for ep, (a, b) in ranges.items():
        for k in range(0, b - a, every):
            at[a + k] = (ep, k)
    rows, masks, shots = [], [], {}
    for i, f in enumerate(rv.decode(rv.video_path(SRC, "wrist", fi))):
        if i not in at:
            continue
        ep, k = at[i]
        h = cv2.cvtColor(f, cv2.COLOR_RGB2HSV)
        m = ((h[..., 0] >= 82) & (h[..., 0] <= 106) & (h[..., 1] >= 90) & (h[..., 2] >= 50)).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        if m.sum() < 1500:
            continue
        g = by_ep[ep].iloc[k]
        rows.append({"ep": ep, "frame": k, "q": [float(x) for x in g["observation.state"][:6]],
                     "qd": [float(x) for x in g["observation.velocity"]], "grip": float(g["observation.state"][6]),
                     "area": int(m.sum())})
        masks.append(cv2.resize(m, (320, 180), interpolation=cv2.INTER_NEAREST).astype(bool))
        if k in (0, 60, 120) and ep % 6 == 0:
            shots[f"ep{ep:03d}_f{k:03d}"] = cv2.imencode(".jpg", cv2.cvtColor(f, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()
    bits = np.packbits(np.stack(masks), axis=None).tobytes() if masks else b""
    return {"file": fi, "rows": rows, "bits": bits, "shots": shots}


@app.local_entrypoint()
def wristdata(out: str = "/tmp/wristcal"):
    import json

    Path(out).mkdir(parents=True, exist_ok=True)
    rows, bits = [], b""
    for r in wrist_cyan.map(range(5)):
        rows += r["rows"]
        bits += r["bits"]
        for n, d in r["shots"].items():
            (Path(out) / f"{n}.jpg").write_bytes(d)
        print("file", r["file"], len(r["rows"]), "samples", flush=True)
    (Path(out) / "rows.json").write_text(json.dumps(rows))
    (Path(out) / "masks.bits").write_bytes(bits)
    print(len(rows), "samples,", len(bits) // 2**20, "MiB of masks")


# ------------------------------------------------- real-frame parts benchmark for the camera policy (item 8)
_here = Path(__file__).resolve()
# a checkout of the `submit` branch next to this repo (only looked up on the laptop; inside Modal the code is at /policy)
import os as _os  # noqa: E402
POLICY_DIR = ((_here.parents[3] / _os.environ.get("RC_POLICY_CHECKOUT", "DAVE-sub09"))
              if modal.is_local() and len(_here.parents) > 3 else Path("/nonexistent"))
policy_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "libgl1", "libglib2.0-0", "libegl1")
    .pip_install("numpy<3", "pandas", "pyarrow", "av", "opencv-python-headless", "pillow", "huggingface_hub",
                 "torch", "torchvision", "safetensors", "mujoco==4.0.1", "scipy")
    .add_local_python_source("rv_lib")
)
if POLICY_DIR.is_dir():
    policy_image = policy_image.add_local_dir(str(POLICY_DIR / "rcpolicy"), "/policy/rcpolicy")


@app.function(image=policy_image, volumes={"/vol": VOL}, cpu=16, memory=32768, timeout=3600, max_containers=5)
def real_parts(fi: int, weights_rev: str = "sub-10", camera: str = "real") -> dict:
    """Run the policy's own first-survey perception on real wrist frames of one video file, with the real camera,
    for each of its segmenters (plain and colour-robust). Per episode: the home frame (step 0) and two frames on
    the way to the pick. Ground truth for where the real part is comes from the arm: the palm position when the
    gripper first closes (kept when the gripper is near vertical). Each detection carries `keep`, the verdict of
    the policy's real-arm filter (perception.real_arm_keep) when the checked-out code has one."""
    import json
    import sys

    import cv2
    import numpy as np
    import pandas as pd
    from huggingface_hub import snapshot_download

    import rv_lib as rv

    sys.path.insert(0, "/policy")
    w = snapshot_download("termvato/DAVE-policy", revision=weights_rev, allow_patterns=["segnet*.safetensors", "assets/**"])
    from rcpolicy import geometry as G
    from rcpolicy import perception as P
    from rcpolicy.robot import Robot, project
    from rcpolicy.segnet import Segmenter

    robot = Robot(w + "/assets")
    # camera: "real" = the correction shipped in the policy (dataset_check/WRIST_CAMERA.md); "model" = the simulator's
    # camera; "aymeric" = the independent fit in photoreal/measured/cameras.json (pose in tool0, 28 Nov 18:08).
    robot.set_real_camera(camera == "real")
    if camera == "aymeric":
        ap = np.array([-0.06888, -0.11256, 0.06864])
        qw, qx, qy, qz = -0.18411, -0.96407, 0.18776, 0.03781
        aR = np.array([[1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
                       [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                       [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]])
        t0 = robot.model.body("tool0").id

        def _aymeric_cam(q):
            robot.fk(q)
            Rt = robot.data.xmat[t0].reshape(3, 3)
            return robot.data.xpos[t0] + Rt @ ap, Rt @ aR

        robot.wrist_cam = _aymeric_cam
    segs = {"robust": Segmenter(w + "/segnet_robust.safetensors")} if camera != "real" else {"plain": Segmenter(w + "/segnet.safetensors")}
    if camera == "real" and Path(w + "/segnet_robust.safetensors").is_file():
        segs["robust"] = Segmenter(w + "/segnet_robust.safetensors")
    K = robot.K_wrist
    fit = getattr(P, "fit_fixture_any", None)
    VOL.reload()
    data = pd.concat([pd.read_parquet(f) for f in sorted((SRC / "data").rglob("*.parquet"))]).sort_values("index")
    by_ep = {int(e): g for e, g in data.groupby("episode_index")}
    ranges = _ranges(rv, "wrist", fi)
    want, truth = {}, {}
    for ep, (a, b) in ranges.items():
        g = by_ep[ep]
        S = np.stack(g["observation.state"].values).astype(float)
        A = np.stack(g["action"].values).astype(float)
        closed = A[:, 6] < 0.4
        i0 = int(np.argmax(closed)) if closed.any() else len(S) - 1
        p, R = robot.tcp(S[i0, :6])
        truth[ep] = {"pick_xy": [float(p[0]), float(p[1])], "vertical": bool(R[2, 2] < -0.97)}
        for tag, k in (("f0", 0), ("mid", int(0.5 * i0)), ("near", int(0.8 * i0))):
            want[a + k] = (ep, tag, S[k, :6])
    rows, shots = [], {}
    for i, f in enumerate(rv.decode(rv.video_path(SRC, "wrist", fi))):
        if i not in want:
            continue
        ep, tag, q = want[i]
        cp, cR = robot.wrist_cam(q)
        hsv = cv2.cvtColor(f, cv2.COLOR_RGB2HSV)
        t = truth[ep]
        uv = project(K, cp, cR, np.array([[t["pick_xy"][0], t["pick_xy"][1], -0.187 + 0.02]]))[0]
        for sname, seg in segs.items():
            lab = seg(f)
            fixture, iou = fit(f, lab, K, cp, cR) if fit else P.fit_fixture(f, K, cp, cR, valid=(lab != 2).astype(np.uint8))
            fx = fixture or G.NOMINAL
            fit_pose = [float(v) for v in fx]
            if camera == "real" and hasattr(robot, "_real_p"):
                fx = G.NOMINAL  # the v2 policy takes the fixture at its nominal pose on the real arm
            gate = None
            if sname == "robust" and hasattr(P, "GATE_CYAN"):
                fxm, pt = lab == 1, lab >= P.CLASS_OFFSET
                cyan = float(P.cyan_mask(f, hsv)[fxm].mean()) if fxm.sum() > 200 else 0.0
                grey = float(P.part_mask(f, hsv)[pt].mean()) if pt.sum() > 100 else 1.0
                gate = {"cyan": cyan, "grey": grey, "plain_chosen": bool(cyan > P.GATE_CYAN and grey > P.GATE_GREY)}
            insts = P.relabel_nuts(P.relabel_bolts(P.part_instances(lab), K, cp, cR), K, cp, cR)
            plaus_ok, plaus_why = None, {}  # Track C's own geometric blob filter (rcpolicy/plausible.py, sub-11 on)
            try:
                from rcpolicy import plausible
                kept = plausible.filter_instances(list(insts), K, cp, cR, fx, log=lambda *a, **k: None, lab=lab)
                plaus_ok = {id(d["mask"]) for d in kept}
                near_robot = plausible.robot_near(lab)
                for d_ in insts:  # the rule that rejects each blob (issue #6)
                    plaus_why[id(d_["mask"])] = plausible.check(d_, K, cp, cR, fx, near_robot)[1]
            except ImportError:
                pass
            parts = []
            for inst in sorted(insts, key=lambda d: -d["px"]):
                try:
                    st = P.estimate_part(inst, K, cp, cR, fx)
                except Exception:  # noqa: BLE001
                    st = None
                if st is None or not (0.30 <= st.pos[0] <= 1.02 and -0.62 <= st.pos[1] <= 0.32):
                    continue
                m = inst["mask"]
                keep = bool(P.real_arm_keep(inst, hsv, K, cp, st.pos)) if hasattr(P, "real_arm_keep") else None
                parts.append({"cls": inst["cls"], "px": int(inst["px"]), "purity": float(inst["purity"]), "keep": keep,
                              "plausible": None if plaus_ok is None else bool(id(m) in plaus_ok),
                              "plaus_why": plaus_why.get(id(m)),
                              "bbox": [int(v) for v in (np.nonzero(m)[1].min(), np.nonzero(m)[0].min(), np.nonzero(m)[1].max(), np.nonzero(m)[0].max())],
                              "xy": [float(st.pos[0]), float(st.pos[1])], "sat": float(hsv[..., 1][m].mean()),
                              "val": float(hsv[..., 2][m].mean()), "uv": [float(inst["centroid"][0]), float(inst["centroid"][1])],
                              "area_m2": float(inst["px"] * (np.linalg.norm(cp - st.pos) / K[0, 0]) ** 2),
                              "on_fixture": bool(P.min_fixture_dist(fx, np.array([[st.pos[0], st.pos[1]]])) <= 0.0)})
            rows.append({"ep": ep, "tag": tag, "seg": sname, "camera": camera, "gate": gate, "fixture_iou": float(iou),
                         "fixture_off_mm": [1000 * (fit_pose[0] - G.NOMINAL[0]), 1000 * (fit_pose[1] - G.NOMINAL[1])],
                         "fixture_yaw_deg": float(np.degrees(fit_pose[2] - G.NOMINAL[2])), "fixture_found": fixture is not None,
                         "cam_height": float(cp[2] + 0.187), "pick_xy": t["pick_xy"], "vertical": t["vertical"],
                         "pick_in_view": bool(20 <= uv[0] <= 620 and 20 <= uv[1] <= 240), "parts": parts})
            if ep % 5 == 0 and sname == "plain":
                over = f.copy()
                pm = lab >= P.CLASS_OFFSET
                over[pm] = (0.4 * over[pm] + 0.6 * np.array([0, 255, 0])).astype(np.uint8)
                for p_ in parts:
                    col = (255, 0, 0) if not p_["keep"] else (255, 255, 255)
                    cv2.circle(over, (int(p_["uv"][0]), int(p_["uv"][1])), 9 if p_["keep"] else 5, col, 2)
                cv2.drawMarker(over, (int(uv[0]), int(uv[1])), (255, 255, 0), cv2.MARKER_CROSS, 24, 2)
                shots[f"ep{ep:03d}_{tag}"] = cv2.imencode(".jpg", cv2.cvtColor(np.hstack([f, over]), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
    return {"file": fi, "rows": json.loads(json.dumps(rows, default=float)), "shots": shots}  # plain Python types only


@app.local_entrypoint()
def realparts(out: str = "/tmp/realparts"):
    import json

    Path(out).mkdir(parents=True, exist_ok=True)
    rows = []
    for r in real_parts.map(range(5)):
        rows += r["rows"]
        for n, d in r["shots"].items():
            (Path(out) / f"{n}.jpg").write_bytes(d)
        print("file", r["file"], len(r["rows"]), "frames", flush=True)
    (Path(out) / "rows.json").write_text(json.dumps(rows))


@app.local_entrypoint()
def cameras(out: str = "/tmp/realparts_cams"):
    """The same real frames through three wrist-camera models (robust segmenter): where is the fixture, where are the parts."""
    import json

    Path(out).mkdir(parents=True, exist_ok=True)
    rows = []
    for r in real_parts.starmap([(fi, "sub-10", cam) for cam in ("model", "aymeric") for fi in range(5)]):
        rows += r["rows"]
    (Path(out) / "rows.json").write_text(json.dumps(rows))
    print(len(rows), "rows")


@app.local_entrypoint()
def v2(out: str = "/tmp/realparts_v2"):
    """The policy checkout named by RC_POLICY_CHECKOUT, its own real camera, both segmenters."""
    import json

    Path(out).mkdir(parents=True, exist_ok=True)
    rows = []
    for r in real_parts.starmap([(fi, "sub-10", "real") for fi in range(5)]):
        rows += r["rows"]
        for n, d in r["shots"].items():
            (Path(out) / f"{n}.jpg").write_bytes(d)
    (Path(out) / "rows.json").write_text(json.dumps(rows))
    print(len(rows), "rows")


# ------------------------------------------------------------------------- policy repo self-test (load + act)
_co = (_here.parents[3] / _os.environ.get("RC_SELFTEST_CHECKOUT", "DAVE-sub09")) if modal.is_local() and len(_here.parents) > 3 else Path("/nonexistent")
selftest_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libglib2.0-0", "libegl1", "libosmesa6", "libgl1-mesa-dri", "git")
    .pip_install("numpy<3", "opencv-python-headless", "pillow", "huggingface_hub", "torch", "torchvision",
                 "safetensors", "mujoco==4.0.1", "scipy")
)
if _co.is_dir():
    selftest_image = selftest_image.add_local_dir(str(_co), "/repo", ignore=[".git", "**/__pycache__"])


@app.function(image=selftest_image, cpu=8, memory=16384, timeout=1800)
def selftest(weights_rev: str = "sub-10") -> dict:
    """Run the policy repo's own scripts/selftest.py (load() and act() on a real step-0 observation) on CPU."""
    import shutil
    import subprocess

    from huggingface_hub import snapshot_download

    w = snapshot_download("termvato/DAVE-policy", revision=weights_rev)
    shutil.copytree("/repo", "/work")
    out = {}
    for gl in ("egl", "osmesa"):
        env = {**__import__("os").environ, "CUDA_VISIBLE_DEVICES": "", "RC_SCRATCH": "/tmp/fake_scratch", "MUJOCO_GL": gl}
        __import__("os").makedirs("/tmp/fake_scratch", exist_ok=True)
        r = subprocess.run(["python", "scripts/selftest.py", "--weights", w], cwd="/work", env=env, capture_output=True, text=True, timeout=1200)
        text = (r.stdout + "\n" + r.stderr).strip().splitlines()
        out[gl] = {"rc": r.returncode, "last": text[-1] if text else "", "tail": text[-25:]}
        if r.returncode == 0 and "ALL PASS" in out[gl]["last"]:
            break
    return out


@app.local_entrypoint()
def runselftest():
    r = selftest.remote()
    for gl, v in r.items():
        print(f"[{gl}] exit {v['rc']}: {v['last']}")
        if v["rc"] != 0 or "ALL PASS" not in v["last"]:
            print("\n".join(v["tail"]))
