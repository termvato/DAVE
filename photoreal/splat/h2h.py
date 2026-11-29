"""Head-to-head photorealism: Gaussian splat (background 2) vs hand-built model (background 1), same poses, against
the real frame. Image metrics (PSNR, SSIM, LPIPS-VGG vs real) and blind triplets for independent judges.

    uv run python h2h.py <out dir> --policy <real dir> <splat dir> <model dir> --frames 0,6 --cameras left,right,wrist
                         [--capture <capture dir> <splat dir> <model dir> --cframes 120,500]
    uv run python h2h.py <out dir> --score '<judge json>'     # judge answers -> per-method grades
    uv run python h2h.py - --pair <dir a> <dir b>              # PSNR / SSIM between same-named PNGs (browser vs gsplat)

Policy renders: render.mjs names (base_<kkkk>_<cam>.png), real frames real_<k>_<cam>.png (replay_real.py).
Capture renders: capture_compare.mjs names (sim_<frame>.png); real frames read from <capture dir>/rgb.mp4.
Writes <out>/metrics.json, <out>/triplet_<k>.jpg (three panels 1 | 2 | 3 in random order, no labels),
<out>/judge_prompt.txt and the key <out>_key.json next to the folder.
"""
import argparse
import json
import random
import subprocess
from pathlib import Path

import cv2
import lpips
import numpy as np
import torch

PROMPT = """You are judging photorealism. Each image triplet_<k>.jpg shows three panels side by side, numbered 1 (left),
2 (middle), 3 (right), all from the same camera pose of the same robot cell and room. One panel is a real camera photo,
the other two are computer renders made by two different methods. Open every image with the Read tool (they are in
{folder}). For each triplet: rate each panel's realism out of 10 (10 = indistinguishable from a real photo), say
which panel you think is the real photo, and name the most visible defects of each non-real panel. Judge the whole
image: the room background, the table and objects, lighting, texture, blur, artefacts.
End your answer with one JSON line, exactly:
{{"triplets": {{"<k>": {{"scores": [s1, s2, s3], "real": <panel number>}}, ...}}}}
Images: {images}
"""


def capture_frame(video: Path, index: int, size: tuple[int, int]) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-vf", f"select=eq(n\\,{index}),scale={size[0]}:{size[1]}",
                          "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(size[1], size[0], 3)


def rgb(path: Path) -> np.ndarray:
    im = cv2.imread(str(path))
    if im is None:
        raise FileNotFoundError(path)
    return im[:, :, ::-1]


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(np.float64) / 255, b.astype(np.float64) / 255
    f = lambda x: cv2.GaussianBlur(x, (11, 11), 1.5)
    ma, mb = f(a), f(b)
    va, vb, cab = f(a * a) - ma ** 2, f(b * b) - mb ** 2, f(a * b) - ma * mb
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return float((((2 * ma * mb + c1) * (2 * cab + c2)) / ((ma ** 2 + mb ** 2 + c1) * (va + vb + c2))).mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--policy", nargs=3, type=Path)
    ap.add_argument("--frames", default="0,6")
    ap.add_argument("--cameras", default="left,right,wrist")
    ap.add_argument("--capture", nargs=3, type=Path, action="append", default=[])
    ap.add_argument("--cframes", action="append", default=[])
    ap.add_argument("--score")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pair", nargs=2, type=Path)
    a = ap.parse_args()
    if a.pair:
        for p in sorted(a.pair[0].glob("*.png")):
            x, y = rgb(p), rgb(a.pair[1] / p.name)
            mse = ((x.astype(np.float64) - y) ** 2).mean()
            print(f"{p.name}: PSNR {10 * np.log10(255 ** 2 / mse):.2f} dB, SSIM {ssim(x, y):.3f}")
        return
    key_path = a.out.parent / f"{a.out.name}_key.json"
    if a.score:
        key = json.loads(key_path.read_text())
        ans = json.loads(a.score)["triplets"]
        res: dict[str, dict[str, list]] = {}
        for k, item in key.items():
            g = ans[k]
            for method, panel in item["panels"].items():
                r = res.setdefault(item["group"], {}).setdefault(method, [])
                r.append((g["scores"][panel - 1], g["real"] == panel))
        summary = {grp: {m: {"mean_score": float(np.mean([s for s, _ in v])), "picked_as_real": int(sum(p for _, p in v)), "n": len(v)}
                         for m, v in ms.items()} for grp, ms in res.items()}
        print(json.dumps(summary, indent=1))
        return

    a.out.mkdir(parents=True, exist_ok=True)
    items = []  # (group, label, real, splat, model)
    if a.policy:
        real_dir, s_dir, m_dir = a.policy
        for k in map(int, a.frames.split(",")):
            for cam in a.cameras.split(","):
                n = f"base_{k:04d}_{cam}.png"
                items.append((f"policy_{cam}", f"policy frame {k} {cam}", rgb(real_dir / f"real_{k}_{cam}.png"), rgb(s_dir / n), rgb(m_dir / n)))
    for (cap, s_dir, m_dir), frames in zip(a.capture, a.cframes):
        for k in map(int, frames.split(",")):
            s = rgb(s_dir / f"sim_{k:04d}.png")
            items.append((f"capture_{cap.name}", f"{cap.name} frame {k}", capture_frame(cap / "rgb.mp4", k, (s.shape[1], s.shape[0])), s, rgb(m_dir / f"sim_{k:04d}.png")))

    lp = lpips.LPIPS(net="vgg")
    t = lambda x: torch.from_numpy(x.astype(np.float32) / 127.5 - 1).permute(2, 0, 1)[None]
    rows = []
    rnd = random.Random(a.seed)
    key, images = {}, []
    for i, (group, label, real, s, m) in enumerate(items):
        row = {"group": group, "label": label}
        for name, x in (("splat", s), ("model", m)):
            x = cv2.resize(x, (real.shape[1], real.shape[0]), interpolation=cv2.INTER_AREA)
            mse = ((x.astype(np.float64) - real) ** 2).mean()
            with torch.no_grad():
                row[name] = {"psnr": float(10 * np.log10(255 ** 2 / mse)), "ssim": ssim(x, real), "lpips": float(lp(t(x), t(real)))}
        rows.append(row)
        order = ["real", "splat", "model"]
        rnd.shuffle(order)
        panels = {"real": real, "splat": s, "model": m}
        h = 360
        tiles = [cv2.resize(panels[o], (round(panels[o].shape[1] * h / panels[o].shape[0]), h), interpolation=cv2.INTER_AREA) for o in order]
        gap = np.full((h, 8, 3), 255, np.uint8)
        sheet = np.concatenate([tiles[0], gap, tiles[1], gap, tiles[2]], 1)
        p = a.out / f"triplet_{i}.jpg"
        cv2.imwrite(str(p), sheet[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
        images.append(str(p.resolve()))
        key[str(i)] = {"group": group, "label": label, "panels": {o: j + 1 for j, o in enumerate(order)}}
    summary = {}
    for grp in sorted({r["group"] for r in rows}) + ["all"]:
        rs = [r for r in rows if grp in ("all", r["group"])]
        summary[grp] = {m: {k: float(np.mean([r[m][k] for r in rs])) for k in ("psnr", "ssim", "lpips")} | {"n": len(rs)} for m in ("splat", "model")}
    (a.out / "metrics.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
    key_path.write_text(json.dumps(key, indent=1))
    (a.out / "judge_prompt.txt").write_text(PROMPT.format(folder=a.out.resolve(), images=", ".join(images)))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
