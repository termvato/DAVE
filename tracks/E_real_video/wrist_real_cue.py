"""Passive real-vs-simulator test from the step-0 WRIST image (issue #50, Caliper's ask to FluxCapacitor).

Question: if the gripper rule misses the real arm at step 0 (it reads 1.00 instead of 0.80, as in recorded episode
51), can the first wrist picture alone tell the policy it is on the real arm?

Data (frame 0 of every episode, wrist camera, 360x640):
  real: the organisers' 90 recorded episodes (volume rc-real:/src = w3joe/reality-check-dataset@v3.0, original pixels)
  sim:  Track B's rc_sim_d2_safe_v1 (2,000 expert episodes, 70 % wide scene variation), gripper fully open at step 0
Protocol (Caliper): episode 51's frame is RESERVED (never used to pick anything); the other real episodes and the
simulator episodes are split by episode into fit / test. Features are simple image statistics, so the result can be
read (no network). Robustness: the same features after a JPEG round trip, brightness / contrast change and blur,
because the stored frames are H.264 video while the runner sends JPEGs.

Experimental and read-only: it changes no policy code. Run from the repo root:
  modal run tracks/E_real_video/wrist_real_cue.py
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
REAL = modal.Volume.from_name("rc-real")
SIM = modal.Volume.from_name("rc-sim-data")
# Same recipe as tracks/F_flux (LeRobot 0.7.0 to read LeRobot v3 video datasets), so Modal reuses the built layers.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "ffmpeg")
    .run_commands(
        "pip install --index-url https://download.pytorch.org/whl/cu130 "
        "'torch==2.13.0+cu130' 'torchvision==0.28.0+cu130' 'numpy>=2.0,<2.3'",
        "pip install --index-url https://download.pytorch.org/whl/cpu 'torchcodec==0.13.0+cpu'",
        "pip install 'lerobot[training,flux3,peft,diffusion] @ git+https://github.com/huggingface/lerobot@v0.7.0' "
        "'torch==2.13.0+cu130' 'torchvision==0.28.0+cu130' 'torchcodec==0.13.0+cpu' "
        "--extra-index-url https://download.pytorch.org/whl/cu130 --extra-index-url https://download.pytorch.org/whl/cpu",
        "pip install 'natten==0.21.7+torch2130cu130' --find-links https://whl.natten.org",
    )
    .pip_install("opencv-python-headless", "pillow")
)
app = modal.App("rc-wrist-real-cue")
WRIST = "observation.images.wrist"


def features(img) -> dict:
    """img: HxWx3 uint8 RGB. Plain statistics; every one is a number a person can check on a picture."""
    import cv2
    import numpy as np

    f = img.astype(np.float32)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
    ycc = cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb).astype(np.float32)
    blur = cv2.GaussianBlur(gray, (0, 0), 1.5)
    hp = gray - blur                                         # fine detail + sensor noise
    gx, gy = cv2.Sobel(blur, cv2.CV_32F, 1, 0), cv2.Sobel(blur, cv2.CV_32F, 0, 1)
    grad = np.hypot(gx, gy)
    flat = grad < np.percentile(grad, 40)                    # the smoothest 40 % of the picture
    cb_hp = ycc[..., 2] - cv2.GaussianBlur(ycc[..., 2], (0, 0), 1.5)
    cr_hp = ycc[..., 1] - cv2.GaussianBlur(ycc[..., 1], (0, 0), 1.5)
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    h, w = gray.shape
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.hypot((yy - h / 2) / (h / 2), (xx - w / 2) / (w / 2))
    centre, corner = gray[r < 0.4].mean(), gray[r > 1.1].mean()
    return {
        "noise_flat": float(1.4826 * np.median(np.abs(hp[flat] - np.median(hp[flat])))),  # luma noise in flat areas
        "chroma_noise": float(0.5 * (cb_hp[flat].std() + cr_hp[flat].std())),
        "lap_var": float(lap.var()),                         # overall sharpness
        "edge_p95": float(np.percentile(grad, 95)),
        "mean_r": float(f[..., 0].mean()), "mean_g": float(f[..., 1].mean()), "mean_b": float(f[..., 2].mean()),
        "std_gray": float(gray.std()),
        "sat_mean": float(hsv[..., 1].mean()), "sat_p95": float(np.percentile(hsv[..., 1], 95)),
        "val_p01": float(np.percentile(gray, 1)), "val_p99": float(np.percentile(gray, 99)),
        "frac_black": float((gray < 8).mean()), "frac_white": float((gray > 247).mean()),
        "rb_ratio": float(f[..., 0].mean() / max(f[..., 2].mean(), 1.0)),
        "vignette": float(corner / max(centre, 1.0)),        # lens fall-off: corners darker than the centre
        "unique_grays": float(len(np.unique(gray.astype(np.uint8)))),
    }


def _variants(img):
    """The picture as stored, and after changes a different runner / camera setting could make."""
    import cv2
    import numpy as np

    out = {"as_stored": img}
    for q in (90, 70):
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
        out[f"jpeg{q}"] = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    out["bright+20%"] = np.clip(img.astype(np.float32) * 1.2, 0, 255).astype(np.uint8)
    out["bright-20%"] = np.clip(img.astype(np.float32) * 0.8, 0, 255).astype(np.uint8)
    out["blur1"] = cv2.GaussianBlur(img, (0, 0), 1.0)
    return out


@app.function(image=image, volumes={"/real": REAL, "/sim": SIM}, cpu=8, memory=32768, timeout=3600)
def run(n_sim: int = 300, seed: int = 0, sim_name: str = "rc_sim_d2_safe_v1") -> dict:
    import random

    import numpy as np
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    t0 = time.time()

    def frame0(root: str, name: str, episodes: list[int] | None):
        ds = LeRobotDataset(f"local/{name}", root=root)
        starts = [int(x) for x in ds.meta.episodes["dataset_from_index"]]
        eps = list(range(len(starts))) if episodes is None else episodes
        out = []
        for e in eps:
            it = ds[starts[e]]
            img = (it[WRIST].clamp(0, 1) * 255).round().byte().permute(1, 2, 0).numpy()
            out.append((e, img, float(it["observation.state"].reshape(-1)[-1])))
        return out, len(starts)

    real, n_real = frame0("/real/src", "rc_real_src", None)
    random.seed(seed)
    sim_meta = LeRobotDataset("local/sim", root=f"/sim/{sim_name}")
    n_sim_total = len(sim_meta.meta.episodes["dataset_from_index"])
    sim_eps = sorted(random.sample(range(n_sim_total), min(n_sim, n_sim_total)))
    sim, _ = frame0(f"/sim/{sim_name}", "sim", sim_eps)
    print(f"loaded {len(real)} real and {len(sim)} sim frame-0 wrist pictures in {time.time() - t0:.0f} s", flush=True)

    grips = {e: g for e, _, g in real}
    ep51 = [e for e, g in grips.items() if g > 0.95]          # the start the gripper rule misses (reads 1.00)
    res: dict = {"n_real": len(real), "n_sim": len(sim), "real_gripper_at_0": {
        "reads_0.80": sum(1 for g in grips.values() if 0.75 < g < 0.85), "reads_1.00_episodes": ep51},
        "sim_gripper_at_0": [round(min(g for _, _, g in sim), 3), round(max(g for _, _, g in sim), 3)]}

    names = list(features(real[0][1]).keys())
    F = {"real": {e: {v: features(im) for v, im in _variants(img).items()} for e, img, _ in real},
         "sim": {e: {v: features(im) for v, im in _variants(img).items()} for e, img, _ in sim}}

    # split by episode; the reserved real episode(s) take no part in choosing anything
    real_ids = [e for e in F["real"] if e not in ep51]
    sim_ids = list(F["sim"])
    random.shuffle(real_ids); random.shuffle(sim_ids)
    fit_r, test_r = real_ids[: len(real_ids) * 2 // 3], real_ids[len(real_ids) * 2 // 3:]
    fit_s, test_s = sim_ids[: len(sim_ids) * 2 // 3], sim_ids[len(sim_ids) * 2 // 3:]

    def col(kind, ids, name, variant="as_stored"):
        return np.array([F[kind][e][variant][name] for e in ids])

    # 1. one-number cues: a threshold placed midway between the classes on the FIT episodes
    table = []
    for n in names:
        a, b = col("real", fit_r, n), col("sim", fit_s, n)
        lo_r, hi_r, lo_s, hi_s = a.min(), a.max(), b.min(), b.max()
        if hi_s < lo_r:
            thr, real_above = (hi_s + lo_r) / 2, True
        elif hi_r < lo_s:
            thr, real_above = (hi_r + lo_s) / 2, False
        else:
            thr, real_above = None, None
        row = {"feature": n, "fit_real": [round(float(lo_r), 3), round(float(hi_r), 3)],
               "fit_sim": [round(float(lo_s), 3), round(float(hi_s), 3)], "separates_fit": thr is not None}
        if thr is not None:
            gap = (lo_r - hi_s) if real_above else (lo_s - hi_r)
            spread = max(a.std(), b.std(), 1e-9)
            row.update(threshold=round(float(thr), 4), real_is="above" if real_above else "below",
                       gap_in_sd=round(float(gap / spread), 2))

            def is_real(x):
                return (x > thr) if real_above else (x < thr)

            row["test"] = {v: {"real_right": int(is_real(col("real", test_r, n, v)).sum()), "real_n": len(test_r),
                               "sim_right": int((~is_real(col("sim", test_s, n, v))).sum()), "sim_n": len(test_s),
                               "reserved_ep_called_real": [bool(is_real(F["real"][e][v][n])) for e in ep51]}
                           for v in F["real"][real_ids[0]]}
        table.append(row)
    res["single_cues"] = sorted(table, key=lambda r: -r.get("gap_in_sd", -1))

    # 2. a small linear rule on standardised features (logistic regression, plain gradient descent)
    X = np.array([[F[k][e]["as_stored"][n] for n in names] for k, ids in (("real", fit_r), ("sim", fit_s)) for e in ids])
    y = np.array([1] * len(fit_r) + [0] * len(fit_s), dtype=np.float64)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    wgt, bias = np.zeros(Z.shape[1]), 0.0
    for _ in range(3000):
        p = 1 / (1 + np.exp(-(Z @ wgt + bias)))
        wgt -= 0.1 * (Z.T @ (p - y) / len(y) + 1e-3 * wgt)
        bias -= 0.1 * float((p - y).mean())

    def score(kind, e, v):
        x = (np.array([F[kind][e][v][n] for n in names]) - mu) / sd
        return float(x @ wgt + bias)

    lin = {}
    for v in F["real"][real_ids[0]]:
        sr = np.array([score("real", e, v) for e in test_r]); ss = np.array([score("sim", e, v) for e in test_s])
        lin[v] = {"real_right": int((sr > 0).sum()), "real_n": len(sr), "sim_right": int((ss < 0).sum()),
                  "sim_n": len(ss), "real_min_score": round(float(sr.min()), 2), "sim_max_score": round(float(ss.max()), 2),
                  "reserved_ep_score": [round(score("real", e, v), 2) for e in ep51]}
    res["linear_rule"] = {"test": lin, "largest_weights": sorted(
        [(n, round(float(w_), 2)) for n, w_ in zip(names, wgt)], key=lambda t: -abs(t[1]))[:6]}
    res["split"] = {"fit_real": len(fit_r), "test_real": len(test_r), "fit_sim": len(fit_s), "test_sim": len(test_s),
                    "reserved_real": ep51, "sim_set": sim_name, "sim_episodes_total": n_sim_total}
    res["wall_s"] = round(time.time() - t0, 1)
    print("RESULT " + json.dumps(res), flush=True)
    return res


# ------------------------------------------------------------------------------------------------ frozen rule
# Review on #50 (Caliper, research-grounded): `run` refits the rule whenever n_sim changes and counts errors at score 0.
# For the decision on the fallback, FREEZE the pilot rule (seed 0, 300 simulator starts: feature order, means, scales,
# weights, intercept) and its operating cutoff (score > 4), then count false-real calls only on simulator starts the
# pilot never saw, and on pictures rendered fresh and JPEG-encoded by the engine itself (what the policy receives).
CUTOFF = 4.0
VAL_P01_THR = 31.0   # the pilot's single-cue threshold (fit real 37-52, fit sim 9-25)


def _pilot_split(n_real_ids: list[int], n_sim_total: int, seed: int = 0, n_sim: int = 300):
    """Exactly the pilot's draws (same calls to `random` in the same order as `run`)."""
    import random

    random.seed(seed)
    sim_eps = sorted(random.sample(range(n_sim_total), min(n_sim, n_sim_total)))
    real_ids = list(n_real_ids)
    sim_ids = list(sim_eps)
    random.shuffle(real_ids); random.shuffle(sim_ids)
    return (real_ids[: len(real_ids) * 2 // 3], real_ids[len(real_ids) * 2 // 3:],
            sim_ids[: len(sim_ids) * 2 // 3], sim_ids[len(sim_ids) * 2 // 3:], sim_eps)


@app.function(image=image, volumes={"/real": REAL, "/sim": SIM}, cpu=8, memory=32768, timeout=3600)
def frozen(sim_name: str = "rc_sim_d2_safe_v1") -> dict:
    import numpy as np
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    t0 = time.time()

    def frame0(root: str, name: str):
        ds = LeRobotDataset(f"local/{name}", root=root)
        starts = [int(x) for x in ds.meta.episodes["dataset_from_index"]]
        out = {}
        for e, st in enumerate(starts):
            it = ds[st]
            img = (it[WRIST].clamp(0, 1) * 255).round().byte().permute(1, 2, 0).numpy()
            out[e] = ({v: features(im) for v, im in _variants(img).items()}, float(it["observation.state"].reshape(-1)[-1]))
        return out

    real = frame0("/real/src", "rc_real_src")
    sim = frame0(f"/sim/{sim_name}", "sim")
    print(f"features for {len(real)} real and {len(sim)} sim starts in {time.time() - t0:.0f} s", flush=True)
    names = list(next(iter(real.values()))[0]["as_stored"].keys())
    variants = list(next(iter(real.values()))[0].keys())
    ep51 = [e for e, (_, g) in real.items() if g > 0.95]
    fit_r, test_r, fit_s, test_s, pilot_sim = _pilot_split([e for e in real if e not in ep51], len(sim))

    def vec(kind, e, v="as_stored"):
        d = (real if kind == "real" else sim)[e][0][v]
        return np.array([d[n] for n in names])

    X = np.array([vec("real", e) for e in fit_r] + [vec("sim", e) for e in fit_s])
    y = np.array([1] * len(fit_r) + [0] * len(fit_s), dtype=np.float64)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    wgt, bias = np.zeros(Z.shape[1]), 0.0
    for _ in range(3000):
        p = 1 / (1 + np.exp(-(Z @ wgt + bias)))
        wgt -= 0.1 * (Z.T @ (p - y) / len(y) + 1e-3 * wgt)
        bias -= 0.1 * float((p - y).mean())
    rule = {"names": names, "mean": mu.tolist(), "scale": sd.tolist(), "weights": wgt.tolist(), "intercept": bias,
            "cutoff": CUTOFF, "val_p01_threshold": VAL_P01_THR, "fit": {"real": len(fit_r), "sim": len(fit_s)},
            "pilot_top_weights": sorted([(n, round(float(w_), 2)) for n, w_ in zip(names, wgt)],
                                        key=lambda t: -abs(t[1]))[:6]}

    def score(x):
        return float(((np.asarray(x) - mu) / sd) @ wgt + bias)

    unused = [e for e in sim if e not in set(pilot_sim)]
    res: dict = {"rule": rule, "unused_sim_starts": len(unused), "pilot_sim_starts": len(pilot_sim),
                 "real_test": len(test_r), "reserved_real": ep51, "by_variant": {}}
    for v in variants:
        ss = np.array([score(vec("sim", e, v)) for e in unused])
        sr = np.array([score(vec("real", e, v)) for e in test_r])
        sall = np.array([score(vec("real", e, v)) for e in fit_r + test_r])
        p01_s = np.array([sim[e][0][v]["val_p01"] for e in unused])
        p01_r = np.array([real[e][0][v]["val_p01"] for e in test_r])
        res["by_variant"][v] = {
            "sim_false_real_at_cutoff4": int((ss > CUTOFF).sum()), "sim_false_real_at_0": int((ss > 0).sum()),
            "sim_worst_score": round(float(ss.max()), 2), "sim_p999_score": round(float(np.quantile(ss, 0.999)), 2),
            "real_test_called_real_at_cutoff4": int((sr > CUTOFF).sum()), "real_test_lowest_score": round(float(sr.min()), 2),
            "real_all89_called_real_at_cutoff4": int((sall > CUTOFF).sum()),
            "reserved_ep_scores": [round(score(vec("real", e, v)), 2) for e in ep51],
            "val_p01": {"sim_false_real": int((p01_s > VAL_P01_THR).sum()), "sim_highest": float(p01_s.max()),
                        "real_test_called_real": int((p01_r > VAL_P01_THR).sum()), "real_test_lowest": float(p01_r.min()),
                        "reserved_ep": [real[e][0][v]["val_p01"] for e in ep51]},
        }
    res["wall_s"] = round(time.time() - t0, 1)
    print("RESULT " + json.dumps(res), flush=True)
    return res


# Fresh simulator starts rendered now and JPEG-encoded by the engine's own encoder at its default quality (90): the
# exact bytes a policy receives at step 0. Profiles: "public" and the team's wide profile (tracks/beta/vary.json
# wide_profile, the stand-in for the organisers' private eval profile; installed in-process as "eval").
ROOT = HERE.parents[1] if len(HERE.parents) > 1 else HERE
ENGINE = ROOT / "reality-check-contestant-pack" / "reality-check-practice" / "engine" / "rc_engine"
engine_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libegl1", "libgl1", "libglvnd0", "libgles2", "libosmesa6")
    .pip_install("mujoco==4.0.1", "numpy==2.4.6", "pillow==13.0.0", "opencv-python-headless")
    .env({"MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl"})
    .add_local_dir(ENGINE, "/eng/rc_engine", copy=True, ignore=["**/__pycache__"])
    .add_local_file(ROOT / "tracks" / "beta" / "vary.json", "/eng/vary.json", copy=True)
)


@app.function(image=engine_image, gpu=["T4", "L4", "A10G"], cpu=4, memory=16384, timeout=3600)
def native(rule: dict, n: int = 150, seed0: int = 7_700_000) -> dict:
    import base64
    import io
    import sys

    import numpy as np
    from PIL import Image

    sys.path.insert(0, "/eng")
    from rc_engine.schema import encode_policy_images
    from rc_engine.tasks import variation
    from rc_engine.tasks.tabletop import TabletopEnv

    variation._EVAL = variation.Profile.from_json(json.loads(Path("/eng/vary.json").read_text())["wide_profile"])  # noqa: SLF001
    mu, sd, wgt = (np.array(rule[k]) for k in ("mean", "scale", "weights"))
    bias = float(rule["intercept"])
    names = rule["names"]
    t0 = time.time()
    out: dict = {"jpeg_quality": 90, "n_per_cell": n, "cells": {}}
    for task in ("bolt_to_tray", "bolt_and_nut_to_fixture"):
        env = TabletopEnv(task)
        for prof in ("public", "eval"):
            sc, p01, grip = [], [], []
            for i in range(n):
                raw = env.reset(seed0 + i, options={"profile": prof})
                b64 = encode_policy_images(raw.images, 90)["wrist"]
                img = np.asarray(Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB"))
                if img.shape[:2] != (360, 640):
                    raise ValueError(f"unexpected wrist picture size {img.shape}")
                f = features(img)
                sc.append(float(((np.array([f[k] for k in names]) - mu) / sd) @ wgt + bias))
                p01.append(f["val_p01"]); grip.append(float(raw.gripper))
            sc, p01 = np.array(sc), np.array(p01)
            out["cells"][f"{task}/{'wide' if prof == 'eval' else 'public'}"] = {
                "n": n, "false_real_at_cutoff4": int((sc > rule["cutoff"]).sum()), "false_real_at_0": int((sc > 0).sum()),
                "worst_score": round(float(sc.max()), 2), "median_score": round(float(np.median(sc)), 2),
                "val_p01_false_real": int((p01 > rule["val_p01_threshold"]).sum()), "val_p01_highest": float(p01.max()),
                "gripper_at_0": [round(min(grip), 3), round(max(grip), 3)]}
            print(task, prof, out["cells"][f"{task}/{'wide' if prof == 'eval' else 'public'}"], flush=True)
    out["wall_s"] = round(time.time() - t0, 1)
    print("RESULT " + json.dumps(out), flush=True)
    return out


@app.local_entrypoint()
def frozen_main(n_native: int = 150):
    res = frozen.remote()
    (HERE / "wrist_real_cue_frozen.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "rule"}, indent=1))
    print("pilot top weights:", res["rule"]["pilot_top_weights"])
    nat = native.remote(res["rule"], n_native)
    (HERE / "wrist_real_cue_native.json").write_text(json.dumps(nat, indent=1))
    print(json.dumps(nat, indent=1))


@app.local_entrypoint()
def native_main(n_native: int = 150):
    """Only the native-JPEG check, with the frozen rule saved by frozen_main."""
    rule = json.loads((HERE / "wrist_real_cue_frozen.json").read_text())["rule"]
    nat = native.remote(rule, n_native)
    (HERE / "wrist_real_cue_native.json").write_text(json.dumps(nat, indent=1))
    print(json.dumps(nat, indent=1))


@app.local_entrypoint()
def main(n_sim: int = 300, seed: int = 0, sim_name: str = "rc_sim_d2_safe_v1"):
    res = run.remote(n_sim, seed, sim_name)
    out = HERE / "wrist_real_cue_result.json"
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "single_cues"}, indent=1))
    for r in res["single_cues"][:8]:
        print(json.dumps(r))
