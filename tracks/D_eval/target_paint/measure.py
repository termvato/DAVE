import base64
import hashlib
from io import BytesIO
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image
from rc_engine.tasks.tabletop import TableTask, TabletopEnv
from rcpolicy.segnet import Segmenter
from residual import residual
from semantic import paint


def jpeg_rgb(raw):
    im = Image.fromarray(raw)
    buf = BytesIO()
    im.save(buf, format="JPEG", quality=90)
    return np.asarray(Image.open(BytesIO(buf.getvalue())).convert("RGB")).copy()


def perturb_live(raw_frames, seed):
    from vary import PRESETS, Wire

    settings = {key: PRESETS["realistic"][key] for key in ("gain", "pixel", "jpeg")}
    wire = Wire(settings, seed)
    payload = {"images": {}, "proprio": {}}
    for cam, frame in raw_frames.items():
        buf = BytesIO()
        Image.fromarray(frame).save(buf, format="JPEG", quality=90)
        payload["images"][cam] = base64.b64encode(buf.getvalue()).decode()
    wire.observation(payload)
    return {
        cam: np.asarray(Image.open(BytesIO(base64.b64decode(img))).convert("RGB")).copy()
        for cam, img in payload["images"].items()
    }


def gen_truth(env, data, cam, width, height):
    r = env._renderer(width, height)
    r.update_scene(data, camera=cam)
    r.enable_segmentation_rendering()
    try:
        frame = r.render().copy()
    finally:
        r.disable_segmentation_rendering()
    is_geom = frame[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
    return {
        p: np.isin(frame[:, :, 0], [g for g, owner in env._geom_part.items() if owner == p]) & is_geom
        for p in env.part_body
    }


def hit(pred, truth, name):
    if pred is None:
        return {"pred": None, "ok": False}
    score, area, cam, mask = pred
    visible = truth[cam]
    overlaps = {n: int((mask & m).sum()) for n, m in visible.items()}
    best = max(overlaps, key=overlaps.get)
    iou = overlaps[name] / max(1, int((mask | visible[name]).sum()))
    return {
        "pred": best if overlaps[best] else None,
        "ok": (best == name and iou >= 0.1),
        "cam": cam,
        "iou": round(iou, 4),
        "score": round(score, 3),
        "pixels": area,
    }


def run_case(specs, seeds):
    weights = Path("/weights")
    side = weights / "segnet_side.safetensors"
    net = Segmenter(str(side if side.exists() else weights / "segnet.safetensors"))
    out = []
    for spec in specs:
        env = TabletopEnv(TableTask.from_json(spec))
        try:
            for seed in seeds:
                obs = env.reset(seed, options={"profile": "public"})
                goal_images = env.episode_goal.frames()
                views = {}
                raw = {}
                rgb = {}
                current_truth = {}
                future_truth = {}
                digest = hashlib.sha256()
                for cam in ("left", "right"):
                    a = jpeg_rgb(obs.images[cam])
                    b = jpeg_rgb(goal_images[cam])
                    raw[cam] = a
                    rgb[cam] = (a, b)
                    digest.update(a.tobytes())
                    views[cam] = (
                        net(a),
                        net(b),
                        np.max(np.abs(a.astype("int16") - b.astype("int16")), axis=-1) > 15,
                    )
                prompt = spec["instructions"][0]
                move, dest = paint(views, prompt)
                # Evaluation labels are only rendered after prediction. They never enter roles.paint.
                for cam in ("left", "right"):
                    h, w = raw[cam].shape[:2]
                    current_truth[cam] = gen_truth(env, env.data, cam, w, h)
                    future_truth[cam] = gen_truth(env, env._goal_data, cam, w, h)
                target = spec["goals"][0]
                name = target["part"]
                gt_dest = current_truth if "on" in target else future_truth
                dest_name = target.get("on", name)
                row = {
                    "task": spec["task_id"],
                    "seed": seed,
                    "prompt": prompt,
                    "scene": digest.hexdigest()[:14],
                    "move": hit(move, current_truth, name),
                    "dest": hit(dest, gt_dest, dest_name),
                    "weight": side.name if side.exists() else "segnet.safetensors",
                    "truth": [name, dest_name],
                }
                r0, r1 = residual(rgb, "on" in target)
                blank0, blank1 = residual({k: (v[0], v[0]) for k, v in rgb.items()}, "on" in target)
                row["residual_move"] = hit(r0, current_truth, name)
                row["residual_dest"] = hit(r1, gt_dest, dest_name)
                row["blank_null"] = blank0 is None and blank1 is None
                noisy = perturb_live(obs.images, seed)
                changed = {cam: (noisy[cam], b) for cam, (a, b) in rgb.items()}
                unchanged = {cam: (noisy[cam], a) for cam, (a, b) in rgb.items()}
                n0, n1 = residual(changed, "on" in target)
                null0, null1 = residual(unchanged, "on" in target)
                row["noisy_move"] = hit(n0, current_truth, name)
                row["noisy_dest"] = hit(n1, gt_dest, dest_name)
                row["noisy_null_source"] = null0 is None
                row["noisy_null_dest"] = null1 is None
                if "on" in target:
                    opposite = (
                        prompt.replace("smaller", "@")
                        .replace("larger", "smaller")
                        .replace("@", "larger")
                    )
                    other = "extra" if dest_name == "base" else "base"
                    _, flipped = paint(views, opposite)
                    row["text_flip_fixed_goal"] = hit(flipped, current_truth, other)
                out.append(row)
                print(spec["task_id"], seed, row["move"], row["dest"], flush=True)
        finally:
            env.close()
    return out
