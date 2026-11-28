"""E1: per-part size accuracy and pose error, Track C segmenter pipeline vs the keypoint detector, on held-out
labelled views from dev/gen_kp.py (survey views for type, hover views for pose with the true type given to the
segmenter path, as dev/eval_parts.py does).

  python dev/eval_kp.py --data data/kp_val --segnet data/segnet_v1.safetensors --kp data/kpnet.safetensors
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from rcpolicy import geometry as G
from rcpolicy import perception as P
from rcpolicy.kpnet import KIT_IDS, part_labels
from rcpolicy.robot import TABLE_Z, backproject_plane, project

TARGETS = set(G.TARGET_PARTS)


def kp_state(det, K, cp, cR):
    """3D centre, bolt head direction (xy unit) and nut yaw (base frame) from one detection."""
    c = backproject_plane(K, cp, cR, det["ctr"][None], TABLE_Z + det["z"])[0]
    out = {"pos": c}
    k = G.KIT.get(det["cls"], {})
    if k.get("shape") == "bolt":
        h = backproject_plane(K, cp, cR, det["head"][None], TABLE_Z + k["af"] / 2)[0]
        t = backproject_plane(K, cp, cR, det["tip"][None], TABLE_Z + k["d"] / 2)[0]
        d = (h - t)[:2]
        out["head_dir"] = d / (np.linalg.norm(d) + 1e-9)
    if k.get("shape") == "nut":
        a = det["yaw_img"]
        uv2 = np.stack([det["ctr"], det["ctr"] + 10 * np.array([math.cos(a), math.sin(a)])])
        pts = backproject_plane(K, cp, cR, uv2, TABLE_Z + det["z"])
        d = pts[1] - pts[0]
        out["yaw"] = math.atan2(d[1], d[0])
    return out


def yaw60(a, b):
    e = (a - b) % (math.pi / 3)
    return math.degrees(min(e, math.pi / 3 - e))


def ang(a, b):
    return math.degrees(math.acos(float(np.clip(a @ b, -1, 1))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/kp_val")
    ap.add_argument("--segnet", default="data/segnet_v1.safetensors")
    ap.add_argument("--kp", default="data/kpnet.safetensors")
    ap.add_argument("--thr", type=float, default=0.3)
    ap.add_argument("--only", default="")
    ap.add_argument("--max", type=int, default=100000)
    a = ap.parse_args()
    import sim
    from rcpolicy.robot import Robot
    K = Robot(str(sim.ASSETS)).K_wrist
    seg = kp = None
    if a.only != "kp":
        from rcpolicy.segnet import Segmenter
        seg = Segmenter(a.segnet)
    if a.only != "seg":
        from rcpolicy.kpnet import KPDetector
        kp = KPDetector(a.kp, thr=a.thr)
    stats = {m: defaultdict(list) for m in ("seg", "kp")}
    conf = {m: Counter() for m in ("seg", "kp")}
    nimg = 0
    for f in sorted(glob.glob(f"{a.data}/*.npz")):
        d = np.load(f)
        for i in range(len(d["img"])):
            kind = int(d["kind"][i])
            if kind not in (2, 3) or nimg >= a.max:
                continue
            nimg += 1
            img, inst = d["img"][i], d["inst"][i]
            cp, cR = d["cam_pos"][i].astype(float), d["cam_R"][i].astype(float)
            fx = tuple(float(v) for v in d["fixture"][i])
            counts = np.bincount(inst.ravel(), minlength=3 + 16)
            gts = []
            for k in range(16):
                pidx = int(d["pid"][i][k])
                if pidx < 0 or pidx >= len(KIT_IDS) or counts[3 + k] < 50:
                    continue
                pos, R = d["pos"][i][k].astype(float), d["rot"][i][k].astype(float)
                uv = project(K, cp, cR, pos[None])[0]
                if not (5 < uv[0] < 635 and 5 < uv[1] < 355):
                    continue
                gts.append((k, KIT_IDS[pidx], pos, R, uv))
            if not gts:
                continue
            if seg is not None:
                lab = seg(img)
                insts = P.part_instances(lab)
                if kind == 2:
                    insts = P.relabel_nuts(P.relabel_bolts(insts, K, cp, cR), K, cp, cR)
                for k, pid, pos, R, uv in gts:
                    gm = inst == 3 + k
                    best = max(insts, key=lambda b: (b["mask"] & gm).sum(), default=None)
                    if best is None or (best["mask"] & gm).sum() < 0.3 * gm.sum():
                        pred = "MISS"
                    else:
                        pred = best["cls"]
                    _rec(stats["seg"], conf["seg"], kind, pid, pred)
                    if pred == "MISS" or pid not in TARGETS:
                        continue
                    st = P.estimate_part(dict(best, cls=pid), K, cp, cR, fx)
                    if st is None:
                        continue
                    _pose_err(stats["seg"], pid, pos, R, st.pos, st.rot[:, 0], None, kind)
            if kp is not None:
                dets = kp(img)
                for k, pid, pos, R, uv in gts:
                    kk = G.KIT[pid]
                    best = min(dets, key=lambda e: np.linalg.norm(e["ctr"] - uv), default=None)
                    if best is None or np.linalg.norm(best["ctr"] - uv) > 25:
                        pred = "MISS"
                    else:
                        pred = best["cls"]
                    _rec(stats["kp"], conf["kp"], kind, pid, pred)
                    if pred == "MISS" or pid not in TARGETS:
                        continue
                    st = kp_state(dict(best, cls=pid), K, cp, cR)
                    _pose_err(stats["kp"], pid, pos, R, st["pos"], None, st, kind)
    print("images", nimg)
    summary = {}
    for m in ("seg", "kp"):
        s = stats[m]
        if not s:
            continue
        out = {}
        for key, v in sorted(s.items()):
            v = np.array(v, float)
            out[key] = (len(v), round(float(np.mean(v)), 3), round(float(np.median(v)), 2),
                        round(float(np.percentile(v, 90)), 2))
        summary[m] = out
        print(f"== {m}  (n, mean, median, p90)")
        for key, v in out.items():
            print(f"  {key:34s} {v}")
        print("  confusions (kind, true, pred) top:", conf[m].most_common(14))
    Path("data/eval_kp_last.json").write_text(json.dumps(summary, indent=1))


def _rec(s, conf, kind, pid, pred):
    tag = "survey" if kind == 2 else "hover"
    tgt = pid in TARGETS
    pred_t = pred in TARGETS
    if tgt:
        s[f"{tag}_target_correct"].append(pred == pid)
        s[f"{tag}_target_miss"].append(pred == "MISS")
        s[f"{tag}_target_wrong_size"].append(pred != pid and pred != "MISS")
    else:
        s[f"{tag}_clutter_called_target"].append(pred_t)
    if pred != pid and not (not tgt and not pred_t):
        conf[(tag, pid, pred)] += 1


def _pose_err(s, pid, pos, R, ppos, pax, kst, kind=3):
    k = G.KIT[pid]
    _c, _h, _t, pose, fn = part_labels(KIT_IDS.index(pid), pos, R)
    pname = {0: "lying/flat", 1: "standing/edge", 2: "leaning"}[pose]
    tag = "survey" if kind == 2 else "hover"
    s[f"{tag}_xy_mm_{k['shape']}"].append(1000 * np.linalg.norm(ppos[:2] - pos[:2]))
    s[f"{tag}_xy_mm_{k['shape']}_{pname}"].append(1000 * np.linalg.norm(ppos[:2] - pos[:2]))
    s[f"{tag}_z_mm_{k['shape']}"].append(1000 * abs(ppos[2] - pos[2]))
    if kind != 3:
        return
    if k["shape"] == "bolt" and pose == 0:
        gt = R[:2, 0] / (np.linalg.norm(R[:2, 0]) + 1e-9)
        if kst is not None:
            hd = kst["head_dir"]
        else:
            hd = pax[:2] / (np.linalg.norm(pax[:2]) + 1e-9)
        e = ang(gt, hd)
        s["hover_bolt_lying_dir_deg"].append(e)
        s["hover_bolt_lying_flip"].append(e > 90)
    if k["shape"] == "nut" and fn is not None:
        yt = math.atan2(fn[1], fn[0])
        yp = kst["yaw"] if kst is not None else math.atan2(pax[1], pax[0])
        s["hover_nut_yaw60_deg"].append(yaw60(yp, yt))


if __name__ == "__main__":
    main()
