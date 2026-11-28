"""Side-camera study (track MV): what do the left/right cameras see at the start pose, and does the wrist segnet
segment them?  Dumps per seed: true vs nominal side-camera pose, per-part GT pixel counts, segnet part pixels.

  python dev/side_study.py --task s_all_tray4 --seeds 0-3 --segnet ../../../rc-speedC/tracks/C_code_policy/data/segnet_v1.safetensors --dump /tmp/x
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sim  # noqa: E402
import seg  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from rcpolicy.segnet import Segmenter  # noqa: E402
from rcpolicy import sidecam  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="s_all_tray4")
    ap.add_argument("--seeds", default="0-3")
    ap.add_argument("--segnet", required=True)
    ap.add_argument("--dump", default="")
    args = ap.parse_args()
    from run import parse_seeds
    env = sim.make(args.task)
    segm = Segmenter(args.segnet)
    nom = sidecam.nominal_cams()
    for s in parse_seeds(args.seeds):
        raw = env.reset(s)
        d = env.data
        tr = sim.truth(env)
        names = list(env.part_body)
        rec = {"task": args.task, "seed": s}
        for c in ("left", "right"):
            cid = env.model.camera(c).id
            tp = d.cam_xpos[cid] - np.array([0, 0, sim.BASE_Z])
            tR = d.cam_xmat[cid].reshape(3, 3)
            npos, nR = nom[c]
            dang = np.degrees(np.arccos(np.clip((np.trace(nR.T @ tR) - 1) / 2, -1, 1)))
            img = raw.images[c]
            gt = seg.render_seg(env, c)
            lab = segm(img)
            parts = {}
            for i, n in enumerate(names):
                if n not in tr["parts"]:
                    continue
                m = gt == seg.PART0 + i
                if m.sum() == 0:
                    parts[n] = dict(gt_px=0)
                    continue
                pl = lab[m]
                parts[n] = dict(gt_px=int(m.sum()), seg_part_px=int((pl >= 3).sum()),
                                seg_cls=np.bincount(pl, minlength=11).tolist())
            rec[c] = dict(true_pos=np.round(tp, 4).tolist(), nom_pos=np.round(npos, 4).tolist(),
                          dpos_mm=round(1000 * float(np.linalg.norm(tp - npos)), 1), drot_deg=round(float(dang), 2),
                          seg_part_px_total=int((lab >= 3).sum()), parts=parts)
            if args.dump:
                Path(args.dump).mkdir(parents=True, exist_ok=True)
                col = (np.array([[0, 0, 0], [0, 200, 200], [120, 120, 120]] + [[255, 0, 0], [255, 128, 0], [255, 255, 0],
                                 [0, 255, 0], [0, 128, 255], [0, 0, 255], [255, 0, 255], [128, 0, 0]], np.uint8))[lab]
                cv2.imwrite(f"{args.dump}/{args.task}_{s}_{c}.jpg", np.concatenate([img, col], 1)[..., ::-1])
        print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
