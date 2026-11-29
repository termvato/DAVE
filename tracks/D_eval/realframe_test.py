"""Real-frame test of Track C's perception on the organisers' REAL episodes (w3joe/reality-check-dataset v3.0).

For each real episode, the wrist frame at a few early steps (arm at or near home, gripper open), with the camera pose
from forward kinematics of the recorded joints: fit the fixture (cyan silhouette, C's fit_fixture), run C's segnet,
split part instances and estimate their table positions. Reports per frame: fixture found / IoU / offset from the
nominal pose (the real fixture stands at nominal), number and classes of parts, plausible positions. Saves overlays.

  env -u PYTHONPATH .venv/bin/python tracks/D_eval/realframe_test.py [--build DIR] [--frames 0,40] [--max-eps 90]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", default="/home/termvato/VatoLabs/rc-trackC/tracks/C_code_policy/build")
    ap.add_argument("--data", default=str(ROOT / "data" / "reality-check-dataset"))
    ap.add_argument("--frames", default="0")
    ap.add_argument("--max-eps", type=int, default=90)
    ap.add_argument("--out", default=str(ROOT / "tracks" / "D_eval" / "results" / "realframe"))
    a = ap.parse_args()
    sys.path.insert(0, str(Path(a.build) / "repo"))
    from rcpolicy import geometry as G
    from rcpolicy import perception as P
    from rcpolicy.robot import Robot
    from rcpolicy.segnet import Segmenter
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    robot = Robot(str(Path(a.build) / "weights" / "assets"))
    seg = Segmenter(str(Path(a.build) / "weights" / "segnet.safetensors"))
    ds = LeRobotDataset("w3joe/reality-check-dataset", root=a.data, video_backend="pyav")
    eps = ds.meta.episodes
    prov = {p["episode_index"]: p for p in json.loads((Path(a.data) / "conversion_provenance.json").read_text())}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    frames = [int(x) for x in a.frames.split(",")]
    for e in range(min(a.max_eps, ds.meta.total_episodes)):
        lo, hi = int(eps[e]["dataset_from_index"]), int(eps[e]["dataset_to_index"])
        for f in frames:
            if lo + f >= hi:
                continue
            it = ds[lo + f]
            img = (it["observation.images.wrist"].permute(1, 2, 0).numpy() * 255).round().clip(0, 255).astype(np.uint8)
            q = it["observation.state"].numpy()[:6].astype(np.float64)
            cp, cR = robot.wrist_cam(q)
            K = robot.K_wrist
            lab = seg(img)
            fixture, iou = P.fit_fixture(img, K, cp, cR, valid=(lab != 2).astype(np.uint8))
            cyan_px = int(P.cyan_mask(img).sum())
            insts = P.part_instances(lab)
            parts = []
            for inst in insts:
                try:
                    st = P.estimate_part(inst, K, cp, cR, fixture or G.NOMINAL)
                except Exception:  # noqa: BLE001
                    st = None
                if st is not None:
                    parts.append({"cls": inst["cls"], "px": inst["px"], "purity": round(inst["purity"], 2),
                                  "xy": [round(float(st.pos[0]), 3), round(float(st.pos[1]), 3)]})
            off = None
            if fixture is not None:
                off = {"dx_mm": round((fixture[0] - G.NOMINAL[0]) * 1000, 1),
                       "dy_mm": round((fixture[1] - G.NOMINAL[1]) * 1000, 1),
                       "dyaw_deg": round(math.degrees(fixture[2] - G.NOMINAL[2]), 1)}
            row = {"ep": e, "frame": f, "task": prov[e]["task_id"], "kind": prov[e]["source_kind"],
                   "cyan_px": cyan_px, "fixture_iou": round(float(iou), 3), "fixture_offset": off,
                   "n_parts": len(parts), "parts": parts,
                   "label_px": {int(k): int(v) for k, v in zip(*np.unique(lab, return_counts=True))}}
            rows.append(row)
            if e % 10 == 0:
                over = img.copy()
                if fixture is not None:
                    r = P.render_fixture(fixture, K, cp, cR, 1.0).astype(bool)
                    over[r] = (0.5 * over[r] + 0.5 * np.array([255, 0, 0])).astype(np.uint8)
                partm = lab >= P.CLASS_OFFSET
                over[partm] = (0.4 * over[partm] + 0.6 * np.array([0, 255, 0])).astype(np.uint8)
                cv2.imwrite(str(out / f"ep{e:02d}_f{f}.jpg"), cv2.cvtColor(np.concatenate([img, over], 1),
                                                                         cv2.COLOR_RGB2BGR))
            print(e, f, row["task"], "iou", row["fixture_iou"], "off", off, "parts",
                  [(p["cls"], p["xy"]) for p in parts], flush=True)
    (out / "rows.json").write_text(json.dumps(rows, indent=1))
    ious = [r["fixture_iou"] for r in rows]
    found = [r for r in rows if r["fixture_iou"] >= 0.6]
    offs = [r["fixture_offset"] for r in found if r["fixture_offset"]]
    summ = {"frames": len(rows), "fixture_iou_median": float(np.median(ious)) if ious else None,
            "fixture_found_iou>=0.6": len(found),
            "fixture_offset_median_mm": [float(np.median([abs(o["dx_mm"]) for o in offs])) if offs else None,
                                         float(np.median([abs(o["dy_mm"]) for o in offs])) if offs else None],
            "fixture_yaw_offset_median_deg": float(np.median([abs(o["dyaw_deg"]) for o in offs])) if offs else None,
            "frames_with_>=1_part": sum(1 for r in rows if r["n_parts"] >= 1),
            "parts_per_frame_median": float(np.median([r["n_parts"] for r in rows])) if rows else None,
            "class_counts": {}}
    for r in rows:
        for p in r["parts"]:
            summ["class_counts"][p["cls"]] = summ["class_counts"].get(p["cls"], 0) + 1
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
