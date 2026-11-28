"""Real frames: part blobs per frame raw / with the current xy window / with rcpolicy.plausible (C2).
  env -u PYTHONPATH .venv/bin/python dev/realframe_c2.py --out DIR [--frames 0] [--max-eps 90]"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
ROOT = Path("/home/termvato/VatoLabs/reality-check-hack")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segnet", default="/home/termvato/VatoLabs/rc-trackC/tracks/C_code_policy/build/weights/segnet.safetensors")
    ap.add_argument("--assets", default="/home/termvato/VatoLabs/rc-trackC/tracks/C_code_policy/build/weights/assets")
    ap.add_argument("--frames", default="0")
    ap.add_argument("--max-eps", type=int, default=90)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from rcpolicy import geometry as G
    from rcpolicy import perception as P
    from rcpolicy import plausible as PL
    from rcpolicy.robot import Robot
    from rcpolicy.segnet import Segmenter
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    robot = Robot(a.assets)
    if hasattr(robot, "set_real_camera"):
        robot.set_real_camera(True)  # the real arm: corrected wrist camera (as the policy does there)
    seg = Segmenter(a.segnet)
    data = ROOT / "data" / "reality-check-dataset"
    ds = LeRobotDataset("w3joe/reality-check-dataset", root=str(data), video_backend="pyav")
    eps = ds.meta.episodes
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for e in range(min(a.max_eps, ds.meta.total_episodes)):
        lo, hi = int(eps[e]["dataset_from_index"]), int(eps[e]["dataset_to_index"])
        for f in [int(x) for x in a.frames.split(",")]:
            if lo + f >= hi:
                continue
            it = ds[lo + f]
            img = (it["observation.images.wrist"].permute(1, 2, 0).numpy() * 255).round().clip(0, 255).astype(np.uint8)
            q = it["observation.state"].numpy()[:6].astype(np.float64)
            cp, cR = robot.wrist_cam(q)
            if e % 10 == 0:
                print("TCP", e, [round(float(v), 3) for v in robot.tcp(q)[0]], "cam", [round(float(v), 3) for v in cp])
            K = robot.K_wrist
            lab = seg(img)
            insts = P.part_instances(lab)
            nr = PL.robot_near(lab)
            fixture, _iou = P.fit_fixture(img, K, cp, cR, valid=(lab != 2).astype(np.uint8))
            fixture = fixture or G.NOMINAL
            win, keep, why = 0, [], {}
            for inst in insts:
                try:
                    st = P.estimate_part(inst, K, cp, cR, G.NOMINAL)
                except Exception:  # noqa: BLE001
                    st = None
                inwin = st is not None and 0.30 <= st.pos[0] <= 1.02 and -0.62 <= st.pos[1] <= 0.32
                win += inwin
                ok, r = PL.check(inst, K, cp, cR, fixture, nr)
                if ok and inwin:
                    keep.append((inst["cls"], inst["px"], [round(float(v), 3) for v in st.pos[:2]], r))
                else:
                    k = r.split(" ")[0] if not ok else "window"
                    why[k] = why.get(k, 0) + 1
            rows.append(dict(ep=e, f=f, raw=len(insts), window=int(win), kept=len(keep), parts=keep, why=why))
            print(e, f, "raw", len(insts), "window", win, "kept", len(keep), keep[:6], why, flush=True)
            if e % 10 == 0:
                over = img.copy()
                for inst in insts:
                    ok, _r = PL.check(inst, K, cp, cR, fixture, nr)
                    col = np.array([0, 255, 0]) if ok else np.array([255, 0, 0])
                    m = inst["mask"]
                    over[m] = (0.4 * over[m] + 0.6 * col).astype(np.uint8)
                cv2.imwrite(str(out / f"ep{e:02d}_f{f}.jpg"), cv2.cvtColor(np.concatenate([img, over], 1), cv2.COLOR_RGB2BGR))
    s = {k: float(np.median([r[k] for r in rows])) for k in ("raw", "window", "kept")}
    s["mean_kept"] = float(np.mean([r["kept"] for r in rows]))
    s["frames"] = len(rows)
    (out / "rows.json").write_text(json.dumps(rows, indent=1))
    print("SUMMARY", json.dumps(s))


if __name__ == "__main__":
    main()
