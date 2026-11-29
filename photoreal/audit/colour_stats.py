"""Median colour of table, fixture and robot: real frames vs the organisers' MuJoCo render (seed 0 lighting).

Masks come from the sim segmentation at the nominal poses, eroded 6 px so small misalignments do not mix
regions; only pixels where the real cyan mask agrees are used for the fixture.
"""
import json
import sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import cv2  # noqa: E402
from common import *  # noqa: E402,F403
from fixture_masks import fixture_mask  # noqa: E402

s = Sim()
picks = [(ep, f) for ep in range(59, 90, 3) for f in (0,)]
acc = {c: {k: {"real": [], "sim": []} for k in ("table", "fixture", "robot")} for c in ("left", "right", "wrist")}
for ep, f in picks:
    st = states(ep)
    s.set_state(st[f])
    for cam in ("left", "right", "wrist"):
        real = frames(ep, cam, [f])[0]
        sim = s.rgb(cam)
        lab = s.segment(cam)
        fx = fixture_mask(real)
        for k, v in (("robot", 1), ("fixture", 2), ("table", 3)):
            m = cv2.erode((lab == v).astype(np.uint8), np.ones((13, 13))) > 0
            if k == "fixture":
                m &= fx > 0
            if k == "table":
                m &= cv2.dilate(fx, np.ones((25, 25))) == 0
            if m.sum() < 200:
                continue
            acc[cam][k]["real"].append(np.median(real[m], 0))
            acc[cam][k]["sim"].append(np.median(sim[m], 0))
out = {}
for cam, d in acc.items():
    for k, v in d.items():
        if not v["real"]:
            continue
        r, si = np.median(v["real"], 0), np.median(v["sim"], 0)
        out[f"{cam}/{k}"] = {"real_rgb": r.round(1).tolist(), "sim_rgb": si.round(1).tolist(), "n": len(v["real"])}
        print(f"{cam:6s} {k:8s} real {r.round(0)}  organisers' sim {si.round(0)}  sim-real {(si - r).round(0)}")
(TMP / "colour_stats.json").write_text(json.dumps(out, indent=1))
