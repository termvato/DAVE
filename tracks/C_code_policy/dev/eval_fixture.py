"""Fixture pose error on the survey dataset."""
from __future__ import annotations

import glob
import math
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sim  # noqa: E402
import numpy as np  # noqa: E402

from rcpolicy import perception as P  # noqa: E402
from rcpolicy.robot import Robot  # noqa: E402

robot = Robot(str(sim.ASSETS))
errs = []
for f in sorted(glob.glob(str(Path(__file__).resolve().parent.parent / "data/views/*.pkl"))):
    r = pickle.load(open(f, "rb"))
    q = r["survey_q"]
    cp, cR = robot.wrist_cam(q)
    valid = (r["survey_seg"] != 2).astype(np.uint8)  # robot pixels excluded (GT for now)
    t0 = time.time()
    pose, iou = P.fit_fixture(r["survey"], robot.K_wrist, cp, cR, valid)
    dt = time.time() - t0
    tx, ty, tyaw = r["truth"]["fixture"]
    e = (1000 * (pose[0] - tx), 1000 * (pose[1] - ty), math.degrees((pose[2] - tyaw + math.pi) % (2 * math.pi) - math.pi))
    errs.append(e)
    print(Path(f).stem, "iou %.3f" % iou, "err mm/deg %.1f %.1f %.2f" % e, "%.2fs" % dt, flush=True)
e = np.abs(np.array(errs))
print("median", np.median(e, 0).round(2), "p95", np.percentile(e, 95, 0).round(2), "max", e.max(0).round(2))
