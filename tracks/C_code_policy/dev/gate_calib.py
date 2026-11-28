"""Colour-gate statistics on the first survey view, plain vs tinted: python dev/gate_calib.py SEGNET TASK... """
import os
import sys

sys.path.insert(0, "dev")
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

import sim  # noqa: E402
import run  # noqa: E402
from rcpolicy import perception as P, views  # noqa: E402
from rcpolicy.robot import Robot  # noqa: E402
from rcpolicy.segnet import Segmenter  # noqa: E402

robot = Robot(str(sim.ASSETS))
sg = Segmenter(sys.argv[1])
q = views.survey_q(robot)
for tint in ("0", "1"):
    os.environ["RCP_TINT"] = tint
    out = []
    for task in sys.argv[2:]:
        env = sim.make(task)
        run.install_tint(env)
        for s in range(6):
            env.reset(s)
            env.data.qpos[:6] = q
            mujoco.mj_forward(env.model, env.data)
            img = run.jpeg_roundtrip(env._grab(env.data, "wrist", (640, 360)))
            lab = sg(img)
            h = P.hsv(img)
            fx, pt = lab == 1, lab >= P.CLASS_OFFSET
            cyan = float(P.cyan_mask(img, h)[fx].mean()) if fx.sum() > 200 else 0.0
            grey = float(P.part_mask(img, h)[pt].mean()) if pt.sum() > 100 else 1.0
            out.append((cyan, grey))
    a = np.array(out)
    print("tint", tint, "cyan pcts", np.round(np.percentile(a[:, 0], [0, 5, 50, 95, 100]), 2),
          "grey pcts", np.round(np.percentile(a[:, 1], [0, 5, 50, 95, 100]), 2),
          "plain-gate rate", np.mean((a[:, 0] > P.GATE_CYAN) & (a[:, 1] > P.GATE_GREY)))
