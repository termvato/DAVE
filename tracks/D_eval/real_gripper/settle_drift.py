"""How far the simulated arm's joint reading moves if the engine settles for more (or fewer) physics steps than the
40 it runs at reset. Plain organisers' engine in process, rendering off, public task bolt_to_tray, one seed."""
import sys

import numpy as np

sys.path.insert(0, sys.argv[1])
import mujoco  # noqa: E402
from rc_engine.tasks import builtin_catalog  # noqa: E402

SIM_START_Q = np.array([-2.9320279878138145, -1.2789594204432009, -2.0761594414730618, -1.3655259247614349, 1.5704740055981032, 0.615173306957949])
env = builtin_catalog().make("bolt_to_tray")
env.render = False
env.configure_episode("three_view", 1200, None)
raw = env.reset(7)
q0 = np.asarray(raw.joint_pos, float)
print("physics timestep", env.model.opt.timestep, "s; first reading minus the patch's constant:", float(np.max(np.abs(q0 - SIM_START_Q))))
print("first velocity (max abs):", float(np.max(np.abs(np.asarray(raw.joint_vel, float)))))
m, d = env.model, env.data
done = 0
for n in (10, 20, 40, 80, 160, 400, 1000, 2500, 5000):
    for _ in range(n - done):
        mujoco.mj_step(m, d)
    done = n
    q = np.array(d.qpos[:6])
    print(f"  after {n:5d} more physics steps ({n * m.opt.timestep:.2f} s): largest joint change {np.max(np.abs(q - q0)):.2e} rad, "
          f"largest velocity {np.max(np.abs(d.qvel[:6])):.2e} rad/s")
