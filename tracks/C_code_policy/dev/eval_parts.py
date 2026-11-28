"""Refine-view part pose error vs truth (nut yaw mod 60, bolt axis/head, xy)."""
import sys, math
sys.path.insert(0, "dev")
import numpy as np, mujoco
import sim
from rcpolicy.robot import Robot, TABLE_Z
from rcpolicy import perception as P, views, geometry as G
from rcpolicy.segnet import Segmenter
task = sys.argv[1]; seeds = range(int(sys.argv[2]), int(sys.argv[3]))
robot = Robot(str(sim.ASSETS)); sg = Segmenter(sys.argv[4] if len(sys.argv) > 4 else "data/segnet_v1.safetensors")
env = sim.make(task)
for s in seeds:
    env.reset(s); t = sim.truth(env); d = env.data
    for name, v in t["parts"].items():
        if name.startswith("clutter"):
            continue
        pid = v["part_id"]
        cam = np.array([v["pos"][0], v["pos"][1], TABLE_Z + 0.28])
        p, R = views.tcp_for_cam(robot, cam)
        q, ok = robot.ik(p, R, views.survey_q(robot), iters=300)
        d.qpos[:6] = q; mujoco.mj_forward(env.model, d)
        img = env._grab(d, "wrist", (640, 360)); lab = sg(img)
        cp, cR = robot.wrist_cam(q)
        insts = P.part_instances(lab)
        uv = P.project(robot.K_wrist, cp, cR, v["pos"][None])[0]
        if not insts:
            print(s, name, "MISS"); continue
        b = min(insts, key=lambda i: np.linalg.norm(i["centroid"] - uv))
        st = P.estimate_part(dict(b, cls=pid), robot.K_wrist, cp, cR, t["fixture"])
        exy = 1000 * np.linalg.norm(st.pos[:2] - v["pos"][:2])
        if G.KIT[pid]["shape"] == "nut":
            yt = math.atan2(v["rot"][1, 0], v["rot"][0, 0]); yp = math.atan2(st.rot[1, 0], st.rot[0, 0])
            e = (yp - yt) % (math.pi / 3); e = min(e, math.pi / 3 - e)
            edge_t = abs(v["rot"][2, 2]) < 0.5
            print(s, name, f"xy {exy:.1f}mm yaw {math.degrees(e):.1f}deg edge truth {edge_t} pred {st.extra.get('on_edge', False)}")
        elif G.KIT[pid]["shape"] == "bolt":
            at, ap = v["rot"][:, 0], st.rot[:, 0]
            print(s, name, f"xy {exy:.1f}mm axis {math.degrees(math.acos(np.clip(at @ ap, -1, 1))):.0f}deg pose {st.extra.get('pose')} ztrue {at[2]:.2f}")
        else:
            print(s, name, f"xy {exy:.1f}mm")
