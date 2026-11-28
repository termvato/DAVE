"""Generate wrist-view segmentation training data (image + per-pixel class) from the engine.

Classes: 0 bg, 1 fixture, 2 robot, 3.. part types (CLASSES below), 10 clutter.
Views per reset: survey (jittered), hover over a random part, the goal wrist view, the home view.

  python dev/gen_seg.py --workers 16 --per-worker 60 --out data/seg
"""
from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

CLASSES = ["bg", "fixture", "robot", "bolt_m16x50", "bolt_m24x70", "bolt_m30x100", "nut_m24", "nut_m30", "nut_m36",
           "washer_m33", "clutter"]


def worker(args):
    wid, n, out, seed0 = args
    import os
    os.environ.setdefault("MUJOCO_GL", "egl")
    import sim
    import seg
    import mujoco
    import numpy as np
    from rcpolicy.robot import Robot, HOME_Q, TABLE_Z
    from rcpolicy import views
    from rcpolicy.motion import topdown_R

    rng = np.random.default_rng(1000 + wid)
    robot = Robot(str(sim.ASSETS))
    qs = views.survey_q(robot)
    tasks = sim.all_tasks()
    envs = {}
    imgs, labs, kinds = [], [], []
    for i in range(n):
        task = tasks[(wid + i) % len(tasks)]
        env = envs.get(task) or envs.setdefault(task, sim.make(task))
        s = int(seed0 + wid * 10000 + i)
        n0 = len(imgs)
        try:
            _one(env, s, robot, qs, rng, imgs, labs, kinds)
        except Exception as exc:  # noqa: BLE001 - flaky EGL segmentation on some drivers: skip the sample
            print("skip", s, repr(exc)[:120], flush=True)
            del imgs[n0:], labs[n0:], kinds[n0:]
    if not imgs:
        return 0
    np.savez_compressed(Path(out) / f"seg_{seed0}_{wid:02d}.npz", img=np.stack(imgs), lab=np.stack(labs),
                        kind=np.array(kinds))
    return len(imgs)


def _one(env, s, robot, qs, rng, imgs, labs, kinds):
    import os
    import sim
    import seg
    import mujoco
    import numpy as np
    from rcpolicy.robot import HOME_Q, TABLE_Z
    from rcpolicy import views
    from rcpolicy.motion import topdown_R
    if True:
        raw = env.reset(s)
        if rng.random() < float(os.environ.get("RCP_COLOR_P", "0.6")):
            # colour randomisation far beyond the public tints: fixture, parts, table any hue
            import colorsys
            m = env.model

            def recolor(mat):
                try:
                    idx = m.material(mat).id
                except Exception:  # noqa: BLE001
                    return
                h, sat, v = rng.uniform(0, 1), rng.uniform(0.0, 0.9), rng.uniform(0.25, 1.0)
                m.mat_rgba[idx, :3] = colorsys.hsv_to_rgb(h, sat, v)
            recolor("mat_fixture_body")
            if rng.random() < 0.7:
                recolor("table_mat")
            shared = rng.random() < 0.6  # one tint for every part (as the engine does), or each its own
            if shared:
                h, sat, v = rng.uniform(0, 1), rng.uniform(0.0, 0.8), rng.uniform(0.3, 1.0)
                for nm in env._parts:
                    try:
                        m.mat_rgba[m.material(f"mat_{nm}").id, :3] = colorsys.hsv_to_rgb(h, sat, v)
                    except Exception:  # noqa: BLE001
                        pass
            else:
                for nm in env._parts:
                    recolor(f"mat_{nm}")
            raw = env._obs()
        lab_geom, names = seg.geom_labels(env)
        # map part index labels to class ids
        cls_of = {}
        for k, name in enumerate(names):
            pid = env._parts[name].part.part_id
            cls_of[seg.PART0 + k] = CLASSES.index(pid) if pid in CLASSES else CLASSES.index("clutter")

        def remap(s_img):
            o = s_img.copy()
            for a, b in cls_of.items():
                o[s_img == a] = b
            return o.astype(np.uint8)

        d = env.data
        # home view
        imgs.append(raw.images["wrist"]); labs.append(remap(seg.render_seg(env, "wrist"))); kinds.append(0)
        # goal view
        goal = env.spec.episode_goal.frames()
        imgs.append(goal["wrist"]); labs.append(remap(seg.render_seg(env, "wrist", data=env._goal_data))); kinds.append(1)
        side = os.environ.get("SEG_SIDE", "0") == "1"  # side cameras too: start, goal, survey-pose arm (kinds 4-6)
        if side:
            for cam in ("left", "right"):
                imgs.append(raw.images[cam]); labs.append(remap(seg.render_seg(env, cam))); kinds.append(4)
                imgs.append(goal[cam]); labs.append(remap(seg.render_seg(env, cam, data=env._goal_data))); kinds.append(5)
        # survey (jittered)
        q = qs + rng.normal(0, 0.02, 6)
        d.qpos[:6] = q
        mujoco.mj_forward(env.model, d)
        imgs.append(env._grab(d, "wrist", (640, 360))); labs.append(remap(seg.render_seg(env, "wrist"))); kinds.append(2)
        if side:
            for cam in ("left", "right"):
                imgs.append(env._grab(d, cam, (640, 360))); labs.append(remap(seg.render_seg(env, cam))); kinds.append(6)
        # hover over a random on-table part
        on = [nm for nm in names if env.part_pose(nm)[0][2] > -0.05]
        nm = on[rng.integers(len(on))]
        p = env.part_pose(nm)[0] - np.array([0, 0, sim.BASE_Z])
        h = rng.uniform(0.15, 0.35)
        yaw = rng.uniform(-math.pi, math.pi)
        # put the camera roughly over the part: palm offset so the part is mid-image
        if rng.random() < 0.6:  # camera straight down over the part (the policy's refine view)
            cam = np.array([p[0] + rng.normal(0, 0.02), p[1] + rng.normal(0, 0.02), TABLE_Z + h])
            ptc, Rtc = views.tcp_for_cam(robot, cam)
            qh, ok = robot.ik(ptc, Rtc, HOME_Q, iters=300)
        else:
            tgt = np.array([p[0] + rng.normal(0, 0.03) - 0.08, p[1] + rng.normal(0, 0.03), TABLE_Z + h])
            qh, ok = robot.ik(tgt, topdown_R(math.pi / 2 + rng.normal(0, 0.4)), HOME_Q, iters=200)
        if ok:
            d.qpos[:6] = qh
            mujoco.mj_forward(env.model, d)
            imgs.append(env._grab(d, "wrist", (640, 360))); labs.append(remap(seg.render_seg(env, "wrist"))); kinds.append(3)
        del yaw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--per-worker", type=int, default=40)
    ap.add_argument("--out", default="data/seg")
    ap.add_argument("--seed0", type=int, default=0)
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("spawn")
    with ctx.Pool(a.workers) as pool:
        counts = pool.map(worker, [(w, a.per_worker, a.out, a.seed0) for w in range(a.workers)])
    print("images", sum(counts))


if __name__ == "__main__":
    main()
