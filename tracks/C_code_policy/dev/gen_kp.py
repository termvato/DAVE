"""E1: wrist-view keypoint/pose training data with free engine labels.

Per image: RGB, instance map (0 bg, 1 fixture, 2 robot, 3+k part k), camera pose (base frame) and, per part, the
part id, base-frame position and rotation. 2D keypoints (centre, bolt head, bolt tip), yaw and pose classes are
derived from these at training time with the wrist intrinsics.

Views per reset: home, 2 jittered surveys (joint noise 0.03 rad), 2 hovers (refine-like, 0.15-0.40 m).

  python dev/gen_kp.py --workers 16 --per-worker 60 --out data/kp --seed0 0
"""
from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

MAXP = 16


def worker(args):
    wid, n, out, seed0, tasks_filter = args
    import os
    os.environ.setdefault("MUJOCO_GL", "egl")
    import numpy as np
    import seg
    import sim
    from rcpolicy.robot import Robot

    rng = np.random.default_rng(seed0 + wid)
    robot = Robot(str(sim.ASSETS))
    tasks = sim.all_tasks() + sorted(t for t in sim.catalog().factories if t.startswith("g_"))
    if tasks_filter:
        tasks = [t for t in tasks if any(f in t for f in tasks_filter.split(","))] or tasks
    envs = {}
    rec = dict(img=[], inst=[], cam_pos=[], cam_R=[], pid=[], pos=[], rot=[], kind=[], seed=[], fixture=[])
    chunk = 0

    def flush():
        nonlocal rec, chunk
        if rec["img"]:
            np.savez_compressed(Path(out) / f"kp_{seed0}_{wid:02d}_{chunk}.npz", **{k: np.stack(v) for k, v in rec.items()})
            print("saved", wid, chunk, len(rec["img"]), flush=True)
            chunk += 1
        rec = {k: [] for k in rec}

    for i in range(n):
        if i and i % 30 == 0:
            flush()
        task = tasks[(wid * 5 + i // 6) % len(tasks)]  # 6 resets per task; one env (GL context) alive at a time
        if task not in envs:
            for e in envs.values():
                try:
                    e.close()
                except Exception:  # noqa: BLE001
                    pass
            for r in seg._SEG.values():
                try:
                    r.close()
                except Exception:  # noqa: BLE001
                    pass
            seg._SEG.clear()
            envs.clear()
            import gc
            gc.collect()
            envs[task] = sim.make(task)
        env = envs[task]
        s = int(seed0 + wid * 10000 + i)
        n0 = len(rec["img"])
        try:
            _one(env, s, robot, rng, rec)
        except Exception as exc:  # noqa: BLE001
            print("skip", task, s, repr(exc)[:160], flush=True)
            for v in rec.values():
                del v[n0:]
    flush()
    return 0


def _one(env, s, robot, rng, rec):
    import mujoco
    import numpy as np
    import seg
    import sim
    from rcpolicy import views
    from rcpolicy.motion import topdown_R
    from rcpolicy.robot import HOME_Q, TABLE_Z
    from rc_engine.cell import BASE_Z

    raw = env.reset(s)
    names = list(env.part_body)
    pid = np.full(MAXP, -1, np.int16)
    pos = np.zeros((MAXP, 3), np.float32)
    rot = np.zeros((MAXP, 3, 3), np.float32)
    from rcpolicy.geometry import KIT
    kit_ids = list(KIT)
    for k, nm in enumerate(names[:MAXP]):
        p, R = env.part_pose(nm)
        pp = env._parts[nm].part.part_id
        pid[k] = kit_ids.index(pp) if pp in kit_ids else 99
        pos[k] = p - np.array([0, 0, BASE_Z])
        rot[k] = R
    d = env.data

    def add(img, q, kind):
        cp, cR = robot.wrist_cam(q)
        inst = seg.render_seg(env, "wrist").astype(np.uint8)
        rec["img"].append(img); rec["inst"].append(inst); rec["cam_pos"].append(cp.astype(np.float32))
        rec["cam_R"].append(cR.astype(np.float32)); rec["pid"].append(pid); rec["pos"].append(pos)
        rec["rot"].append(rot); rec["kind"].append(kind); rec["seed"].append(s)
        fp = env.fixture_pose
        rec["fixture"].append(np.array([fp.x, fp.y, fp.yaw], np.float32))

    add(raw.images["wrist"], np.array(raw.joint_pos), 0)
    qs = views.survey_q(robot)
    for _ in range(2):
        q = qs + rng.normal(0, 0.03, 6)
        d.qpos[:6] = q
        mujoco.mj_forward(env.model, d)
        add(env._grab(d, "wrist", (640, 360)), q, 2)
    on = [nm for nm in names if env.part_pose(nm)[0][2] > -0.05]
    for _ in range(2):
        nm = on[rng.integers(len(on))]
        p = env.part_pose(nm)[0] - np.array([0, 0, sim.BASE_Z])
        h = rng.uniform(0.15, 0.40)
        if rng.random() < 0.7:
            cam = np.array([p[0] + rng.normal(0, 0.03), p[1] + rng.normal(0, 0.03), TABLE_Z + h])
            ptc, Rtc = views.tcp_for_cam(robot, cam)
            qh, ok = robot.ik(ptc, Rtc, HOME_Q, iters=300)
        else:
            tgt = np.array([p[0] + rng.normal(0, 0.03) - 0.08, p[1] + rng.normal(0, 0.03), TABLE_Z + h])
            qh, ok = robot.ik(tgt, topdown_R(math.pi / 2 + rng.normal(0, 0.4)), HOME_Q, iters=200)
        if ok:
            d.qpos[:6] = qh
            mujoco.mj_forward(env.model, d)
            add(env._grab(d, "wrist", (640, 360)), qh, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--per-worker", type=int, default=40)
    ap.add_argument("--out", default="data/kp")
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--tasks", default="")
    ap.add_argument("--one", type=int, default=-1)
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    if a.one >= 0:
        worker((a.one, a.per_worker, a.out, a.seed0, a.tasks))
        return
    import subprocess
    procs = [subprocess.Popen([sys.executable, __file__, "--one", str(w), "--per-worker", str(a.per_worker), "--out",
                               a.out, "--seed0", str(a.seed0), "--tasks", a.tasks]) for w in range(a.workers)]
    print("return codes", [p.wait() for p in procs])


if __name__ == "__main__":
    main()
