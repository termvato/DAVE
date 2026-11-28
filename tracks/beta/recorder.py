"""Record privileged-expert episodes as a LeRobot v3 dataset (track B).

Features match the organisers' real dataset (w3joe/reality-check-dataset, codebase v3.0, 20 fps):
  observation.state      7  = 6 joints (rad, proprio.joint_pos order) + gripper opening (0 closed, 1 open)
  observation.velocity   6
  action                 7  = the NEXT frame's observation.state (as in the real data: action[t] == state[t+1])
  next.done              1
  observation.images.{wrist,left,right}   360x640 video, h264 crf 18 (as the real data)
plus, for this event:
  observation.images.goal_{wrist,left,right}  the episode's three goal views (constant per episode)
  action.target          7  = commanded absolute joint target after the step + gripper command
  action.delta           7  = applied joint increment (what /act returns) + gripper command
  action.clean           7  = the expert's intended absolute target before execution noise (clean label)
  observation.task_id    1  = 0 bolt_to_tray, 1 bolt_and_nut_to_fixture
  task (LeRobot task string) = the episode's instruction
Sidecar meta/rc_episodes.jsonl: seed, task_id, instruction, profile, recovery start, room, fixture pose, score.

Variation: a share of episodes uses the public profile, the rest a WIDER one (wide_profile.py). Recovery starts:
an unrecorded prefix leaves the scene off-nominal (arm moved away, part dropped mid-carry, part knocked to a new
pose), then the expert is recorded from there. Only successful episodes are written.

  env -u PYTHONPATH .venv/bin/python tracks/beta/recorder.py --task bolt_to_tray --episodes 500 --shards 4 \
      --name rc_sim_tray_v1
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
OUT_ROOT = Path(os.environ.get("RC_SIM_OUT", str(ROOT / "data" / "sim")))
TASK_IDS = {"bolt_to_tray": 0, "bolt_and_nut_to_fixture": 1}
for _i, _f in enumerate(sorted((HERE / "tasks_gen").glob("*.json"))):
    TASK_IDS[_f.stem] = 2 + _i  # generated coverage tasks (gen_tasks.py)
for _i, _f in enumerate(sorted((HERE / "tasks_beta").glob("*.json"))):
    TASK_IDS[_f.stem] = 1000 + _i  # track beta tasks (gen_tasks_beta.py)
for _i, _f in enumerate(sorted((HERE / "tasks_pairs").glob("*.json"))):
    TASK_IDS[_f.stem] = 2000 + _i  # paired tasks (gen_pairs.py)
CAMS = ("wrist", "left", "right")


def features() -> dict:
    vid = {"dtype": "video", "shape": [360, 640, 3], "names": ["height", "width", "channels"]}
    joints = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint",
              "wrist_3_joint"]
    f = {
        "observation.state": {"dtype": "float32", "shape": [7], "names": joints + ["gripper_opening"]},
        "observation.velocity": {"dtype": "float32", "shape": [6], "names": joints},
        "action": {"dtype": "float32", "shape": [7], "names": joints + ["gripper_opening"]},
        "next.done": {"dtype": "bool", "shape": [1], "names": None},
        "action.target": {"dtype": "float32", "shape": [7], "names": joints + ["gripper_command"]},
        "action.delta": {"dtype": "float32", "shape": [7], "names": joints + ["gripper_command"]},
        "action.clean": {"dtype": "float32", "shape": [7], "names": joints + ["gripper_command"]},
        "observation.task_id": {"dtype": "int64", "shape": [1], "names": None},
    }
    for c in CAMS:
        f[f"observation.images.{c}"] = dict(vid)
    for c in CAMS:
        f[f"observation.images.goal_{c}"] = dict(vid)
    return f


# ----------------------------------------------------------------------------- recovery prefixes

def prefix_arm(ctl, rng) -> str:
    import numpy as np
    from expert_lib import topdown_R, axis_angle_R

    for _ in range(6):
        p = np.array([rng.uniform(0.35, 0.78), rng.uniform(-0.40, 0.20), rng.uniform(0.15, 0.45)])
        R = topdown_R(rng.uniform(-math.pi, math.pi))
        tilt_axis = np.array([rng.normal(), rng.normal(), 0.0])
        R = axis_angle_R(tilt_axis, rng.uniform(0, math.radians(20))) @ R
        if ctl.goto(p, R, grip=float(rng.uniform(0.2, 1.0))):
            ctl.hold(int(rng.integers(0, 4)))
            return "arm_moved"
    return "none"


def prefix_arm_jitter(ctl, rng) -> str:
    """Start from a random joint configuration near home (judged runs start at home; this widens the
    start-state distribution). Collision-checked."""
    import numpy as np

    q0 = ctl.env.target.copy()
    for _ in range(8):
        q = q0 + rng.uniform(-1, 1, 6) * np.array([0.35, 0.25, 0.30, 0.35, 0.35, 0.6])
        q[2] = np.clip(q[2], -2.7, 2.7)
        p, _R = ctl.kin.fk(q)
        if p[2] < 0.25 or ctl.collides(q, True):
            continue
        ctl.joint_move(q)
        ctl.settle(tol=0.01, max_n=10)
        return "arm_jitter"
    return "none"


def prefix_drop(ctl, rng) -> str:
    import numpy as np
    import experts

    env = ctl.env
    sc = experts.Scene(env)
    name = env.task.goals[0].part
    try:
        if sc.part(name).shape == "bolt":
            experts.pick_bolt(ctl, sc, name)
        elif sc.part(name).shape == "washer":
            experts.pick_washer(ctl, sc, name)
        else:
            experts.pick_nut(ctl, sc, name)
        p, R = ctl.cmd_pose()
        tray = sc.seat("tray").xy
        f = rng.uniform(0.0, 0.7)
        q = np.array([p[0] + f * (tray[0] - p[0]), p[1] + f * (tray[1] - p[1]), rng.uniform(0.12, 0.28)])
        q[2] = max(q[2], p[2])
        ctl.line(q, R, vmax=0.8)
        ctl.hold(int(rng.integers(3, 8)), grip=1.0)
        ctl.hold(10)
        return "dropped"
    except experts.ExpertFailure:
        ctl.hold(3, grip=1.0)
        return "drop_attempt"


def prefix_knock(ctl, rng) -> str:
    import mujoco
    import numpy as np

    env = ctl.env
    name = env.task.goals[0].part
    pos, _R = env.part_pose(name)
    xy = pos[:2] + rng.uniform(-0.04, 0.04, 2)
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    if rng.random() < 0.5:  # mostly near-flat
        yaw = rng.uniform(-math.pi, math.pi)
        q = np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
    env._set_part(env.data, name, np.array([xy[0], xy[1], 0.07]), q)  # noqa: SLF001
    mujoco.mj_forward(env.model, env.data)
    ctl.hold(25)
    p2, _ = env.part_pose(name)
    if env.fixture_pose.distance(p2[:2]) < 0.005 or p2[2] < -0.01:
        return "knock_bad"
    return "knocked"


# ----------------------------------------------------------------------------- one shard

def run_shard(task: str, shard: int, n_target: int, name: str, wide_frac: float, rec_frac: float,
              seed_base: int, max_tries_factor: float = 1.6, jitter_frac: float = 0.2, noise_frac: float = 0.5,
              task_file: str | None = None, clutter: bool = True, pair_file: str | None = None) -> dict:
    os.environ.setdefault("MUJOCO_GL", "egl")
    import numpy as np
    from lerobot.configs.video import RGBEncoderConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    import experts
    import wide_profile
    import skills  # noqa: PLC0415
    skills.install()  # track beta: skills expert functions replace B's
    from expert_lib import Ctl, TabletopEnv

    wide_profile.install()
    root = OUT_ROOT / f"{name}_shards" / f"s{shard}"
    enc = RGBEncoderConfig(vcodec="h264", pix_fmt="yuv420p", g=2, crf=18, preset="veryfast")
    ds = LeRobotDataset.create(repo_id=f"local/{name}_s{shard}", fps=20, features=features(), root=root,
                               robot_type="ur12e_robotiq_2f140", use_videos=True, rgb_encoder=enc,
                               streaming_encoding=True, encoder_threads=2)
    import beta_clutter
    if task_file:
        from rc_engine.tasks.tabletop import load_task_file
        task_def = load_task_file(Path(task_file), default_visibility="public")
    else:
        task_def = task
    pair_def = pair_task = None
    if pair_file:  # paired tasks (gen_pairs.py): the partner task, recorded on the same seed
        from rc_engine.tasks.tabletop import load_task_file
        pair_def = load_task_file(Path(pair_file), default_visibility="public")
        pair_task = Path(pair_file).stem
    env = cplan = None
    side = open(root / "meta" / "rc_episodes.jsonl", "a")
    stats = {"task": task, "tried": 0, "saved": 0, "frames": 0, "recovery": {}, "fail": 0}
    if pair_task:
        stats["pair_task"] = pair_task
    t0 = time.time()

    def attempt(tname, tdef, seed):
        """One episode from `seed`; the frames and its sidecar record, or None (failed or a bad prefix)."""
        nonlocal env, cplan
        rng = np.random.default_rng(seed + 7)
        wide = rng.random() < wide_frac
        if clutter:  # track beta: a fresh env per episode for its clutter plan (beta_clutter.py)
            env, cplan = beta_clutter.make_env(tdef, seed)
        elif env is None or pair_def is not None:
            env = TabletopEnv(tdef)
        env.render = False
        env.reset(seed, options={"profile": "eval"} if wide else None)
        ctl = Ctl(env)
        rec = "none"
        u = rng.random()
        try:
            if rng.random() < jitter_frac:
                rec = prefix_arm_jitter(ctl, rng)
            if rec != "none":
                pass
            elif u < rec_frac / 3:
                rec = prefix_arm(ctl, rng)
            elif pair_def is not None:
                pass  # pairs: no drop / knock prefix (they move the target part, so the two scenes would differ)
            elif u < 2 * rec_frac / 3:
                rec = prefix_drop(ctl, rng)
            elif u < rec_frac:
                rec = prefix_knock(ctl, rng)
        except experts.EpisodeDone:
            return None
        if rec in ("knock_bad",):
            return None
        env.render = True
        goal = env.episode_goal.frames()
        obs = env._obs()  # noqa: SLF001
        frames: list[dict] = []

        def snap(o):
            return {"state": np.concatenate([o.joint_pos, [o.gripper]]).astype(np.float32),
                    "vel": np.asarray(o.joint_vel, np.float32), "images": o.images}

        cur = {"o": snap(obs), "target_before": env.target.copy()}

        def hook(kind, x):
            if kind == "pre":
                cur["action"] = x
                cur["target_before"] = env.target.copy()
            else:
                res = x
                nxt = snap(res.obs)
                a = cur["action"]
                clean_t, clean_g = ctl.last_clean
                frames.append({"o": cur["o"], "target": np.concatenate([env.target, [a.gripper]]).astype(np.float32),
                               "delta": np.concatenate([env.target - cur["target_before"], [a.gripper]]).astype(np.float32),
                               "clean": np.concatenate([clean_t, [clean_g]]).astype(np.float32),
                               "next_state": nxt["state"]})
                cur["o"] = nxt

        ctl.on_step = hook
        noisy = rng.random() < noise_frac
        ctl.noise_std = float(rng.uniform(0.002, 0.008)) if noisy else 0.0
        ctl.noise_rng = np.random.default_rng(seed + 11)
        ctl.log.phases.clear()
        r = experts.run_expert(ctl)
        if not r["success"] or len(frames) < 5:
            return None
        ep = env.episode
        meta = {"seed": seed, "task_id": tname, "instruction": env.spec.instruction,
                "profile": "wide" if wide else "public", "recovery": rec, "room": ep.room,
                "retries": sum(1 for _s, ph in ctl.log.phases if ph.startswith("retry")),
                "noise_std": ctl.noise_std,
                "clutter_plan": None if cplan is None else {
                    "heavy": cplan.heavy, "parts": cplan.parts, "looks": cplan.looks, "pile": cplan.pile,
                    "jig_rgb": cplan.jig_rgb},
                "fixture": [ep.fixture.x, ep.fixture.y, ep.fixture.yaw], "clutter": list(env.active_clutter),
                "frames": len(frames), "score": r["score"], "quality": r["quality"], "engine_steps": r["steps"]}
        return frames, goal, meta

    def write(frames, goal, meta):
        tid = TASK_IDS.get(meta["task_id"], 2)
        for k, fr in enumerate(frames):
            o = fr["o"]
            frame = {"observation.state": o["state"], "observation.velocity": o["vel"],
                     "action": fr["next_state"], "next.done": np.array([k == len(frames) - 1]),
                     "action.target": fr["target"], "action.delta": fr["delta"], "action.clean": fr["clean"],
                     "observation.task_id": np.array([tid], dtype=np.int64), "task": meta["instruction"]}
            for c in CAMS:
                frame[f"observation.images.{c}"] = o["images"][c]
                frame[f"observation.images.goal_{c}"] = goal[c]
            ds.add_frame(frame)
        ds.save_episode()
        side.write(json.dumps({"episode_index": stats["saved"], **meta}) + "\n")
        side.flush()
        stats["saved"] += 1
        stats["frames"] += len(frames)
        stats["recovery"][meta["recovery"]] = stats["recovery"].get(meta["recovery"], 0) + 1

    i = 0
    while stats["saved"] < n_target and stats["tried"] < n_target * max_tries_factor:
        seed = seed_base + shard * 1_000_000 + i
        i += 1
        stats["tried"] += 1
        got = attempt(task, task_def, seed)
        if got is None:
            stats["fail"] += 1
            continue
        if pair_def is None:
            write(*got)
        else:  # both targets on the same seed, saved only together
            stats["tried"] += 1
            other = attempt(pair_task, pair_def, seed)
            if other is None:
                stats["fail"] += 1
                continue
            pid = f"{task.rsplit('_', 1)[0]}:{seed}"
            for (fr, gl, meta), role in ((got, "a"), (other, "b")):
                write(fr, gl, {**meta, "pair_id": pid, "pair_role": role})
        if stats["saved"] % 20 < (2 if pair_def is not None else 1):
            el = time.time() - t0
            print(f"[shard {shard}] {stats['saved']}/{n_target} saved, {stats['tried']} tried, "
                  f"{stats['frames'] / el:.1f} frames/s, {el:.0f} s", flush=True)
            (root / "meta" / "rc_progress.json").write_text(json.dumps(stats))
    ds.finalize()
    stats["wall_s"] = round(time.time() - t0, 1)
    (root / "meta" / "rc_progress.json").write_text(json.dumps(stats))
    side.close()
    return stats


def _shard_entry(args):
    if isinstance(args, dict):
        return run_shard(**args)
    return run_shard(*args)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", default="bolt_to_tray", choices=list(TASK_IDS))  # incl. tasks_beta
    ap.add_argument("--episodes", type=int, default=500)
    ap.add_argument("--shards", type=int, default=4)
    ap.add_argument("--name", default="rc_sim_tray_v1")
    ap.add_argument("--wide-frac", type=float, default=0.7)
    ap.add_argument("--recovery-frac", type=float, default=0.15)
    ap.add_argument("--seed-base", type=int, default=100_000)
    ap.add_argument("--no-merge", action="store_true")
    args = ap.parse_args(argv)
    per = math.ceil(args.episodes / args.shards)
    jobs = [(args.task, s, per, args.name, args.wide_frac, args.recovery_frac, args.seed_base)
            for s in range(args.shards)]
    t0 = time.time()
    if args.shards == 1:
        results = [run_shard(*jobs[0])]
    else:
        from multiprocessing import get_context
        with get_context("spawn").Pool(args.shards) as pool:
            results = pool.map(_shard_entry, jobs)
    total = {"saved": sum(r["saved"] for r in results), "tried": sum(r["tried"] for r in results),
             "frames": sum(r["frames"] for r in results), "wall_s": round(time.time() - t0, 1), "shards": results}
    print(json.dumps(total, indent=1))
    if not args.no_merge:
        merge(args.name, args.shards)
    (OUT_ROOT / f"{args.name}_summary.json").write_text(json.dumps(total, indent=1))
    return 0


def merge(name: str, shards: int, roots: list | None = None, out: Path | None = None) -> Path:
    from lerobot.datasets.aggregate import aggregate_datasets

    roots = roots or [OUT_ROOT / f"{name}_shards" / f"s{s}" for s in range(shards)]
    roots = [Path(r) for r in roots]
    shards = len(roots)
    out = out or OUT_ROOT / name
    aggregate_datasets(repo_ids=[f"local/{name}_{r.name}" for r in roots], aggr_repo_id=f"local/{name}",
                       roots=roots, aggr_root=out)
    # sidecar: concatenate with global episode indices
    lines, base = [], 0
    for r in roots:
        recs = [json.loads(x) for x in (r / "meta" / "rc_episodes.jsonl").read_text().splitlines() if x.strip()]
        for rec in recs:
            rec.setdefault("shard", r.name)
            rec["episode_index"] += base
            lines.append(json.dumps(rec))
        base += len(recs)
    (out / "meta" / "rc_episodes.jsonl").write_text("\n".join(lines) + "\n")
    (out / "meta" / "rc_task_ids.json").write_text(json.dumps({str(v): k for k, v in TASK_IDS.items()}, indent=1))
    print(f"merged -> {out}")
    return out


if __name__ == "__main__":
    raise SystemExit(main())
