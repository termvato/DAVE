"""Track beta: DAgger (Ross, Gordon & Bagnell 2011, Algorithm 3.1) with the privileged expert as the labeller.

Round i runs the mixture pi_i = beta_i * expert + (1 - beta_i) * policy (one coin per chunk of n_exec steps) and
labels EVERY visited state with the expert's action there; Alpha aggregates all rounds' data and retrains; repeat.

  - The policy runs exactly as judged: the engine's /act observation (rc_engine.schema.encode_obs, JPEG 90) into
    Alpha's AlphaPolicy (the build's own code and weights), its action_chunk executed step by step.
  - The expert is ONE persistent program per episode (PersistentExpert): the usual scripted expert, running in a
    thread against the real env. Each step it proposes its next action (the label), whoever acts; then it sees the
    resulting real state and continues its plan from there (its moves are relative to the real commanded target,
    so it pulls back onto its path; its grasp / seat checks read the real state). Restarting the script at every
    state does NOT work (checked 28 Nov: 0/60 at beta = 1): a fresh script begins with zero-length filler moves and
    re-chooses its grasp each time, so the labels freeze or oscillate.
    The program is restarted (fresh plan from the current state, skills_resume.py for a part already in hand) when
    the executed gripper command disagrees with the expert's, when its next target is far from the real one
    (> RESTART_DQ rad), or some steps after it ended (gave up or done).
  - Every episode is kept, failed ones too (DAgger aggregates all visited states, not successes).

Dataset: recorder.py's features plus
  action.clean              7 = the expert's label at this state (absolute joint target + gripper): train on this
  observation.dagger_actor  1 = who executed this step: 0 policy, 1 expert
  observation.expert_age    1 = steps since the expert's program (re)started here (first steps can be its filler)
  action / action.target / action.delta = what was executed (the policy's action on policy steps)
Sidecar meta/rc_episodes.jsonl as recorder.py, plus beta, success, policy_frac, restarts.

  local check (no policy, no GPU): a noisy copy of the expert's label as a stand-in for a weak policy
    MUJOCO_GL=egl PYTHONPATH=<engine> python dagger.py --task g_b24_hole --seed 60000000 --noise 0.01
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

RESTART_DQ = 0.15  # rad: the expert's next target this far from the real one -> fresh plan
IDLE_RESTART = 25  # steps after the program ended (gave up / done) before a fresh one


class _Kill(BaseException):  # BaseException: run_expert catches Exception
    pass


# ----------------------------------------------------------------------------- the expert as labeller

class _EnvProxy:
    """The real env for the expert's program, except step(): the program's action goes to the main loop as a
    label, and the program gets back the REAL step result (whoever acted)."""

    def __init__(self, env, owner):
        object.__setattr__(self, "_env", env)
        object.__setattr__(self, "_owner", owner)

    def __getattr__(self, name):
        return getattr(self._env, name)

    def __setattr__(self, name, value):
        setattr(self._env, name, value)

    def step(self, action):
        o = self._owner
        t, g = o.ctl.last_clean
        o.to_main.put(np.concatenate([t, [g]]).astype(np.float32))
        res = o.to_exp.get()
        if res is _Kill:
            raise _Kill
        return res


class PersistentExpert:
    def __init__(self, env):
        self.env = env
        self.thread = None
        self.restarts = 0
        self.age = 0
        self.idle = 0
        self.label_now = None

    def _start(self) -> None:
        import skills
        import skills_resume
        from expert_lib import Ctl

        skills.install()
        skills_resume.install()
        self.to_main, self.to_exp = queue.Queue(1), queue.Queue(1)
        self.ctl = Ctl(_EnvProxy(self.env, self))
        # The expert's noisy-recording tolerance (expert_lib.Ctl.follow: free-space moves end within 0.02 rad, not
        # 1e-4): its moves must finish although someone else executes them. The noise it would add is never used
        # (the label is ctl.last_clean, taken before noise).
        self.ctl.noise_std = 1e-9

        def run():
            try:
                skills.run_expert(self.ctl)
            except _Kill:
                return
            self.to_main.put(None)  # program ended (gave up, or waited out the episode)

        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()
        self.restarts += 1
        self.age = 0

    def label(self) -> np.ndarray:
        """The expert's action at the current state (absolute target + gripper)."""
        if self.thread is None and self.idle <= 0:
            self._start()
        if self.thread is not None:
            msg = self.to_main.get()
            if msg is not None:
                self.label_now = msg
                return msg
            self.thread.join()
            self.thread, self.idle = None, IDLE_RESTART
        self.idle -= 1  # no program: hold here
        c = float(self.env.data.ctrl[self.env.grip_act])
        g = (c - self.env.grip_closed_ctrl) / (self.env.grip_open_ctrl - self.env.grip_closed_ctrl)
        self.label_now = None
        return np.concatenate([self.env.target, [float(np.clip(g, 0, 1))]]).astype(np.float32)

    def deliver(self, res, grip_exec: float) -> None:
        """The real step happened: hand the result to the program, or restart it if the state left its plan."""
        if self.thread is None:
            return
        lab = self.label_now
        off = float(np.abs(lab[:6] - self.env.target).max())
        if (grip_exec < 0.5) != (lab[6] < 0.5) or off > RESTART_DQ:
            self.kill()
            return
        self.age += 1
        self.to_exp.put(res)

    def kill(self) -> None:
        if self.thread is not None:
            self.to_exp.put(_Kill)
            self.thread.join(timeout=10)
            self.thread = None
        self.idle = 0


# ----------------------------------------------------------------------------- actors

class PolicyActor:
    """Alpha's submission class, fed the engine's /act observation."""

    def __init__(self, repo: str, weights: str):
        os.environ["RC_WEIGHTS_DIR"] = weights
        sys.path.insert(0, repo)
        from policy.alpha_policy import AlphaPolicy  # the build's own code
        self.p = AlphaPolicy()
        self.p.load()

    def chunk(self, env, raw, eid: str) -> list:
        from rc_engine.schema import encode_obs
        obs = encode_obs(env.spec, env.step_count, raw, 90)
        obs["episode_id"] = eid
        out = self.p.act(obs)
        return [(np.asarray(a["values"], float), float(a["gripper"])) for a in out["actions"]]

    def sync(self, eid: str, step: int, delta, grip: float) -> None:
        """A step the expert executed: the policy's own target sum must include it (it never saw it)."""
        # create the episode if the policy has not acted yet: else expert steps before its first chunk are lost and
        # its target sum starts from home (trial seed 62900003: 0.818 rad off, protective stop)
        ep = self.p.episodes.get(eid)
        if ep is None:
            ep = self.p.episodes[eid] = sys.modules[type(self.p).__module__]._Episode()
        ep.deltas[step] = np.asarray(delta, float)
        ep.grips[step] = float(grip)
        ep.memo.pop(step, None)


class NoisyLabel:
    """Local stand-in for a weak policy (no GPU): the expert's label plus per-chunk bias and per-step noise, and
    now and then a wrong gripper command. Only for checking the loop."""

    per_step = True

    def __init__(self, noise: float = 0.01, grip_flip: float = 0.0, seed: int = 0):
        self.noise, self.grip_flip, self.rng = noise, grip_flip, np.random.default_rng(seed)
        self.bias = np.zeros(6)

    def new_chunk(self) -> None:
        self.bias = self.rng.normal(0, self.noise, 6)

    def step(self, env, label) -> tuple:
        from expert_lib import DT, FLANGE_VMAX, Kin
        if getattr(self, "kin", None) is None or self.kin.env is not env:
            self.kin = Kin(env)
        d = np.clip(label[:6] - env.target + self.bias + self.rng.normal(0, self.noise, 6), -0.05, 0.05)
        f0 = self.kin.flange(env.target)
        dist = float(np.linalg.norm(self.kin.flange(env.target + d) - f0))
        if dist > FLANGE_VMAX * DT:  # the flange speed guard every real policy has (Alpha's safe_step)
            d *= FLANGE_VMAX * DT / dist
        g = float(label[6])
        if self.rng.random() < self.grip_flip:
            g = 1.0 - round(g)
        return d, g

    def sync(self, *a) -> None:
        pass


# ----------------------------------------------------------------------------- one DAgger episode

def run_episode(task_name: str, tdef, seed: int, beta: float, actor, n_exec: int = 8, wide: bool = False,
                clutter: bool = True, max_steps: int | None = None, render: bool = True) -> tuple:
    import beta_clutter
    import wide_profile
    from expert_lib import TabletopEnv
    from rc_engine.schema import JointDelta

    wide_profile.install()
    if clutter:
        env, cplan = beta_clutter.make_env(tdef, seed)
    else:
        env, cplan = TabletopEnv(tdef), None
    env.render = render  # off only for checks without a policy (it needs the cameras)
    raw = env.reset(seed, options={"profile": "eval"} if wide else None)
    goal = env.episode_goal.frames() if render else None
    rng = np.random.default_rng([seed, 0xDA])
    eid = f"dagger-{task_name}-{seed}"
    expert = PersistentExpert(env)
    frames: list[dict] = []
    t_label = t_policy = 0.0
    res = None
    limit = max_steps or 10 ** 9
    plan: list = []
    left = 0
    expert_turn = False
    try:
        while (res is None or not res.done) and env.step_count < limit:
            if left == 0:  # a new chunk: who acts
                expert_turn = bool(rng.random() < beta)
                left = n_exec
                plan = []
                if not expert_turn:
                    if getattr(actor, "per_step", False):
                        actor.new_chunk()
                    else:
                        t = time.time()
                        plan = actor.chunk(env, raw, eid)
                        t_policy += time.time() - t
                        left = len(plan)
            t = time.time()
            lab = expert.label()
            t_label += time.time() - t
            if expert_turn:
                delta, grip = lab[:6] - env.target, float(lab[6])
            elif plan:
                delta, grip = plan.pop(0)
            else:
                delta, grip = actor.step(env, lab)
            left -= 1
            before = env.target.copy()
            fr = {"state": np.concatenate([raw.joint_pos, [raw.gripper]]).astype(np.float32),
                  "vel": np.asarray(raw.joint_vel, np.float32), "images": raw.images, "label": lab,
                  "actor": int(expert_turn), "age": expert.age}
            step = env.step_count
            res = env.step(JointDelta([float(x) for x in delta], grip))
            applied = env.target - before
            if expert_turn:
                actor.sync(eid, step, applied, grip)
            expert.deliver(res, grip)
            raw = res.obs
            fr["target"] = np.concatenate([env.target, [grip]]).astype(np.float32)
            fr["delta"] = np.concatenate([applied, [grip]]).astype(np.float32)
            fr["next_state"] = np.concatenate([raw.joint_pos, [raw.gripper]]).astype(np.float32)
            frames.append(fr)
    finally:
        expert.kill()
    ep = env.episode
    meta = {"seed": seed, "task_id": task_name, "instruction": env.spec.instruction, "beta": beta,
            "profile": "wide" if wide else "public", "recovery": "dagger", "room": ep.room,
            "success": bool(res.success), "score": float(res.score), "frames": len(frames),
            "engine_steps": env.step_count, "protective_stop": env.protective_stop,
            "policy_frac": round(1.0 - sum(f["actor"] for f in frames) / max(1, len(frames)), 3),
            "restarts": expert.restarts, "label_s": round(t_label, 1), "policy_s": round(t_policy, 1),
            "clutter_plan": None if cplan is None else {"heavy": cplan.heavy, "parts": cplan.parts},
            "fixture": [ep.fixture.x, ep.fixture.y, ep.fixture.yaw]}
    return frames, goal, meta


# ----------------------------------------------------------------------------- dataset

def features() -> dict:
    import recorder
    f = recorder.features()
    f["observation.dagger_actor"] = {"dtype": "int64", "shape": [1], "names": None}
    f["observation.expert_age"] = {"dtype": "int64", "shape": [1], "names": None}
    return f


def run_shard(tasks: list[tuple[str, str]], seeds: list[int], beta: float, name: str, shard: int,
              repo: str | None, weights: str | None, wide_frac: float = 0.3, n_exec: int = 8,
              out_root: str | None = None) -> dict:
    """tasks: (task name, task json path or '') per episode, with seeds alongside."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    from lerobot.configs.video import RGBEncoderConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    import recorder
    from rc_engine.tasks.tabletop import load_task_file

    actor = PolicyActor(repo, weights) if repo else NoisyLabel()
    root = Path(out_root or recorder.OUT_ROOT) / f"{name}_shards" / f"s{shard}"
    enc = RGBEncoderConfig(vcodec="h264", pix_fmt="yuv420p", g=2, crf=18, preset="veryfast")
    ds = LeRobotDataset.create(repo_id=f"local/{name}_s{shard}", fps=20, features=features(), root=root,
                               robot_type="ur12e_robotiq_2f140", use_videos=True, rgb_encoder=enc,
                               streaming_encoding=True, encoder_threads=2)
    side = open(root / "meta" / "rc_episodes.jsonl", "a")
    stats = {"episodes": 0, "success": 0, "frames": 0, "label_s": 0.0, "policy_s": 0.0, "fail": 0}
    t0 = time.time()
    for (tname, tfile), seed in zip(tasks, seeds):
        tdef = load_task_file(Path(tfile), default_visibility="public") if tfile else tname
        wide = np.random.default_rng(seed + 7).random() < wide_frac
        try:
            frames, goal, meta = run_episode(tname, tdef, seed, beta, actor, n_exec=n_exec, wide=wide)
        except Exception as exc:  # noqa: BLE001
            stats["fail"] += 1
            print(f"[dagger {shard}] {tname} {seed}: {type(exc).__name__}: {exc}", flush=True)
            continue
        tid = recorder.TASK_IDS.get(tname, 2)
        for k, fr in enumerate(frames):
            frame = {"observation.state": fr["state"], "observation.velocity": fr["vel"],
                     "action": fr["next_state"], "next.done": np.array([k == len(frames) - 1]),
                     "action.target": fr["target"], "action.delta": fr["delta"], "action.clean": fr["label"],
                     "observation.dagger_actor": np.array([fr["actor"]], dtype=np.int64),
                     "observation.expert_age": np.array([fr["age"]], dtype=np.int64),
                     "observation.task_id": np.array([tid], dtype=np.int64), "task": meta["instruction"]}
            for c in recorder.CAMS:
                frame[f"observation.images.{c}"] = fr["images"][c]
                frame[f"observation.images.goal_{c}"] = goal[c]
            ds.add_frame(frame)
        ds.save_episode()
        side.write(json.dumps({"episode_index": stats["episodes"], **meta}) + "\n")
        side.flush()
        stats["episodes"] += 1
        stats["success"] += int(meta["success"])
        stats["frames"] += len(frames)
        stats["label_s"] += meta["label_s"]
        stats["policy_s"] += meta["policy_s"]
        print(f"[dagger {shard}] {tname} {seed}: success {meta['success']} frames {len(frames)} "
              f"policy {meta['policy_frac']} restarts {meta['restarts']}, total {time.time() - t0:.0f} s", flush=True)
        (root / "meta" / "rc_progress.json").write_text(json.dumps(stats))
    ds.finalize()
    side.close()
    stats["wall_s"] = round(time.time() - t0, 1)
    (root / "meta" / "rc_progress.json").write_text(json.dumps(stats))
    return stats


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", default="g_b24_hole")
    ap.add_argument("--seed", type=int, default=60_000_000)
    ap.add_argument("--beta", type=float, default=0.0)
    ap.add_argument("--noise", type=float, default=0.01)
    ap.add_argument("--grip-flip", type=float, default=0.0)
    ap.add_argument("--max-steps", type=int, default=1200)
    args = ap.parse_args(argv)
    os.chdir(HERE)
    tfile = next((p for p in HERE.glob(f"tasks_*/{args.task}.json")), None)
    from rc_engine.tasks.tabletop import load_task_file
    tdef = load_task_file(tfile, default_visibility="public") if tfile else args.task
    t = time.time()
    frames, _goal, meta = run_episode(args.task, tdef, args.seed, args.beta,
                                      NoisyLabel(args.noise, args.grip_flip, args.seed), max_steps=args.max_steps,
                                      render=False)
    print(json.dumps(meta, default=str))
    print(f"{len(frames)} frames in {time.time() - t:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
