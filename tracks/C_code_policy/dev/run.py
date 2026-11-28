"""Run the agent in-process on engine episodes and report scores.

  python dev/run.py --task bolt_to_tray --seeds 0-9 [--oracle] [--video out.mp4]
"""
from __future__ import annotations

import argparse
import os
import base64
import io
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sim  # noqa: E402

import numpy as np  # noqa: E402

from rc_engine.schema import JointDelta  # noqa: E402
from rcpolicy import geometry as G  # noqa: E402
from rcpolicy.agent import Agent  # noqa: E402
from rcpolicy.robot import Robot  # noqa: E402


class OraclePerceiver:
    """Ground-truth world from the engine (for controller development)."""

    def __init__(self, env):
        self.env = env

    def initial(self, agent, obs):
        t = sim.truth(self.env)
        parts = {n: G.PartState(n, v["part_id"], v["pos"], v["rot"]) for n, v in t["parts"].items()}
        for p in parts.values():
            if p.part_id.startswith("bolt") and p.rot[2, 0] < -0.95:
                p.extra["pose"] = "standing"
        goals = []
        for part, seat, on, _pose in t["goals"]:
            goals.append((part, "on" if on and not seat else (seat + "+washer" if on else seat)))
        return G.World(t["fixture"], parts, goals)

    def refine(self, agent, part, **_k):
        """Truth needs no close look (generator, as the camera perceiver's refine)."""
        if False:
            yield
        return part


def parse_seeds(s: str) -> list[int]:
    out = []
    for tok in s.split(","):
        if "-" in tok:
            a, b = tok.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(tok))
    return out


def jpeg_roundtrip(img: np.ndarray, q: int = 90) -> np.ndarray:
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=q)
    return np.array(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))


class LazyImages(dict):
    """Renders a camera only when the policy reads it (most steps only need proprio)."""

    def __init__(self, env, jpeg):
        super().__init__()
        self.env, self.jpeg = env, jpeg

    def __contains__(self, k):
        return k in ("wrist", "left", "right")

    def __getitem__(self, k):
        if not dict.__contains__(self, k):
            img = self.env._grab(self.env.data, k, (640, 360))
            dict.__setitem__(self, k, jpeg_roundtrip(img) if self.jpeg else img)
        return dict.__getitem__(self, k)


def install_tint(env):
    """RCP_TINT=1: recolour fixture, parts and table per episode (any hue), current AND goal views."""
    import colorsys
    import os
    if os.environ.get("RCP_TINT") != "1" or getattr(env, "_tint_installed", False):
        return
    orig = env._apply_visuals

    def apply(ep):
        orig(ep)
        rng = np.random.default_rng(int(ep.seed) + 12345)
        m = env.model

        def rgb(smin=0.3):
            return colorsys.hsv_to_rgb(rng.uniform(0, 1), rng.uniform(smin, 0.9), rng.uniform(0.35, 1.0))
        m.mat_rgba[m.material("mat_fixture_body").id, :3] = rgb()
        part_rgb = rgb()
        for nm in env._parts:
            try:
                m.mat_rgba[m.material(f"mat_{nm}").id, :3] = part_rgb
            except Exception:  # noqa: BLE001
                pass
        if rng.random() < 0.5:
            m.mat_rgba[m.material("table_mat").id, :3] = rgb(0.0)
    env._apply_visuals = apply
    env._tint_installed = True


_STEP = [0]
PHASES: dict = {}


def install_phases():
    """RCP_PHASES=1 (dev only): count the actions each perception phase emits (innermost phase wins)."""
    from rcpolicy import agent as _ag, perception as _pc
    stack: list = []
    calls = {"n": 0}

    def wrap(cls, meth, name):
        f = getattr(cls, meth)

        def w(self, agent, *a, **k):
            tag = name
            if meth == "initial":
                tag = "survey0" if calls["n"] == 0 else "resurvey"
                calls["n"] += 1
            stack.append(tag)
            try:
                r = f(self, agent, *a, **k)
                if hasattr(r, "__next__"):
                    r = yield from r
            finally:
                stack.pop()
            return r
        setattr(cls, meth, w)
    for m, n in (("initial", ""), ("refine", "refine"), ("verify_seat", "verify"),
                 ("refine_fixture", "fixref"), ("_side_probe", "sideprobe")):
        wrap(_pc.Perceiver, m, n)
    orig_adv = _ag.Agent._advance

    def adv(self, value):
        n0 = len(self.buf)
        orig_adv(self, value)
        d = len(self.buf) - n0
        if d > 0:
            tag = stack[-1] if stack else "exec"
            PHASES[tag] = PHASES.get(tag, 0) + d
    _ag.Agent._advance = adv

    def reset():
        PHASES.clear()
        calls["n"] = 0
    return reset


def run_episode(env, agent, seed: int, oracle: bool, frames: list | None = None, verbose=False, jpeg=True):
    install_tint(env)
    env._goal_episode = None
    env.render = True
    raw = env.reset(seed)
    env.render = frames is not None
    if oracle:
        agent.perceiver = OraclePerceiver(env)
    goal = {k: (jpeg_roundtrip(v) if jpeg else v) for k, v in env.spec.episode_goal.frames().items()}
    step = 0
    res = None
    t_act = 0.0
    ep_id = f"ep{seed}-{time.time()}"
    while True:
        obs = {"episode_id": ep_id, "step": step, "task_id": env.spec.task_id, "instruction": env.spec.instruction,
               "images_np": ({k: (jpeg_roundtrip(v) if jpeg else v) for k, v in raw.images.items()} if raw.images
                             else LazyImages(env, jpeg)), "goal_np": goal,
               "proprio": {"joint_pos": raw.joint_pos.tolist(), "joint_vel": raw.joint_vel.tolist(),
                           "gripper": float(raw.gripper), "ee_pos": raw.ee_pos.tolist(),
                           "ee_quat": raw.ee_quat.tolist()}}
        t0 = time.time()
        actions = agent.act(obs)
        t_act += time.time() - t0
        for delta, grip in actions:
            _pk = env.safety_peaks.get("tcp_force_n", 0.0) if os.environ.get("RCP_FORCEDBG") == "1" else None
            if os.environ.get("RCP_STEPDUMP"):
                _q = np.asarray(raw.joint_pos, float)
                _d = np.asarray(delta, float)
                with open(os.environ["RCP_STEPDUMP"], "a") as _f:
                    _f.write(f"{step} {float(np.abs(_d).max()):.4f} {agent.robot.flange_speed(_q + _d, _d):.3f} {float(grip):.2f}\n")
            res = env.step(JointDelta(list(delta), float(grip)))
            if _pk is not None and env.safety_peaks.get("tcp_force_n", 0.0) > max(_pk, 60.0):
                print(f"[forcedbg] step {step + 1} peak {env.safety_peaks['tcp_force_n']:.0f} N grip {grip:.2f} ee {np.round(res.obs.ee_pos, 3).tolist()} "
                      f"parts {[(n, np.round(env.part_pose(n)[0], 3).tolist()) for n in env.part_body if not n.startswith('clutter') or n in env.active_clutter]}", flush=True)
            step += 1
            _STEP[0] = step
            raw = res.obs
            if frames is not None and step % 2 == 0:
                frames.append(np.concatenate([raw.images["wrist"], raw.images["left"]], 1))
            if res.done:
                return res, step, t_act
        if step >= 1200:
            return res, step, t_act


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="bolt_to_tray")
    ap.add_argument("--seeds", default="0-3")
    ap.add_argument("--oracle", action="store_true")
    ap.add_argument("--video", default="")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--twin", action="store_true")
    ap.add_argument("--bdata", default="/home/termvato/VatoLabs/reality-check-hack/tracks/B_data")
    ap.add_argument("--segnet", default="data/segnet_v1.safetensors")
    args = ap.parse_args()
    env = sim.make(args.task)
    robot = Robot(str(sim.ASSETS))
    log = (lambda *a, **k: None) if args.quiet else (lambda *a, **k: print(f"@{_STEP[0]}", *a, **k))
    from rcpolicy.perception import Perceiver
    from rcpolicy.segnet import Segmenter
    if "," in args.segnet:
        from rcpolicy.segnet import DualSegmenter
        a_, b_ = args.segnet.split(",", 1)
        b_ = b_ if os.path.isabs(b_) else os.path.join(os.path.dirname(a_), b_)
        segm = DualSegmenter(Segmenter(a_), Segmenter(b_))
    else:
        segm = Segmenter(args.segnet)
    perc = None if args.oracle else Perceiver(robot, segm, log=log)
    agent = Agent(robot, perc, log=log)
    if os.environ.get("RCP_FORCEDBG") == "1" or os.environ.get("RCP_RETARGET_ORACLE") == "1":
        agent._truth_env = env
    if args.twin:
        from rcpolicy.twin import Twin
        agent.twin = Twin(str(sim.ENGINE), args.bdata, log=log)
    results = []
    ph_reset = install_phases() if os.environ.get("RCP_PHASES") == "1" else None
    for seed in parse_seeds(args.seeds):
        if ph_reset:
            ph_reset()
        frames = [] if args.video else None
        t0 = time.time()
        res, steps, t_act = run_episode(env, agent, seed, args.oracle, frames)
        ev = env.last_eval
        r = dict(seed=seed, success=bool(res.success), score=round(res.score, 2), steps=steps,
                 quality=round(res.quality or 0, 3), limit=res.quality_limit, act_s=round(t_act, 1),
                 wall_s=round(time.time() - t0, 1),
                 goals=[(g.goal.part, g.pose_ok, g.released, g.at_rest, g.wrong_seat if hasattr(g, "wrong_seat") else None) for g in ev.goals] if ev else None,
                 violations=ev.violations if ev else None,
                 stop=(res.limits or {}).get("protective_stop") if res is not None else None)
        if ph_reset:
            r["phases"] = dict(PHASES)
        if os.environ.get("RCP_FORCEDBG") == "1":
            agent.seatdbg(env)
            agent._last_plan = None
            print("[truth]", [(n, np.round(env.part_pose(n)[0], 3).tolist(), np.round(env.part_pose(n)[1][:, 0], 2).tolist())
                              for n in env.part_body if not n.startswith("clutter") or n in env.active_clutter], flush=True)
        print(json.dumps(r), flush=True)
        results.append(r)
        if frames:
            import cv2
            path = args.video.replace(".mp4", f"_{seed}.mp4")
            h, w = frames[0].shape[:2]
            vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 10, (w, h))
            for f in frames:
                vw.write(f[..., ::-1])
            vw.release()
    sc = [r["score"] for r in results]
    print(f"TASK {args.task} n={len(sc)} success={sum(r['success'] for r in results)}/{len(sc)} "
          f"mean_score={np.mean(sc):.2f}")


if __name__ == "__main__":
    main()
