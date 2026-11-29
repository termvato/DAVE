"""Record a public sub-29 episode with policy decision and action attribution.

Pass the extracted public sub-29 code as --package and its Hugging Face sub-29
weights as --weights. The video uses simulation time, one picture per 50 ms.
events.jsonl records elapsed wall time and the observation the policy was given.
decisions.jsonl maps each /act call to the frames its returned actions produced.
actions.jsonl holds the post-action measured state and referee measurements.
"""

import argparse
import hashlib
import json
import os
import sys
import time
from collections import deque
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np


def instrument(agent):
    # Observe yielded actions before they are buffered. Carry their labels through
    # the real limiter's subdivision and the following calls that drain its queue.
    raw_labels, ready = deque(), deque()
    advance, limit = agent._advance, agent._speed_limit

    def capture(value):
        before = len(agent.buf)
        advance(value)
        count = len(agent.buf) - before
        if not count:
            return
        chain = []
        generator = agent.gen
        while getattr(generator, "gi_frame", None):
            frame = generator.gi_frame
            chain.append(frame)
            generator = generator.gi_yieldfrom
        leaf = chain[-1]
        name = leaf.f_code.co_name
        origin = f"{Path(leaf.f_code.co_filename).name}:{leaf.f_lineno}"
        state = leaf.f_locals
        for index in range(count):
            phase = name
            if name == "twin_script" and leaf.f_lineno == 1517:
                absolute = int(state["_wg"]) + int(state["i"]) + index
                for step, label in state["plan"]["phases"]:
                    if step <= absolute:
                        phase = label
            raw_labels.append((phase, origin))

    def carry_labels(actions):
        before = list(actions)
        limited = limit(actions)
        index = 0
        for delta, grip in before:
            label = raw_labels.popleft() if raw_labels else ("fallback hold", "_act")
            total = np.zeros(6)
            while True:
                limited_delta, limited_grip = limited[index]
                assert limited_grip == grip
                total += limited_delta
                ready.append(label)
                index += 1
                if np.allclose(total, np.clip(delta, -0.05, 0.05), atol=1e-10, rtol=0):
                    break
        assert index == len(limited)
        return limited

    agent._advance = capture
    agent._speed_limit = carry_labels
    return ready


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--package", required=True, type=Path)
    ap.add_argument("--weights", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--scratch", required=True, type=Path)
    ap.add_argument("--task", default="bolt_to_tray")
    ap.add_argument("--seed", default=0, type=int)
    ap.add_argument(
        "--skip-bolt-press",
        action="store_true",
        help="Run the diagnostic control without the post-insertion press",
    )
    args = ap.parse_args()
    if args.skip_bolt_press:
        os.environ["RCP_PRESS_KINDS"] = "none"
    agent_file = args.package / "rcpolicy" / "agent.py"
    digest = hashlib.sha256(agent_file.read_bytes()).hexdigest()
    if digest != "866d74cab84380d27f7e09edfa202dcabf5e3b89491ad56949db4e78ae464999":
        ap.error("The action-source mapping expects the public sub-29 agent.py")
    expected_weights = {
        "learncorr.safetensors": "ce9808cb68ea576f94e79beb61e2920a4ea45bd87807a810f844d69c69568e93",
        "segnet.safetensors": "53ae06b40c7f87d05855e42c3040c27b74005aa158fc3e2254ac68f6a89a2c05",
        "segnet_robust.safetensors": "6acdcbfa5e7c97650822b32207aaa64028e2248c25ac84c8d75d534ba4b74a56",
    }
    for filename, expected in expected_weights.items():
        with (args.weights / filename).open("rb") as model_file:
            if hashlib.file_digest(model_file, "sha256").hexdigest() != expected:
                ap.error(f"{filename} differs from the published sub-29 weights")
    out = args.output.resolve()
    out.mkdir(exist_ok=True, parents=True)
    os.environ["RC_WEIGHTS_DIR"] = str(args.weights.resolve())
    os.environ["RC_SCRATCH"] = str(args.scratch.resolve())
    os.environ.setdefault("MUJOCO_GL", "egl")
    sys.path.insert(0, str(args.package.resolve()))
    import mujoco
    from rcpolicy.policy import CodePolicy

    class EventLog:
        def __init__(self, path):
            self.file = path.open("w", buffering=1)
            self.frame = None
            self.started = time.perf_counter()
            self.buffer = ""

        def write(self, message):
            self.buffer += message
            while "\n" in self.buffer:
                line, self.buffer = self.buffer.split("\n", 1)
                self.file.write(
                    json.dumps(
                        {
                            "decision_observation_frame": self.frame,
                            "wall_s": round(time.perf_counter() - self.started, 5),
                            "message": line,
                        }
                    )
                    + "\n"
                )

        def flush(self):
            self.file.flush()

    logs = EventLog(out / "events.jsonl")
    policy = CodePolicy()
    with redirect_stdout(logs):
        policy.load()

    from rc_engine.schema import encode_obs, parse_action
    from rc_engine.tasks.tabletop import TabletopEnv

    env = TabletopEnv(args.task)
    env.configure_episode("three_view", 1200)
    raw = env.reset(args.seed)
    labels = instrument(policy.agent)
    initial = env.data.qpos.copy()
    qposes = [initial]
    rows = []
    calls = []
    total = 0.0
    done = False
    while not done:
        frame = env.step_count
        env.render = True
        raw = env._obs()
        obs = encode_obs(env.spec, frame, raw, 90)
        obs["episode_id"] = f"public-{args.task}-{args.seed}"
        logs.frame = frame
        tic = time.perf_counter()
        with redirect_stdout(logs):
            outcome = policy.act(obs)
        duration = time.perf_counter() - tic
        total += duration
        print(
            f"call frame {frame}, {duration:.3f}s, {len(outcome['actions'])} actions",
            flush=True,
        )
        actions = parse_action(outcome)
        results = []
        # Observation images are requested at decision boundaries. Physics, goal
        # tests and actions still advance one control step at a time. The final
        # video is rendered from each state's measured qpos after the run.
        env.render = False
        for action in actions:
            phase, origin = labels.popleft()
            result = env.step(action)
            raw = result.obs
            qposes.append(env.data.qpos.copy())
            rows.append(
                {
                    "frame": env.step_count,
                    "sim_s": env.step_count / 20,
                    "decision_frame": frame,
                    "source": origin,
                    "phase": phase,
                    "dq": list(action.values),
                    "grip_command": action.gripper,
                    "grip_measured": raw.gripper,
                    "q": raw.joint_pos.tolist(),
                    "tcp_m": raw.ee_pos.tolist(),
                    "hold": env.hold,
                    "parts_m": {
                        p.name: env.part_pose(p.name)[0].tolist()
                        for p in env.task.parts
                    },
                    "goals": [
                        {
                            "part": g.goal.part,
                            "pose_ok": g.pose_ok,
                            "released": g.released,
                            "at_rest": g.at_rest,
                            "quality": g.quality,
                            "quality_limit": g.quality_limit,
                        }
                        for g in env.last_eval.goals
                    ],
                }
            )
            results.append(env.step_count)
            done = result.done
            if done:
                break
        calls.append(
            {
                "observation_frame": frame,
                "wall_s": duration,
                "sim_s": frame / 20,
                "action_frames": results,
            }
        )
    summary = {
        "policy_sha": "b029e8700837d2ba0c1515e8c855fafaf4749e9c",
        "weights_sha": "d4930d3ae0ba8c452779846079ec851642443f2b",
        "engine": "policy's bundled rc_engine",
        "mujoco": mujoco.__version__,
        "device": str(policy.segmenter.device),
        "warmup": "cold; single in-process episode",
        "task": args.task,
        "press_kinds": os.environ.get("RCP_PRESS_KINDS", "bolt_m16x50"),
        "seed": args.seed,
        "instruction": obs["instruction"],
        "policy_compute_s": total,
        "success": result.success,
        "score": result.score,
        "steps": env.step_count,
        "precision": result.quality,
        "precision_limit": result.quality_limit,
        "fps": 20,
        "timebase": "frame 0 is reset. Row f describes action f-1 to f.",
    }
    for name, data in (("actions", rows), ("decisions", calls)):
        with (out / (name + ".jsonl")).open("w") as f:
            f.writelines(json.dumps(x) + "\n" for x in data)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    np.savez_compressed(
        args.scratch / (args.task + "-" + str(args.seed) + ".npz"),
        qpos=np.array(qposes),
    )
    print(json.dumps(summary), flush=True)

    import cv2

    width, height = 1000, 416
    movie = cv2.VideoWriter(
        str(out / "episode.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 20, (width, height)
    )
    if not movie.isOpened():
        raise RuntimeError("Cannot open video encoder")
    cv2.setNumThreads(1)
    replay = mujoco.MjData(env.model)
    # Apply the same fixture mocap and each recorded position. The images describe
    # the simulated camera geometry and bodies. Physics is never re-integrated.
    replay.mocap_pos[:] = env.data.mocap_pos
    replay.mocap_quat[:] = env.data.mocap_quat
    for frame, qpos in enumerate(qposes):
        replay.qpos[:] = qpos
        mujoco.mj_forward(env.model, replay)
        left = env._grab(replay, "left", (500, 320))
        wrist = env._grab(replay, "wrist", (500, 320))
        canvas = np.full((height, width, 3), 22, np.uint8)
        canvas[:320] = np.concatenate((left, wrist), axis=1)[:, :, ::-1]
        row = rows[frame - 1] if frame else {}
        text = [
            f"LEFT CAMERA                                      WRIST CAMERA     |     frame {frame:03d}    {frame / 20:05.2f}s",
            f"{row.get('phase', 'reset')}    |    decision frame {row.get('decision_frame', '-')}    |    hold {row.get('hold', 0)}/6",
            (
                f"gripper command {row['grip_command']:.2f}    measured {row['grip_measured']:.2f}"
                if row
                else "reset observation; no preceding action"
            )
            + f"    |    sub-29  {args.task}  seed {args.seed}",
        ]
        for i, s in enumerate(text):
            cv2.putText(
                canvas,
                s,
                (12, 343 + i * 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.57,
                (240, 240, 240),
                1,
                cv2.LINE_AA,
            )
        movie.write(canvas)
    movie.release()
    print("video complete", flush=True)


if __name__ == "__main__":
    main()
