"""Trace the judged practice runner's decisions and applied actions on a private simulator.

Usage: DAVE_CAPTURE_WORK=/path/to/work modal run record.py --output /path/to/results --seed 1604906820
The work directory contains policy/ (public sub-29) and kit/ (DAVE checkout).
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import os
import runpy
import subprocess
import sys
import time
from pathlib import Path

POLICY = "b029e8700837d2ba0c1515e8c855fafaf4749e9c"
WEIGHTS = "d4930d3ae0ba8c452779846079ec851642443f2b"
KIT = "388469b0c5a4af1a3a5caa9e201ac03e5b634feb"
IMAGE = "ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4"
CHECKSUMS = {
    "segnet.safetensors": "53ae06b40c7f87d05855e42c3040c27b74005aa158fc3e2254ac68f6a89a2c05",
    "segnet_robust.safetensors": "6acdcbfa5e7c97650822b32207aaa64028e2248c25ac84c8d75d534ba4b74a56",
    "learncorr.safetensors": "ce9808cb68ea576f94e79beb61e2920a4ea45bd87807a810f844d69c69568e93",
}


def append(path, row):
    with open(path, "a") as stream:
        print(json.dumps(row), file=stream)


def policy_main():
    from rcpolicy import policy
    from rcpolicy.agent import Agent

    act = policy.CodePolicy.act
    plan = Agent._twin_plan
    context = {}
    out = Path(os.environ["CAPTURE_DIR"]) / "decisions.jsonl"

    def emit(kind, **data):
        append(
            out, {**context, "wall_monotonic_s": time.monotonic(), "kind": kind, **data}
        )

    def trace_log(msg):
        if context:
            emit("log", message=msg)
        print(msg, flush=True)

    def trace_plan(self, world, pr, step, tried):
        result = plan(self, world, pr, step, tried)
        if result is not None:
            emit(
                "selected_plan",
                plan_step=step,
                phases=result.get("phases"),
                goals=result.get("goals"),
                steps=len(result["actions"]),
                checkpoint=result.get("checkpoint"),
            )
        return result

    def trace_act(self, obs):
        context.update(episode_id=obs.get("episode_id"), step=obs.get("step"))
        emit("act_start", retime=os.environ.get("RCP_RETIME"))
        since = time.monotonic()
        try:
            result = act(self, obs)
            emit(
                "act_end",
                elapsed_s=time.monotonic() - since,
                generated=result["actions"],
            )
            return result
        finally:
            context.clear()

    policy._b = trace_log
    Agent._twin_plan = trace_plan
    policy.CodePolicy.act = trace_act
    sys.argv = [
        "rc_runtime",
        "--submission",
        "/sub",
        "--port",
        "8080",
        "--host",
        "127.0.0.1",
    ]
    runpy.run_module("rc_runtime", run_name="__main__")


def runner_main():
    import cv2
    import numpy as np
    from rc_runner import practice
    from rc_runner.engine_client import EngineClient

    original = EngineClient._request
    directory = Path(os.environ["CAPTURE_DIR"])
    pending = None
    movie = None
    frames = None

    def store(resp, action):
        obs = resp["observation"]
        step = int(resp["step"])
        pro = obs["proprio"]
        row = {
            "frame": step,
            "sim_s": step / 20,
            "sample_wall_monotonic_s": time.monotonic(),
            "episode_id": resp["episode_id"],
            "action_applied": action,
            "proprio": pro,
            "done": resp.get("done", False),
            "success": resp.get("success", False),
            "score": resp.get("score", 0),
            "doneness": resp.get("doneness", 0),
            "info": resp.get("info", {}),
            "task_id": obs.get("task_id"),
            "instruction": obs.get("instruction"),
        }
        frames.write(json.dumps(row) + "\n")
        tiles = []
        for role in ("wrist", "left", "right"):
            jpeg = np.frombuffer(base64.b64decode(obs["images"][role]), dtype=np.uint8)
            tiles.append(
                cv2.resize(
                    cv2.imdecode(jpeg, cv2.IMREAD_COLOR),
                    (320, 180),
                    interpolation=cv2.INTER_AREA,
                )
            )
        tile = np.hstack(tiles)
        for i, role in enumerate(("WRIST", "LEFT", "RIGHT")):
            cv2.putText(
                tile,
                role,
                (i * 320 + 6, 17),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
        movie.write(tile)

    def request(self, method, path, body=None, **kwargs):
        nonlocal movie, frames, pending
        resp = original(self, method, path, body, **kwargs)
        if path == "/reset":
            pending = resp
        elif path == "/step":
            if pending is not None:
                if movie is not None:
                    raise ValueError("This recorder captures one scored episode")
                frames = (directory / "frames.jsonl").open("w")
                movie = cv2.VideoWriter(
                    str(directory / "cameras.mp4"),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    20,
                    (960, 180),
                )
                if not movie.isOpened():
                    raise RuntimeError("MP4 writer unavailable")
                store(pending, None)
                pending = None
            if resp["step"] != body["step"] + 1:
                raise RuntimeError("Runner returned a multi-step jump")
            store(resp, body["action"])
        return resp

    EngineClient._request = request
    try:
        sys.argv = [
            "practice",
            "--engine",
            "http://127.0.0.1:8090",
            "--policy",
            "http://127.0.0.1:8080",
            "--judged",
            "--tasks",
            "hd_two_nuts",
            "--seeds",
            os.environ["CAPTURE_SEED"],
        ]
        raise SystemExit(practice.main())
    finally:
        if movie is not None:
            movie.release()
            frames.close()


def capture(seed, single_goal=False, wire_id="2", no_retime=False):
    import io
    import tarfile
    import urllib.request

    os.environ.update(
        MUJOCO_GL="egl",
        PYOPENGL_PLATFORM="egl",
        RC_WEIGHTS_DIR="/vol/builds/exp-s29/weights",
        RC_SCRATCH="/scratch/trace",
        CAPTURE_DIR="/trace",
        CAPTURE_SEED=str(seed),
    )
    if no_retime:
        os.environ["RCP_RETIME"] = "0"
    out = Path("/trace")
    out.mkdir()
    Path(os.environ["RC_SCRATCH"]).mkdir(parents=True, exist_ok=True)
    weights = Path(os.environ["RC_WEIGHTS_DIR"])
    for name, wanted in CHECKSUMS.items():
        with (weights / name).open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == wanted, name
    task = json.loads(Path("/input/hd_two_nuts.json").read_text())
    task.update(visibility="hidden", wire_id=wire_id)
    if single_goal:
        task["goals"] = [goal for goal in task["goals"] if goal["seat"] == "hex_m36"]
        task["instructions"] = ["Place the M36 nut into its hex pocket."]

    packs = Path("/tmp/diagnosis-packs")
    packs.mkdir(exist_ok=True)
    (packs / "hd_two_nuts.json").write_text(json.dumps(task))
    script = "/recorder.py"

    def launch(args, pythonpath, log):
        return subprocess.Popen(
            [sys.executable, *args],
            env={**os.environ, "PYTHONPATH": pythonpath},
            stdout=log,
            stderr=subprocess.STDOUT,
        )

    with contextlib.ExitStack() as stack:
        engine = launch(
            ["-m", "rc_engine", "--port", "8090", "--task-packs", str(packs)],
            "/pk/engine",
            stack.enter_context((out / "engine.log").open("w")),
        )
        stack.callback(engine.terminate)
        pol = launch(
            [script, "policy"],
            "/sub",
            stack.enter_context((out / "policy.log").open("w")),
        )
        stack.callback(pol.terminate)
        for port, proc in [(8090, engine), (8080, pol)]:
            deadline = time.monotonic() + 180
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(
                        (
                            out / ("policy.log" if port == 8080 else "engine.log")
                        ).read_text()[-3500:]
                    )
                try:
                    with urllib.request.urlopen(
                        f"http://127.0.0.1:{port}/readyz", timeout=1
                    ) as resp:
                        if json.load(resp).get("ready"):
                            break
                except OSError:
                    pass
                time.sleep(0.25)
            else:
                raise TimeoutError(port)
        env = {**os.environ, "PYTHONPATH": "/pk/runner:/pk/checks"}
        with (
            (out / "score.json").open("w") as score,
            (out / "runner.log").open("w") as rlog,
        ):
            status = subprocess.run(
                [sys.executable, script, "runner"],
                env=env,
                stdout=score,
                stderr=rlog,
                check=False,
            )
        if status.returncode:
            raise RuntimeError((out / "runner.log").read_text()[-4500:])
    (out / "metadata.json").write_text(
        json.dumps(
            {
                "policy": POLICY,
                "weights": WEIGHTS,
                "weight_sha256": CHECKSUMS,
                "kit": KIT,
                "task": task,
                "seed": seed,
                "policy_overrides": {"RCP_RETIME": "0"} if no_retime else {},
                "fps": 20,
                "camera_order": ["wrist", "left", "right"],
                "gpu": "A10G",
            },
            indent=2,
        )
    )
    result = io.BytesIO()
    with tarfile.open(fileobj=result, mode="w:gz") as tar:
        for f in out.iterdir():
            if f.name != "engine.log":
                tar.add(f, arcname=f.name)
    return result.getvalue()


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] in ("policy", "runner"):
    if sys.argv[1] == "policy":
        policy_main()
    else:
        runner_main()
else:
    import modal

    app = modal.App("caliper-two-nut-camera-trace")
    work = Path(
        os.environ.get(
            "DAVE_CAPTURE_WORK", str(Path.home() / ".cache" / "caliper-two-nut")
        )
    )
    kit = work / "kit" / "reality-check-contestant-pack" / "reality-check-practice"
    image = modal.Image.from_registry(IMAGE).entrypoint([])
    if modal.is_local():
        image = (
            image.add_local_dir(kit / "engine" / "rc_engine", "/pk/engine/rc_engine")
            .add_local_dir(kit / "runner" / "rc_runner", "/pk/runner/rc_runner")
            .add_local_dir(
                kit / "checks" / "rc_checks" / "rc_checks", "/pk/checks/rc_checks"
            )
            .add_local_dir(work / "policy", "/sub")
            .add_local_file(
                work
                / "kit"
                / "tracks"
                / "D_eval"
                / "packs_hard"
                / "packs"
                / "hd_two_nuts.json",
                "/input/hd_two_nuts.json",
            )
            .add_local_file(Path(__file__), "/recorder.py")
        )
    remote = app.function(
        image=image,
        volumes={"/vol": modal.Volume.from_name("rc-track-d", create_if_missing=False)},
        gpu="A10G",
        cpu=6,
        memory=24576,
        timeout=1200,
    )(capture)

    @app.local_entrypoint()
    def main(
        output: str,
        seed: int = 1604906820,
        single_goal: bool = False,
        wire_id: str = "2",
        no_retime: bool = False,
    ):
        import io
        import tarfile

        result = remote.remote(seed, single_goal, wire_id, no_retime)
        dst = Path(output)
        dst.mkdir(parents=True, exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(result), mode="r:gz") as tar:
            tar.extractall(dst, filter="data")
