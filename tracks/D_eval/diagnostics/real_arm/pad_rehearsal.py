"""Rehearse the public fixture task with controlled changes to external MuJoCo pad contacts."""

import contextlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import modal

here = Path(__file__).resolve().parent
kit = Path(os.environ.get("DAVE_REHEARSAL_REPO", ".")).resolve()
pack = kit / "reality-check-contestant-pack/reality-check-practice"
img = modal.Image.from_registry(
    "ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4"
).entrypoint([])
if modal.is_local():
    for src, dst in [
        (pack / "engine/rc_engine", "/original/rc_engine"),
        (pack / "runner/rc_runner", "/pk/runner/rc_runner"),
        (pack / "checks/rc_checks/rc_checks", "/pk/checks/rc_checks"),
        (Path(os.environ["DAVE_SUB32_TEST_COPY"]).resolve(), "/test-policy"),
    ]:
        img = img.add_local_dir(src, dst, ignore=["**/__pycache__/**"])
    for name, source in [
        ("d_runner.py", "tracks/D_eval/d_runner.py"),
        ("frame_tap.py", "tracks/D_eval/frame_tap.py"),
        ("vary.py", "tracks/beta/vary.py"),
        ("vary.json", "tracks/beta/vary.json"),
    ]:
        img = img.add_local_file(kit / source, "/rehearse/tracks/beta/" + name)
    trace_script = os.environ.get("DAVE_PAD_TRACE_SCRIPT", "trace_engine.py")
    img = img.add_local_file(here / trace_script, "/trace_engine.py")
app = modal.App("caliper-real-pad-traces")
CONTACT = {
    "nominal": (0.7, 0.01296),
    "slide": (0.49, 0.01296),
    "twist": (0.7, 0.009072),
    "both": (0.49, 0.009072),
}
wire = {"delay": 1, "real_grip": 0.1494, "real_grip_rate": 0.042, "real_grip_held": 0.157}


def wait(url, proc, logfile):
    for _ in range(300):
        if proc.poll() is not None:
            raise RuntimeError(logfile.read_text()[-3000:])
        try:
            with urllib.request.urlopen(url, timeout=1) as res:
                obj = json.load(res)
                if obj.get("ready", True):
                    return
        except OSError:
            pass
        time.sleep(0.3)
    raise RuntimeError(f"{url} startup timeout: {logfile.read_text()[-3000:]}")


@app.function(
    image=img,
    gpu="A10G",
    cpu=4,
    memory=16384,
    max_containers=4,
    volumes={"/vol": modal.Volume.from_name("rc-track-d")},
    timeout=600,
)
def episode(condition, seed):
    slide, twist = CONTACT[condition]
    with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
        root = Path(tmp)
        engine = root / "engine"
        shutil.copytree("/original/rc_engine", engine / "rc_engine")
        model = engine / "rc_engine/assets/robotiq_2f140/2f140.xml"
        xml = model.read_text()
        old = 'size="0.0135 0.0325 0.00375" friction="0.7 0.01296 0.0001"'
        assert xml.count(old) == 1
        model.write_text(
            xml.replace(old, f'size="0.0135 0.0325 0.00375" friction="{slide} {twist} 0.0001"')
        )
        prof = json.loads((engine / "rc_engine/assets/variation/public.json").read_text())
        prof.update(profile="eval", fixture_pose={"xy_m": 0.0, "yaw_deg": 0.0}, rooms=["real_cell"])
        prof.pop("notes", None)
        packs = root / "packs"
        (packs / "profiles").mkdir(parents=True)
        (packs / "profiles/eval.json").write_text(json.dumps(prof))
        base = {
            **os.environ,
            "RC_SAFETY_STOP": "enforce",
            "MUJOCO_GL": "egl",
            "PYOPENGL_PLATFORM": "egl",
            "HF_HUB_OFFLINE": "1",
            "RC_WEIGHTS_DIR": "/vol/builds/exp-s29/weights",
            "CONTACT_TRACE": str(root / "trace.csv"),
            "RC_SCRATCH": str(root / "scratch"),
            "PYTHONUNBUFFERED": "1",
        }
        (root / "scratch").mkdir()

        def start(label, args, pypath, cwd):
            logfile = root / (label + ".log")
            log = stack.enter_context(logfile.open("w"))
            proc = subprocess.Popen(
                [sys.executable, *args],
                cwd=cwd,
                stdout=log,
                stderr=subprocess.STDOUT,
                env={**base, "PYTHONPATH": str(pypath)},
            )

            def shutdown():
                proc.terminate()
                try:
                    proc.wait(2)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()

            stack.callback(shutdown)
            return proc, logfile

        eng = start(
            "engine", ["/trace_engine.py", "--port", "8090", "--task-packs", str(packs)], engine, engine
        )
        pol = start(
            "policy",
            ["-m", "rc_runtime", "--submission", "/test-policy", "--host", "127.0.0.1", "--port", "8080"],
            "/test-policy",
            "/test-policy",
        )
        tap = start(
            "tap",
            [
                "/rehearse/tracks/beta/frame_tap.py",
                "--engine-port",
                "8090",
                "--port",
                "8091",
                "--seed",
                str(seed),
                "--noise",
                json.dumps(wire),
            ],
            "/rehearse/tracks/beta",
            "/rehearse/tracks/beta",
        )
        wait("http://127.0.0.1:8090/tasks", *eng)
        wait("http://127.0.0.1:8080/readyz", *pol)
        wait("http://127.0.0.1:8091/tasks", *tap)
        reply = subprocess.run(
            [
                sys.executable,
                "/rehearse/tracks/beta/d_runner.py",
                "--engine",
                "http://127.0.0.1:8091",
                "--policy",
                "http://127.0.0.1:8080",
                "--tasks",
                "bolt_and_nut_to_fixture",
                "--seeds",
                str(seed),
                "--judged",
            ],
            env={
                **base,
                "PYTHONPATH": "/pk/runner:/pk/checks",
                "DAVE_EPISODE_OPTIONS": '{"profile":"eval"}',
            },
            check=False,
            capture_output=True,
            text=True,
            timeout=340,
        )
        if reply.returncode:
            raise RuntimeError((reply.stdout + reply.stderr)[-1500:] + " / " + pol[1].read_text()[-2000:])
        row = json.loads(reply.stdout)["episodes"][0]
        logs = [s for s in pol[1].read_text().splitlines() if "readyz" not in s and "/act" not in s]
        assert any("real arm switches" in s for s in logs), logs[-35:]
        return {
            "seed": seed,
            "condition": condition,
            "slide": slide,
            "twist": twist,
            "gpu": subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
            ).strip(),
            "result": row,
            "policy_log": logs,
            "trace": (root / "trace.csv").read_text(),
        }


@app.local_entrypoint()
def main(seeds: str = "1,0", conditions: str = "nominal,slide,twist,both", output: str = "contact_results"):
    results = Path(output)
    results.mkdir(parents=True, exist_ok=True)
    seeds_to_run = [int(seed.strip()) for seed in seeds.split(",")]
    names = [name.strip() for name in conditions.split(",")]
    if any(name not in CONTACT for name in names):
        raise ValueError(f"Choose contact conditions from {tuple(CONTACT)}")
    errors = []
    for r in episode.starmap(
        [(c, seed) for seed in seeds_to_run for c in names], order_outputs=False, return_exceptions=True
    ):
        if isinstance(r, BaseException):
            errors.append(repr(r))
            continue
        (results / f"{r['condition']}-{r['seed']}.json").write_text(json.dumps(r, indent=2))
        print("RESULT", r["seed"], r["condition"], r["result"]["score"], r["result"]["steps"], flush=True)
    if errors:
        raise RuntimeError(errors)
