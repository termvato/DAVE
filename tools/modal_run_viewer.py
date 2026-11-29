"""The run viewer on Modal: watch a submitted build play an episode, from a browser tab (see tools/run_viewer.py).

One container holds the judged policy image, the organisers' engine and runner and the build, like one job of
Track D's evaluator. Builds are fetched from the public submit repo and weights repo by tag (sub-NN) and kept on the
Modal volume `rc-run-viewer`.

Run from the repo root (uses whichever Modal workspace you are logged in to):
  modal deploy tools/modal_run_viewer.py     # prints the URL; it stays the same across deploys
  modal app stop rc-run-viewer               # take it down

The container starts on the first page load and stops after 10 idle minutes. GPU: change GPU below for a model
that needs more (the judged machine is an RTX PRO 6000 Blackwell, 96 GB). One container, one shared session. The
URL is public to anyone who has it. Pinned to us-east, next to Modal's web entry point (see modal_sim_viewer.py).
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / "reality-check-contestant-pack" / "reality-check-practice"
JUDGED = "ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4"
GPU = ["L4", "A10G", "L40S"]  # first one available; the engine's rendering and the policy share it
PORT = 8100
NOPYC = ["**/__pycache__"]

image = (
    modal.Image.from_registry(JUDGED).entrypoint([])
    .add_local_dir(PACK / "engine" / "rc_engine", "/pk/engine/rc_engine", ignore=NOPYC)
    .add_local_dir(PACK / "runner" / "rc_runner", "/pk/runner/rc_runner", ignore=NOPYC)
    .add_local_dir(PACK / "checks" / "rc_checks" / "rc_checks", "/pk/checks/rc_checks", ignore=NOPYC)
    .add_local_dir(ROOT / "tracks" / "D_eval" / "packs_dev", "/pk/packs_dev")
    .add_local_file(ROOT / "tracks/D_eval/packs_hard/packs/hd_two_nuts.json", "/pk/packs_hard/hd_two_nuts.json")
    .add_local_file(ROOT / "tools" / "run_viewer.py", "/pk/run_viewer.py")
    .add_local_file(ROOT / "tools" / "trace_practice.py", "/pk/trace_practice.py")
)
app = modal.App("rc-run-viewer", image=image)
vol = modal.Volume.from_name("rc-run-viewer", create_if_missing=True)


@app.function(gpu=GPU, cpu=8, memory=32768, volumes={"/vol": vol}, max_containers=1, scaledown_window=600,
              timeout=3600, region="us-east")
@modal.concurrent(max_inputs=32)
@modal.web_server(PORT, startup_timeout=600)
def viewer() -> None:
    subprocess.Popen([sys.executable, "/pk/run_viewer.py", "--host", "0.0.0.0", "--port", str(PORT)])
