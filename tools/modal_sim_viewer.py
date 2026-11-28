"""The sim viewer on Modal: the organisers' MuJoCo engine and tools/sim_viewer.py run in one Modal container, and
you only open a browser tab. Nothing heavy runs on your machine.

Run from the repo root (uses whichever Modal workspace you are logged in to):
  modal deploy tools/modal_sim_viewer.py     # prints the URL; it stays the same across deploys
  modal app stop rc-sim-viewer               # take it down

The container starts on the first page load (about a minute) and stops after 5 idle minutes, so it only costs
while a tab is in use (one T4 GPU, about $0.60 an hour, Modal list price, unverified). One container, one shared
session: two people on the same URL drive the same arm. The URL is public to anyone who has it.
The container is pinned to us-east, next to Modal's web entry point: left unpinned, each request took about 0.8 s
instead of 0.13 s (measured 28 Nov).
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
PACK = "reality-check-contestant-pack/reality-check-practice/engine/rc_engine"
PORT = 8100

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libegl1", "libgl1", "libglvnd0", "libgles2", "libosmesa6")
    .pip_install("mujoco==4.0.1", "numpy==2.4.6", "pillow==13.0.0")
    .env({"MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(ROOT / PACK, f"/rc/{PACK}", ignore=["**/__pycache__"])
    .add_local_file(ROOT / "tools" / "sim_viewer.py", "/rc/tools/sim_viewer.py")
)
app = modal.App("rc-sim-viewer", image=image)


@app.function(gpu="T4", cpu=4, memory=8192, max_containers=1, scaledown_window=300, timeout=3600, region="us-east")
@modal.concurrent(max_inputs=32)
@modal.web_server(PORT, startup_timeout=300)
def viewer() -> None:
    subprocess.Popen(["python", "/rc/tools/sim_viewer.py", "--host", "0.0.0.0", "--port", str(PORT),
                      "--jpeg-quality", "60"])  # smaller pictures than the policy's quality 90, so the page keeps up
