"""Sim-to-sim rehearsal of the real-arm run on Modal: Isaac Sim (PhysX) plays the real robot's physics.

Per episode, as on the real arm: the organisers' runner, the policy in its judged image (rc_runtime), the engine with
  - Isaac PhysX owning every free part (cosim.py + isaac_server.py: grasp, slip, drop, seating; pads force-capped),
  - the photoreal cameras calibrated to the real cell (photoreal/closed_loop.py, real_like: real camera poses and
    wrist mount, pictures one step late, gripper starting at 0.80 so the policy's real-arm mode switches on,
    fixture at its nominal pose, JPEG 80),
  - track beta's noise (ione/eval-pin-gpu vary.py): the realistic preset plus the real gripper's reading scale,
    speed and held reading, reading delay,
  - the real-cell profile (venue room, nominal fixture; dave_eval --cell).
MuJoCo still runs the arm's servo, the cameras' body poses and the scoring.

  env -u PYTHONPATH /home/esechkin/MarmotLab/DAVE/.venv/bin/modal run tracks/tao_s2s/isaac_eval.py --reps 2
  ... --tasks bolt_and_nut_to_fixture,bolt_to_tray --reps 4      (subset)
  ... --plain                                                     (same, but MuJoCo physics: the control arm)
Results: tracks/tao_s2s/results/<name>.json (per episode: success, score, steps, quality, policy log tail).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] if len(HERE.parents) > 1 else HERE
SCR = Path("/tmp/claude-1000/-home-esechkin-MarmotLab-DAVE/39e91ebf-cdee-4321-8279-7daafe88c5b3/scratchpad")
IONE = SCR / "s2s" / "ione" / "tracks"  # git archive of origin/ione/eval-pin-gpu (vary.py with real_grip)
PACK = ROOT / "reality-check-contestant-pack" / "reality-check-practice"
PHOTO = ROOT / "photoreal"
JUDGED = "ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4"
PUBLIC = ("bolt_to_tray", "bolt_and_nut_to_fixture")
NOISE = {  # realistic preset (vary.json) + the measured real gripper and lag (REAL_ARM_ORDER.md rehearsal values)
    "track_rad": 0.0001, "joint_rad": 3e-05, "gripper": 0.0015, "pixel": 2.0, "gain": 0.05, "jpeg": 80,
    "home_deg": 0.05, "mass": 0.15, "friction": 0.2, "pad_friction": 0.2,
    "real_grip": 0.1494, "real_grip_held": 0.157, "real_grip_rate": 0.042, "delay": 1}
PHOTO_CFG = {"real_like": True}  # lag 1, real cameras, gripper start 0.80, nominal fixture

image = (
    modal.Image.from_registry(JUDGED).entrypoint([])
    .apt_install("curl", "ca-certificates", "libvulkan1", "vulkan-tools", "mesa-vulkan-drivers", "libglu1-mesa",
                 "libgl1", "libxrender1", "libxi6", "libxkbcommon0", "libsm6", "libice6", "libxext6", "libxt6")
    .run_commands("curl -fsSL https://deb.nodesource.com/setup_22.x | bash -", "apt-get install -y nodejs",
                  "mkdir -p /opt/vulkan", """echo '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0","api_version":"1.3"}}' > /opt/vulkan/nvidia_egl_icd.json""")
    .env({"NVIDIA_DRIVER_CAPABILITIES": "all", "VK_ICD_FILENAMES": "/opt/vulkan/nvidia_egl_icd.json", "CHROME_ARGS":
          "--no-sandbox --use-vulkan=native --use-angle=vulkan --disable-vulkan-surface --enable-features=Vulkan,VulkanFromANGLE,DefaultANGLEVulkan",
          "OMNI_KIT_ACCEPT_EULA": "YES", "ACCEPT_EULA": "Y", "PYTHONUNBUFFERED": "1"})
    # Isaac Sim 5.1 (pip) in its own Python 3.11: physics only (no Isaac rendering)
    .run_commands("python3 -m pip install --break-system-packages uv || python3 -m pip install uv",
                  "TMPDIR=/tmp UV_CACHE_DIR=/tmp/uvc uv venv -p 3.11 /opt/isaac",
                  "TMPDIR=/tmp UV_CACHE_DIR=/tmp/uvc VIRTUAL_ENV=/opt/isaac uv pip install 'isaacsim[all,extscache]==5.1.0' scipy "
                  "--extra-index-url https://pypi.nvidia.com --index-strategy unsafe-best-match")
    .add_local_file(PHOTO / "web" / "package.json", "/photoreal/web/package.json", copy=True)
    .add_local_file(PHOTO / "web" / "package-lock.json", "/photoreal/web/package-lock.json", copy=True)
    .run_commands("export TMPDIR=/tmp && cd /photoreal/web && npm ci && npx playwright install --with-deps chromium")
    .add_local_dir(PACK / "engine" / "rc_engine", "/pk/engine/rc_engine", copy=True, ignore=["**/__pycache__"])
    .add_local_dir(PACK / "runner" / "rc_runner", "/pk/runner/rc_runner", copy=True, ignore=["**/__pycache__"])
    .add_local_dir(PACK / "checks" / "rc_checks" / "rc_checks", "/pk/checks/rc_checks", copy=True,
                   ignore=["**/__pycache__"])
    .add_local_file(IONE / "D_eval" / "d_runner.py", "/pk/runner/d_runner.py", copy=True)
    .add_local_file(IONE / "D_eval" / "frame_tap.py", "/pk/runner/frame_tap.py", copy=True)
    .add_local_dir(IONE / "beta", "/rc/tracks/beta", copy=True,
                   ignore=["tasks_gen", "tasks_beta", "referee_runs", "record_runs", "**/__pycache__", "*.md", "*.png"])
    .add_local_dir(PHOTO / "measured", "/photoreal/measured", copy=True)
    .add_local_dir(PHOTO / "web", "/photoreal/web", copy=True,
                   ignore=["node_modules", "out", "**/*.ply", "assets/scene_loop_*", "assets/scene/states_*"])
    # the page reads assets/scene/table_tape.json (project_table.py output, gitignored); the committed layout instead
    .add_local_file(PHOTO / "measured" / "table_tape.json", "/photoreal/web/assets/scene/table_tape.json", copy=True)
    .add_local_file(PHOTO / "closed_loop.py", "/photoreal/closed_loop.py", copy=True)
    .add_local_file(PHOTO / "export_scene.py", "/photoreal/export_scene.py", copy=True)
    .add_local_dir(SCR / "sub29", "/sub", copy=True, ignore=[".git"])
    .add_local_dir(SCR / "weights27", "/weights", copy=True, ignore=[".cache"])
    .add_local_dir(HERE, "/s2s", copy=True, ignore=["results", "**/__pycache__"])
)
app = modal.App("tao-s2s")
VOL = modal.Volume.from_name("rc-track-d", create_if_missing=True)


def _ready(url: str, key: str) -> bool:
    import urllib.request

    try:
        with urllib.request.urlopen(url, timeout=3) as r:
            body = r.read().decode()
    except Exception:  # noqa: BLE001
        return False
    if key == '"ready": true':
        try:
            return json.loads(body).get("ready") is True
        except ValueError:
            return False
    return key in body


@app.function(image=image, gpu=["A10G", "L4", "L40S"], cpu=8, memory=32768, timeout=5400, volumes={"/vol": VOL})
def run_task(task: dict | None, task_id: str, seeds: list[int], profile: dict, noise: dict, photo: dict,
             cosim: bool, run_name: str = "") -> dict:
    t0 = time.time()
    ep, pp = 8190, 8280
    packs = Path("/tmp/packs")
    (packs / "profiles").mkdir(parents=True, exist_ok=True)
    (packs / "profiles" / "eval.json").write_text(json.dumps(profile))
    if task is not None:
        (packs / f"{task_id}.json").write_text(json.dumps(task))
    base = {**os.environ, "PYTHONPATH": "", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    wire = {k: v for k, v in noise.items() if k in WIRE}
    physical = {k: v for k, v in noise.items() if k not in WIRE}
    eng_env = {**base, "MUJOCO_GL": "egl", "PYTHONPATH": "/pk/engine", "DAVE_PHOTOREAL": json.dumps(photo),
               "DAVE_VARY_DIR": "/rc/tracks/beta", "DAVE_VARIATION": json.dumps(physical),
               "DAVE_VARIATION_LOG": "/tmp/vary.jsonl"}
    if cosim:
        eng_env.update(COSIM_ISAAC_PY="/opt/isaac/bin/python", COSIM_TARGET="/photoreal/closed_loop.py",
                       COSIM_LOG="/tmp/cosim.jsonl", COSIM_ISAAC_LOG="/tmp/isaac.log",
                       COSIM_TRACE="/tmp/trace.jsonl", COSIM_KIT="/s2s/s2s_physics.kit")
        launcher = ["/s2s/cosim_launch.py"]
    else:
        launcher = ["/photoreal/closed_loop.py"]
    eng = subprocess.Popen([sys.executable, *launcher, "--port", str(ep), "--task-packs", str(packs)],
                           cwd="/pk/engine", env=eng_env, stdout=open("/tmp/engine.log", "w"), stderr=subprocess.STDOUT)
    scr = "/scratch"
    for d in ("tmp", "home", "hf", "pycache", "triton", "inductor", "xdg"):
        os.makedirs(f"{scr}/{d}", exist_ok=True)
    pol_env = {**base, "RC_WEIGHTS_DIR": "/weights", "RC_SCRATCH": scr, "TMPDIR": f"{scr}/tmp", "HOME": f"{scr}/home",
               "HF_HOME": f"{scr}/hf", "PYTHONPYCACHEPREFIX": f"{scr}/pycache", "TRITON_CACHE_DIR": f"{scr}/triton",
               "TORCHINDUCTOR_CACHE_DIR": f"{scr}/inductor", "XDG_CACHE_HOME": f"{scr}/xdg"}
    pol = subprocess.Popen([sys.executable, "-m", "rc_runtime", "--submission", "/sub", "--port", str(pp),
                            "--host", "0.0.0.0"], cwd="/sub", env=pol_env, stdout=open("/tmp/policy.log", "w"),
                           stderr=subprocess.STDOUT)
    out = {"task": task_id, "seeds": seeds, "cosim": cosim, "gpu": subprocess.run(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()}
    while not (_ready(f"http://127.0.0.1:{pp}/readyz", '"ready": true') and _ready(f"http://127.0.0.1:{ep}/tasks", "tasks")):
        if pol.poll() is not None or eng.poll() is not None or time.time() - t0 > 360:
            out["error"] = f"startup failed: policy {pol.poll()} engine {eng.poll()}"
            el = [ln for ln in Path("/tmp/engine.log").read_text(errors="replace").splitlines() if "GET /tasks" not in ln]
            out["engine_log"] = "\n".join(el)[-6000:]
            for f in ("/tmp/isaac.log",):
                if Path(f).exists():
                    out["isaac_log"] = Path(f).read_text(errors="replace")[-3000:]
            out["policy_log"] = Path("/tmp/policy.log").read_text()[-3000:]
            pol.kill(); eng.kill()
            return out
        time.sleep(2)
    out["load_s"] = round(time.time() - t0, 1)
    eps = []
    for s in seeds:
        n0 = len(Path("/tmp/policy.log").read_text(errors="replace").splitlines())
        tap = subprocess.Popen([sys.executable, "/pk/runner/frame_tap.py", "--engine-port", str(ep), "--port",
                                str(ep + 1), "--seed", str(s), "--noise", json.dumps(wire)]
                               + (["--out", f"/vol/frames/tao-s2s/{run_name}/{task_id}__{s}"] if run_name else []),
                               env={**os.environ, "PYTHONPATH": "/rc/tracks/beta"})
        while not _ready(f"http://127.0.0.1:{ep + 1}/tasks", "tasks"):
            time.sleep(0.2)
        env = {**base, "PYTHONPATH": "/pk/runner:/pk/checks", "DAVE_EPISODE_OPTIONS": json.dumps({"profile": "eval"})}
        r = subprocess.run([sys.executable, "/pk/runner/d_runner.py", "--engine", f"http://127.0.0.1:{ep + 1}",
                            "--policy", f"http://127.0.0.1:{pp}", "--tasks", task_id, "--seeds", str(s), "--judged"],
                           cwd="/pk/runner", env=env, capture_output=True, text=True)
        tap.terminate(); tap.wait()
        lines = [ln for ln in Path("/tmp/policy.log").read_text(errors="replace").splitlines()[n0:]
                 if "/act" not in ln and "readyz" not in ln and "healthz" not in ln]
        js = [ln for ln in r.stdout.splitlines() if ln.startswith("{")]
        if js:
            for e in json.loads(js[-1]).get("episodes", []):
                e["log"] = lines[:40] + ["..."] + lines[-200:]
                eps.append(e)
        else:
            out.setdefault("runner_errors", []).append((r.stdout + r.stderr)[-2500:])
    pol.terminate(); eng.terminate()
    out["episodes"] = eps
    if run_name:
        if Path("/tmp/trace.jsonl").exists():
            import shutil
            Path(f"/vol/frames/tao-s2s/{run_name}").mkdir(parents=True, exist_ok=True)
            shutil.copy("/tmp/trace.jsonl", f"/vol/frames/tao-s2s/{run_name}/{task_id}__trace.jsonl")
        Path(f"/vol/frames/tao-s2s/{run_name}").mkdir(parents=True, exist_ok=True)
        Path(f"/vol/frames/tao-s2s/{run_name}/{task_id}__result.json").write_text(json.dumps(out))
        VOL.commit()
    out["wall_s"] = round(time.time() - t0, 1)
    for f, k in (("/tmp/cosim.jsonl", "cosim_log"), ("/tmp/isaac.log", "isaac_log_tail"), ("/tmp/engine.log", "engine_log_tail")):
        if Path(f).exists():
            out[k] = Path(f).read_text(errors="replace")[-3000:]
    return out


WIRE = {"track_rad", "joint_rad", "gripper", "pixel", "gain", "jpeg", "delay", "image_delay", "real_grip",
        "real_grip_rate", "real_grip_held"}


@app.local_entrypoint()
def main(reps: int = 2, tasks: str = "", plain: bool = False, tag: str = "s29"):
    pub = json.loads((PACK / "engine" / "rc_engine" / "assets" / "variation" / "public.json").read_text())
    pub.pop("notes", None)
    profile = {**pub, "profile": "eval", "fixture_pose": {"xy_m": 0.0, "yaw_deg": 0.0}, "rooms": ["real_cell"]}
    d = ROOT / "tracks" / "D_eval"
    roots = {"dev": d / "packs_dev", "hard": d / "packs_hard" / "packs"}
    cal = json.loads((d / "cal_set.json").read_text())["groups"]
    jobs = [(None, t) for t in PUBLIC] + [(json.loads((roots[v["set"]] / f"{t}.json").read_text()), t)
                                         for v in cal.values() for t in v["tasks"]]
    if tasks:
        want = set(tasks.split(","))
        jobs = [j for j in jobs if j[1] in want]
    seeds = list(range(101, 101 + reps))
    name = f"{tag}_{'plain' if plain else 'isaac'}_r{reps}_{time.strftime('%H%M%S')}"
    print(f"[s2s] {len(jobs)} tasks x {reps} reps, {'MuJoCo' if plain else 'Isaac'} physics -> {name}")
    res = list(run_task.starmap([(task, tid, seeds, profile, NOISE, PHOTO_CFG, not plain, name) for task, tid in jobs],
                                return_exceptions=True))
    res = [r if isinstance(r, dict) else {"error": repr(r)[:500]} for r in res]
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / f"{name}.json").write_text(json.dumps(res, indent=1))
    for r in res:
        eps = r.get("episodes", [])
        ok = sum(bool(e.get("success")) for e in eps)
        pts = sum(e.get("score") or 0 for e in eps) / max(1, len(eps))
        print(f"{r.get('task', '?'):28s} {ok}/{len(eps)}  {pts:6.1f} pts  {r.get('error', '') or ''}"
              f"{' runner errors' if r.get('runner_errors') else ''}")
    print("[s2s] saved", HERE / "results" / f"{name}.json")
