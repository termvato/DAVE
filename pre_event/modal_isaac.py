"""Isaac Sim 5.1 + Isaac Lab v2.3.2 stand-in on Modal (headless). See research_raw_20261127/18_isaac_on_modal.md.

STATUS 28 Nov: physics-only runs work (96/96, up to 1024 envs per L40S). Camera rendering (--cameras) CRASHES on
Modal with Isaac Sim 5.1: Modal's host driver 620.70.06 is too new for the 5.1 RTX renderer (segfault in
librtx.scenedb.plugin.so). Isaac Sim 6.2 renders fine on Modal L40S (smoke test), not on H100 (no RT cores).

Base: NVIDIA's public container nvcr.io/nvidia/isaac-sim:5.1.0 (anonymous pull works, no NGC login), Isaac Lab v2.3.2
cloned from GitHub and installed as in IsaacLab/docker/Dockerfile.base. Our isaac_standin scripts are mounted at
run time (no image rebuild when they change).

Commands (from the project folder, prefix `env -u PYTHONPATH .venv/bin/`):
  modal run modal_isaac.py::check --gpu L40S        # GPU / Vulkan stack check, does NOT start Isaac Sim
  modal run modal_isaac.py::main --gpu L40S --tag T --runs "nocam256:--num_envs 256 --num_batches 2;nocam1024:--num_envs 1024 --num_batches 1"
  modal run modal_isaac.py::smoke --version 62 --repeat 2 --gpu L40S   # Isaac Sim 6.2 render test (cold + warm)
Each run in --runs is launched one after the other in ONE container (so later launches show the warm start).
Outputs: isaac_standin/modal/out/<tag>_<run>.json (stats, timings, peak GPU memory), .log (full Kit log),
<tag>_<run>_sheet.png when --save_dir is given.

The owner accepted the NVIDIA Omniverse licence for these runs (28 Nov 2026, via the coordinator); ACCEPT_EULA and
OMNI_KIT_ACCEPT_EULA are set only in the run functions, never in check().
"""
import json
import os
import shlex
import subprocess
import threading
import time
from pathlib import Path

import modal

HERE = Path(__file__).parent
OUT = HERE / "isaac_standin" / "modal" / "out"
LAB = "/workspace/isaaclab"

def lab_image(sim_tag: str = "5.1.0", lab_tag: str = "v2.3.2"):
    return (
    modal.Image.from_registry(f"nvcr.io/nvidia/isaac-sim:{sim_tag}", add_python="3.11")
    .entrypoint([])
    .env({"ISAACSIM_ROOT_PATH": "/isaac-sim", "ISAACLAB_PATH": LAB, "LANG": "C.UTF-8",
          "DEBIAN_FRONTEND": "noninteractive", "PYTHONUNBUFFERED": "1"})
    .apt_install("build-essential", "cmake", "git", "libglib2.0-0", "ncurses-term", "wget", "vulkan-tools",
                 "pciutils")
    .run_commands(
        f"git clone --depth 1 --branch {lab_tag} https://github.com/isaac-sim/IsaacLab.git {LAB}",
        f"chmod +x {LAB}/isaaclab.sh && ln -sf /isaac-sim {LAB}/_isaac_sim",
        f"{LAB}/isaaclab.sh -p -m pip install toml",
        # flatdict 4.0.1 (an isaaclab dependency) has only an sdist whose setup.py imports pkg_resources, which the
        # newest setuptools dropped: in pip's isolated build env the core isaaclab install fails. Kit python already
        # has setuptools 78, so build it without isolation (28 Nov, measured). Do NOT pip install wheel/packaging
        # into Kit python: upgrading packaging broke Kit's pip (pip._vendor.packaging._structures missing).
        *([f"{LAB}/isaaclab.sh -p -m pip install 'setuptools<81'"] if not sim_tag.startswith("5") else []),
        f"{LAB}/isaaclab.sh -p -m pip install --no-build-isolation flatdict==4.0.1",
        f"{LAB}/isaaclab.sh -p {LAB}/tools/install_deps.py apt {LAB}/source",
        # Installing the isaaclab deps upgrades packaging 23.0 -> 26.x in Kit python and that breaks Kit's own pip
        # (ModuleNotFoundError pip._vendor.packaging._structures) for every later install; on Sim 6.2 a downgrade breaks it
        # the same way. Pin packaging to the version already installed (28 Nov, measured).
        # (isaaclab.sh prints terminal escape codes on stdout: keep only the requirement itself)
        f"{LAB}/isaaclab.sh -p -c 'import importlib.metadata as m; print(\"packaging==\" + m.version(\"packaging\"))'"
        " | grep -ao 'packaging==[0-9.]*' > /etc/pip_constraints.txt && cat -A /etc/pip_constraints.txt",
        # On Sim 6.2 isaaclab_rl (needs packaging<24) cannot install; the stand-in only needs isaaclab + assets.
        f"PIP_CONSTRAINT=/etc/pip_constraints.txt {LAB}/isaaclab.sh --install none"
        + ("" if sim_tag.startswith("5") else " || true"),
        f"{LAB}/isaaclab.sh -p -c 'import importlib.metadata as m; print(\"isaaclab\", m.version(\"isaaclab\"),"
        " m.version(\"isaaclab_assets\"))'",
    )
    .add_local_file(HERE / "isaac_standin" / "standin_gen.py", "/rc/isaac_standin/standin_gen.py")
    .add_local_file(HERE / "isaac_standin" / "contact_sheet.py", "/rc/isaac_standin/contact_sheet.py")
)


image = lab_image()
# Tried 28 Nov: lab_image("6.2.0", "v2.3.2") builds, but isaaclab_assets then fails to import
# (No module named 'omni.physics.tensors.impl'): Isaac Lab 2.3.2 needs Isaac Sim 5.x. Removed from the app.

app = modal.App("rc-isaac-standin", image=image)

# Isaac Sim 6.2.0 (newest public tag, 28 Nov): only for the renderer smoke test, to tell a driver-version problem
# (Modal hosts run driver 620.70.06; Isaac Sim 5.1 is validated on 580.65.06) from a gVisor problem.
image62 = (
    modal.Image.from_registry("nvcr.io/nvidia/isaac-sim:6.2.0", add_python="3.11")
    .entrypoint([])
    .add_local_file(HERE / "isaac_standin" / "modal" / "render_smoke.py", "/rc/render_smoke.py")
)
image51_smoke = image.add_local_file(HERE / "isaac_standin" / "modal" / "render_smoke.py", "/rc/render_smoke.py")


def _smoke(extra: str = "") -> dict:
    os.environ["ACCEPT_EULA"] = "Y"
    os.environ["OMNI_KIT_ACCEPT_EULA"] = "YES"
    os.environ["PRIVACY_CONSENT"] = "Y"
    t0 = time.time()
    p = subprocess.run(f"/isaac-sim/python.sh /rc/render_smoke.py /tmp/smoke.png {extra}", shell=True,
                       capture_output=True, text=True, timeout=1200)
    out = p.stdout + p.stderr
    keep = [ln for ln in out.splitlines() if any(k in ln for k in ("SMOKE", "[Error]", "[Fatal]", "crash", "Driver Version",
                                                                  "Segmentation", "Traceback", "Error:"))]
    r = {"rc": p.returncode, "wall_s": round(time.time() - t0, 1), "lines": keep[:120], "tail": out[-4000:],
         "gpu": sh("nvidia-smi --query-gpu=name,driver_version --format=csv,noheader")}
    if Path("/tmp/smoke.png").exists():
        r["png"] = Path("/tmp/smoke.png").read_bytes()
    return r


@app.function(image=image51_smoke, gpu="L40S", cpu=8, memory=32768, timeout=1500)
def smoke51(extra: str = "") -> dict:
    return _smoke(extra)


@app.function(image=image62, gpu="L40S", cpu=8, memory=32768, timeout=1500)
def smoke62(extra: str = "", repeat: int = 1) -> dict:
    r = _smoke(extra)
    r["repeats"] = [{"wall_s": r["wall_s"], "smoke": [ln for ln in r["lines"] if "SMOKE" in ln]}]
    for _ in range(repeat - 1):  # same container: shows the warm (shader-cache) start
        r2 = _smoke(extra)
        r["repeats"].append({"wall_s": r2["wall_s"], "smoke": [ln for ln in r2["lines"] if "SMOKE" in ln]})
    return r


@app.local_entrypoint()
def smoke(version: str = "62", extra: str = "", repeat: int = 1, gpu: str = "L40S"):
    t0 = time.time()
    fn = (smoke62 if version == "62" else smoke51).with_options(gpu=gpu)
    r = fn.remote(extra, repeat) if version == "62" else fn.remote(extra)
    OUT.mkdir(parents=True, exist_ok=True)
    png = r.pop("png", None)
    if png:
        (OUT / f"smoke{version}_{gpu}.png").write_bytes(png)
    r["local_total_s"] = round(time.time() - t0, 1)
    (OUT / f"smoke{version}_{gpu}.json").write_text(json.dumps(r, indent=1))
    print("\n".join(r["lines"][:60]))
    print("rc", r["rc"], "wall", r["wall_s"], "local", r["local_total_s"], "png", bool(png), r["gpu"])
    for x in r.get("repeats", []):
        print("repeat", x)


def sh(cmd: str, timeout: int = 60) -> str:
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout + p.stderr).strip()
    except Exception as e:  # noqa: BLE001
        return f"ERR {e!r}"


def gpu_report() -> dict:
    """GPU / graphics stack, without starting Isaac Sim."""
    r = {}
    r["nvidia-smi"] = sh("nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv")
    r["env"] = {k: v for k, v in os.environ.items() if "NVIDIA" in k or k.startswith("VK_") or "MODAL_GPU" in k}
    r["icd_files"] = sh("ls -la /etc/vulkan/icd.d /usr/share/vulkan/icd.d /etc/glvnd/egl_vendor.d "
                        "/usr/share/glvnd/egl_vendor.d 2>&1; cat /etc/vulkan/icd.d/*.json 2>&1 | head -30")
    r["nvidia_libs"] = sh("ldconfig -p | grep -Ei 'nvidia|libcuda' | awk '{print $1}' | sort -u")
    r["libs_found"] = sh("find / -xdev \\( -name 'libGLX_nvidia*' -o -name 'libnvidia-gl*' -o -name 'libEGL_nvidia*' "
                         "-o -name 'libnvidia-rtcore*' -o -name 'libnvoptix*' -o -name 'libnvidia-glvkspirv*' "
                         "-o -name 'libnvidia-glcore*' \\) 2>/dev/null | head -40", timeout=120)
    r["mounts"] = sh("grep -i nvidia /proc/mounts | awk '{print $2}' | head -60")
    r["vulkaninfo"] = sh("vulkaninfo --summary 2>&1 | head -60", timeout=60)
    r["uname"] = sh("uname -a; cat /etc/os-release | head -3; nproc; free -g | head -2")
    return r


@app.function(gpu="L40S", cpu=8, memory=32768, timeout=900)
def check_gpu() -> dict:
    return gpu_report()


@app.function(gpu="L40S", cpu=8, memory=32768, timeout=3600)
def run_standin(runs: list[tuple[str, str]], t_called: float, sheet: bool = True) -> list[dict]:
    return _run_standin(runs, t_called, sheet)


def _run_standin(runs: list[tuple[str, str]], t_called: float, sheet: bool = True) -> list[dict]:
    t_entry = time.time()
    os.environ["ACCEPT_EULA"] = "Y"
    os.environ["OMNI_KIT_ACCEPT_EULA"] = "YES"
    os.environ["PRIVACY_CONSENT"] = "Y"
    gpu = sh("nvidia-smi --query-gpu=name,driver_version --format=csv,noheader")
    peak = {"mib": 0}
    stop = threading.Event()

    def poll():
        while not stop.is_set():
            try:
                v = int(sh("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits", 10).split()[0])
                peak["mib"] = max(peak["mib"], v)
            except Exception:  # noqa: BLE001
                pass
            stop.wait(0.5)

    th = threading.Thread(target=poll, daemon=True)
    th.start()
    results = []
    for name, argstr in runs:
        peak["mib"] = 0
        stats_path = f"/tmp/stats_{name}.json"
        cmd = [f"{LAB}/isaaclab.sh", "-p", "/rc/isaac_standin/standin_gen.py", "--headless",
               *shlex.split(argstr), "--stats_json", stats_path]
        print("::", " ".join(cmd), flush=True)
        t0 = time.time()
        marks = {}
        lines = []
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd="/rc")
        for line in p.stdout:
            dt = time.time() - t0
            line = line.rstrip()
            lines.append(f"{dt:7.1f} {line}")
            for key, pat in (("envs_line", "[standin] envs="), ("home_q", "[standin] home q"),
                             ("first_batch_done", "[batch 0]"), ("summary", "[standin] SUMMARY")):
                if key not in marks and pat in line:
                    marks[key] = round(dt, 1)
            if any(k in line for k in ("[standin]", "[batch", "Error", "error:", "Traceback", "EULA", "Vulkan",
                                        "GPU", "vk")):
                print(f"{dt:7.1f} {line[:300]}", flush=True)
        rc = p.wait()
        wall = time.time() - t0
        stats = json.loads(Path(stats_path).read_text()) if Path(stats_path).exists() else None
        r = {"name": name, "args": argstr, "rc": rc, "launch_to_exit_s": round(wall, 1), "marks_s": marks,
             "peak_gpu_mem_mib": peak["mib"], "gpu": gpu, "stats": stats, "full_log": "\n".join(lines)}
        crash = sorted(Path("/isaac-sim/kit/data/Kit/Isaac-Sim/5.1").glob("*.py.txt"))
        if crash:
            r["crash_py"] = crash[-1].read_text()[-6000:]
            for c in crash:
                c.rename(str(c) + ".seen")
        sd = None
        toks = shlex.split(argstr)
        if "--save_dir" in toks:
            sd = toks[toks.index("--save_dir") + 1]
        if sheet and sd and Path(sd).exists():
            eps = sorted(Path(sd).glob("*.npz"))
            r["n_npz"] = len(eps)
            r["npz_mb"] = round(sum(e.stat().st_size for e in eps) / 1e6, 1)
            if eps:
                png = f"/tmp/sheet_{name}.png"
                r["sheet_log"] = sh(f"/isaac-sim/python.sh /rc/isaac_standin/contact_sheet.py {eps[0]} {png}", 300)
                if Path(png).exists():
                    r["sheet_png"] = Path(png).read_bytes()
        results.append(r)
        print(f"== {name}: rc={rc} wall {wall:.0f}s marks {marks} peak {peak['mib']} MiB "
              f"success {stats and stats.get('success')}/{stats and stats.get('episodes')} "
              f"eps/h {stats and stats.get('episodes_per_hour')}", flush=True)
    stop.set()
    results[0]["container_timing"] = {"called_to_entry_s": round(t_entry - t_called, 1),
                                      "entry_to_end_s": round(time.time() - t_entry, 1)}
    return results


@app.local_entrypoint()
def main(gpu: str = "L40S", runs: str = "nocam32:--num_envs 32 --num_batches 1", tag: str = "", cpu: int = 8):
    rl = []
    for part in runs.split(";"):
        part = part.strip()
        if part:
            n, a = part.split(":", 1)
            rl.append((n.strip(), a.strip()))
    tag = tag or f"{gpu}_{time.strftime('%H%M%S')}"
    OUT.mkdir(parents=True, exist_ok=True)
    t_called = time.time()
    fn = run_standin.with_options(gpu=gpu, cpu=cpu)
    res = fn.remote(rl, t_called)
    total = time.time() - t_called
    for r in res:
        png = r.pop("sheet_png", None)
        if png:
            (OUT / f"{tag}_{r['name']}_sheet.png").write_bytes(png)
        r["local_call_total_s"] = round(total, 1)
        (OUT / f"{tag}_{r['name']}.log").write_text(r.pop("full_log"))
        (OUT / f"{tag}_{r['name']}.json").write_text(json.dumps(r, indent=1, default=str))
        s = r["stats"] or {}
        print(f"{r['name']}: rc {r['rc']} success {s.get('success')}/{s.get('episodes')} eps/h {s.get('episodes_per_hour')}"
              f" sim-only eps/h {s.get('sim_wall_only_eps_per_hour')} launch->exit {r['launch_to_exit_s']}s "
              f"marks {r['marks_s']} peak {r['peak_gpu_mem_mib']} MiB")
    print("container", res[0].get("container_timing"), "local total", round(total, 1), "s")


@app.local_entrypoint()
def check(gpu: str = "L40S"):
    r = check_gpu.with_options(gpu=gpu).remote()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"gpucheck_{gpu}.json").write_text(json.dumps(r, indent=1))
    for k, v in r.items():
        print(f"--- {k}\n{v if isinstance(v, str) else json.dumps(v, indent=1)}")
