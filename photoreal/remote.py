# /// script
# requires-python = "==3.11.*"  # same Python as the container image
# dependencies = ["modal>=1.0"]
# ///
"""Run the LiDAR jobs (lidar_score, scoreboard geometry, bake_plane, fit_poses, room_score, ...) on a Modal CPU
container instead of the Mac. Same scripts, same arguments, same outputs written locally.

    cd photoreal/lidar
    uv run ../remote.py score ../../tmp/<you>/model [--capture all|both|1|2|3] [--every 6]   # all = 1, 2 and 3 (default) --note "..."
    uv run ../remote.py run lidar_score.py <same args as locally>   # any photoreal/*.py by name
    uv run ../remote.py run ../../tmp/<you>/my_analysis.py <args>    # or any script path in the repo
    uv run ../remote.py bake <bake_plane.py args>        # = run bake_plane.py ...
    uv run ../remote.py fit <fit_poses.py args>          # = run fit_poses.py ...
    uv run ../remote.py room <room_score.py args>        # = run room_score.py ...
    uv run ../remote.py upload                           # sync the static inputs (also done before every run)
    cd photoreal/web   # GPU renders on an L4 (headless Chromium WebGPU on NVIDIA Vulkan), files into the local out dir:
    uv run ../remote.py render render.mjs ../../tmp/<you>/r --states states_real.json --frames 0,6 --set background=1
    uv run ../remote.py render capture_compare.mjs ../../tmp/<you>/c ../../capture/lidar/out_metric/scan_cameras_world.json --frames 0,300 --scale 0.25
    uv run ../remote.py render profile.mjs ../../tmp/<you>/p --frames 20
    options anywhere: --dry (print what would be sent, no Modal call), --cores N (default 16; bake 32),
    --profile (use the active ~/.modal.toml profile instead of .env)
    cd photoreal/web   # batch recorder (fast renderer) on H100s, videos into the volume rc-photoreal-record:
    uv run ../remote.py record ../../tmp/<you>/rec --states <header.json> --episodes 0-19 --gpus 2 --instances 1

The static inputs (both captures' depth, confidence, poses, rgb.mp4, people masks; web/assets/scene) live on the
Modal Volume `rc-photoreal-lidar`; files whose size or mtime changed are re-uploaded before each run. Each run
ships only photoreal/*.py, photoreal/measured/*.json and the files its arguments name (a model prefix ships
<prefix>.f32 and <prefix>.json). The container mirrors the repository layout and working directory, so relative
paths work unchanged. Files the script writes come back to the same paths; lines it appends to
photoreal/measured/*.jsonl are appended to the local histories. The LiDAR ray cache (tmp/lidar_ray_cache) lives
on a second volume, so it is built once for all agents; the static inputs are mounted read-only.

Credentials: MODAL_TOKEN_ID, MODAL_TOKEN_SECRET (and MODAL_PROFILE) from the repository's .env, never printed; or
--profile to use the active ~/.modal.toml profile instead.
Cost: CPU containers, 16 physical cores (32 for bake, --cores N to choose) and 2 GiB per core; each run prints its seconds and dollar cost at Modal's
list prices (https://modal.com/pricing, 28 Nov 2026: $0.0000131 per physical core per second, $0.00000222 per
GiB per second).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
HERE = REPO / "photoreal"
VOLUME = "rc-photoreal-lidar"
SYNC = ["capture/lidar/fe57344849/depth", "capture/lidar/fe57344849/confidence", "capture/lidar/fe57344849/rgb.mp4",
        "capture/lidar/fe57344849/camera_matrix.csv", "capture/lidar/fe57344849/odometry.csv",
        "capture/lidar/out_metric",
        "capture/lidar/cap2/257f4ff57c/depth", "capture/lidar/cap2/257f4ff57c/confidence",
        "capture/lidar/cap2/257f4ff57c/rgb.mp4", "capture/lidar/cap2/257f4ff57c/camera_matrix.csv",
        "capture/lidar/cap2/257f4ff57c/odometry.csv", "capture/lidar/cap2/out_metric",
        "capture/lidar/cap3/71b3f7e736/depth", "capture/lidar/cap3/71b3f7e736/confidence",
        "capture/lidar/cap3/71b3f7e736/rgb.mp4", "capture/lidar/cap3/71b3f7e736/camera_matrix.csv",
        "capture/lidar/cap3/71b3f7e736/odometry.csv", "capture/lidar/cap3/out_metric",
        "photoreal/web/assets/scene", "photoreal/web/out/real", "photoreal/web/out/real_heldout"]
CAPTURES = {"1": ("../../capture/lidar/fe57344849", "../../capture/lidar/out_metric"),
            "2": ("../../capture/lidar/cap2/257f4ff57c", "../../capture/lidar/cap2/out_metric"),
            "3": ("../../capture/lidar/cap3/71b3f7e736", "../../capture/lidar/cap3/out_metric")}  # 3: after dark, 16:41
ALIASES = {"bake": "bake_plane.py", "fit": "fit_poses.py", "room": "room_score.py"}
CORES = 16  # physical cores; memory 2 GiB per core
CORE_S, GIB_S = 0.0000131, 0.00000222


def credentials(profile: bool) -> None:
    """Point the Modal client at the chosen account before it is imported."""
    if profile:
        for k in ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET"):
            os.environ.pop(k, None)
        return
    env = dict(l.split("=", 1) for l in (REPO / ".env").read_text().splitlines() if "=" in l and not l.startswith("#"))
    env = {k.strip(): v.strip().strip('"').strip("'") for k, v in env.items()}
    if not env.get("MODAL_TOKEN_ID") or not env.get("MODAL_TOKEN_SECRET"):
        raise SystemExit("remote.py: .env needs MODAL_TOKEN_ID and MODAL_TOKEN_SECRET; "
                         "or pass --profile to use the active ~/.modal.toml profile")
    for k in ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "MODAL_PROFILE"):
        if env.get(k):
            os.environ[k] = env[k]


def local_inventory() -> dict[str, list]:
    inv = {}
    for rel in SYNC:
        p = REPO / rel
        if not p.exists():
            raise FileNotFoundError(p)
        for f in ([p] if p.is_file() else sorted(x for x in p.rglob("*") if x.is_file())):
            st = f.stat()
            inv[str(f.relative_to(REPO))] = [st.st_size, int(st.st_mtime)]
    return inv


def shipped(argv: list[str], cwd: Path) -> dict[str, bytes]:
    """Scripts, small measurements and every local file the arguments name, keyed by repo-relative path."""
    files = [f for f in HERE.rglob("*.py") if not {"node_modules", ".venv", "out"} & set(f.relative_to(HERE).parts)]
    files += list((HERE / "measured").glob("*.json"))
    for a in argv:
        for part in a.split(":"):  # bake_plane --cap DIR:CAMS:MASKS
            p = (cwd / part).resolve()
            for c in [p] + [Path(str(p) + ext) for ext in (".f32", ".json")]:
                if c.is_file() and REPO in c.parents and not str(c.relative_to(REPO)).startswith(("capture/", "photoreal/web/assets/scene/")):
                    files.append(c)
            if p.is_dir() and REPO / "tmp" in p.parents:  # an output folder under tmp/: ship what is in it (renders)
                files += [f for f in p.rglob("*") if f.is_file() and f.suffix not in (".npy", ".npz")]  # not old residuals
    size = sum(f.stat().st_size for f in set(files))
    if size > 300e6:
        raise SystemExit(f"remote.py: the arguments name {size / 1e6:.0f} MB of local files (limit 300 MB)")
    return {str(f.relative_to(REPO)): f.read_bytes() for f in set(files)}


def write_back(out: dict) -> None:
    for rel, data in out["files"].items():
        p = REPO / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if rel.startswith("photoreal/measured/") and rel.endswith(".jsonl"):
            with p.open("ab") as fh:
                fh.write(data)
        else:
            p.write_bytes(data)
        print(f"  <- {rel} ({len(data)} B)")
    cost = out["seconds"] * (out["cores"] * CORE_S + 2 * out["cores"] * GIB_S)
    print(f"remote {out['script']}: {out['seconds']:.0f} s on {out['cores']} cores / {2 * out['cores']} GiB = ${cost:.4f}")


# ------------------------------------------------------------------ Modal side
if __name__ == "__main__":
    credentials("--profile" in sys.argv)  # before modal reads its configuration on import
import modal  # noqa: E402

image = (modal.Image.debian_slim(python_version="3.11")
         .apt_install("libgl1", "libgomp1", "libglib2.0-0")
         .pip_install("open3d==0.19.0", "numpy<2", "opencv-python-headless", "pillow", "trimesh", "scipy", "matplotlib"))
vol = modal.Volume.from_name(VOLUME, create_if_missing=True)  # static inputs, mounted read-only in the containers
cache_vol = modal.Volume.from_name(VOLUME + "-cache", create_if_missing=True)  # LiDAR ray and video frame caches
app = modal.App("rc-photoreal-lidar", image=image)


@app.function(cpu=CORES, memory=2 * CORES * 1024, volumes={"/vol": vol.read_only(), "/cache": cache_vol}, timeout=3600)
def run(script: str, argv: list[str], cwd_rel: str, files: dict[str, bytes], cores: int) -> dict:
    import subprocess

    import tempfile

    t0 = time.time()  # billed time starts at container start; this misses only the image boot
    # A fresh tree per call: Modal reuses a warm container for the next call (both captures of `score`).
    repo = Path(tempfile.mkdtemp(prefix="run_")) / "repo"
    (repo / "tmp").mkdir(parents=True, exist_ok=True)
    (Path("/cache/lidar_ray_cache")).mkdir(parents=True, exist_ok=True)
    os.symlink("/vol/repo/capture", repo / "capture")
    os.symlink("/cache/lidar_ray_cache", repo / "tmp" / "lidar_ray_cache")
    (repo / "photoreal/web/assets").mkdir(parents=True, exist_ok=True)
    os.symlink("/vol/repo/photoreal/web/assets/scene", repo / "photoreal/web/assets/scene")
    (repo / "photoreal/web/out").mkdir(parents=True, exist_ok=True)
    os.symlink("/vol/repo/photoreal/web/out/real", repo / "photoreal/web/out/real")
    os.symlink("/vol/repo/photoreal/web/out/real_heldout", repo / "photoreal/web/out/real_heldout")
    for rel, data in files.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_bytes(data)
    cwd = repo / cwd_rel
    cwd.mkdir(parents=True, exist_ok=True)
    for a in argv:  # output prefixes: their folders must exist, as they do locally
        if "/" in a and not a.startswith("-"):
            p = (cwd / a).resolve()
            if repo in p.parents and not str(p).startswith(("/vol", str(repo / "capture"))):
                p.parent.mkdir(parents=True, exist_ok=True)
    def walk() -> list[Path]:  # os.walk does not follow the symlinks into the volume
        return [Path(d) / f for d, _, fs in os.walk(repo) for f in fs]
    before = {p: p.stat().st_mtime for p in walk()}
    subprocess.run([sys.executable, str(repo / script), *argv], cwd=cwd, check=True)
    seconds = time.time() - t0
    cache_vol.commit()  # keep the ray cache
    # Only outputs come back: files under tmp/, files at a path an argument names (output prefixes such as
    # fit_poses.py's pose_fit.json), and lines appended to measured/*.jsonl. Other files the script rewrote are not
    # copied over the local tree (they would undo other agents' concurrent edits); they are listed.
    named = [str((cwd / a).resolve()) for a in argv if "/" in a and not a.startswith("-")]
    out, skipped = {}, []
    for p in walk():
        if "__pycache__" in p.parts or before.get(p) == p.stat().st_mtime:
            continue
        rel = str(p.relative_to(repo))
        if rel.startswith("tmp/") or (rel.startswith("photoreal/measured/") and rel.endswith(".jsonl")) or any(str(p).startswith(n) for n in named):
            out[rel] = p.read_bytes()
        else:
            skipped.append(rel)
    if skipped:
        print(f"not copied back (not under tmp/ nor named by an argument): {skipped}")
    return {"script": script, "seconds": seconds, "files": out, "cores": cores}


# GPU renders: the same page and render.mjs / capture_compare.mjs as on the Mac, headless Chromium WebGPU on Linux
# NVIDIA through Vulkan (as modal_render.py). photoreal/web (without node_modules and out) is mounted per run.
ICD = '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0","api_version":"1.3"}}'
CHROME_ARGS = "--use-vulkan=native --use-angle=vulkan --disable-vulkan-surface --enable-features=Vulkan,VulkanFromANGLE,DefaultANGLEVulkan"
WEB = HERE / "web"
GPU_RATE = {"T4": 0.000164, "L4": 0.000222, "A10": 0.000306, "H100": 0.001097}  # $/s, https://modal.com/pricing (28 Nov 2026)
render_base = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("curl", "ca-certificates", "libvulkan1", "vulkan-tools", "mesa-vulkan-drivers", "ffmpeg")
    .run_commands("curl -fsSL https://deb.nodesource.com/setup_22.x | bash -", "apt-get install -y nodejs")
    # Modal mounts its own /etc/vulkan/icd.d/nvidia_icd.json at run time (libGLX_nvidia, which fails without an X
    # server: "Could not get vkCreateInstance"), so ours lives elsewhere and VK_ICD_FILENAMES selects it.
    .run_commands("mkdir -p /opt/vulkan", f"echo '{ICD}' > /opt/vulkan/nvidia_egl_icd.json")
    .env({"NVIDIA_DRIVER_CAPABILITIES": "all", "CHROME_ARGS": CHROME_ARGS, "VK_ICD_FILENAMES": "/opt/vulkan/nvidia_egl_icd.json"})
    .add_local_file(WEB / "package.json", "/web/package.json", copy=True)
    .add_local_file(WEB / "package-lock.json", "/web/package-lock.json", copy=True)
    .run_commands("cd /web && npm ci && npx playwright install --with-deps chromium")
)
render_image = render_base.add_local_dir(WEB, "/web", ignore=["node_modules", "out", "**/*.ply"])
render_app = modal.App("rc-photoreal-render", image=render_image)

# Batch recorder (web/record.mjs, fast renderer): the same browser set-up plus the Python of the delivery pass
# (camera/deliver_stream.py: pillow's libjpeg-turbo JPEG stage, then ffmpeg libx264), videos into a volume.
record_image = (render_base.pip_install("numpy==2.4.6", "pillow==13.0.0")  # as photoreal/pyproject.toml
                .add_local_dir(WEB, "/web", ignore=["node_modules", "out", "**/*.ply"])
                .add_local_dir(HERE / "camera", "/camera", ignore=["__pycache__"]))
rec_vol = modal.Volume.from_name("rc-photoreal-record", create_if_missing=True)


@render_app.function(gpu="H100", cpu=16, memory=32 * 1024, timeout=3 * 3600, image=record_image,
                     volumes={"/vol": vol.read_only(), "/rec": rec_vol})
def gpu_record(run: str, shard: int, argv: list[str], states: dict[str, bytes], fetch: int) -> dict:
    """node record.mjs /rec/<run>/shard<k> <argv> in /web. `states`: the states header and its float32 file when they
    are not on the static volume ("@STATES" in argv is the header's path). Returns the manifest, the first `fetch`
    episodes' videos, and what the container was."""
    import subprocess
    import tempfile

    t0 = time.time()
    d = Path(tempfile.mkdtemp(prefix="states_"))
    for name, data in states.items():
        (d / name).write_bytes(data)
    out = Path(f"/rec/{run}/shard{shard:02d}")
    out.mkdir(parents=True, exist_ok=True)
    header = str(d / next(n for n in states if n.endswith(".json"))) if states else ""
    subprocess.run(["node", "record.mjs", str(out), *(a.replace("@STATES", header).replace("@REPO", "/vol/repo") for a in argv)],
                   cwd="/web", check=True, env={**os.environ, "RECORD_PYTHON": sys.executable})
    manifest = json.loads((out / "manifest.json").read_text())
    files = {}
    for e in manifest["episodes"][:fetch]:
        for f in e["files"].values():
            files[f] = (out / f).read_bytes()
    rec_vol.commit()
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout.strip()
    return {"seconds": time.time() - t0, "manifest": manifest, "files": files, "gpu": gpu, "cpus": os.cpu_count(),
            "bytes": sum(p.stat().st_size for p in out.glob("*.mp4"))}


# Any of these (Modal picks one with capacity; L4 queued for 10+ minutes on 28 Nov). The GPU used is recorded.
GPUS = ["L4", "A10", "T4"]


@render_app.function(gpu=GPUS, cpu=4, memory=16 * 1024, timeout=3600, volumes={"/vol": vol.read_only()})
def gpu_render(steps: list[list[str]], diag: bool) -> dict:
    """Run `node <step...>` in /web for each step (one container, one snapshot of photoreal/web, so an export and the
    renders come from the same code); "@OUT" in a step is the output folder, "@REPO" the volume's repository copy.
    Returns the written files and the hash of web/src. diag prints the driver set-up."""
    import hashlib
    import subprocess
    import tempfile

    t0 = time.time()
    if diag:  # streamed, each step time-limited
        subprocess.run("nvidia-smi -L; ls -la /dev/nvidia* 2>&1; cat /etc/vulkan/icd.d/nvidia_icd.json; echo; "
                       "VK_LOADER_DEBUG=error,warn timeout 60 vulkaninfo --summary 2>&1 | grep -E 'deviceName|driverName|ERROR'",
                       shell=True)
    if not Path("/web/assets/scene/scene.json").exists():
        raise FileNotFoundError("/web/assets/scene/scene.json")
    outdir = tempfile.mkdtemp(prefix="out_")  # fresh per call: warm containers are reused
    for step in steps:
        subprocess.run(["node", *(a.replace("@OUT", outdir).replace("@REPO", "/vol/repo") for a in step)], cwd="/web", check=True)
    files = {str(p.relative_to(outdir)): p.read_bytes() for p in Path(outdir).rglob("*") if p.is_file()}
    # Hash of everything the page loads or runs (code, assets, scene, batch scripts), not node_modules or outputs.
    web = sorted(p for p in Path("/web").rglob("*") if p.is_file() and not {"node_modules", "out"} & set(p.relative_to("/web").parts))
    src = hashlib.sha1(b"".join(str(p).encode() + p.read_bytes() for p in web)).hexdigest()[:10]
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout.strip()
    return {"seconds": time.time() - t0, "files": files, "src_sha": src, "gpu": gpu}


# People masks (splat/people_masks.py, Mask R-CNN) on a GPU: the capture is read from the volume, the npz comes back.
torch_image = (modal.Image.debian_slim(python_version="3.11").apt_install("libgl1", "libglib2.0-0")
               .pip_install("torch", "torchvision", "opencv-python-headless", "numpy"))
masks_app = modal.App("rc-photoreal-masks", image=torch_image)


@masks_app.function(gpu=GPUS, cpu=4, memory=16 * 1024, timeout=3600, volumes={"/vol": vol.read_only()})
def gpu_masks(script: bytes, args: list[str]) -> dict:
    """python <script> <args> with "@REPO" = the volume's repository copy and "@OUT" = a fresh output file."""
    import subprocess
    import tempfile

    t0 = time.time()
    d = Path(tempfile.mkdtemp(prefix="masks_"))
    (d / "script.py").write_bytes(script)
    args = [a.replace("@REPO", "/vol/repo").replace("@OUT", str(d / "out.npz")) for a in args]
    subprocess.run([sys.executable, str(d / "script.py"), *args], check=True)
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout.strip()
    return {"seconds": time.time() - t0, "npz": (d / "out.npz").read_bytes(), "gpu": gpu}


def masks_main(rest: list[str], cwd: Path) -> None:
    """masks <capture dir> <out npz> [--every 2]: people masks of a capture video (splat/people_masks.py);
    masks --images <folder of real_*.png> <out npz>: people masks of still frames (people_masks_images.py)."""
    images = rest[0] == "--images"
    rest = rest[1:] if images else rest
    src, out = (cwd / rest[0]).resolve(), (cwd / rest[1]).resolve()
    if images:
        script, args = HERE / "people_masks_images.py", ["@REPO/" + str(src.relative_to(REPO)), "@OUT"]
    else:
        every = rest[rest.index("--every") + 1] if "--every" in rest else "2"
        script, args = HERE / "splat" / "people_masks.py", ["@REPO/" + str(src.relative_to(REPO)), "@OUT", "--every", every]
    with modal.enable_output(), masks_app.run():
        sync(vol, False)
        r = gpu_masks.remote(script.read_bytes(), args)
    out.write_bytes(r["npz"])
    rate = next(v for k, v in GPU_RATE.items() if k in r["gpu"])
    print(f"{out} ({len(r['npz'])} B); {r['seconds']:.0f} s on {r['gpu']} = ${r['seconds'] * (rate + 4 * CORE_S + 16 * GIB_S):.4f}")


def sync(vol, dry: bool) -> None:
    """Upload the static files whose size or mtime changed. One sync at a time on this machine (a lock file): several
    agents launching runs together would otherwise upload the same files at once and collide on the volume."""
    import fcntl

    lock = (REPO / "tmp" / "remote_sync.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX)  # released when the process exits or the file is closed
    inv = local_inventory()
    remote = json.loads(b"".join(vol.read_file("manifest.json"))) if any(e.path == "manifest.json" for e in vol.listdir("/")) else {}
    todo = [r for r, v in inv.items() if remote.get(r) != v]
    print(f"volume {VOLUME}: {len(inv)} static files, {len(todo)} to upload "
          f"({sum(inv[r][0] for r in todo) / 1e6:.0f} MB)")
    if dry or not todo:
        lock.close()
        return
    with vol.batch_upload(force=True) as b:
        for r in todo:
            b.put_file(str(REPO / r), f"/repo/{r}")
    import io
    with vol.batch_upload(force=True) as b:
        b.put_file(io.BytesIO(json.dumps(inv).encode()), "/manifest.json")
    lock.close()


def render_main(rest: list[str], cwd: Path, dry: bool) -> None:
    """render <render.mjs|capture_compare.mjs|export_static.mjs|profile.mjs> <local out dir> [script args]: GPU run on
    Modal (L4), files into the local out dir (profile.mjs: profile.json; export_static.mjs: model.f32/.json).
    capture_compare.mjs takes its cameras json first, as locally (read from the volume's copy of capture/).
    steps <local out dir> <json list of node argument lists>: several scripts in one container (one code snapshot)."""
    out = (cwd / rest[1]).resolve()
    diag = "--diag" in rest
    rest = [a for a in rest if a != "--diag"]
    gpu = None  # --gpu L4|A10|T4 pins the GPU type (benchmarks must compare on one type)
    if "--gpu" in rest:
        i = rest.index("--gpu"); gpu = rest[i + 1]; rest = rest[:i] + rest[i + 2:]
    cpu = 4  # --cpu N: physical cores for the container (several browser pages per GPU need more)
    if "--cpu" in rest:
        i = rest.index("--cpu"); cpu = int(rest[i + 1]); rest = rest[:i] + rest[i + 2:]
    if rest[0] == "steps":
        steps = json.loads(rest[2])
    else:
        script, argv = rest[0], rest[2:]
        if script == "capture_compare.mjs":
            cams = (cwd / argv[0]).resolve()
            if REPO / "capture" not in cams.parents:
                raise SystemExit("capture_compare: the cameras json must be under capture/ (it is read from the volume)")
            steps = [[script, "@REPO/" + str(cams.relative_to(REPO)), "@OUT", *argv[1:]]]
        elif script == "profile.mjs":
            steps = [[script, "--json", "@OUT/profile.json", *argv]]
        elif script == "export_static.mjs":
            steps = [[script, "@OUT/model", *argv]]
        elif script in ("render.mjs", "pt_bench.mjs", "raster_bench.mjs", "fast_gate.mjs"):
            steps = [[script, "@OUT", *argv]]
        else:
            raise SystemExit("render: script must be render.mjs, pt_bench.mjs, capture_compare.mjs, export_static.mjs or profile.mjs")
    print(f"GPU run ({' or '.join(GPUS)}): {steps} -> {out}")
    if dry:
        return
    t_wall = time.time()
    with modal.enable_output(), render_app.run():
        if any("@REPO" in a for st in steps for a in st):
            sync(vol, False)
        opts = {**({"gpu": gpu} if gpu else {}), **({"cpu": cpu, "memory": 4 * cpu * 1024} if cpu != 4 else {})}
        r = (gpu_render.with_options(**opts) if opts else gpu_render).remote(steps, diag)
    out.mkdir(parents=True, exist_ok=True)
    for name, data in r["files"].items():
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        (out / name).write_bytes(data)
    (out / "gpu_run.json").write_text(json.dumps({"src_sha": r["src_sha"], "seconds": round(r["seconds"], 1), "gpu": r["gpu"], "steps": steps}))
    rate = next(v for k, v in GPU_RATE.items() if k in r["gpu"]) + cpu * CORE_S + max(16, 4 * cpu) * GIB_S
    print(f"{len(r['files'])} files -> {out}; {r['seconds']:.0f} s on {r['gpu']} + {cpu} cores = ${r['seconds'] * rate:.4f} "
          f"(in-container time; container start and transfers add up to ~1 min: wall {time.time() - t_wall:.0f} s, "
          f"at most ${(time.time() - t_wall) * rate:.4f})")


def record_main(rest: list[str], cwd: Path, dry: bool) -> None:
    """record <local out dir> --states <header.json> [--episodes 0-19] [--gpus 10] [--instances 1] [--cpu 16]
    [--gpu H100] [--fetch 1] [--run NAME] [other record.mjs options: --set, --lag, --format, --variations, --seed,
    --limit-steps]: the batch recorder on up to --gpus GPU containers, the selected episodes split evenly between
    them. Videos stay on the Modal volume rc-photoreal-record under <run>/shard<k>/ (`modal volume get
    rc-photoreal-record <run> <dir>` brings them back); the manifests and the first --fetch episodes of each shard
    come back into the local out dir. Prints steps per second per GPU and the cost. A states header under
    photoreal/web/assets/scene/ is read from the static volume; any other is sent with the call (300 MB at most)."""
    out = (cwd / rest[0]).resolve()
    rest = rest[1:]

    def take(flag: str, default: str) -> str:
        nonlocal rest
        if flag not in rest:
            return default
        i = rest.index(flag); v = rest[i + 1]; rest = rest[:i] + rest[i + 2:]
        return v
    gpus, cpu, gpu = int(take("--gpus", "10")), int(take("--cpu", "16")), take("--gpu", "H100")
    fetch, run = int(take("--fetch", "1")), take("--run", time.strftime("rec_%m%d_%H%M%S"))
    states_path = (cwd / take("--states", "")).resolve()
    header = json.loads(states_path.read_text())
    n_total = len(header["episodes"]) if "episodes" in header else 1
    sel = take("--episodes", f"0-{n_total - 1}")
    idx = [i for part in sel.split(",") for i in (range(int(part.split("-")[0]), int(part.split("-")[-1]) + 1))]
    shards = [idx[k::gpus] for k in range(min(gpus, len(idx)))]
    on_volume = (REPO / "photoreal/web/assets/scene") in states_path.parents
    states = {}
    if on_volume:
        states_arg = "@REPO/" + str(states_path.relative_to(REPO))
    else:
        states_arg = "@STATES"
        states[states_path.name] = states_path.read_bytes()
        if "frames_f32" in header:
            states[header["frames_f32"]] = (states_path.parent / header["frames_f32"]).read_bytes()
        if sum(map(len, states.values())) > 300e6:
            raise SystemExit("record: states over 300 MB: put the header and its float32 file in photoreal/web/assets/scene/")
    steps = sum((header["episodes"][i]["count"] if "episodes" in header else len(header["frames"])) for i in idx)
    print(f"record run {run}: {len(idx)} episodes, {steps} steps, {len(shards)} x {gpu} with {cpu} cores -> volume rc-photoreal-record/{run}")
    if dry:
        return
    rate = GPU_RATE[gpu] + cpu * CORE_S + 2 * cpu * GIB_S
    t_wall = time.time()
    with modal.enable_output(), render_app.run():
        if on_volume:
            sync(vol, False)
        fn = gpu_record.with_options(gpu=gpu, cpu=cpu, memory=2 * cpu * 1024)
        calls = [fn.spawn(run, k, ["--states", states_arg, "--episodes", ",".join(map(str, sh)), *rest], states, fetch) for k, sh in enumerate(shards)]
        results = [c.get() for c in calls]
    out.mkdir(parents=True, exist_ok=True)
    total_s, rows = 0.0, []
    for k, r in enumerate(results):
        (out / f"manifest_shard{k:02d}.json").write_text(json.dumps(r["manifest"], indent=1))
        for name, data in r["files"].items():
            (out / name).write_bytes(data)
        sm = r["manifest"]["summary"]
        total_s += r["seconds"]
        rows.append({"shard": k, "gpu": r["gpu"], "cpus": r["cpus"], "container_s": round(r["seconds"], 1), "mp4_MB": round(r["bytes"] / 1e6, 1), **sm})
        print(f"  shard {k}: {r['gpu']}, {sm['steps']} steps in {sm['wall_s']} s = {sm['steps_per_s']} steps/s "
              f"(render {sm['render_ms_per_step_median']} ms per step, {sm['bakes']} bakes of {sm['bake_ms_median']} ms), "
              f"container {r['seconds']:.0f} s, {r['bytes'] / 1e6:.0f} MB of mp4")
    sps = sum(r["steps"] for r in rows) / max(r["wall_s"] for r in rows)
    summary = {"run": run, "gpu": gpu, "cpu": cpu, "shards": rows, "steps": steps, "steps_per_s_all_gpus": round(sps, 1),
               "container_seconds": round(total_s, 1), "cost_usd_in_container": round(total_s * rate, 3),
               "wall_s": round(time.time() - t_wall, 1), "cost_usd_upper_bound": round(len(shards) * (time.time() - t_wall) * rate, 3)}
    (out / "record_run.json").write_text(json.dumps(summary, indent=1))
    print(f"{steps} steps on {len(shards)} GPU(s): {sps:.1f} steps/s together; {total_s:.0f} container-seconds = ${total_s * rate:.3f} "
          f"(upper bound with container starts: ${summary['cost_usd_upper_bound']}); manifests and samples -> {out}")


def main() -> None:
    args = sys.argv[1:]
    dry, profile = "--dry" in args, "--profile" in args
    args = [a for a in args if a not in ("--dry", "--profile")]
    cores = None
    if "--cores" in args:
        i = args.index("--cores"); cores = int(args[i + 1]); args = args[:i] + args[i + 2:]
    if not args:
        raise SystemExit(__doc__)
    cmd, rest = args[0], args[1:]
    cwd = Path.cwd().resolve()
    if REPO not in cwd.parents and cwd != REPO:
        raise SystemExit(f"run from inside {REPO}")
    jobs = []
    if cmd == "score":
        model, opts = rest[0], rest[1:]
        cap = opts[opts.index("--capture") + 1] if "--capture" in opts else "all"
        if "--capture" in opts:
            i = opts.index("--capture"); opts = opts[:i] + opts[i + 2:]
        if "--every" not in opts:
            opts += ["--every", "6"]
        if "--confidence" not in opts:
            opts += ["--confidence", "1"]
        for c in ({"all": ["1", "2", "3"], "both": ["1", "2"]}.get(cap) or [cap]):
            cdir, meta = CAPTURES[c]
            rel = lambda p: os.path.relpath(HERE / "lidar" / p, cwd)
            jobs.append(("photoreal/lidar_score.py", [rel(cdir), rel(meta + "/scan_cameras_world.json"), model,
                                            f"{model}_cap{c}", "--masks", rel(meta + "/people_masks.npz"), *opts]))
    elif cmd == "run":
        script = (cwd / rest[0]) if (cwd / rest[0]).is_file() else HERE / rest[0]
        if not script.is_file() or REPO not in script.resolve().parents:
            raise SystemExit(f"no script {rest[0]} (looked in {cwd} and {HERE})")
        jobs.append((str(script.resolve().relative_to(REPO)), rest[1:]))
    elif cmd in ALIASES:
        jobs.append((f"photoreal/{ALIASES[cmd]}", rest))
    elif cmd == "masks":
        return masks_main(rest, cwd)
    elif cmd == "record":
        return record_main(rest, cwd, dry)
    elif cmd in ("render", "steps"):
        return render_main([cmd] + rest if cmd == "steps" else rest, cwd, dry)
    elif cmd != "upload":
        raise SystemExit(f"unknown command {cmd}")
    cwd_rel = str(cwd.relative_to(REPO))
    # Absolute paths inside the repository become relative to the working directory, which the container mirrors.
    rel = lambda a: ":".join(os.path.relpath(x, cwd) if x.startswith(str(REPO)) else x for x in a.split(":"))
    jobs = [(s, [rel(x) for x in argv]) for s, argv in jobs]
    payloads = []
    for script, argv in jobs:
        files = shipped([str(REPO / script), *argv], cwd)
        payloads.append(files)
        extra = sorted(r for r in files if not (r.startswith("photoreal/") and r.count("/") == 1) and "/measured/" not in r)
        print(f"{script} {' '.join(argv)}\n  cwd {cwd_rel}; ships {len(files)} files "
              f"({sum(map(len, files.values())) / 1e6:.1f} MB), named by the arguments: {extra}")
    if dry:
        print(f"static inputs: {len(local_inventory())} files (dry run: Modal not contacted)")
        return
    sync(vol, False)
    if not jobs:
        return
    with modal.enable_output(), app.run():
        n = cores or (32 if cmd == "bake" else CORES)
        fn = run.with_options(cpu=n, memory=2 * n * 1024)
        t0 = time.time()
        calls = [fn.spawn(s, a, cwd_rel, f, n) for (s, a), f in zip(jobs, payloads)]
        for c in calls:
            write_back(c.get())
        print(f"wall time including container start and transfers: {time.time() - t0:.0f} s "
              f"(upper bound on billed cost, {len(calls)} container(s): ${len(calls) * (time.time() - t0) * (n * CORE_S + 2 * n * GIB_S):.4f})")


if __name__ == "__main__":
    main()
