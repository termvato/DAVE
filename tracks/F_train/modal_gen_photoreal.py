"""Track F: the expert demos of modal_gen.py with the photoreal renderer as the cameras, on Modal H100s.

Same recorder, experts, task mix and LeRobot features as modal_gen.py (tracks/beta/recorder.py, unchanged); only the
six pictures differ: the three cameras and the three goal views are drawn by photoreal/web (headless Chromium with
WebGPU, fast renderer) at the engine's body poses and pass the real cameras' JPEG stage (quality 80, 4:2:2,
photoreal/closed_loop.py Page.jpegs) before LeRobot's h264. The physics runs with MuJoCo's pictures off; pictures
are drawn only for the episodes that succeeded, when they are written. As on the real arm, a picture shows the scene
one 20 Hz step before the joint reading it is stored with. The gripper reading is the engine's, untouched.

Per episode, from its seed alone (look()): hour of day, cloud, ceiling light level (one of LIGHTS lighting settings
drawn per shard, so a browser bakes few of them), side-camera pose jitter around the calibrated cameras, exposure.
They are written to meta/photoreal_episodes.jsonl of the dataset (episode_index, seed, the knobs).

Seeds from 80,000,000. Parts go to the volume rc-aym-data under <name>_parts/, the merged dataset to
rc-aym-data:/<name> and, for modal_flux.py, to rc-aym-runs:/data/<name>.

NEEDS tracks/beta (branch track/beta-datagen): here, or a worktree of that branch at tmp/photodata/beta_wt.

  M=/Users/aymeric/Documents/Code/DAVE/ultisim/.venv/bin/modal
  $M run tracks/F_train/modal_gen_photoreal.py::main --name photoreal_smoke --shards 8 --gpus 1 --tries 1.6 --pictures both
  $M run tracks/F_train/modal_gen_photoreal.py::check_main --name photoreal_smoke --engine photoreal_smoke_engine
  $M run --detach tracks/F_train/modal_gen_photoreal.py::main --name photoreal_v1 --total 1200 --gpus 2 --procs 8
  $M run --detach tracks/F_train/modal_gen_photoreal.py::main --name photoreal_v1 --total 160 --gpus 2 --procs 8 --first-shard 1000
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] if len(HERE.parents) > 1 else HERE
BETA = ROOT / "tracks" / "beta" if (ROOT / "tracks" / "beta").exists() else ROOT / "tmp/photodata/beta_wt/tracks/beta"
ENGINE_PKG = ROOT / "reality-check-contestant-pack" / "reality-check-practice" / "engine" / "rc_engine"
PHOTO = ROOT / "photoreal"
RC = "/rc"
WEB = f"{RC}/photoreal/web"
SEED_BASE = 80_000_000
LIGHTS = 2  # lighting settings per shard (10 episodes at most): two bakes of 4 to 5 s per page
W = 640
STALL_S = 1800  # no shard finished for this long: the container's call fails (its finished groups are on the volume)
# Chromium finds the NVIDIA Vulkan driver through this file (photoreal/remote.py: libEGL_nvidia, not Modal's GLX one).
ICD = '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0","api_version":"1.3"}}'
CHROME_ARGS = "--use-vulkan=native --use-angle=vulkan --disable-vulkan-surface --enable-features=Vulkan,VulkanFromANGLE,DefaultANGLEVulkan"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("curl", "ca-certificates", "libvulkan1", "vulkan-tools", "mesa-vulkan-drivers", "ffmpeg", "libegl1",
                 "libgl1", "libglvnd0", "libgles2", "libosmesa6")
    .run_commands("curl -fsSL https://deb.nodesource.com/setup_22.x | bash -", "apt-get install -y nodejs")
    .run_commands("mkdir -p /opt/vulkan", f"echo '{ICD}' > /opt/vulkan/nvidia_egl_icd.json")
    .pip_install("lerobot[dataset]==0.7.0", "mujoco==4.0.1", "pillow", "pandas")
    .env({"NVIDIA_DRIVER_CAPABILITIES": "all", "CHROME_ARGS": CHROME_ARGS,
          "VK_ICD_FILENAMES": "/opt/vulkan/nvidia_egl_icd.json", "MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl",
          "PYTHONUNBUFFERED": "1", "RC_SIM_OUT": "/tmp/aym_out",
          "DAVE_PHOTOREAL": json.dumps({"renderer": 2, "cameras": "real"})})
    .add_local_file(PHOTO / "web" / "package.json", f"{WEB}/package.json", copy=True)
    .add_local_file(PHOTO / "web" / "package-lock.json", f"{WEB}/package-lock.json", copy=True)
    .run_commands(f"cd {WEB} && npm ci && npx playwright install --with-deps chromium")
    .add_local_dir(ENGINE_PKG, f"{RC}/reality-check-contestant-pack/reality-check-practice/engine/rc_engine",
                   ignore=["**/__pycache__"])
    .add_local_dir(BETA, f"{RC}/tracks/beta", ignore=["referee_runs", "record_runs", "**/__pycache__", "*.log"])
    .add_local_dir(PHOTO / "web", WEB, ignore=["node_modules", "out", "**/*.ply", "assets/scene_loop_*"])
    .add_local_dir(PHOTO / "measured", f"{RC}/photoreal/measured")
    .add_local_file(PHOTO / "closed_loop.py", f"{RC}/photoreal/closed_loop.py")
    .add_local_file(PHOTO / "export_scene.py", f"{RC}/photoreal/export_scene.py")
    .add_local_file(HERE / "flux_train.py", f"{RC}/f/flux_train.py")
)
app = modal.App("rc-aym-gen-photoreal", image=image)
vol = modal.Volume.from_name("rc-aym-data", create_if_missing=True)
runs_vol = modal.Volume.from_name("rc-aym-runs", create_if_missing=True)


def look(seed: int) -> dict[str, float | int]:
    """The renderer knobs of the episode recorded from `seed` (a function of the seed alone).
    Lighting: one of the LIGHTS settings of the seed's shard; half of the settings have their hour inside
    15.4 to 16.1 (the real run's window), the others in the rest of 14.7 to 16.7. Camera and sensor: per episode."""
    import numpy as np

    r = np.random.default_rng(seed + 13)
    light = np.random.default_rng([SEED_BASE, (seed - SEED_BASE) // 1_000_000, int(r.integers(LIGHTS))])
    if light.random() < 0.5:
        hour = light.uniform(15.4, 16.1)
    else:
        u = light.uniform(0.0, 1.3)  # 0.7 h before the window, 0.6 h after it
        hour = 14.7 + u if u < 0.7 else 16.1 + (u - 0.7)
    return {"hour": round(float(hour), 3), "cloud": round(float(light.uniform(0.2, 1.0)), 3),
            "ceiling": round(float(light.uniform(0.7, 1.3)), 3),
            "camJitter": round(float(r.uniform(0.0, 0.01)), 4), "camSeed": int(r.integers(1000)),
            "exposure": round(2.0 * 2.0 ** float(r.uniform(-0.3, 0.3)), 3)}  # 2.0 is the calibrated exposure


PAGE: dict = {}  # this process's renderer page, once install() ran


def install() -> None:
    """Patch the engine in this process: MuJoCo draws nothing; every rendered observation and the episode's goal
    carry pictures that the photoreal page draws when (and only if) the recorder reads them."""
    import dataclasses
    import sys

    sys.path.insert(0, f"{RC}/photoreal")
    import closed_loop as cl
    from rc_engine import schema

    env_cls = cl.TabletopEnv
    page = PAGE["page"] = cl.Page()
    PAGE["times"] = cl.TIMES
    live: dict = {"env": None, "look": None, "before": None, "set": None}
    reset, step, obs, frames = env_cls.reset, env_cls.step, env_cls._obs, schema.GoalSet.frames

    class Shots:
        """The three delivered pictures of one state, drawn at the first read."""

        def __init__(self, state: dict, t: int, knobs: dict, keep: bool) -> None:
            self.state, self.t, self.knobs, self.keep, self.px = state, t, knobs, keep, None

        def __getitem__(self, cam: str):
            if self.px is None:
                if live["set"] != self.knobs:
                    cl.post(f"{page.url}/params", json.dumps(self.knobs).encode())
                    live["set"] = self.knobs
                strip = page.jpegs(self.state, self.t)[1]
                self.px = {c: strip[:, i * W:(i + 1) * W] for i, c in enumerate(cl.CAMS)}
            return self.px[cam] if self.keep else self.px.pop(cam)  # a camera frame is read once: freed then

    def new_reset(self, seed, options=None):
        raw = reset(self, seed, options)
        if not PAGE["on"]:
            return raw
        if not hasattr(self, "moving"):  # a new env on the task already loaded: export it again
            page.loaded = None
        loads = cl.TIMES["loads"]
        page.use(self)
        if cl.TIMES["loads"] != loads:
            live["set"] = None  # a reloaded page is back to its default knobs
        live.update(env=self, look=look(seed), before=None)
        return raw

    def new_step(self, action):
        # the state one step before the reading: what a real picture shows (20 Hz, one frame late)
        live["before"] = cl.poses(self, self.data) if self.render and PAGE["on"] else None
        res = step(self, action)
        live["before"] = None
        return res

    def new_obs(self):
        if not self.render or not PAGE["on"]:
            return obs(self)
        self.render = False
        raw = obs(self)
        self.render = True
        state = live["before"] or cl.poses(self, self.data)
        return dataclasses.replace(raw, images=Shots(state, self.step_count, live["look"], keep=False))

    def new_frames(self):
        env = live["env"]
        if not PAGE["on"] or env is None or self is not env.episode_goal:
            return frames(self)
        return Shots(cl.poses(env, env._goal_data), 0, live["look"], keep=True)

    env_cls.reset, env_cls.step, env_cls._obs, schema.GoalSet.frames = new_reset, new_step, new_obs, new_frames


def shard(job: dict) -> dict:
    """One recorder shard in a pool process; the process keeps one renderer page for all its shards."""
    import recorder

    job = dict(job)
    PAGE["on"] = job.pop("pictures") == "photoreal"  # off: the patched engine behaves as the plain one
    if PAGE["on"] and "page" not in PAGE:
        install()
    stats = recorder._shard_entry(job)
    if "page" in PAGE:
        stats["node_pid"], stats["render"] = PAGE["page"].proc.pid, dict(PAGE["times"])
    return stats


def _setup() -> None:
    import os
    import sys

    sys.path.insert(0, f"{RC}/tracks/beta")
    os.chdir(f"{RC}/tracks/beta")


def _record(groups: list[list[dict]], procs: int, name: str, cidx: int) -> dict:
    """Run recorder shards with `procs` processes (one browser each). After each group of shards, merge it into
    one part and commit the part to the volume."""
    import os
    import shutil
    import signal
    import subprocess
    from multiprocessing import get_context

    _setup()
    import recorder

    gpu = "no GPU"
    if shutil.which("nvidia-smi"):
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                             text=True, check=True).stdout.strip()
    print(f"[c{cidx}] started on {gpu}: {sum(len(g) for g in groups)} shards in {len(groups)} groups", flush=True)
    t0 = time.time()
    stats: list[dict] = []
    out_root = Path(os.environ["RC_SIM_OUT"])
    pool = get_context("spawn").Pool(procs)
    for g, jobs in enumerate(groups):
        results = pool.imap_unordered(shard, jobs)
        got = [results.next(timeout=STALL_S) for _ in jobs]  # multiprocessing.TimeoutError when stalled
        stats += got
        for nm in sorted({j["name"] for j in jobs}):  # one dataset name, or two with --pictures both
            roots = [out_root / f"{nm}_shards" / f"s{j['shard']}" for j in jobs if j["name"] == nm]
            kept = [r for r in roots if json.loads((r / "meta" / "rc_progress.json").read_text())["saved"] > 0]
            if kept:
                part = out_root / f"{nm}_parts" / f"c{cidx}_g{g}_s{jobs[0]['shard']}"  # unique across top-up runs
                recorder.merge(nm, len(kept), roots=kept, out=part)
                dst = Path("/vol") / f"{nm}_parts" / part.name
                if dst.exists():
                    shutil.rmtree(dst)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(part, dst)
                vol.commit()
                shutil.rmtree(part)
            for r in roots:
                shutil.rmtree(r)
        print(f"[c{cidx}] group {g + 1}/{len(groups)}: {sum(s['saved'] for s in stats)} saved of "
              f"{sum(s['tried'] for s in stats)} tried, {sum(s['frames'] for s in stats)} frames, "
              f"{time.time() - t0:.0f} s", flush=True)
    pool.close()
    pool.join()
    render = {}
    for s in stats:  # the latest counters of each browser
        if "node_pid" in s and s["render"]["draws"] >= render.get(s["node_pid"], {"draws": 0})["draws"]:
            render[s["node_pid"]] = s["render"]
    for pid in render:
        os.kill(pid, signal.SIGTERM)
    return {"cidx": cidx, "gpu": gpu, "wall_s": round(time.time() - t0, 1), "saved": sum(s["saved"] for s in stats),
            "tried": sum(s["tried"] for s in stats), "frames": sum(s["frames"] for s in stats),
            "render": {k: round(sum(r[k] for r in render.values()), 1) for k in ("draw_s", "draws", "load_s", "loads")},
            "per_shard": [{"task": s["task"], "saved": s["saved"], "tried": s["tried"]} for s in stats]}


@app.function(gpu="H100", cpu=16.0, memory=49152, volumes={"/vol": vol}, timeout=12 * 3600)
def record_jobs(groups: list[list[dict]], procs: int, name: str, cidx: int) -> dict:
    return _record(groups, procs, name, cidx)


@app.function(cpu=8.0, memory=32768, volumes={"/vol": vol}, timeout=3600, env={"MUJOCO_GL": "osmesa", "PYOPENGL_PLATFORM": "osmesa"})
def record_cpu(groups: list[list[dict]], procs: int, name: str, cidx: int) -> dict:
    """The same without a GPU, for --pictures engine (MuJoCo's software renderer): the check that only pictures differ."""
    return _record(groups, procs, name, cidx)


@app.function(cpu=8.0, memory=32768, volumes={"/vol": vol, "/runs": runs_vol}, timeout=3 * 3600)
def aggregate(name: str, pictures: str) -> dict:
    """Merge every part of `name` into /vol/<name> (one LeRobot v3 dataset), write the per-episode renderer knobs,
    and copy the dataset to the trainer's volume (rc-aym-runs:/data/<name>)."""
    import shutil

    _setup()
    import recorder

    vol.reload()
    parts = sorted(p for p in (Path("/vol") / f"{name}_parts").iterdir() if (p / "meta" / "info.json").exists())
    out = Path("/vol") / name
    if out.exists():
        shutil.rmtree(out)
    recorder.merge(name, len(parts), roots=parts, out=out)
    info = json.loads((out / "meta" / "info.json").read_text())
    episodes = [json.loads(x) for x in (out / "meta" / "rc_episodes.jsonl").read_text().splitlines()]
    if len(episodes) != info["total_episodes"]:
        raise ValueError(f"{len(episodes)} sidecar rows for {info['total_episodes']} episodes")
    if pictures == "photoreal":
        (out / "meta" / "photoreal_episodes.jsonl").write_text("".join(
            json.dumps({"episode_index": e["episode_index"], "seed": e["seed"], **look(e["seed"])}) + "\n"
            for e in episodes))
    vol.commit()
    dst = Path("/runs/data") / name
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(out, dst)
    runs_vol.commit()
    return {"parts": len(parts), "episodes": info["total_episodes"], "frames": info["total_frames"]}


@app.function(cpu=4.0, memory=8192, timeout=12 * 3600)
def run(jobs: list[dict], name: str, gpus: int, procs: int, group: int, gpu: str, pictures: str) -> dict:
    """The whole run, driven from Modal (a detached run survives the laptop): record on `gpus` containers, then
    merge whatever parts were committed. A container whose call failed is reported, not retried."""
    t0 = time.time()
    per = [jobs[i::gpus] for i in range(gpus)]  # interleaved: every container gets every family
    calls = [([c[k:k + group] for k in range(0, len(c), group)], procs, name, i) for i, c in enumerate(per)]
    fn = record_cpu if gpu == "none" else record_jobs.with_options(gpu=gpu)
    out = list(fn.starmap(calls, return_exceptions=True))
    ok = [o for o in out if isinstance(o, dict)]
    summary = {"name": name, "wall_s": round(time.time() - t0, 1), "containers": ok,
               "failed": [repr(o) for o in out if not isinstance(o, dict)],
               "saved": sum(o["saved"] for o in ok), "tried": sum(o["tried"] for o in ok),
               "frames": sum(o["frames"] for o in ok), "gpu_s": round(sum(o["wall_s"] for o in ok), 1)}
    summary["merged"] = {nm: aggregate.remote(nm, "photoreal" if nm == name and pictures != "engine" else "engine")
                         for nm in sorted({j["name"] for j in jobs})}
    print(json.dumps({k: v for k, v in summary.items() if k != "containers"}), flush=True)
    return summary


@app.local_entrypoint()
def main(name: str, total: int = 1200, gpus: int = 2, procs: int = 4, per_shard: int = 10, group: int = 8,
         tries: float = 1.0, shards: int = 0, first_shard: int = 0, gpu: str = "H100", pictures: str = "photoreal",
         wide_frac: float = 0.7, rec_frac: float = 0.15):
    """Try about `total` x `tries` episodes split by track beta's mix.py weights (the successful ones are kept).
    --shards N: only N shards of one episode each, spread over the mix (smoke). --gpu A100-80GB or L40S when
    H100s queue, none for --pictures engine on processors. --first-shard N: number the shards from N (a top-up of an existing dataset: new
    seeds, parts added next to the old ones, everything merged again). --pictures engine: MuJoCo's pictures, same seeds; both: the two on the
    same machine (the check that only the pictures differ: MuJoCo is not bit-reproducible across processor types)."""
    import sys

    sys.path.insert(0, str(BETA))
    import mix

    held = {t for ts in json.loads((HERE / "holdout.json").read_text())["groups"].values() for t in ts}
    jobs, k = [], first_shard
    for task, (n, f, _fam) in sorted(mix.allocation(total).items()):
        if task in held:  # kept out of training: scored with dave_eval.py --set holdout
            continue
        tf = None if f is None else f"{RC}/tracks/beta/{Path(f).parent.name}/{Path(f).name}"
        while n > 0:
            m = min(per_shard, n)
            jobs.append({"task": task, "shard": k, "n_target": m, "name": name, "wide_frac": wide_frac,
                         "rec_frac": rec_frac, "seed_base": SEED_BASE, "task_file": tf, "clutter": False,
                         "max_tries_factor": tries, "pictures": pictures})
            k, n = k + 1, n - m
    if shards:
        jobs = [{**j, "n_target": 1} for j in jobs[::len(jobs) // shards][:shards]]
    if pictures == "both":  # every shard twice in the same container: <name> photoreal, <name>_engine MuJoCo's
        jobs = [x for j in jobs for x in ({**j, "pictures": "photoreal"},
                                          {**j, "pictures": "engine", "name": f"{name}_engine"})]
    print(f"[aym] {name}: {sum(j['n_target'] for j in jobs)} demos wanted, {len(jobs)} shards, {gpus} x {gpu}, "
          f"{procs} browsers each", flush=True)
    s = run.remote(jobs, name, gpus, procs, group, gpu, pictures)
    out = ROOT / "tmp" / "photodata" / f"{name}_run.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(s, indent=1))
    for c in s["containers"]:
        print(f"  c{c['cidx']} {c['gpu']}: {c['saved']} saved of {c['tried']}, {c['frames']} frames, {c['wall_s']} s, "
              f"render {c['render']}")
    print(f"[aym] saved {s['saved']} of {s['tried']} tried, {s['frames']} frames, {s['wall_s']} s wall, "
          f"{s['gpu_s']} GPU container seconds, failed containers: {s['failed']}, merged: {s['merged']}")


@app.function(cpu=8.0, memory=32768, volumes={"/vol": vol}, timeout=3600)
def check(name: str, engine: str, reference: str) -> dict:
    """Smoke check of dataset `name`: loads with LeRobotDataset and through flux_train's DroidView; features equal
    those of `reference` (an engine-picture dataset on the volume); every non-video column equals that of `engine`
    (the same seeds with MuJoCo's pictures); pictures of the first episode as JPEGs; gripper reading at frame 0."""
    import io
    import sys

    import numpy as np
    import pandas as pd
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from PIL import Image

    sys.path.insert(0, f"{RC}/f")
    from flux_train import DroidView

    vol.reload()

    def table(n: str) -> pd.DataFrame:
        return pd.concat([pd.read_parquet(p) for p in sorted((Path("/vol") / n / "data").rglob("*.parquet"))]) \
            .sort_values("index").reset_index(drop=True)

    def side(n: str) -> list[dict]:
        return [json.loads(x) for x in (Path("/vol") / n / "meta" / "rc_episodes.jsonl").read_text().splitlines()]

    def info(n: str) -> dict:
        return json.loads((Path("/vol") / n / "meta" / "info.json").read_text())

    def span(t: pd.DataFrame, e: int) -> tuple[int, int]:
        rows = t[t.episode_index == e]["index"]
        return int(rows.min()), int(rows.max())

    ds = LeRobotDataset(f"local/{name}", root=Path("/vol") / name)
    ref = LeRobotDataset(f"local/{reference}", root=Path("/vol") / reference)
    item, ref_item = ds[0], ref[0]
    droid = DroidView(f"local/{name}", root=Path("/vol") / name)[0]
    shape = lambda it: {k: [str(v.dtype), list(v.shape)] for k, v in it.items() if hasattr(v, "shape")}  # noqa: E731
    res: dict = {"episodes": ds.num_episodes, "frames": ds.num_frames, "fps": ds.fps,
                 "features_equal_reference": ds.meta.features == ref.meta.features,
                 "item_shapes_equal_reference": shape(item) == shape(ref_item), "item_shapes": shape(item),
                 "droid_view": {k: [str(droid[k].dtype), list(droid[k].shape)] for k in ("observation.state", "action.clean")},
                 "info_differs": {k: [v, info(reference).get(k)] for k, v in info(name).items()
                                  if not k.startswith("total_") and v != info(reference).get(k)}}
    a, b = table(name), table(engine)
    seeds_a, seeds_b = [e["seed"] for e in side(name)], [e["seed"] for e in side(engine)]
    res["seeds"], res["seeds_equal_engine"] = seeds_a, sorted(seeds_a) == sorted(seeds_b)
    cols = ["observation.state", "observation.velocity", "action", "next.done", "action.target", "action.delta",
            "action.clean", "observation.task_id", "timestamp", "frame_index"]
    worst = dict.fromkeys(cols, 0.0)
    for ea, seed in enumerate(seeds_a):
        xa, xb = a[a.episode_index == ea], b[b.episode_index == seeds_b.index(seed)]
        if len(xa) != len(xb):
            res.setdefault("length_differs", {})[seed] = [len(xa), len(xb)]
            n = min(len(xa), len(xb))
            xa, xb = xa.iloc[:n], xb.iloc[:n]
        for c in cols:
            d = np.abs(np.stack(xa[c].to_numpy()).astype(np.float64) - np.stack(xb[c].to_numpy()).astype(np.float64))
            worst[c] = max(worst[c], float(d.max()))
            if d.max() > 0:
                res.setdefault("first_difference", {}).setdefault(seed, {})[c] = int(np.argmax(d.reshape(len(d), -1).max(1) > 0))
    res["max_abs_difference_to_engine"] = worst
    for label, t in ((name, a), (reference, table(reference))):
        g = np.stack(t[t.frame_index == 0]["observation.state"].to_numpy())[:, 6]
        res[f"gripper_at_start_{label}"] = {"episodes": len(g), "min": float(g.min()), "mean": float(g.mean()),
                                            "max": float(g.max())}
    jpg: dict[str, bytes] = {}

    def keep(key: str, x, where: dict) -> None:
        buf = io.BytesIO()
        Image.fromarray((x.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)).save(buf, "JPEG", quality=95)
        where[key] = buf.getvalue()

    for e in range(min(3, ds.num_episodes)):  # frames 0, middle, last of the first episodes; the goal of each
        lo, hi = span(a, e)
        for tag, i in (("a", lo), ("b", (lo + hi) // 2), ("c", hi)):
            it = ds[i]
            for cam in ("wrist", "left", "right"):
                keep(f"e{e}_{tag}_{cam}", it[f"observation.images.{cam}"], jpg)
                if tag == "a":
                    keep(f"e{e}_goal_{cam}", it[f"observation.images.goal_{cam}"], jpg)
    eng = LeRobotDataset(f"local/{engine}", root=Path("/vol") / engine)
    lo, hi = span(b, seeds_b.index(seeds_a[0]))
    for cam in ("wrist", "left", "right"):  # the engine's pictures of the same episode, same middle frame
        keep(f"engine_b_{cam}", eng[(lo + hi) // 2][f"observation.images.{cam}"], jpg)
    res["look"] = [json.loads(x) for x in (Path("/vol") / name / "meta" / "photoreal_episodes.jsonl").read_text().splitlines()]
    return {"result": res, "jpg": jpg}


@app.local_entrypoint()
def check_main(name: str = "photoreal_smoke", engine: str = "photoreal_smoke_engine", reference: str = "aym_unify_smoke"):
    r = check.remote(name, engine, reference)
    out = ROOT / "tmp" / "photodata" / f"{name}_check"
    out.mkdir(parents=True, exist_ok=True)
    for k, v in r["jpg"].items():
        (out / f"{k}.jpg").write_bytes(v)
    (out / "check.json").write_text(json.dumps(r["result"], indent=1))
    print(json.dumps(r["result"], indent=1))
