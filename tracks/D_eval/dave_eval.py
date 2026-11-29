"""DAVE evaluator (track D): a contest-total proxy for any package, run like judging, on Modal.

What it runs, per package: the judged policy image (rc-policy v13 amd64 digest), the organisers' engine and runner
(rc_runner.practice --judged: 90 s /act budget, 1,200 steps, one attempt per call, 3 warmup acts), the policy served
by the image's own loader (rc_runtime, as judging does), weights read-only at /weights, no network for the policy.
One container per task; 8 repetitions per task by default (judging plays 4; --reps N), 1 in 4 on the wider "eval"
profile as the judged plan does. Seeds are stratified by start pose (seeds.py): every task gets lying, leaning,
standing and on-edge starts of its goal parts in the engine's own proportions, so a 4-seed draw cannot miss the hard
starts. --no-stratified gives the plain hashed seeds used until 28 Nov 19:00 London (all results before that).

Tasks: the 2 public tasks + 4 hidden-like GROUPS of engine task packs (hidden visibility, wire ids "1".."4", so the
policy sees task_id "1".."4" exactly as in judging):
  H1 bolt -> hole   H2 nut -> pocket   H3 tray / washer   H4 two-part (both orders)
Sets: "cal" (DEFAULT since 29 Nov) = tracks/D_eval/cal_set.json: bolt to hole and two-part tasks from dev, plus two
      groups of hard-set tasks the rules allow. Chosen because the dev set read 5.6 points above the judged totals of
      sub-10 to sub-22 (too many fast single-placement tasks); this one is within 1.8 (root mean square), no bias.
      "like" = tracks/D_eval/like_set.json: per judged task, the 1 to 3 tasks of ours whose score history follows
      it (9 tasks + the 2 public ones). Run it with many seeds (--reps 32) on a judged build and on the candidate,
      then `python tracks/D_eval/report.py judged` gives the predicted judged total. Not a robustness gate.
      "dev" = tracks/D_eval/packs_dev (built from Track B's and C's task packs, visible to everyone);
      "sealed" = ~/VatoLabs/dave_sealed (outside the repo; only track D runs it; own tasks, own seeds);
      "blind" = ~/VatoLabs/dave_sealed/blind (sealed too): instructions worded outside the public pool (size names,
      hexagon, middle/medium, both/each, "after ...", pocket called a hole, ordered, decoys). Gates submissions.
      "practice" = a fresh draw from Track B's tasks_gen (59 pairings) per --practice-round N (--per-group K tasks per group,
      new seeds each round): for failure mining and tuning (tracks/D_eval/fail_mine.py). Never gates.
      "mix" = a fresh draw per --practice-round from track beta's 101 tasks (tracks/beta/tasks_gen + tasks_beta:
      washer on a standing bolt, small nuts, stacks, standing in the tray, long multi-goal), --per-group K per group:
      the widest task diversity we have. Never gates (some of those goals are outside the written rules).
      "holdout" = the 8 tasks of tracks/F_train/holdout.json, never in a trained model's data: its generalisation.
      "hard" = tracks/D_eval/packs_hard (gen_hard.py: variants, same-type decoys, standing/on-edge starts, stacks,
      2-3 part and ordered tasks): calibrated against the JUDGED totals (tracks/D_eval/predict.py).
Score: per task mean points (judged formula, engine-v2), successes with Wilson 95 %, precision, steps;
      group = mean of its tasks; PROXY = (public1 + public2 + 1.5 x (H1 + H2 + H3 + H4)) / 8, printed with a 95 %
      bootstrap interval (episodes resampled within each task; too narrow when most tasks are 0/N or N/N).
      WORST-TASK PROXY = the same formula with each group replaced by its lowest task: a judged hidden task is ONE
      task, so a task that fails every repetition costs 19 % of the judged total but only 5 % of the PROXY.
      --safety also runs every episode with RC_SAFETY_STOP=enforce (a second proxy).
      --noise LEVEL, PRESET or JSON: a ROBUSTNESS column, never the headline (judging has no noise). The axes, their
      realistic 1x values and the presets are in tracks/beta/vary.json, shared with the demo recorder: LEVEL scales
      the "realistic" preset, PRESET names one ("data" = the training mix: clutter, fixture colour, mishap starts),
      JSON gives values directly, e.g. '{"pixel": 5, "mass": 0.3, "start_recovery": 1, "start_home": 1}'. Every draw
      depends only on the episode seed, so a varied run pairs with the plain run of the same seeds (report.py pair).
      --only task:seed:profile[,...] replays just those episodes (profile public or eval); no proxy.
      --bank replays the regression bank of the set: every episode any build ever failed (fail_bank.json, made by
      `python tracks/D_eval/report.py bank`); no proxy, compare with report.py pair.
      Wider-profile repetitions (1 in 4) also get mildly reworded instructions (phrasing_test/phrasings.json, arm
      "mild") and extra small clutter parts, as the engine's eval profile allows; --no-wide-extras turns both off.
      --frames also keeps small camera pictures of every episode on the volume (frames/<result file name>/), for the
      local episode viewer: python tracks/D_eval/viewer.py

Run from the repo root (prefix env -u PYTHONPATH .venv/bin/):
  modal run tracks/D_eval/dave_eval.py --tag sub-04 --hf termvato/DAVE-policy --revision sub-04
  modal run tracks/D_eval/dave_eval.py --code-dir PATH --weights-dir PATH [--set sealed] [--safety] [--reps 8]
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import seeds as strat  # noqa: E402
ROOT = HERE.parents[1] if len(HERE.parents) > 1 else HERE  # in the container the file sits in /root
PACK = ROOT / "reality-check-contestant-pack" / "reality-check-practice"
SEALED = Path.home() / "VatoLabs" / "dave_sealed"
JUDGED = "ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4"
VOL = modal.Volume.from_name("rc-track-d", create_if_missing=True)
PUBLIC = ("bolt_to_tray", "bolt_and_nut_to_fixture")
GROUPS = ("H1", "H2", "H3", "H4")
# dev set: group -> task ids in packs_dev (B's tasks_gen + C's packs, 28 Nov)
# Every variation axis, the presets and the wider profile live in tracks/beta/vary.json, shared with the demo
# recorder; tracks/beta/vary.py applies them ("wire" axes in frame_tap.py, "engine" axes in the engine process).
VARY = json.loads((ROOT / "tracks" / "beta" / "vary.json").read_text())
AXES = VARY["axes"]
WIRE_KEYS = {k for k, v in AXES.items() if v["where"] == "wire"}


def noise_config(arg: str) -> dict:
    """--noise: "" -> {}; a preset name of vary.json; a number -> the "realistic" preset scaled by it (settings
    such as jpeg and delay are not scaled); JSON -> those values as given."""
    if not arg:
        return {}
    if arg in VARY["presets"]:
        cfg = VARY["presets"][arg]
    elif arg.lstrip().startswith("{"):
        cfg = json.loads(arg)
    else:
        cfg = {k: v * float(arg) if AXES[k]["scaled"] else v for k, v in VARY["presets"]["realistic"].items()} \
            if float(arg) else {}
    bad = sorted(k for k in cfg if k not in AXES or AXES[k]["where"] == "expert")
    if bad:
        raise ValueError(f"not evaluation axes: {bad}; known: {sorted(k for k, v in AXES.items() if v['where'] != 'expert')}")
    return dict(cfg)


DEV = {
    "H1": ["g_b16_hole_d24", "g_b24_hole", "g_b30_hole_d16", "syn_two_bolts"],
    "H2": ["g_n24_pocket_d36", "g_n30_pocket", "g_n36_pocket_d24", "syn_nut24_pocket"],
    "H3": ["g_n30_tray", "g_b16_tray", "syn_washer_hole", "g_w33_on_b30"],
    "H4": ["g_b16n24", "g_b24n36_bf", "g_b30n30_nf", "syn_bolt_nut_big"],
}

BETA = ROOT / "tracks" / "beta"
PARTS = ROOT / "data" / "beta_parts"  # track beta's converted clutter parts (git-ignored); only clutter_sizes needs them
image = (
    modal.Image.from_registry(JUDGED).entrypoint([])
    .add_local_dir(PACK / "engine" / "rc_engine", "/pk/engine/rc_engine", copy=True, ignore=["**/__pycache__"])
    .add_local_dir(PACK / "runner" / "rc_runner", "/pk/runner/rc_runner", copy=True, ignore=["**/__pycache__"])
    .add_local_dir(PACK / "checks" / "rc_checks" / "rc_checks", "/pk/checks/rc_checks", copy=True,
                   ignore=["**/__pycache__"])
    .add_local_file(HERE / "d_runner.py", "/pk/runner/d_runner.py", copy=True)
    .add_local_file(HERE / "frame_tap.py", "/pk/runner/frame_tap.py", copy=True)
    .add_local_file(HERE / "seeds.py", "/root/seeds.py", copy=True)
    .add_local_file(BETA / "vary.json", "/root/tracks/beta/vary.json", copy=True)
    # vary.py and the expert it uses for mishap starts, laid out as in the repo
    .add_local_dir(BETA, "/rc/tracks/beta", copy=True,
                   ignore=["tasks_gen", "tasks_beta", "referee_runs", "record_runs", "**/__pycache__", "*.md", "*.png"])
)
if PARTS.exists():
    image = image.add_local_dir(PARTS, "/rc/data/beta_parts", copy=True)
dl_image = (  # this module is imported in every container, so each image carries what it imports at load
    modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub")
    .add_local_file(HERE / "seeds.py", "/root/seeds.py", copy=True)
    .add_local_file(BETA / "vary.json", "/root/tracks/beta/vary.json", copy=True)
)
# --images: the same image plus the photoreal viewer (photoreal/closed_loop.py in front of the engine, issue #92);
# browser set-up as photoreal/remote.py (Chrome on the NVIDIA Vulkan driver through our own ICD file).
PHOTO = ROOT / "photoreal"
photo_image = (
    image.apt_install("curl", "ca-certificates", "libvulkan1", "vulkan-tools", "mesa-vulkan-drivers")
    .run_commands("curl -fsSL https://deb.nodesource.com/setup_22.x | bash -", "apt-get install -y nodejs",
                  "mkdir -p /opt/vulkan", """echo '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0","api_version":"1.3"}}' > /opt/vulkan/nvidia_egl_icd.json""")
    .env({"NVIDIA_DRIVER_CAPABILITIES": "all", "VK_ICD_FILENAMES": "/opt/vulkan/nvidia_egl_icd.json", "CHROME_ARGS":
          "--no-sandbox --use-vulkan=native --use-angle=vulkan --disable-vulkan-surface --enable-features=Vulkan,VulkanFromANGLE,DefaultANGLEVulkan"})
    .add_local_file(PHOTO / "web" / "package.json", "/photoreal/web/package.json", copy=True)
    .add_local_file(PHOTO / "web" / "package-lock.json", "/photoreal/web/package-lock.json", copy=True)
    .run_commands("cd /photoreal/web && npm ci && npx playwright install --with-deps chromium")
    .add_local_dir(PHOTO / "measured", "/photoreal/measured", copy=True)
    .add_local_dir(PHOTO / "web", "/photoreal/web", copy=True,
                   ignore=["node_modules", "out", "**/*.ply", "assets/scene_loop_*", "assets/scene/states_*"])
    .add_local_file(PHOTO / "closed_loop.py", "/photoreal/closed_loop.py", copy=True)
    .add_local_file(PHOTO / "export_scene.py", "/photoreal/export_scene.py", copy=True)
)
app = modal.App("rc-track-d")


# ------------------------------------------------------------------------------------------------ container side
def _wait_ready(url: str, key: str) -> bool:
    """True when the route answers 200 and, for /readyz, reports ready (JSON parsed: rc_runtime writes
    '"ready":true' without a space, rc_sdk with one)."""
    import urllib.request

    try:
        body = urllib.request.urlopen(url, timeout=3).read().decode()
    except Exception:  # noqa: BLE001
        return False
    if "readyz" in url:
        try:
            return json.loads(body).get("ready") is True
        except ValueError:
            return False
    return key in body


_PREP_LOCK = None


def _prep_build(build: str) -> None:
    """Copy the build once per container: code at /sub, weights read-only at /weights (shared by all slots)."""
    import shutil
    import threading

    global _PREP_LOCK
    if _PREP_LOCK is None:
        _PREP_LOCK = threading.Lock()
    with _PREP_LOCK:
        marker = Path("/tmp/prepared_" + build)
        if marker.exists():
            return
        VOL.reload()
        sub, w = Path("/sub"), Path("/weights")
        for d in (sub, w):
            if d.exists():
                subprocess.run(["chmod", "-R", "u+w", str(d)])
                shutil.rmtree(d, ignore_errors=True)
        shutil.copytree(f"/vol/builds/{build}/repo", sub)
        shutil.copytree(f"/vol/builds/{build}/weights", w)
        subprocess.run(["chmod", "-R", "a-w", str(w)])
        marker.touch()


@app.function(image=image, volumes={"/vol": VOL}, gpu=(os.environ.get("RC_EVAL_GPU") or "L40S,A10G,L4,A100-40GB").split(","), cpu=8, memory=32768,
              timeout=5400)
def run_task(build: str, task: dict | None, task_id: str, seeds: list[int], eval_seeds: list[int],
             safety: bool, profile_json: dict, frames: str = "", noise: dict | None = None) -> dict:
    return _run_task(build, task, task_id, seeds, eval_seeds, safety, profile_json, frames, noise or {}, 0)


def _save(save: str, jobs: list, out: list) -> list:
    """Keep a batch's results on the volume (results/<run name>/<first task>.json), so a run launched with
    `modal run --detach` survives the launching computer going away; `--collect <run name>` builds the file later."""
    if save:
        path = Path(f"/vol/results/{save}/{jobs[0][2]}{'_safe' if jobs[0][5] else ''}.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out, default=str))
        VOL.commit()
    return out


@app.function(image=image, volumes={"/vol": VOL}, gpu=["L40S", "A100-40GB", "A10G"], cpu=24, memory=98304,
              timeout=7200)
def run_batch(jobs: list, save: str = "") -> list:
    """Several task jobs at once in ONE GPU container (own ports, packs and logs per slot): the workspace's GPU
    container count, not GPU power, is the bottleneck for small policies."""
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(len(jobs)) as ex:
        futs = [ex.submit(_run_task, *j, i) for i, j in enumerate(jobs)]
        out = []
        for f in futs:
            try:
                out.append(f.result())
            except Exception as e:  # noqa: BLE001
                out.append({"error": repr(e)[:500]})
        return _save(save, jobs, out)


@app.function(image=photo_image, volumes={"/vol": VOL}, gpu=["A10G", "L4"], cpu=8, memory=32768, timeout=7200)
def run_photo(jobs: list, photo: dict, save: str = "") -> list:
    """run_batch with the photoreal viewer's pictures (--images): one browser per job on this GPU."""
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(len(jobs)) as ex:
        futs = [ex.submit(_run_task, *j, i, photo) for i, j in enumerate(jobs)]
        out = []
        for f in futs:
            try:
                out.append(f.result())
            except Exception as e:  # noqa: BLE001
                out.append({"error": repr(e)[:500]})
        return _save(save, jobs, out)


def _run_task(build: str, task: dict | None, task_id: str, seeds: list[int], eval_seeds: list[int],
              safety: bool, profile_json: dict, frames: str, noise: dict, slot: int, photo: dict | None = None) -> dict:
    """One task, several seeds: engine (+ this task's pack) + the build + the organisers' runner, on slot ports.
    frames: "" or a run name; then every episode's pictures go to /vol/frames/<frames>/ (frame_tap.py)."""
    import shutil

    t0 = time.time()
    _prep_build(build)
    ep, pp = 8090 + 2 * slot + 100, 8080 + 2 * slot + 200
    elog, plog = f"/tmp/engine{slot}.log", f"/tmp/policy{slot}.log"
    packs = Path(f"/tmp/packs{slot}")
    shutil.rmtree(packs, ignore_errors=True)
    (packs / "profiles").mkdir(parents=True)
    (packs / "profiles" / "eval.json").write_text(json.dumps(profile_json))
    if task is not None:
        (packs / f"{task_id}.json").write_text(json.dumps(task))
    sub = Path("/sub")
    os.makedirs("/scratch/tmp", exist_ok=True)
    base = {**os.environ, "PYTHONPATH": "", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    eng_env = {**base, "MUJOCO_GL": "egl", "PYTHONPATH": "/pk/engine"}
    if safety:
        eng_env["RC_SAFETY_STOP"] = "enforce"
    wire = {k: v for k, v in noise.items() if k in WIRE_KEYS}
    physical = {k: v for k, v in noise.items() if k not in WIRE_KEYS}
    launcher, vlog = ["-m", "rc_engine"], Path(f"/tmp/vary{slot}.jsonl")
    if physical or frames:  # vary.py in front of the engine: the engine axes, and what every reset drew (the viewer)
        vlog.unlink(missing_ok=True)
        eng_env.update(DAVE_VARIATION=json.dumps(physical), DAVE_VARIATION_LOG=str(vlog))
        launcher = ["/rc/tracks/beta/vary.py"]
    if photo:  # the viewer's pictures instead of MuJoCo's; it runs vary.py itself when the variables above are set
        eng_env.update(DAVE_PHOTOREAL=json.dumps(photo), DAVE_VARY_DIR="/rc/tracks/beta")
        launcher = ["/photoreal/closed_loop.py"]
    eng = subprocess.Popen([sys.executable, *launcher, "--port", str(ep), "--task-packs", str(packs)],
                           cwd="/pk/engine", env=eng_env, stdout=open(elog, "w"), stderr=subprocess.STDOUT)
    # each slot gets its own writable scratch (policies assemble files under RC_SCRATCH; shared paths collide)
    scr = f"/scratch/slot{slot}"
    for d in ("tmp", "home", "hf", "pycache", "triton", "inductor", "xdg"):
        os.makedirs(f"{scr}/{d}", exist_ok=True)
    pol_env = {**base, "RC_WEIGHTS_DIR": "/weights", "RC_SCRATCH": scr, "TMPDIR": f"{scr}/tmp", "HOME": f"{scr}/home",
               "HF_HOME": f"{scr}/hf", "PYTHONPYCACHEPREFIX": f"{scr}/pycache", "TRITON_CACHE_DIR": f"{scr}/triton",
               "TORCHINDUCTOR_CACHE_DIR": f"{scr}/inductor", "XDG_CACHE_HOME": f"{scr}/xdg"}
    pol = subprocess.Popen([sys.executable, "-m", "rc_runtime", "--submission", str(sub), "--port", str(pp),
                            "--host", "0.0.0.0"], cwd=str(sub), env=pol_env, stdout=open(plog, "w"),
                           stderr=subprocess.STDOUT)
    out = {"build": build, "task": task_id, "seeds": seeds, "eval_seeds": eval_seeds, "safety": safety}
    while not (_wait_ready(f"http://127.0.0.1:{pp}/readyz", '"ready": true')
               and _wait_ready(f"http://127.0.0.1:{ep}/tasks", "tasks")):
        if pol.poll() is not None or eng.poll() is not None or time.time() - t0 > 900:
            out["error"] = (f"startup failed: policy exit {pol.poll()}, engine exit {eng.poll()}, "
                            f"{time.time() - t0:.0f} s, readyz {_wait_ready(f'http://127.0.0.1:{pp}/readyz', '')}, "
                            f"engine {_wait_ready(f'http://127.0.0.1:{ep}/tasks', 'tasks')}")
            out["policy_log"] = Path(plog).read_text()[-3000:]
            out["engine_log"] = Path(elog).read_text()[-3000:]
            pol.kill(); eng.kill()
            return out
        time.sleep(2)
    out["load_s"] = round(time.time() - t0, 1)
    eps = []

    def _plines() -> list[str]:
        return [ln for ln in Path(plog).read_text(errors="replace").splitlines()
                if "/act" not in ln and "readyz" not in ln and "healthz" not in ln]

    # one runner call per seed, so each episode carries exactly its own policy log lines (failure mining)
    for group, opts in ((seeds, None), (eval_seeds, {"profile": "eval"})):
        env = {**base, "PYTHONPATH": "/pk/runner:/pk/checks"}
        if opts:
            env["DAVE_EPISODE_OPTIONS"] = json.dumps(opts)
        for s in group:
            n0 = len(_plines())
            eport, tap = ep, None
            if frames or wire:  # the runner talks to the engine through the pass-through (pictures, wire noise)
                eport = ep + 1
                cmd = [sys.executable, "/pk/runner/frame_tap.py", "--engine-port", str(ep), "--port", str(eport),
                       "--seed", str(s), "--noise", json.dumps(wire)]
                if frames:
                    cmd += ["--out", f"/vol/frames/{frames}/{task_id}__{s}{'__safe' if safety else ''}"]
                tap = subprocess.Popen(cmd, env={**os.environ, "PYTHONPATH": "/rc/tracks/beta"})
                while not _wait_ready(f"http://127.0.0.1:{eport}/tasks", "tasks"):
                    if tap.poll() is not None:
                        raise RuntimeError(f"frame_tap exited with {tap.returncode}")
                    time.sleep(0.2)
            r = subprocess.run([sys.executable, "/pk/runner/d_runner.py", "--engine", f"http://127.0.0.1:{eport}",
                                "--policy", f"http://127.0.0.1:{pp}", "--tasks", task_id,
                                "--seeds", str(s), "--judged"],
                               cwd="/pk/runner", env=env, capture_output=True, text=True)
            if tap:
                tap.terminate()
                tap.wait()
            seg = _plines()[n0:]
            js = [ln for ln in r.stdout.splitlines() if ln.startswith("{")]
            if js:
                for e in json.loads(js[-1]).get("episodes", []):
                    e["profile"] = "eval" if opts else "public"
                    e["log"] = seg[:60] + (["..."] if len(seg) > 360 else []) + seg[max(60, len(seg) - 300):]
                    if vlog.exists():  # the scene this seed drew (last reset of the seed: the warmup resets come first)
                        e["drawn"] = [d for d in map(json.loads, vlog.read_text().splitlines()) if d["seed"] == s][-1]
                    eps.append(e)
            else:
                out.setdefault("runner_errors", []).append((r.stdout + r.stderr)[-2000:])
    pol.terminate(); eng.terminate()
    if frames:
        VOL.commit()
    out["episodes"] = eps
    out["wall_s"] = round(time.time() - t0, 1)
    lines = _plines()
    out["policy_log_tail"] = lines[-8:]
    out["policy_log"] = lines[:40]  # load lines; per-episode lines are in each episode's "log"
    if photo:
        out["photoreal"] = [ln for ln in Path(elog).read_text(errors="replace").splitlines() if ln.startswith("[photoreal]")]
    return out


@app.function(image=dl_image, volumes={"/vol": VOL}, cpu=4, timeout=3600)
def fetch_hf(repo: str, revision: str, build: str) -> dict:
    """Download a public HF model snapshot as the judged runner would, into /vol/builds/<build>/weights."""
    import shutil

    from huggingface_hub import snapshot_download

    dst = Path(f"/vol/builds/{build}/weights")
    shutil.rmtree(dst, ignore_errors=True)
    snapshot_download(repo, revision=revision, local_dir=str(dst))
    shutil.rmtree(dst / ".cache", ignore_errors=True)
    VOL.commit()
    files = [str(p.relative_to(dst)) for p in dst.rglob("*") if p.is_file()]
    return {"files": len(files), "MB": round(sum(p.stat().st_size for p in dst.rglob("*") if p.is_file()) / 1e6, 1)}


# ------------------------------------------------------------------------------------------------ local side
def _wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 1.0]
    c = (k + z * z / 2) / (n + z * z)
    h = z * math.sqrt(k * (n - k) / n + z * z / 4) / (n + z * z)
    return [round(c - h, 3), round(c + h, 3)]


ALL_EVAL = False  # set by --cam-jitter: every repetition plays the (jittered) eval profile
ROUND, PER_GROUP = 0, 4  # practice set: draw number and tasks per group
TASKS_GEN = ROOT / "tracks" / "B_data" / "tasks_gen"


def _practice_group(task_id: str) -> str:
    """tasks_gen id -> hidden-like group (H1 bolt->hole, H2 nut->pocket, H3 tray/washer, H4 two-part)."""
    t = task_id
    if t.endswith("_tray") or t.startswith("g_w33") or "washer" in t:
        return "H3"
    if t.startswith("g_b") and ("n" in t[4:7] or "thru" in t):
        return "H4"
    if t.startswith("g_b"):
        return "H1"
    return "H2"


STRATIFIED = True  # --no-stratified: plain hashed seeds
EXTRA_CLUTTER = ("nut_m12", "nut_m16", "nut_m20", "washer_m12", "washer_m16", "washer_m20")  # wide profile only
PUBLIC_TASKS = PACK / "engine" / "rc_engine" / "assets" / "tasks"


def _seeds(set_name: str, task_id: str, reps: int, task: dict) -> tuple[list[int], list[int]]:
    """Deterministic per-task seeds (like the judged plan: hash of a secret + task id), stratified by start pose
    unless --no-stratified; 1 of every 4 on 'eval'."""
    secret = (SEALED / "SALT").read_text().strip() if (SEALED / "SALT").exists() else "dave-sealed-v1"
    if set_name in ("cal", "like"):  # every task keeps the seeds of the set it comes from: runs stay comparable
        set_name = "hard" if task_id.startswith("hd_") else "sweep" if task_id.startswith("s_") else "dev"
    salt = {"dev": "dave-dev-v1", "sealed": secret, "blind": secret + ":blind",
            "practice": f"dave-practice-r{ROUND}", "hard": "dave-hard-v1", "sweep": "dave-sweep-v1",
            "holdout": "dave-holdout-v1", "mix": f"dave-mix-r{ROUND}"}[set_name]
    picked = (strat.stratified(salt, task_id, task, reps) if STRATIFIED
              else [strat.hashed(salt, task_id, i) for i in range(reps)])
    seeds, ev = [], []
    for i, s in enumerate(picked):
        (ev if (ALL_EVAL or i % 4 == 3) else seeds).append(s)
    return seeds, ev


def _load_set(set_name: str) -> dict[str, list[tuple[str, dict]]]:
    if set_name == "practice":  # fresh draw per round from tasks_gen, K per group (deterministic in the round)
        allt: dict[str, list[str]] = {g: [] for g in GROUPS}
        for f in sorted(TASKS_GEN.glob("*.json")):
            allt[_practice_group(f.stem)].append(f.stem)
        pick = {}
        for g, ts in allt.items():
            ts = sorted(ts, key=lambda t: hashlib.sha256(f"r{ROUND}:{t}".encode()).hexdigest())
            pick[g] = [(t, json.loads((TASKS_GEN / f"{t}.json").read_text())) for t in ts[:PER_GROUP]]
        return pick
    if set_name == "mix":  # fresh draw per round from track beta's 101-task mix (tracks/beta/mix.py families)
        sys.path.insert(0, str(ROOT / "tracks" / "beta"))
        import mix

        fam_group = {"bolt_hole": "H1", "nut_pocket": "H2", "tray": "H3", "washer_on_bolt": "H3", "other": "H4",
                     "long": "H4"}
        pool: dict[str, list[tuple[str, str]]] = {g: [] for g in GROUPS}
        for t, f in mix.all_tasks():
            if f is not None and t not in mix.EXCLUDE:
                pool[fam_group[mix.family(t)]].append((t, f))
        return {g: [(t, json.loads(Path(f).read_text())) for t, f in
                    sorted(ts, key=lambda tf: hashlib.sha256(f"mix-r{ROUND}:{tf[0]}".encode()).hexdigest())[:PER_GROUP]]
                for g, ts in pool.items()}
    if set_name == "cal":  # the default: the composition that agrees with the judged totals (cal_set.json)
        roots = {"dev": HERE / "packs_dev", "hard": HERE / "packs_hard" / "packs"}
        cal = json.loads((HERE / "cal_set.json").read_text())["groups"]
        return {g: [(t, json.loads((roots[v["set"]] / f"{t}.json").read_text())) for t in v["tasks"]]
                for g, v in cal.items()}
    if set_name == "like":  # each judged task's look-alikes among our own tasks (like_set.json; report.py judged)
        roots = {"hd": HERE / "packs_hard" / "packs", "s": HERE / "packs_sweep" / "packs"}
        like = json.loads((HERE / "like_set.json").read_text())["groups"]
        return {g: [(t, json.loads((roots.get(t.split("_")[0], HERE / "packs_dev") / f"{t}.json").read_text()))
                    for t in ts] for g, ts in like.items()}
    if set_name == "holdout":  # tasks kept out of the trained models' data (tracks/F_train/holdout.json)
        groups = json.loads((ROOT / "tracks" / "F_train" / "holdout.json").read_text())["groups"]
        return {g: [(t, json.loads((TASKS_GEN / f"{t}.json").read_text())) for t in ts] for g, ts in groups.items()}
    if set_name == "dev":
        d = HERE / "packs_dev"
        return {g: [(t, json.loads((d / f"{t}.json").read_text())) for t in ts] for g, ts in DEV.items()}
    root = {"sealed": SEALED, "blind": SEALED / "blind", "hard": HERE / "packs_hard", "sweep": HERE / "packs_sweep"}[set_name]
    groups = json.loads((root / "groups.json").read_text())
    return {g: [(t, json.loads((root / "packs" / f"{t}.json").read_text())) for t in ts] for g, ts in groups.items()}


def _upload_build(build: str, code_dir: str = "", weights_dir: str = "", tag: str = "", hf: str = "",
                  revision: str = "") -> None:
    import shutil
    import tempfile

    mod = [sys.executable, "-m", "modal", "volume"]
    if tag:
        tmp = Path(tempfile.mkdtemp()) / "repo"
        tmp.mkdir()
        arc = subprocess.run(["git", "-C", str(ROOT), "archive", tag], capture_output=True, check=True).stdout
        subprocess.run(["tar", "-x", "-C", str(tmp)], input=arc, check=True)
        code_dir = str(tmp)
    subprocess.run(mod + ["rm", "-r", "rc-track-d", f"builds/{build}"], capture_output=True)
    snap = Path(tempfile.mkdtemp()) / "repo"
    shutil.copytree(code_dir, snap)
    subprocess.run(mod + ["put", "-f", "rc-track-d", str(snap), f"builds/{build}/repo"], check=True,
                   capture_output=True)
    if hf:
        print(fetch_hf.remote(hf, revision or "main", build))
    else:
        wsnap = Path(tempfile.mkdtemp()) / "weights"
        shutil.copytree(weights_dir, wsnap)
        subprocess.run(["chmod", "-R", "u+rw,go+r", str(wsnap)])
        subprocess.run(mod + ["put", "-f", "rc-track-d", str(wsnap), f"builds/{build}/weights"], check=True,
                       capture_output=True)


def _interval(scores: dict[str, list[float]], group_of: dict[str, str], draws: int = 2000) -> list[float]:
    """95 % bootstrap interval of the proxy: episodes resampled within each task."""
    import random

    rng = random.Random(0)
    out = []
    for _ in range(draws):
        m = {t: statistics.mean(rng.choices(x, k=len(x))) for t, x in scores.items()}
        grp = [statistics.mean(v) for g in GROUPS if (v := [m[t] for t in m if group_of[t] == g])]
        out.append((sum(m[t] for t in PUBLIC) + 1.5 * sum(grp) * 4 / len(grp)) / 8)
    out.sort()
    return [round(out[int(0.025 * draws)], 2), round(out[int(0.975 * draws) - 1], 2)]


def _summarise(eps: list[dict]) -> dict:
    n = len(eps)
    k = sum(1 for e in eps if e.get("success"))
    q = [e["quality"] for e in eps if e.get("success") and e.get("quality") is not None]
    st = [e["steps"] for e in eps if e.get("success")]
    return {"n": n, "success": k, "wilson95": _wilson(k, n),
            "points": round(statistics.mean(e["score"] for e in eps), 2) if n else 0.0,
            "precision": round(statistics.mean(q), 3) if q else None,
            "steps_success": round(statistics.mean(st), 1) if st else None,
            "end_reasons": {r: sum(1 for e in eps if e.get("end_reason") == r) for r in {e.get("end_reason") for e in eps}},
            "act_p50_ms": round(statistics.median(e["act"]["p50_ms"] for e in eps if e.get("act")), 1)
            if any(e.get("act") for e in eps) else None}


@app.local_entrypoint()
def main(build: str = "", code_dir: str = "", weights_dir: str = "", tag: str = "", hf: str = "", revision: str = "",
         set: str = "cal", reps: int = 8, safety: bool = False, groups: str = "H1,H2,H3,H4", public: bool = True,
         post: bool = True, skip_upload: bool = False, per_container: int = 6, cam_jitter: str = "",
         practice_round: int = 0, per_group: int = 4, phrasing_arm: str = "", frames: bool = False,
         stratified: bool = True, noise: str = "", only: str = "", name_tag: str = "", bank: bool = False,
         wide_extras: bool = True, images: str = "", photo_gpu: str = "", collect: str = "", nowait: bool = False):
    build = build or tag or Path(code_dir).resolve().parent.name
    global ROUND, PER_GROUP, STRATIFIED
    ROUND, PER_GROUP, STRATIFIED = practice_round, per_group, stratified
    if not skip_upload:
        _upload_build(build, code_dir, weights_dir, tag, hf, revision)
    profile = dict(VARY["wide_profile"])
    global ALL_EVAL
    if cam_jitter:  # CAMERA-JITTER column: e.g. "0.03,3" = side cameras +-3 cm / +-3 deg on EVERY repetition
        ALL_EVAL = True
        pos, rot = (float(x) for x in cam_jitter.split(","))
        pub = json.loads((PACK / "engine" / "rc_engine" / "assets" / "variation" / "public.json").read_text())
        pub.pop("notes", None)  # public ranges, only the side cameras widened (isolates camera robustness)
        profile = {**pub, "profile": "eval", "camera_jitter": {"pos_m": pos, "rot_deg": rot}}
    if phrasing_arm:  # PHRASING column: every repetition on the public ranges; "base" keeps each task's own
        # wordings, any other arm swaps in that arm's off-pool wordings from phrasing_test/phrasings.json (same seeds,
        # same scenes: the engine draws the wording from its own random stream)
        ALL_EVAL = True
        pub = json.loads((PACK / "engine" / "rc_engine" / "assets" / "variation" / "public.json").read_text())
        pub.pop("notes", None)
        profile = {**pub, "profile": "eval"}
        if phrasing_arm != "base":
            profile["instructions"] = json.loads((HERE / "phrasing_test" / "phrasings.json").read_text())[phrasing_arm]
    tasks = _load_set(set)
    if wide_extras and not cam_jitter and not phrasing_arm:
        profile["instructions"] = json.loads((HERE / "phrasing_test" / "phrasings.json").read_text())["mild"]
        specs = {t: json.loads((PUBLIC_TASKS / f"{t}.json").read_text()) for t in PUBLIC}
        specs.update({t: spec for lst in tasks.values() for t, spec in lst})
        profile["clutter_parts"] = {
            t: [{"part": p} for p in EXTRA_CLUTTER if p not in {c["part"] for c in spec.get("clutter", [])}]
            for t, spec in specs.items()}
    jit = f"_cam{cam_jitter.replace(',', '-')}" if cam_jitter else ""
    jit += f"_round{practice_round}" if set in ("practice", "mix") else ""
    jit += f"_phr-{phrasing_arm}" if phrasing_arm else ""
    ncfg = noise_config(noise)
    jit += f"_noise{noise}" if ncfg and not noise.lstrip().startswith("{") else ("_noisecustom" if ncfg else "")
    jit += "_bank" if bank else ""
    # --images photoreal, or JSON for photoreal/closed_loop.py, e.g. '{"hour": 15.5, "real_like": false}': same seeds
    # and report, pictures from the photoreal viewer. Default: hour 15.75, real-arm conditions on (picture one step
    # late, gripper open reads 0.80, fixture at its nominal pose). Use --per-container 2 to 4 (one browser per job).
    photo = {"hour": 15.75, "real_like": True, **(json.loads(images) if images.startswith("{") else {})} if images else None
    jit += f"_photo{photo['hour']}" if photo else ""
    jit += f"_{name_tag}" if name_tag else ""
    # result file name; --collect NAME (with the run's other options unchanged): build the file of a detached run
    name = collect or f"{build}_{set}_r{reps}{'_safe' if safety else ''}{jit}_{time.strftime('%H%M%S')}"
    print(f"run name {name}", flush=True)
    picks: dict[str, tuple[list[int], list[int]]] = {}  # --only: task -> (public-profile seeds, eval-profile seeds)
    for item in only.split(",") if only else []:
        t, seed, prof = item.split(":")
        picks.setdefault(t, ([], []))[prof == "eval"].append(int(seed))
    if bank:
        picks = {t: (pr.get("public", []), pr.get("eval", []))
                 for t, pr in json.loads((HERE / "fail_bank.json").read_text())[set].items()}
    only = only or ("bank" if bank else "")
    fr = name if frames else ""
    jobs, meta = [], []
    for safe in ([False, True] if safety else [False]):
        if public:
            for t in PUBLIC:
                if only and t not in picks:
                    continue
                s, ev = picks[t] if only else _seeds(set, t, reps, json.loads((PUBLIC_TASKS / f"{t}.json").read_text()))
                jobs.append((build, None, t, s, ev, safe, profile, fr, ncfg))
                meta.append(("public", t, safe))
        for gi, g in enumerate(GROUPS):
            if g not in groups.split(","):
                continue
            for t, spec in tasks[g]:
                spec = {**spec, "visibility": "hidden", "wire_id": str(gi + 1)}
                if only and t not in picks:
                    continue
                s, ev = picks[t] if only else _seeds(set, t, reps, spec)
                jobs.append((build, spec, t, s, ev, safe, profile, fr, ncfg))
                meta.append((g, t, safe))
    t0 = time.time()
    batches = [jobs[i:i + per_container] for i in range(0, len(jobs), per_container)]
    res = []
    photo_fn = run_photo.with_options(gpu=photo_gpu) if photo_gpu else run_photo  # --photo-gpu H100: speed runs
    if nowait:  # with modal run --detach: start the batches and leave; --collect NAME (same options) builds the file
        for bj in batches:
            (photo_fn.spawn(bj, photo, save=name) if photo else run_batch.spawn(bj, save=name))
        return print(f"started {len(batches)} batches; later: the same command with --collect {name} in place of --nowait")
    if collect:
        runs = [json.loads(b"".join(VOL.read_file(f"results/{name}/{bj[0][2]}{'_safe' if bj[0][5] else ''}.json"))) for bj in batches]
    else:
        runs = photo_fn.map(batches, kwargs={"photo": photo, "save": name}, return_exceptions=True) if photo \
            else run_batch.map(batches, kwargs={"save": name}, return_exceptions=True)
    for bj, b in zip(batches, runs):
        res += b if isinstance(b, list) else [b] * len(bj)
    report = {"build": build, "set": set, "reps": reps, "round": practice_round if set == "practice" else None, "wall_s": round(time.time() - t0), "frames": fr or None, "seeds": "bank" if bank else "only" if only else "stratified" if stratified else "hashed", "noise": ncfg or None, "images": photo,
              "variants": {}}
    for safe in ([False, True] if safety else [False]):
        key = "safety_enforce" if safe else "normal"
        per_task, errors, scores = {}, [], {}
        for (g, t, s_), r in zip(meta, res):
            if s_ != safe:
                continue
            if isinstance(r, Exception) or "error" in r or not r.get("episodes") or r.get("runner_errors"):
                errors.append({"task": t, "error": repr(r)[:500] if isinstance(r, Exception)
                               else {k: r.get(k) for k in ("error", "runner_errors", "policy_log", "engine_log")}})
                per_task[t] = {"group": g, **_summarise([])}
                continue
            per_task[t] = {"group": g, **_summarise(r["episodes"]), "load_s": r.get("load_s")}
            scores[t] = [e["score"] for e in r["episodes"]]
        grp, worst = {}, {}
        for g in GROUPS:
            pts = [v["points"] for v in per_task.values() if v["group"] == g]
            grp[g] = round(statistics.mean(pts), 2) if pts else None
            worst[g] = min(pts) if pts else None
        public = public and not only  # a partial replay has no contest total
        p = [per_task[t]["points"] if t in per_task else 0.0 for t in PUBLIC]
        hs = [grp[g] for g in GROUPS if grp[g] is not None]
        proxy = round((sum(p) + 1.5 * sum(hs) * (4 / len(hs) if hs else 0)) / 8, 2) if public else None
        ws = [worst[g] for g in GROUPS if worst[g] is not None]
        proxy_worst = round((sum(p) + 1.5 * sum(ws) * (4 / len(ws) if ws else 0)) / 8, 2) if public else None
        interval = None
        if errors:  # an errored task would count as 0 points: never report that as a score
            proxy = proxy_worst = f"INVALID ({len(errors)} tasks errored)"
        elif public and hs:
            interval = _interval(scores, {t: v["group"] for t, v in per_task.items()})
        report["variants"][key] = {"proxy": proxy, "proxy_interval95": interval, "proxy_worst_task": proxy_worst,
                                   "public": dict(zip(PUBLIC, p)), "groups": grp, "groups_worst_task": worst,
                                   "tasks": per_task, "errors": errors}
    out = HERE / "results" / f"{name}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"report": report, "raw": [r if not isinstance(r, Exception) else repr(r)
                                                          for r in res]}, indent=1, default=str))
    for key, v in report["variants"].items():
        line = (f"D eval {build} [{set}, {reps} reps, {key}{', cam jitter ' + cam_jitter if cam_jitter else ''}{', wording ' + phrasing_arm if phrasing_arm else ''}{', noise ' + noise if ncfg else ''}]: PROXY {v['proxy']} {v['proxy_interval95'] or ''} | WORST-TASK PROXY {v['proxy_worst_task']} | public "
                f"{v['public']['bolt_to_tray']:.1f} / {v['public']['bolt_and_nut_to_fixture']:.1f} | hidden-like "
                + " ".join(f"{g} {v['groups'][g]}" for g in GROUPS) + f" | errors {len(v['errors'])}")
        print(line)
        for t, x in v["tasks"].items():
            print(f"   {x['group']:6s} {t:24s} {x['success']}/{x['n']} succ {x['wilson95']}  {x['points']:6.2f} pts"
                  f"  Q {x['precision']}  steps {x['steps_success']}  ends {x['end_reasons']}")
        if post:
            subprocess.run([sys.executable, str(ROOT / "notifier.py"), line, "--status", "info", "--who", "agent-D"],
                           env={k: val for k, val in os.environ.items() if k != "PYTHONPATH"})
    print("saved", out)
