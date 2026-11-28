"""DAVE evaluator (track D): a contest-total proxy for any package, run like judging, on Modal.

What it runs, per package: the judged policy image (rc-policy v13 amd64 digest), the organisers' engine and runner
(rc_runner.practice --judged: 90 s /act budget, 1,200 steps, one attempt per call, 3 warmup acts), the policy served
by the image's own loader (rc_runtime, as judging does), weights read-only at /weights, no network for the policy.
One container per task; 4 repetitions per task like judging (3 public-profile + 1 wider "eval"-profile episode, as
the judged plan does); --reps N for a bigger bank.

Tasks: the 2 public tasks + 4 hidden-like GROUPS of engine task packs (hidden visibility, wire ids "1".."4", so the
policy sees task_id "1".."4" exactly as in judging):
  H1 bolt -> hole   H2 nut -> pocket   H3 tray / washer   H4 two-part (both orders)
Sets: "dev" = tracks/D_eval/packs_dev (built from Track B's and C's task packs, visible to everyone);
      "sealed" = ~/VatoLabs/dave_sealed (outside the repo; only track D runs it; own tasks, own seeds);
      "blind" = ~/VatoLabs/dave_sealed/blind (sealed too): instructions worded outside the public pool (size names,
      hexagon, middle/medium, both/each, "after ...", pocket called a hole, ordered, decoys). Gates submissions.
      "practice" = a fresh draw from Track B's tasks_gen (59 pairings) per --practice-round N (--per-group K tasks per group,
      new seeds each round): for failure mining and tuning (tracks/D_eval/fail_mine.py). Never gates.
      "hard" = tracks/D_eval/packs_hard (gen_hard.py: variants, same-type decoys, standing/on-edge starts, stacks,
      2-3 part and ordered tasks): calibrated against the JUDGED totals (tracks/D_eval/predict.py).
Score: per task mean points (judged formula, engine-v2), successes with Wilson 95 %, precision, steps;
      group = mean of its tasks; PROXY = (public1 + public2 + 1.5 x (H1 + H2 + H3 + H4)) / 8.
      --safety also runs every episode with RC_SAFETY_STOP=enforce (a second proxy).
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
ROOT = HERE.parents[1] if len(HERE.parents) > 1 else HERE  # in the container the file sits in /root
PACK = ROOT / "reality-check-contestant-pack" / "reality-check-practice"
SEALED = Path.home() / "VatoLabs" / "dave_sealed"
JUDGED = "ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4"
VOL = modal.Volume.from_name("rc-track-d", create_if_missing=True)
PUBLIC = ("bolt_to_tray", "bolt_and_nut_to_fixture")
GROUPS = ("H1", "H2", "H3", "H4")
# dev set: group -> task ids in packs_dev (B's tasks_gen + C's packs, 28 Nov)
DEV = {
    "H1": ["g_b16_hole_d24", "g_b24_hole", "g_b30_hole_d16", "syn_two_bolts"],
    "H2": ["g_n24_pocket_d36", "g_n30_pocket", "g_n36_pocket_d24", "syn_nut24_pocket"],
    "H3": ["g_n30_tray", "g_b16_tray", "syn_washer_hole", "g_w33_on_b30"],
    "H4": ["g_b16n24", "g_b24n36_bf", "g_b30n30_nf", "syn_bolt_nut_big"],
}

image = (
    modal.Image.from_registry(JUDGED).entrypoint([])
    .add_local_dir(PACK / "engine" / "rc_engine", "/pk/engine/rc_engine", copy=True, ignore=["**/__pycache__"])
    .add_local_dir(PACK / "runner" / "rc_runner", "/pk/runner/rc_runner", copy=True, ignore=["**/__pycache__"])
    .add_local_dir(PACK / "checks" / "rc_checks" / "rc_checks", "/pk/checks/rc_checks", copy=True,
                   ignore=["**/__pycache__"])
    .add_local_file(HERE / "d_runner.py", "/pk/runner/d_runner.py", copy=True)
    .add_local_file(HERE / "frame_tap.py", "/pk/runner/frame_tap.py", copy=True)
)
dl_image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub")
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


@app.function(image=image, volumes={"/vol": VOL}, gpu=["L40S", "A10G", "L4", "A100-40GB"], cpu=8, memory=32768,
              timeout=5400)
def run_task(build: str, task: dict | None, task_id: str, seeds: list[int], eval_seeds: list[int],
             safety: bool, profile_json: dict, frames: str = "") -> dict:
    return _run_task(build, task, task_id, seeds, eval_seeds, safety, profile_json, frames, 0)


@app.function(image=image, volumes={"/vol": VOL}, gpu=["L40S", "A100-40GB", "A10G"], cpu=24, memory=98304,
              timeout=7200)
def run_batch(jobs: list) -> list:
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
        return out


def _run_task(build: str, task: dict | None, task_id: str, seeds: list[int], eval_seeds: list[int],
              safety: bool, profile_json: dict, frames: str, slot: int) -> dict:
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
    eng = subprocess.Popen([sys.executable, "-m", "rc_engine", "--port", str(ep), "--task-packs", str(packs)],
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
            if frames:  # the runner talks to the engine through the recording pass-through
                eport = ep + 1
                stem = f"/vol/frames/{frames}/{task_id}__{s}{'__safe' if safety else ''}"
                tap = subprocess.Popen([sys.executable, "/pk/runner/frame_tap.py", "--engine-port", str(ep),
                                        "--port", str(eport), "--out", stem])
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


def _seeds(set_name: str, task_id: str, reps: int) -> tuple[list[int], list[int]]:
    """Deterministic per-task seeds (like the judged plan: hash of a secret + task id), 1 of every 4 on 'eval'."""
    secret = (SEALED / "SALT").read_text().strip() if (SEALED / "SALT").exists() else "dave-sealed-v1"
    salt = {"dev": "dave-dev-v1", "sealed": secret, "blind": secret + ":blind",
            "practice": f"dave-practice-r{ROUND}", "hard": "dave-hard-v1", "sweep": "dave-sweep-v1"}[set_name]
    seeds, ev = [], []
    for i in range(reps):
        s = int.from_bytes(hashlib.sha256(f"{salt}:{task_id}:{i}".encode()).digest()[:4], "big") & 0x7FFFFFFF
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
         set: str = "dev", reps: int = 4, safety: bool = False, groups: str = "H1,H2,H3,H4", public: bool = True,
         post: bool = True, skip_upload: bool = False, per_container: int = 6, cam_jitter: str = "",
         practice_round: int = 0, per_group: int = 4, phrasing_arm: str = "", frames: bool = False):
    build = build or tag or Path(code_dir).resolve().parent.name
    global ROUND, PER_GROUP
    ROUND, PER_GROUP = practice_round, per_group
    if not skip_upload:
        _upload_build(build, code_dir, weights_dir, tag, hf, revision)
    profile = json.loads((HERE / "profiles" / "eval.json").read_text())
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
    jit = f"_cam{cam_jitter.replace(',', '-')}" if cam_jitter else ""
    jit += f"_round{practice_round}" if set == "practice" else ""
    jit += f"_phr-{phrasing_arm}" if phrasing_arm else ""
    name = f"{build}_{set}_r{reps}{'_safe' if safety else ''}{jit}_{time.strftime('%H%M%S')}"  # result file name
    fr = name if frames else ""
    jobs, meta = [], []
    for safe in ([False, True] if safety else [False]):
        if public:
            for t in PUBLIC:
                s, ev = _seeds(set, t, reps)
                jobs.append((build, None, t, s, ev, safe, profile, fr))
                meta.append(("public", t, safe))
        for gi, g in enumerate(GROUPS):
            if g not in groups.split(","):
                continue
            for t, spec in tasks[g]:
                spec = {**spec, "visibility": "hidden", "wire_id": str(gi + 1)}
                s, ev = _seeds(set, t, reps)
                jobs.append((build, spec, t, s, ev, safe, profile, fr))
                meta.append((g, t, safe))
    t0 = time.time()
    batches = [jobs[i:i + per_container] for i in range(0, len(jobs), per_container)]
    res = []
    for bj, b in zip(batches, run_batch.map(batches, return_exceptions=True)):
        res += b if isinstance(b, list) else [b] * len(bj)
    report = {"build": build, "set": set, "reps": reps, "round": practice_round if set == "practice" else None, "wall_s": round(time.time() - t0), "frames": fr or None, "variants": {}}
    for safe in ([False, True] if safety else [False]):
        key = "safety_enforce" if safe else "normal"
        per_task, errors = {}, []
        for (g, t, s_), r in zip(meta, res):
            if s_ != safe:
                continue
            if isinstance(r, Exception) or "error" in r or not r.get("episodes"):
                errors.append({"task": t, "error": repr(r)[:500] if isinstance(r, Exception)
                               else {k: r.get(k) for k in ("error", "runner_errors", "policy_log", "engine_log")}})
                per_task[t] = {"group": g, **_summarise([])}
                continue
            per_task[t] = {"group": g, **_summarise(r["episodes"]), "load_s": r.get("load_s")}
        grp = {}
        for g in GROUPS:
            pts = [v["points"] for v in per_task.values() if v["group"] == g]
            grp[g] = round(statistics.mean(pts), 2) if pts else None
        p = [per_task[t]["points"] if t in per_task else 0.0 for t in PUBLIC]
        hs = [grp[g] for g in GROUPS if grp[g] is not None]
        proxy = round((sum(p) + 1.5 * sum(hs) * (4 / len(hs) if hs else 0)) / 8, 2) if public else None
        if errors:  # an errored task would count as 0 points: never report that as a score
            proxy = f"INVALID ({len(errors)} tasks errored)"
        report["variants"][key] = {"proxy": proxy, "public": dict(zip(PUBLIC, p)), "groups": grp,
                                   "tasks": per_task, "errors": errors}
    out = HERE / "results" / f"{name}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"report": report, "raw": [r if not isinstance(r, Exception) else repr(r)
                                                          for r in res]}, indent=1, default=str))
    for key, v in report["variants"].items():
        line = (f"D eval {build} [{set}, {reps} reps, {key}{', cam jitter ' + cam_jitter if cam_jitter else ''}{', wording ' + phrasing_arm if phrasing_arm else ''}]: PROXY {v['proxy']} | public "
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
