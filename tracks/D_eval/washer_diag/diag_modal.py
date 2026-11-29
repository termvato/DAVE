"""Washer-on-bolt diagnostic on Modal: the evaluator's pipeline (judged policy image, organisers' engine and
runner, policy served by rc_runtime, weights at /weights) for a few episodes, plus two read-only taps:

  truth_tap.py  in the engine process: the true pose of every part at every control step
  wdiag.py      in the policy process: its estimates, close-look images, and the twin's own trajectory

Always one A10G container per task (the GPU model changes pixels, so runs are only comparable on one type).
Builds are read from --builds-dir/<code> (mounted, no upload); weights from the volume build --weights-build.

  modal run tracks/D_eval/washer_diag/diag_modal.py --code sub22 --tasks dev:g_w33_on_b30,hard:hd_w33_on_b30 \
      --name base [--flags RCP_X=1,RCP_Y=0] [--safety] [--no-wdiag] [--public-only]
Output: <out-dir>/<name>/result.json (+ images/*.npz); analyse with analyse.py.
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
DEVAL = HERE.parent
ROOT = DEVAL.parents[1] if len(DEVAL.parents) > 1 else HERE
PACK = ROOT / "reality-check-contestant-pack" / "reality-check-practice"
JUDGED = "ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4"
VOL = modal.Volume.from_name("rc-track-d", create_if_missing=True)
BUILDS = Path(os.environ.get("WDIAG_BUILDS", "/tmp/claude-1000/-home-danb-git-DAVE/088d4990-764c-42e8-9ce6-45de9624e0df/scratchpad/builds"))
OUT = Path(os.environ.get("WDIAG_OUT", "/tmp/claude-1000/-home-danb-git-DAVE/088d4990-764c-42e8-9ce6-45de9624e0df/scratchpad/wdiag_runs"))

image = (  # the evaluator's first layers (same definition, so Modal reuses its build), then the taps and the builds
    modal.Image.from_registry(JUDGED).entrypoint([])
    .add_local_dir(PACK / "engine" / "rc_engine", "/pk/engine/rc_engine", copy=True, ignore=["**/__pycache__"])
    .add_local_dir(PACK / "runner" / "rc_runner", "/pk/runner/rc_runner", copy=True, ignore=["**/__pycache__"])
    .add_local_dir(PACK / "checks" / "rc_checks" / "rc_checks", "/pk/checks/rc_checks", copy=True,
                   ignore=["**/__pycache__"])
    .add_local_file(DEVAL / "d_runner.py", "/pk/runner/d_runner.py", copy=True)
    .add_local_dir(HERE, "/pk/diag", ignore=["**/__pycache__", "*.md"])
    .add_local_dir(BUILDS, "/builds", ignore=["**/__pycache__"])
)
app = modal.App("rc-washer-diag")


def _ready(url: str, key: str) -> bool:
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


@app.function(image=image, volumes={"/vol": VOL}, gpu="A10G", cpu=8, memory=32768, timeout=3600)
def run_diag(job: dict) -> dict:
    """One task, its seeds, one build. job: code, weights_build, task (spec or None), task_id, seeds, eval_seeds,
    safety, profile, pol_env, wdiag (bool), images (bool)."""
    import base64
    import shutil

    t0 = time.time()
    sub, w = Path("/sub"), Path("/weights")
    for d in (sub, w, Path("/tmp/packs")):  # the image ships empty /sub and /weights; a warm container has ours
        if d.exists():
            subprocess.run(["chmod", "-R", "u+w", str(d)])
            shutil.rmtree(d, ignore_errors=True)
    for f in ("/tmp/truth.jsonl", "/tmp/wdiag_policy.jsonl"):
        Path(f).unlink(missing_ok=True)
    shutil.rmtree("/tmp/wdiag_img", ignore_errors=True)
    shutil.copytree(f"/builds/{job['code']}", sub)
    shutil.copytree(f"/vol/builds/{job['weights_build']}/weights", w)
    subprocess.run(["chmod", "-R", "a-w", str(w)])
    truth, plog_d, img_d = "/tmp/truth.jsonl", "/tmp/wdiag_policy.jsonl", "/tmp/wdiag_img"
    if job.get("wdiag", True):
        for f in ("wdiag.py", "policy_wd.py"):
            shutil.copy(f"/pk/diag/{f}", sub / "rcpolicy" / f)
        man = json.loads((sub / "manifest.json").read_text())
        man["entry_point"] = "rcpolicy.policy_wd:CodePolicy"
        (sub / "manifest.json").write_text(json.dumps(man))
    ep, pp = 8190, 8280
    elog, plog = "/tmp/engine.log", "/tmp/policy.log"
    packs = Path("/tmp/packs")
    (packs / "profiles").mkdir(parents=True)
    (packs / "profiles" / "eval.json").write_text(json.dumps(job["profile"]))
    if job.get("task") is not None:
        (packs / f"{job['task_id']}.json").write_text(json.dumps(job["task"]))
    base = {**os.environ, "PYTHONPATH": "", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    eng_env = {**base, "MUJOCO_GL": "egl", "PYTHONPATH": "/pk/engine", "WDIAG_TRUTH": truth}
    if job.get("safety"):
        eng_env["RC_SAFETY_STOP"] = "enforce"
    eng = subprocess.Popen([sys.executable, "/pk/diag/truth_tap.py", "--port", str(ep), "--task-packs", str(packs)],
                           cwd="/pk/engine", env=eng_env, stdout=open(elog, "w"), stderr=subprocess.STDOUT)
    scr = "/scratch/slot0"
    for d in ("tmp", "home", "hf", "pycache", "triton", "inductor", "xdg"):
        os.makedirs(f"{scr}/{d}", exist_ok=True)
    pol_env = {**base, "RC_WEIGHTS_DIR": "/weights", "RC_SCRATCH": scr, "TMPDIR": f"{scr}/tmp", "HOME": f"{scr}/home",
               "HF_HOME": f"{scr}/hf", "PYTHONPYCACHEPREFIX": f"{scr}/pycache", "TRITON_CACHE_DIR": f"{scr}/triton",
               "TORCHINDUCTOR_CACHE_DIR": f"{scr}/inductor", "XDG_CACHE_HOME": f"{scr}/xdg",
               "RCP_WDIAG_LOG": plog_d, "RCP_WDIAG_DIR": img_d, **{k: str(v) for k, v in (job.get("pol_env") or {}).items()}}
    pol = subprocess.Popen([sys.executable, "-m", "rc_runtime", "--submission", str(sub), "--port", str(pp),
                            "--host", "0.0.0.0"], cwd=str(sub), env=pol_env, stdout=open(plog, "w"),
                           stderr=subprocess.STDOUT)
    out = {k: job.get(k) for k in ("code", "task_id", "seeds", "eval_seeds", "safety", "pol_env")}
    try:
        out["gpu"] = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                                    text=True, timeout=20).stdout.strip().splitlines()[0]
    except Exception:  # noqa: BLE001
        out["gpu"] = "?"
    while not (_ready(f"http://127.0.0.1:{pp}/readyz", "") and _ready(f"http://127.0.0.1:{ep}/tasks", "tasks")):
        if pol.poll() is not None or eng.poll() is not None or time.time() - t0 > 900:
            out["error"] = f"startup failed: policy exit {pol.poll()}, engine exit {eng.poll()}, {time.time() - t0:.0f} s"
            out["policy_log"] = Path(plog).read_text()[-4000:]
            out["engine_log"] = Path(elog).read_text()[-4000:]
            pol.kill(); eng.kill()
            return out
        time.sleep(2)
    out["load_s"] = round(time.time() - t0, 1)

    def lines(path: str) -> list[str]:
        return Path(path).read_text(errors="replace").splitlines() if Path(path).exists() else []

    def plines() -> list[str]:
        return [ln for ln in lines(plog) if "/act" not in ln and "readyz" not in ln and "healthz" not in ln]

    eps = []
    for group, opts in ((job["seeds"], None), (job["eval_seeds"], {"profile": "eval"})):
        env = {**base, "PYTHONPATH": "/pk/runner:/pk/checks"}
        if opts:
            env["DAVE_EPISODE_OPTIONS"] = json.dumps(opts)
        for s in group:
            n0, t_0, d_0 = len(plines()), len(lines(truth)), len(lines(plog_d))
            r = subprocess.run([sys.executable, "/pk/runner/d_runner.py", "--engine", f"http://127.0.0.1:{ep}",
                                "--policy", f"http://127.0.0.1:{pp}", "--tasks", job["task_id"],
                                "--seeds", str(s), "--judged"],
                               cwd="/pk/runner", env=env, capture_output=True, text=True)
            js = [ln for ln in r.stdout.splitlines() if ln.startswith("{")]
            if not js:
                out.setdefault("runner_errors", []).append((r.stdout + r.stderr)[-2000:])
                continue
            for e in json.loads(js[-1]).get("episodes", []):
                e["profile"] = "eval" if opts else "public"
                e["log"] = plines()[n0:]
                e["truth"] = [json.loads(x) for x in lines(truth)[t_0:]]
                e["diag"] = [json.loads(x) for x in lines(plog_d)[d_0:]]
                eps.append(e)
    pol.terminate(); eng.terminate()
    out["episodes"] = eps
    out["wall_s"] = round(time.time() - t0, 1)
    out["policy_log_head"] = plines()[:40]
    out["engine_log_tail"] = lines(elog)[-10:]
    if job.get("images", True) and Path(img_d).is_dir():
        out["images"] = {p.name: base64.b64encode(p.read_bytes()).decode() for p in sorted(Path(img_d).glob("*.npz"))}
    return out


@app.local_entrypoint()
def main(code: str = "sub22", tasks: str = "dev:g_w33_on_b30", name: str = "", flags: str = "", safety: bool = False,
         wdiag: bool = True, images: bool = True, public_only: bool = False, weights_build: str = "exp-ione22a",
         only_seeds: str = ""):
    import base64

    sys.path.insert(0, str(DEVAL))
    import dave_eval as D  # seeds, sets and the wide profile exactly as the evaluator builds them

    profile = dict(D.VARY["wide_profile"])
    pol_env = dict(kv.split("=", 1) for kv in flags.split(",") if kv)
    jobs = []
    for item in tasks.split(","):
        set_name, tid = item.split(":")
        groups = D._load_set(set_name)
        g, spec = next((g, sp) for g, lst in groups.items() for t, sp in lst if t == tid)
        spec = {**spec, "visibility": "hidden", "wire_id": str(D.GROUPS.index(g) + 1)}
        seeds, ev = D._seeds(set_name, tid, 8, spec)
        if only_seeds:
            keep = {int(x) for x in only_seeds.split("+")}
            seeds, ev = [s for s in seeds if s in keep], [s for s in ev if s in keep]
        # the evaluator's wide-profile extras (mild rewording, small clutter), as dave_eval.main builds them
        prof = dict(profile)
        prof["instructions"] = json.loads((DEVAL / "phrasing_test" / "phrasings.json").read_text())["mild"]
        specs = {t: json.loads((D.PUBLIC_TASKS / f"{t}.json").read_text()) for t in D.PUBLIC}
        specs.update({t: sp for lst in groups.values() for t, sp in lst})
        prof["clutter_parts"] = {t: [{"part": p} for p in D.EXTRA_CLUTTER
                                     if p not in {c["part"] for c in sp.get("clutter", [])}] for t, sp in specs.items()}
        jobs.append(dict(code=code, weights_build=weights_build, task=spec, task_id=tid, seeds=seeds,
                         eval_seeds=[] if public_only else ev, safety=safety, profile=prof, pol_env=pol_env,
                         wdiag=wdiag, images=images))
    name = name or f"{code}_{time.strftime('%H%M%S')}"
    out = OUT / name
    (out / "images").mkdir(parents=True, exist_ok=True)
    res = list(run_diag.map(jobs, return_exceptions=True))
    for j, r in zip(jobs, res):
        if isinstance(r, Exception):
            print("ERROR", j["task_id"], repr(r)[:800])
            continue
        for fn, b in (r.pop("images", None) or {}).items():
            (out / "images" / f"{j['task_id']}__{fn}").write_bytes(base64.b64decode(b))
        (out / f"{j['task_id']}.json").write_text(json.dumps(r))
        if r.get("error") or r.get("runner_errors"):
            print("ERROR", j["task_id"], r.get("error"), r.get("runner_errors"), (r.get("policy_log") or "")[-1500:])
        for e in r.get("episodes", []):
            print(f"{j['task_id']:20s} {e['seed']:>11d} {e['profile']:6s} succ {e['success']} score {e['score']:.1f} "
                  f"steps {e['steps']} Q {e['quality']:.3f} {e['quality_limit']} force {e['safety_peaks'].get('tcp_force_n', 0):.1f} "
                  f"gpu {r.get('gpu')}")
    print("saved", out)
