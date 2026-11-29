"""Step-0 census on Modal in the judged Linux image (issue #99 -> #50): the first observation's joint positions,
joint velocities and gripper for every task of dev, hard and sweep plus the two public tasks, the evaluator's 8
stratified seeds per task, every seed on both the public and the wide profile. Plain organisers' engine, no policy,
no vary.py. Nothing runs locally except computing the seed lists.
Run from the repo root: modal run tracks/D_eval/step0_census/census_modal.py --cpu
  --cpu  : environments in process with rendering off, CPU containers (the run behind step0_linux.jsonl)
  default: the engine's HTTP server with rendering, one small GPU per container
Results and reading: README.md next to this file."""
import json
import sys
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
D = HERE.parent
ROOT = D.parents[1]
PACK = ROOT / "reality-check-contestant-pack" / "reality-check-practice"
JUDGED = "ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4"
EXTRA = ("nut_m12", "nut_m16", "nut_m20", "washer_m12", "washer_m16", "washer_m20")
PUBLIC = ("bolt_to_tray", "bolt_and_nut_to_fixture")

image = (modal.Image.from_registry(JUDGED).entrypoint([])
         .add_local_dir(PACK / "engine" / "rc_engine", "/pk/engine/rc_engine", copy=True, ignore=["**/__pycache__"]))
app = modal.App("rc-step0-census")


@app.function(image=image, gpu=["L4", "A10G", "L40S"], cpu=4, memory=32768, timeout=3600)
def census(name: str, packs: dict, profile: dict, plan: list) -> list:
    """packs: task id -> pack JSON (pack tasks only); plan: [task, seed] pairs. Each pair is reset on both profiles."""
    import os, subprocess, time, urllib.request

    import tempfile

    d = Path(tempfile.mkdtemp())  # a container can serve several jobs in turn
    (d / "profiles").mkdir()
    (d / "profiles" / "eval.json").write_text(json.dumps(profile))
    for t, s in packs.items():
        (d / f"{t}.json").write_text(json.dumps(s))
    env = {**os.environ, "MUJOCO_GL": "egl", "PYTHONPATH": "/pk/engine"}
    eng = subprocess.Popen([sys.executable, "-m", "rc_engine", "--port", "8190", "--task-packs", str(d)],
                           cwd="/pk/engine", env=env, stdout=open("/tmp/engine.log", "w"), stderr=subprocess.STDOUT)
    t0 = time.time()
    while True:
        if eng.poll() is not None or time.time() - t0 > 1500:
            raise RuntimeError(f"engine not ready (exit {eng.poll()}): " + Path("/tmp/engine.log").read_text()[-2000:])
        try:
            urllib.request.urlopen("http://127.0.0.1:8190/tasks", timeout=3).read()
            break
        except OSError:
            time.sleep(2)
    rows = []
    for t, seed in plan:
        for prof in ("public", "eval"):
            body = {"task_id": t, "seed": seed, "camera_configuration": "three_view", "max_steps": 1200}
            if prof == "eval":
                body["options"] = {"profile": "eval"}
            req = urllib.request.Request("http://127.0.0.1:8190/reset", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
            p = json.loads(urllib.request.urlopen(req, timeout=300).read())["observation"]["proprio"]
            rows.append({"set": name, "task": t, "seed": seed, "profile": prof,
                         "joint_pos": [repr(x) for x in p["joint_pos"]], "joint_vel": [repr(x) for x in p["joint_vel"]],
                         "gripper": repr(p["gripper"]), "ee_pos": [repr(x) for x in p["ee_pos"]]})
        print(name, t, seed, f"{time.time() - t0:.0f}s", flush=True)
    eng.terminate()
    eng.wait()
    return rows


@app.function(image=image, cpu=4, memory=16384, timeout=3600)
def census_cpu(name: str, packs: dict, profile: dict, plan: list) -> list:
    """Same starts with no GPU: the engine's environments in process, rendering off, the reset calls the engine's
    server makes (configure_episode, then reset(seed) or reset(seed, options={"profile": "eval"}))."""
    import tempfile, time

    sys.path.insert(0, "/pk/engine")
    from rc_engine.packs import load_packs
    from rc_engine.tasks import builtin_catalog

    d = Path(tempfile.mkdtemp())
    (d / "profiles").mkdir()
    (d / "profiles" / "eval.json").write_text(json.dumps(profile))
    for t, s in packs.items():
        (d / f"{t}.json").write_text(json.dumps(s))
    catalog = builtin_catalog()
    load_packs(d, catalog)
    rows, t0, envs = [], time.time(), {}
    for t, seed in plan:
        if t not in envs:
            envs = {t: catalog.make(t)}  # one scene in memory at a time
            envs[t].render = False
        env = envs[t]
        for prof in ("public", "eval"):
            env.configure_episode("three_view", 1200, None)
            raw = env.reset(seed) if prof == "public" else env.reset(seed, options={"profile": "eval"})
            rows.append({"set": name, "task": t, "seed": seed, "profile": prof,
                         "joint_pos": [repr(x) for x in raw.joint_pos.tolist()],
                         "joint_vel": [repr(x) for x in raw.joint_vel.tolist()],
                         "gripper": repr(float(raw.gripper)), "ee_pos": [repr(x) for x in raw.ee_pos.tolist()]})
        print(name, t, seed, f"{time.time() - t0:.0f}s", flush=True)
    return rows


@app.local_entrypoint()
def main(cpu: bool = False, smoke: bool = False):
    sys.path.insert(0, str(D))
    import seeds as strat

    sets = {"dev": (D / "packs_dev", "dave-dev-v1"), "hard": (D / "packs_hard" / "packs", "dave-hard-v1"),
            "sweep": (D / "packs_sweep" / "packs", "dave-sweep-v1")}
    pub = {t: json.loads((PACK / "engine/rc_engine/assets/tasks" / f"{t}.json").read_text()) for t in PUBLIC}
    vary = json.loads((ROOT / "tracks" / "beta" / "vary.json").read_text())
    mild = json.loads((D / "phrasing_test" / "phrasings.json").read_text())["mild"]
    jobs = []
    for name, (root, salt) in sets.items():
        specs = {f.stem: json.loads(f.read_text()) for f in sorted(root.glob("*.json"))}
        profile = dict(vary["wide_profile"], instructions=mild)  # as dave_eval.py main() builds it (wide extras on)
        profile["clutter_parts"] = {t: [{"part": p} for p in EXTRA if p not in {c["part"] for c in s.get("clutter", [])}][:4]  # the engine takes at most 4
                                    for t, s in {**pub, **specs}.items()}
        tasks = {**(pub if name == "dev" else {}), **specs}  # public tasks once, with the dev salt (evaluator default)
        ids = list(tasks)
        for i, chunk in enumerate([ids[:13], ids[13:]]):  # at most 13 scenes of the plan per container
            plan = [[t, s] for t in chunk for s in strat.stratified(salt, t, tasks[t], 8)]
            if plan:
                jobs.append((f"{name}{i}", {t: specs[t] for t in chunk if t in specs}, profile, plan))
    if smoke:
        jobs = [(n, p, pr, pl[:2]) for n, p, pr, pl in jobs[:1]]
    out = HERE / ("step0_smoke.jsonl" if smoke else "step0_linux.jsonl")
    with open(out, "w") as f:
        for rows in (census_cpu if cpu else census).starmap(jobs):
            for r in rows:
                f.write(json.dumps(r) + "\n")
            f.flush()
            print("got", rows[0]["set"], len(rows))
    print("written", out)
