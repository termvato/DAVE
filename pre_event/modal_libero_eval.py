"""Paired LIBERO evaluation of public checkpoints on Modal, with eval-time perturbations.

Rehearsal only: public checkpoints, no training, nothing pushed. One Modal container per task; inside it, every
condition runs the SAME episodes (init states 0..n-1 of that task, same torch seed), so conditions are paired.

Conditions (comma-separated in --conditions), each one change against the checkpoint as shipped:
  base          shipped config (SmolVLA: n_action_steps=50)
  h10, h5, h1   n_action_steps 10 / 5 / 1 (execution horizon)
  wrist         third-person camera (observation.images.image = agentview) replaced by a black image
  wrist_h10     wrist + n_action_steps 10
  freeze        third-person camera held at the episode's first frame (in-distribution image, no live side view)
  side          wrist camera replaced by a black image
  swap, swap_h10  instruction of task (i + shift) % n_tasks of the same suite; success is checked for BOTH the
                original goal and the swapped goal (its BDDL goal predicates evaluated in this scene)
  orig_h10 ...  any name: tokens joined by "_" are parsed: hN = horizon N, wrist, swap

Run (from the project folder):
  env -u PYTHONPATH .venv/bin/modal run modal_libero_eval.py --suite libero_10 --conditions base,h10 --n-episodes 10
  env -u PYTHONPATH .venv/bin/modal run modal_libero_eval.py --probe --suite libero_goal     # list tasks/objects
Results: research_raw_20261127/libero_results/<suite>_<conditions>_<time>.json, plus a printed table.
"""
import json
import math
import time
from pathlib import Path

import modal

LEROBOT = Path.home() / "VatoLabs" / "lerobot"
OUT_DIR = Path(__file__).parent / "research_raw_20261127" / "libero_results"

# NVIDIA EGL vendor file so MuJoCo can render headless on the GPU (driver libs are mounted by Modal).
_EGL_JSON = '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}'
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "ffmpeg", "libegl1", "libgl1", "libglvnd0", "libgles2", "libosmesa6", "build-essential", "cmake")
    .add_local_dir(LEROBOT, "/lerobot", copy=True, ignore=[".git", "**/__pycache__", "media", "docs", "tests"])
    .run_commands("cd /lerobot && pip install -e '.[smolvla,pi,libero]'")
    # Gated PaliGemma tokenizer, downloaded locally by Vato's account (licence accepted), baked in so no HF token
    # goes to Modal. Only the tokenizer files (21 MB), not the model weights.
    .add_local_dir(Path(__file__).parent / "data" / "paligemma_tok", "/paligemma_tok", copy=True, ignore=[".cache"])
    .run_commands(
        "mkdir -p /usr/share/glvnd/egl_vendor.d",
        f"echo '{_EGL_JSON}' > /usr/share/glvnd/egl_vendor.d/10_nvidia.json",
    )
    .env({"MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl", "TOKENIZERS_PARALLELISM": "false"})
    # First import of libero writes ~/.libero/config.yaml; do it at build time so it is not asked at run time.
    .run_commands("echo N | python -c 'from libero.libero import benchmark; print(benchmark.get_benchmark_dict().keys())'")
)
app = modal.App("rc-hack-libero-eval", image=image)

SMOLVLA_RENAME = {"observation.images.image": "observation.images.camera1",
                  "observation.images.image2": "observation.images.camera2"}


def parse_condition(name: str) -> dict:
    c = {"name": name, "n_action_steps": None, "blank": None, "freeze": None, "swap": False}
    for tok in name.split("_"):
        if tok.startswith("h") and tok[1:].isdigit():
            c["n_action_steps"] = int(tok[1:])
        elif tok == "wrist":
            c["blank"] = "observation.images.image"  # agentview (third-person) -> black
        elif tok == "freeze":
            c["freeze"] = "observation.images.image"  # agentview held at the episode's first frame
        elif tok == "side":
            c["blank"] = "observation.images.image2"  # wrist -> black
        elif tok == "swap":
            c["swap"] = True
        elif tok in ("base", "orig"):
            pass
        else:
            raise ValueError(f"unknown token {tok!r} in condition {name!r}")
    return c


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, round(100 * (c - h), 1)), min(100.0, round(100 * (c + h), 1)))


def _stack(xs):
    import numpy as np

    if isinstance(xs[0], dict):
        return {k: _stack([x[k] for x in xs]) for k in xs[0]}
    return np.stack(xs)


@app.function(cpu=2, memory=8192, timeout=600)
def probe_suite(suite_name: str):
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs.bddl_utils import robosuite_parse_problem
    import os

    suite = benchmark.get_benchmark_dict()[suite_name]()
    out = []
    for i, t in enumerate(suite.tasks):
        p = robosuite_parse_problem(os.path.join(get_libero_path("bddl_files"), t.problem_folder, t.bddl_file))
        out.append({"id": i, "name": t.name, "language": t.language, "goal": p["goal_state"],
                    "objects": p.get("objects"), "fixtures": p.get("fixtures"), "scene": t.problem_folder})
    return out


@app.function(gpu="A10G", cpu=4, memory=16384, timeout=2 * 3600)
def official_eval(policy_path: str, suite_name: str, n_episodes: int, seed: int, extra: list[str]) -> dict:
    """Stock lerobot-eval on the same suite, as a cross-check of the custom loop in run_task."""
    import subprocess

    cmd = ["lerobot-eval", f"--policy.path={policy_path}", "--env.type=libero", f"--env.task={suite_name}",
           f"--eval.batch_size={n_episodes}", f"--eval.n_episodes={n_episodes}", f"--seed={seed}",
           "--policy.device=cuda", "--output_dir=/tmp/official_eval", *extra]
    if "smolvla" in policy_path:
        cmd.append("--rename_map=" + json.dumps(SMOLVLA_RENAME))
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True)
    print(p.stdout[-3000:], p.stderr[-6000:])
    info = json.loads(Path("/tmp/official_eval/eval_info.json").read_text())
    per_task = [{k: v for k, v in t.items() if k in ("task_group", "task_id", "n_success", "n_episodes", "pc_success")}
                for t in info.get("per_task", [])]
    for t, raw in zip(per_task, info.get("per_task", [])):
        t["successes"] = raw.get("metrics", {}).get("successes")
    return {"cmd": " ".join(cmd), "overall": info.get("overall"), "per_task": per_task, "wall_s": time.time() - t0}


@app.function(gpu="A10G", cpu=2, memory=16384, timeout=3 * 3600)
def run_task(policy_path: str, suite_name: str, task_id: int, conditions: list[str], n_episodes: int,
             seed: int, swap_shift: int = 1, rename: str = "smolvla") -> list[dict]:
    import os

    import gymnasium as gym
    import numpy as np
    import torch
    from libero.libero import get_libero_path
    from libero.libero.envs.bddl_utils import robosuite_parse_problem

    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.envs.configs import LiberoEnv as LiberoEnvConfig
    from lerobot.envs.libero import LiberoEnv, _get_suite
    from lerobot.envs.utils import preprocess_observation
    from lerobot.policies.factory import make_policy, make_pre_post_processors
    from lerobot.envs.factory import make_env_pre_post_processors

    t_start = time.time()
    torch.backends.cuda.matmul.allow_tf32 = True
    env_cfg = LiberoEnvConfig(task=suite_name, task_ids=[task_id])
    rename_map = SMOLVLA_RENAME if rename == "smolvla" else {}
    pcfg = PreTrainedConfig.from_pretrained(policy_path)
    pcfg.pretrained_path = policy_path
    pcfg.device = "cuda"
    if hasattr(pcfg, "compile_model"):
        # pi05_libero_finetuned ships compile_model=true (max-autotune); on A10G the compiled kernel crashed with
        # "illegal memory access" (27 Nov). Eager is enough for evaluation.
        pcfg.compile_model = False
    policy = make_policy(cfg=pcfg, env_cfg=env_cfg, rename_map=rename_map)
    policy.eval()
    shipped_steps = policy.config.n_action_steps
    pre, post = make_pre_post_processors(
        policy_cfg=pcfg, pretrained_path=policy_path,
        preprocessor_overrides={"device_processor": {"device": "cuda"},
                                **({"tokenizer_processor": {"tokenizer_name": "/paligemma_tok"}}
                                   if pcfg.type == "pi05" else {}),
                                "rename_observations_processor": {"rename_map": rename_map}})
    env_pre, env_post = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=pcfg)
    t_load = time.time() - t_start

    suite = _get_suite(suite_name)
    n_tasks = len(suite.tasks)
    alt_id = (task_id + swap_shift) % n_tasks
    alt_task = suite.get_task(alt_id)
    alt_goal = robosuite_parse_problem(
        os.path.join(get_libero_path("bddl_files"), alt_task.problem_folder, alt_task.bddl_file))["goal_state"]
    kw = env_cfg.gym_kwargs
    kw.pop("task_ids", None)

    results = []
    for cname in conditions:
        c = parse_condition(cname)
        t0 = time.time()
        policy.config.n_action_steps = c["n_action_steps"] or shipped_steps
        envs = [LiberoEnv(task_suite=suite, task_id=task_id, task_suite_name=suite_name,
                          camera_name=env_cfg.camera_name, init_states=True, episode_index=i, n_envs=n_episodes,
                          control_mode=env_cfg.control_mode, **kw) for i in range(n_episodes)]
        instr = alt_task.language if c["swap"] else envs[0].task_description
        torch.manual_seed(seed + 1000 * task_id)
        np.random.seed(seed + 1000 * task_id)
        policy.reset()
        pre.reset()
        post.reset()
        obs_list = [e.reset(seed=seed + i)[0] for i, e in enumerate(envs)]
        t_reset = time.time() - t0
        max_steps = envs[0]._max_episode_steps
        done = np.zeros(n_episodes, bool)
        succ = np.zeros(n_episodes, bool)
        alt_succ = np.zeros(n_episodes, bool)
        steps = np.full(n_episodes, max_steps)
        t_pol = t_sim = 0.0
        last_obs = list(obs_list)
        step = 0
        while not done.all() and step < max_steps:
            ts = time.time()
            obs = preprocess_observation(_stack(last_obs))
            if c["blank"]:
                obs[c["blank"]] = torch.zeros_like(obs[c["blank"]])
            if c["freeze"]:
                if step == 0:
                    frozen = obs[c["freeze"]].clone()
                obs[c["freeze"]] = frozen
            obs["task"] = [instr] * n_episodes
            obs = env_pre(obs)
            obs = pre(obs)
            with torch.inference_mode():
                act = policy.select_action(obs)
            act = post(act)
            act = env_post({"action": act})["action"].to("cpu").numpy()
            t_pol += time.time() - ts
            ts = time.time()
            for i, e in enumerate(envs):
                if done[i]:
                    continue
                o, _, term, trunc, info = e.step(act[i])
                last_obs[i] = o
                ok = bool(info["is_success"])
                alt_ok = bool(all(e._env.env._eval_predicate(s) for s in alt_goal)) if c["swap"] else False
                succ[i] |= ok
                alt_succ[i] |= alt_ok
                if term or trunc or ok or alt_ok:
                    done[i] = True
                    steps[i] = step + 1
            t_sim += time.time() - ts
            step += 1
        for e in envs:
            e.close()
        dt = time.time() - t0
        for i in range(n_episodes):
            results.append({"suite": suite_name, "task_id": task_id, "task": envs[0].task_description,
                            "condition": cname, "episode": i, "success": bool(succ[i]),
                            "alt_task_id": alt_id if c["swap"] else None,
                            "alt_task": alt_task.language if c["swap"] else None,
                            "alt_success": bool(alt_succ[i]) if c["swap"] else None, "steps": int(steps[i]),
                            "n_action_steps": policy.config.n_action_steps})
        print(f"[task {task_id}] {cname}: {succ.sum()}/{n_episodes} ok"
              + (f", swapped-goal {alt_succ.sum()}" if c["swap"] else "")
              + f" | {dt:.0f}s (reset {t_reset:.0f}s, policy {t_pol:.0f}s, sim {t_sim:.0f}s, {step} steps)", flush=True)
        results[-1]["_timing"] = {"cond_s": round(dt, 1), "reset_s": round(t_reset, 1), "policy_s": round(t_pol, 1),
                                  "sim_s": round(t_sim, 1), "steps": step, "load_s": round(t_load, 1)}
    return results


@app.local_entrypoint()
def main(policy: str = "lerobot/smolvla_libero", suite: str = "libero_10", conditions: str = "base",
         n_episodes: int = 10, task_ids: str = "", seed: int = 1000, swap_shift: int = 1, probe: bool = False,
         gpu: str = "A10G", official: bool = False):
    if official:
        r = official_eval.remote(policy, suite, n_episodes, seed, [])
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        (OUT_DIR / f"{suite}_official_{time.strftime('%H%M%S')}.json").write_text(json.dumps(r, indent=1, default=str))
        print(json.dumps(r["overall"], default=str))
        for t in r["per_task"]:
            print(t)
        return
    if probe:
        for t in probe_suite.remote(suite):
            print(json.dumps(t, default=str))
        return
    conds = [c.strip() for c in conditions.split(",") if c.strip()]
    for c in conds:
        parse_condition(c)
    n_tasks = 90 if suite == "libero_90" else 10
    tids = [int(t) for t in task_ids.split(",")] if task_ids else list(range(n_tasks))
    rename = "smolvla" if "smolvla" in policy else "none"
    t0 = time.time()
    rows = []
    args = [(policy, suite, t, conds, n_episodes, seed, swap_shift, rename) for t in tids]
    fn = run_task if gpu == "A10G" else run_task.with_options(gpu=gpu)
    for r in fn.starmap(args, return_exceptions=True):
        if isinstance(r, Exception):
            print("TASK FAILED:", repr(r)[:500])
            continue
        rows.extend(r)
    wall = time.time() - t0
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{suite}_{'-'.join(conds)}_{time.strftime('%H%M%S')}.json"
    out.write_text(json.dumps({"policy": policy, "suite": suite, "seed": seed, "n_episodes_per_task": n_episodes,
                               "task_ids": tids, "wall_s": round(wall, 1), "rows": rows}, indent=1))
    print(f"\nwrote {out}  (wall {wall / 60:.1f} min)")
    print(f"{'condition':<14}{'success':>10}{'rate':>8}  95% Wilson     extra")
    for c in conds:
        rs = [r for r in rows if r["condition"] == c]
        k, n = sum(r["success"] for r in rs), len(rs)
        extra = ""
        if rs and rs[0]["alt_success"] is not None:
            ka = sum(r["alt_success"] for r in rs)
            extra = f"swapped-goal {ka}/{n} {100 * ka / max(n, 1):.0f}% {wilson(ka, n)}"
        lo, hi = wilson(k, n)
        print(f"{c:<14}{k:>5}/{n:<4}{100 * k / max(n, 1):>7.1f}%  [{lo}, {hi}]  {extra}")
    tim = [r["_timing"] for r in rows if "_timing" in r]
    if tim:
        gpu_s = sum(t["cond_s"] for t in tim) + sum(t["load_s"] for t in tim) / max(len(conds), 1)
        print(f"approx GPU container time {gpu_s / 60:.1f} min -> ~${gpu_s / 3600 * 1.10:.2f} at A10G $1.10/h (+CPU/mem)")
