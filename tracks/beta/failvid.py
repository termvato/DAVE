"""Videos of the expert's failed tries, to see why it fails (track beta).

Replays an episode exactly as the referee ran it (same seed, clutter plan, profile; no execution noise, so the
same failure), renders every step and writes one mp4 per episode: left | right on top, wrist | goal (left) below,
with the step and the expert's current phase written on the frame. Plus a json with the phase log and the error.

Run on Modal: beta_modal.py::failvid_main.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path


def record(task: str, seed: int, task_file: str | None, out_dir: str, wide: bool = True, clutter: bool = True) -> dict:
    os.environ.setdefault("MUJOCO_GL", "egl")
    import numpy as np
    from PIL import Image, ImageDraw

    import experts
    import skills
    skills.install()
    from expert_lib import Ctl, TabletopEnv
    options = None
    if wide:
        import wide_profile
        wide_profile.install()
        options = {"profile": "eval"}
    if task_file:
        from rc_engine.tasks.tabletop import load_task_file
        task_def = load_task_file(Path(task_file), default_visibility="public")
    else:
        task_def = task
    if clutter:
        import beta_clutter
        env, _plan = beta_clutter.make_env(task_def, seed)
    else:
        env = TabletopEnv(task_def)
    env.render = False  # as the referee and the recorder: reset headless, then render
    env.reset(seed, options=options)
    env.render = True
    goal = env.episode_goal.frames()["left"]
    ctl = Ctl(env)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{task}_{seed}"
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                           "-s", "1280x720", "-r", "20", "-i", "-", "-c:v", "libx264", "-crf", "26",
                           "-pix_fmt", "yuv420p", str(out / f"{stem}.mp4")], stdin=subprocess.PIPE)

    def hook(kind, x):
        if kind != "post":
            return
        im = x.obs.images
        grid = np.vstack([np.hstack([im["left"], im["right"]]), np.hstack([im["wrist"], goal])])
        img = Image.fromarray(grid)
        d = ImageDraw.Draw(img)
        phase = ctl.log.phases[-1][1] if ctl.log.phases else "-"
        d.rectangle([0, 0, 1280, 22], fill=(0, 0, 0))
        d.text((6, 4), f"{task} seed {seed}  step {env.step_count}  phase: {phase}", fill=(255, 255, 255))
        d.text((646, 364), "goal (left)", fill=(255, 255, 255))
        ff.stdin.write(img.tobytes())

    ctl.on_step = hook
    t0 = time.time()
    r = experts.run_expert(ctl)
    ff.stdin.close()
    ff.wait()
    rec = {"task": task, "seed": seed, "success": r["success"], "steps": r["steps"], "error": r["error"],
           "phases": r["phases"], "protective_stop": env.protective_stop, "wall_s": round(time.time() - t0, 1)}
    (out / f"{stem}.json").write_text(json.dumps(rec, indent=1, default=str))
    return {k: rec[k] for k in ("task", "seed", "success", "steps", "error")}
