"""Forward training curves from Modal app logs to Weights & Biases (LeRobot 0.7.0 has no wandb logger).

Runs on the laptop: one process per training run tails `modal app logs <app id>`, parses lerobot-train's metric
lines and logs them. The log prints abbreviated step counts ("2K"), so the step is rebuilt from the line count
times --log-freq.

  WANDB_API_KEY=... uv run --with wandb python tracks/F_flux/wandb_forward.py r1b=ap-XXXX r3-sim=ap-YYYY
  ... wandb_forward.py f4=rc-f-flux::fc-01ABC...      # one job of a deployed app, by function-call id
"""
from __future__ import annotations

import multiprocessing as mp
import re
import subprocess
import sys

PROJECT = "dave-flux"
LOG_FREQ = 20
PAT = re.compile(r"step:\S+ .*?loss:([\d.eE+-]+) grdn:([\d.eE+-]+) lr:([\d.eE+-]+) .*?updt_s:([\d.]+) step_s:([\d.]+) "
                 r".*?mem_gb:([\d.]+) video_mse:([\d.eE+-]+) action_mse:([\d.eE+-]+)")
NAMES = ("loss", "grad_norm", "lr", "update_s", "step_s", "mem_gb", "video_mse", "action_mse")


TS = re.compile(r"INFO (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)")


def forward(name: str, app_id: str) -> None:
    """Backfill from the app's stored logs (`--since`), then follow live (`-f`); a metric line is identified by
    its timestamp so the overlap between the two is logged once. Reconnects until the app stops."""
    import time

    import wandb

    # "app" or "app::fc-..." (a deployed app runs several jobs: pick one by its function-call id)
    app_id, _, call_id = app_id.partition("::")
    sel = ["--function-call", call_id] if call_id else []
    run = wandb.init(project=PROJECT, name=name, id=f"{name}-{(call_id or app_id)[-6:]}-v2", resume="allow",
                     config={"modal_app": app_id, "function_call": call_id, "model": "flux-3-action-droid"})
    seen: set[str] = set()
    n = 0

    def feed(stream) -> None:
        nonlocal n
        for chunk in stream:
            for line in chunk.replace("\r", "\n").split("\n"):
                m = PAT.search(line)
                t = TS.search(line)
                if not m or not t or t.group(1) in seen:
                    continue
                seen.add(t.group(1))
                n += 1
                run.log({k: float(v) for k, v in zip(NAMES, m.groups())}, step=n * LOG_FREQ)

    out = subprocess.run(["modal", "app", "logs", app_id, "--since", "12h"] + sel, capture_output=True, text=True,
                         errors="ignore").stdout
    feed([out])
    print(f"[{name}] backfilled {n} points", flush=True)
    idle = 0
    while idle < 5:  # the follow stream ends when the app stops (or drops): retry a few times, then finish
        before = n
        p = subprocess.Popen(["modal", "app", "logs", app_id, "-f"] + sel, stdout=subprocess.PIPE,
                             stderr=subprocess.DEVNULL, text=True, errors="ignore")
        feed(p.stdout)
        p.wait()
        idle = 0 if n > before else idle + 1
        time.sleep(30)
    print(f"[{name}] finished at {n} points", flush=True)
    run.finish()


if __name__ == "__main__":
    procs = []
    for arg in sys.argv[1:]:
        name, app_id = arg.split("=")
        pr = mp.Process(target=forward, args=(name, app_id))
        pr.start()
        procs.append(pr)
    for pr in procs:
        pr.join()
