"""Which multi-GPU shapes can Modal schedule right now? One tiny function per shape; each just reports its GPUs.

Modal has no "what is free" query, so this asks for each shape and times how long it takes to start. A shape that
has not started within the wait is reported as still queued and its call is cancelled.

  modal run tracks/F_flux/modal_gpu_probe.py --wait 240
"""
from __future__ import annotations

import json
import time

import modal

app = modal.App("rc-f-gpu-probe")
image = modal.Image.debian_slim(python_version="3.12")
SHAPES = ["H200:8", "H100:8", "H200:4", "H100:4", "H200:2", "A100-80GB:8", "A100-80GB:4", "L40S:8", "L40S:4",
          "B200:1", "B200:2", "B200:4"]


def _report(shape: str) -> dict:
    import subprocess

    out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip().splitlines()
    return {"shape": shape, "gpus": len(out), "first": out[0] if out else "?"}


# One module-level function per shape (Modal looks functions up by name in this module inside the container).
FNS = {}
for _s in SHAPES:
    _name = "probe_" + _s.replace(":", "x").replace("-", "_")
    exec(f"def {_name}(shape: str) -> dict:\n    return _report(shape)\n")  # noqa: S102
    FNS[_s] = app.function(image=image, gpu=_s, cpu=4, memory=8192, timeout=120)(globals()[_name])


@app.local_entrypoint()
def main(wait: int = 240):
    t0 = time.time()
    calls = {s: FNS[s].spawn(s) for s in SHAPES}
    done: dict[str, dict] = {}
    while time.time() - t0 < wait and len(done) < len(calls):
        for s, c in calls.items():
            if s in done:
                continue
            try:
                r = c.get(timeout=0)
                done[s] = {**r, "started_within_s": round(time.time() - t0)}
                print("GOT", json.dumps(done[s]), flush=True)
            except TimeoutError:
                pass
            except Exception as e:  # noqa: BLE001
                done[s] = {"shape": s, "error": f"{type(e).__name__}: {str(e)[:160]}"}
                print("ERR", json.dumps(done[s]), flush=True)
        time.sleep(5)
    for s, c in calls.items():
        if s not in done:
            try:
                c.cancel()
            except Exception:  # noqa: BLE001
                pass
            print("QUEUED", json.dumps({"shape": s, "not_started_after_s": wait}), flush=True)
