"""dave_eval.py's run, but played by ONE remote call that nobody has to wait for (heavy policies, sleeping laptops).

dave_eval.py fans its batches out from the laptop. This builds the very same batches (tasks, seeds, profiles), then
hands them all to one spawned function: it plays them one batch after the other in one big-memory GPU container
(the jobs of a batch side by side, each with its own copy of the policy) and saves every batch the way dave_eval
does (results/<run name>/<first task>.json on the volume rc-track-d). Build the report later with dave_eval.py's
own --collect, same options:

  modal run --detach tracks/D_eval/eval_detached.py --build aym-pi05 --per-container 6
  modal run tracks/D_eval/dave_eval.py --build aym-pi05 --skip-upload --per-container 6 --no-post --collect <run name>
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dave_eval as de  # noqa: E402


class _Captured(Exception):
    pass


class _Capture:
    batches: list = []
    save: str = ""

    def map(self, batches, kwargs=None, **_kw):
        _Capture.batches, _Capture.save = list(batches), (kwargs or {}).get("save", "")
        raise _Captured


@de.app.function(image=de.image, volumes={"/vol": de.VOL}, gpu=["H100", "A100-80GB"], cpu=32, memory=131072,
                 timeout=6 * 3600)
def run_all(batches: list, save: str) -> dict:
    from concurrent.futures import ThreadPoolExecutor

    done = 0
    for jobs in batches:
        with ThreadPoolExecutor(len(jobs)) as ex:
            futs = [ex.submit(de._run_task, *j, i) for i, j in enumerate(jobs)]
            out = []
            for f in futs:
                try:
                    out.append(f.result())
                except Exception as e:  # noqa: BLE001 - as run_batch: one job's failure is recorded, the rest go on
                    out.append({"error": repr(e)[:500]})
        de._save(save, jobs, out)
        done += len(jobs)
        print(f"[eval_detached] {save}: {done} jobs saved", flush=True)
    return {"run": save, "jobs": done}


@de.app.local_entrypoint()
def launch(build: str, per_container: int = 6, reps: int = 8, set: str = "cal", name_tag: str = ""):
    de.run_batch = _Capture()
    try:
        de.main.info.raw_f(build=build, skip_upload=True, set=set, reps=reps, post=False,
                           per_container=per_container, name_tag=name_tag)
    except _Captured:
        pass
    call = run_all.spawn(_Capture.batches, _Capture.save)
    print("spawned", call.object_id, "| batches", len(_Capture.batches), "| run name", _Capture.save)
