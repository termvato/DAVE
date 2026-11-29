"""Camera-role study and matched support-binding control. Run with the team's Modal evaluator volume."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
if (HERE.parent / "dave_eval.py").exists():
    sys.path.insert(0, str(HERE.parent))
import dave_eval as evaluator

app = modal.App("rc-left-field-target-paint")
# The existing evaluator image has the competition runtime and public engine.
study_image = evaluator.image.add_local_file(
    HERE.parent / "dave_eval.py", "/root/dave_eval.py"
).add_local_dir(HERE, "/study", ignore=["**/__pycache__", "*.json", "*.png", "*.jpg", "README.md"])


@app.function(
    image=study_image,
    volumes={"/vol": evaluator.VOL},
    gpu="A10G",
    cpu=6,
    memory=24576,
    max_containers=2,
    timeout=650,
)
def pixels(specs, seeds):
    evaluator._prep_build("probe-meridian-s23")
    os.environ["MUJOCO_GL"] = "egl"
    sys.path[:0] = ["/study", "/sub", "/pk/engine", "/rc/tracks/beta"]
    from measure import run_case

    return run_case(specs, seeds)


@app.function(
    image=study_image,
    volumes={"/vol": evaluator.VOL},
    gpu="A10G",
    cpu=8,
    memory=32768,
    max_containers=2,
    timeout=1600,
)
def actions(spec, seeds, candidate):
    import shutil

    build = "probe-meridian-s23on"
    evaluator._prep_build(build)
    policy = Path("/sub/rcpolicy")
    agent = policy / "agent.py"
    stock = agent.read_bytes()
    if (
        hashlib.sha256(stock).hexdigest()
        != "d7e837138baf6c5e9bcd3cc8974c1ee8b70fef220c14b004f17938489f003570"
    ):
        raise ValueError("Unexpected ONBASE control source")
    rows = []
    try:
        for slot, arm in enumerate(["onbase", "paint"]):
            os.environ["RCP_PAINT_SUPPORT"] = "1" if arm == "paint" else "0"
            if arm == "paint":
                agent.write_bytes(candidate)
                shutil.copyfile("/study/residual.py", policy / "paint_residual.py")
                shutil.copyfile("/study/binding.py", policy / "paint_binding.py")
            result = evaluator._run_task(
                build,
                spec,
                spec["task_id"],
                seeds,
                [],
                True,
                dict(evaluator.VARY["wide_profile"]),
                "",
                {},
                slot,
            )
            if len(result.get("episodes", [])) != len(seeds):
                raise RuntimeError(str(result.get("error") or result.get("runner_errors")))
            result["arm"] = arm
            rows.append(result)
    finally:
        agent.write_bytes(stock)
        for filename in ("paint_binding.py", "paint_residual.py"):
            (policy / filename).unlink(missing_ok=True)
    return rows


def patched_agent():
    import tempfile

    original = b"".join(evaluator.VOL.read_file("builds/probe-meridian-s23on/repo/rcpolicy/agent.py"))
    if (
        hashlib.sha256(original).hexdigest()
        != "d7e837138baf6c5e9bcd3cc8974c1ee8b70fef220c14b004f17938489f003570"
    ):
        raise ValueError("Unexpected ONBASE control source")
    with tempfile.TemporaryDirectory() as work:
        dest = Path(work) / "rcpolicy" / "agent.py"
        dest.parent.mkdir()
        dest.write_bytes(original)
        subprocess.run(["git", "apply", str(HERE / "binding.diff")], cwd=work, check=True)
        return dest.read_bytes()


@app.local_entrypoint()
def study(stage: str = "pixels", out: str = "results.json", first_seed: int = 43520):
    import copy

    tasks = json.loads((HERE / "cases.json").read_text())
    seeds = list(range(first_seed, first_seed + 4))
    if stage == "pixels":
        results = [
            r
            for batch in pixels.starmap([(p, [22810, 22811, 22812, 22813] + seeds) for p in tasks])
            for r in batch
        ]
    elif stage == "actions":
        candidate = patched_agent()
        jobs = []
        for name, idx, text, seed_list in [
            ("neutral_small", 0, "Place the washer on the standing bolt.", seeds),
            ("neutral_large", 1, "Place the washer on the standing bolt.", seeds),
            ("word_small", 0, "Put the washer on the smaller bolt.", seeds[:2]),
        ]:
            spec = copy.deepcopy(tasks[-1][idx])
            spec["task_id"] = "lf_" + name
            spec["instructions"] = [text]
            jobs.append((spec, seed_list, candidate))
        results = [r for batch in actions.starmap(jobs) for r in batch]
    else:
        raise ValueError("Choose pixels or actions")
    Path(out).write_text(json.dumps(results, indent=1) + "\n")
