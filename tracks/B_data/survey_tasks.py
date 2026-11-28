"""Expert yield per generated task (in-process, no rendering): which pairings the expert covers."""
import glob, sys, json, os
from multiprocessing import get_context
from pathlib import Path


def work(args):
    f, seeds = args
    os.environ.setdefault("MUJOCO_GL", "egl")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from expert_lib import Ctl
    import experts
    from rc_engine.tasks.tabletop import TabletopEnv, load_task_file
    env = TabletopEnv(load_task_file(Path(f), default_visibility="public")); env.render = False
    ok, steps, q = 0, [], []
    for s in seeds:
        env.reset(s); r = experts.run_expert(Ctl(env)); ok += r["success"]
        if r["success"]: steps.append(r["steps"]); q.append(r["quality"])
    return Path(f).stem, ok, len(seeds), (sum(steps) / len(steps) if steps else None), (sum(q) / len(q) if q else None)


if __name__ == "__main__":
    files = sorted(glob.glob(sys.argv[1])); n = int(sys.argv[2])
    with get_context("spawn").Pool(int(sys.argv[3]) if len(sys.argv) > 3 else 6) as p:
        res = p.map(work, [(f, list(range(4000, 4000 + n))) for f in files])
    out = {r[0]: {"ok": r[1], "n": r[2], "steps": r[3], "q": r[4]} for r in res}
    for k, v in out.items():
        print(f"{k:<22} {v['ok']:>3}/{v['n']}  steps {v['steps'] and round(v['steps'])}  Q {v['q'] and round(v['q'], 2)}")
    Path(Path(__file__).resolve().parent / "logs" / "survey_tasks.json").write_text(json.dumps(out, indent=1))
