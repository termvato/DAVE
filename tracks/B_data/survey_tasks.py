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
    ok, steps, q, pts, over = 0, [], [], [], 0
    for s in seeds:
        env.reset(s); r = experts.run_expert(Ctl(env)); ok += r["success"]; pts.append(r["score"])
        over += int(env.safety_peaks.get("tcp_force_n", 0) > 150 or env.safety_peaks.get("power_w", 0) > 300
                    or env.safety_peaks.get("momentum_kg_m_s", 0) > 25)
        if r["success"]: steps.append(r["steps"]); q.append(r["quality"])
    return (Path(f).stem, ok, len(seeds), (sum(steps) / len(steps) if steps else None),
            (sum(q) / len(q) if q else None), sum(pts) / len(pts), over)


if __name__ == "__main__":
    files = sorted(glob.glob(sys.argv[1])); n = int(sys.argv[2])
    with get_context("spawn").Pool(int(sys.argv[3]) if len(sys.argv) > 3 else 6) as p:
        res = p.map(work, [(f, list(range(4000, 4000 + n))) for f in files])
    out = {r[0]: {"ok": r[1], "n": r[2], "steps": r[3], "q": r[4], "points": r[5], "reps_over_limit": r[6]} for r in res}
    for k, v in out.items():
        print(f"{k:<22} {v['ok']:>3}/{v['n']}  pts {v['points']:6.1f}  steps {v['steps'] and round(v['steps'])}  "
              f"Q {v['q'] and round(v['q'], 2)}  over-limit {v['reps_over_limit']}")
    tag = os.environ.get("SURVEY_TAG", "")
    Path(Path(__file__).resolve().parent / "logs" / f"survey_tasks{tag}.json").write_text(json.dumps(out, indent=1))
