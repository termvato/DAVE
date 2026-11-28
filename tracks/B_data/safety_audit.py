"""Per-phase hardware-limit audit of the expert (UR12e default limits, averaged per 50 ms step as the engine does):
TCP force 150 N, momentum 25 kg m/s, power 300 W. Also reports how many episodes would end under
RC_SAFETY_STOP=enforce (first step over any limit).

  env -u PYTHONPATH .venv/bin/python tracks/B_data/safety_audit.py --task bolt_and_nut_to_fixture --seeds 1000-1029
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from expert_lib import Ctl, TabletopEnv  # noqa: E402
import experts  # noqa: E402

LIMITS = {"force": 150.0, "momentum": 25.0, "power": 300.0}


def audit(task: str, seeds: list[int]) -> dict:
    if task.endswith(".json"):
        from rc_engine.tasks.tabletop import load_task_file  # noqa: PLC0415
        env = TabletopEnv(load_task_file(Path(task), default_visibility="public"))
    else:
        env = TabletopEnv(task)
    env.render = False
    per_phase = defaultdict(lambda: {"steps": 0, "force": 0.0, "momentum": 0.0, "power": 0.0,
                                     "over_force": 0, "over_momentum": 0, "over_power": 0})
    stops, succ = 0, 0
    firsts: list = []
    for seed in seeds:
        env.reset(seed)
        ctl = Ctl(env)
        samples: list = []
        orig = env._safety.measure  # noqa: SLF001

        def measure(data, _o=orig):
            v = _o(data)
            samples.append(v)
            return v

        env._safety.measure = measure  # noqa: SLF001
        stopped = [False]

        def hook(kind, _x):
            if kind == "pre":
                samples.clear()
                return
            if not samples:
                return
            f = sum(s[0] for s in samples) / len(samples)
            mo = sum(s[1] for s in samples) / len(samples)
            pw = sum(s[2] for s in samples) / len(samples)
            phase = re.sub(r" (small_bolt|large_bolt|nut|bolt|washer)$", "", ctl.log.phases[-1][1]) if ctl.log.phases else "start"
            phase = phase.split(" after")[0]
            st = per_phase[phase]
            st["steps"] += 1
            st["force"], st["momentum"], st["power"] = max(st["force"], f), max(st["momentum"], mo), max(st["power"], pw)
            over = False
            for k, v in (("force", f), ("momentum", mo), ("power", pw)):
                if v > LIMITS[k]:
                    st[f"over_{k}"] += 1
                    over = True
            if over and not stopped[0]:
                m_, d_ = env.model, env.data
                gg_ = env._safety.gripper_geom  # noqa: SLF001
                parts_ = set()
                for c in d_.contact[:d_.ncon]:
                    a_, b_ = int(c.geom1), int(c.geom2)
                    if gg_[a_] != gg_[b_]:
                        o_ = b_ if gg_[a_] else a_
                        g_ = a_ if gg_[a_] else b_
                        parts_.add((m_.geom(g_).name.split("/")[-1], m_.body(m_.geom_bodyid[o_]).name))
                firsts.append((seed, env.step_count, ctl.log.phases[-1][1] if ctl.log.phases else "", round(f), sorted(parts_)))
            if over:
                stopped[0] = True
                m, d = env.model, env.data
                gg = env._safety.gripper_geom  # noqa: SLF001
                for c in d.contact[:d.ncon]:
                    a, b = int(c.geom1), int(c.geom2)
                    if gg[a] != gg[b]:
                        other = b if gg[a] else a
                        nm = m.body(m.geom_bodyid[other]).name or m.geom(other).name
                        st.setdefault("partners", {}).setdefault(nm, 0)
                        st["partners"][nm] += 1

        ctl.on_step = hook
        r = experts.run_expert(ctl)
        env._safety.measure = orig  # noqa: SLF001
        stops += stopped[0]
        succ += r["success"]
    return {"task": task, "n": len(seeds), "success": succ, "episodes_with_any_violation": stops, "firsts": firsts,
            "phases": {k: {kk: (round(vv, 1) if isinstance(vv, float) else vv) for kk, vv in v.items()}
                       for k, v in per_phase.items()}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="bolt_and_nut_to_fixture")
    ap.add_argument("--seeds", default="1000-1019")
    a = ap.parse_args()
    lo, hi = map(int, a.seeds.split("-"))
    res = audit(a.task, list(range(lo, hi + 1)))
    print(f"{res['task']}: success {res['success']}/{res['n']}, episodes with a step over a limit: "
          f"{res['episodes_with_any_violation']}/{res['n']}")
    for f in res["firsts"]:
        print("  first violation:", f)
    print(f"{'phase':<14} {'steps':>6} {'maxF N':>8} {'maxP kgm/s':>10} {'maxW':>7} {'>F':>5} {'>P':>5} {'>W':>5}")
    for ph, s in sorted(res["phases"].items(), key=lambda kv: -kv[1]["force"]):
        print(f"{ph:<14} {s['steps']:>6} {s['force']:>8} {s['momentum']:>10} {s['power']:>7} "
              f"{s['over_force']:>5} {s['over_momentum']:>5} {s['over_power']:>5}  {s.get('partners', '')}")


if __name__ == "__main__":
    main()
