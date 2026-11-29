"""True-state A/B of the expert as the camera policy runs it, on Modal (CPU only: no rendering, no perception).

Each scene is played by Track B's goal-driven expert (`expert_generic`) with the engine's true poses, wrapped in
the policy's own safety layer (`rcpolicy/twin.py: install_safety`, flange cap and safety box). Without that layer
the raw expert trips the engine's protective stop within the first second on most scenes, so a plain
`tracks/B_data/referee.py expert` run says nothing on the current engine.

File sets:
  A = the copy of tracks/B_data in $EXPERT_AB_BASE, for example
      git archive origin/main tracks/B_data | tar -x -C /tmp/base    ->  EXPERT_AB_BASE=/tmp/base/tracks/B_data
  B = this checkout's tracks/B_data
  $EXPERT_AB_POLICY = a checkout of the `submit` branch (only rcpolicy/twin.py is used)
Arms (--arms): "name=files[,v_free][,rot_step][,KEY=VAL ...]" separated by ";" (KEY=VAL sets an environment switch
of the expert for that arm, e.g. SK_STANDSTEP=0.049). The first arm is the reference.
Scenes: every task named in the given dave_eval result files (dev and hard packs, the two public tasks), with the
public-profile seeds of those files plus `--extra` plain seeds from 4000, all on the public variation profile.

  EXPERT_AB_BASE=DIR EXPERT_AB_POLICY=DIR env -u PYTHONPATH modal run tracks/D_eval/harsh_review/expert_ab.py \
      --results "RESULT_dev.json,RESULT_hard.json" --arms "A=A;B=B;C=A,0.5;D=A,,0.049" --out OUT.json
  python tracks/D_eval/harsh_review/expert_ab.py show OUT.json
"""
from __future__ import annotations

import hashlib
import json
import os
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2] if len(HERE.parents) > 2 else HERE
HEAVY = ("b24", "b30", "two_bolts", "bolt_nut_big", "bolt_var", "bn_var", "bn_dec", "wbn", "tray_three")


def summary(arms: dict[str, list[dict]]) -> str:
    names = list(arms)
    idx = {n: {(r["task"], r["seed"]): r for r in rows} for n, rows in arms.items()}
    ref = names[0]
    a = idx[ref]
    out = []
    for n in names:
        rows = arms[n]
        out.append(f"arm {n}: {sum(r['success'] for r in rows)}/{len(rows)} finished, protective stops "
                   f"{sum(1 for r in rows if r.get('stop'))}, expert errors {sum(1 for r in rows if r['error'])}, "
                   f"force > 150 N in {sum(1 for r in rows if r['safety_peaks'].get('tcp_force_n', 0) > 150)}")
    for n in names[1:]:
        b = idx[n]
        keys = sorted(k for k in a if k in b)
        out.append(f"--- {n} against {ref}")
        for name, ks in (("all tasks", keys), ("tasks with an M24 or M30 bolt", [k for k in keys if any(h in k[0] for h in HEAVY)]),
                         ("other tasks", [k for k in keys if not any(h in k[0] for h in HEAVY)])):
            if not ks:
                continue
            both = [k for k in ks if a[k]["success"] and b[k]["success"]]
            only_a = [k for k in ks if a[k]["success"] and not b[k]["success"]]
            only_b = [k for k in ks if b[k]["success"] and not a[k]["success"]]
            line = (f"{name}: n={len(ks)} finishes {sum(a[k]['success'] for k in ks)} -> {sum(b[k]['success'] for k in ks)}"
                    f" (lost {len(only_a)}, gained {len(only_b)})")
            if both:
                m = lambda x, f: st.mean(x[k][f] for k in both)  # noqa: E731
                dq = [b[k]["quality"] - a[k]["quality"] for k in both]
                se = st.pstdev(dq) / max(1, len(dq)) ** 0.5
                line += (f"; both finish {len(both)}: steps {m(a, 'steps'):.0f} -> {m(b, 'steps'):.0f},"
                         f" Q {m(a, 'quality'):.3f} -> {m(b, 'quality'):.3f} (mean change {st.mean(dq):+.3f} +- {1.96 * se:.3f}),"
                         f" points {m(a, 'score'):.2f} -> {m(b, 'score'):.2f}")
            line += f"; all scenes points {st.mean(a[k]['score'] for k in ks):.2f} -> {st.mean(b[k]['score'] for k in ks):.2f}"
            out.append(line)
            for k in only_a[:12]:
                out.append(f"    lost {k}: {b[k]['end_reason']} {b[k].get('stop') or ''} {str(b[k]['error'] or '')[:80]}")
    out.append("per task, scenes every arm finishes: ok / steps / Q for each arm")
    keys = sorted(set.intersection(*[set(i) for i in idx.values()]))
    for t in sorted({k[0] for k in keys}):
        ks = [k for k in keys if k[0] == t]
        allok = [k for k in ks if all(idx[n][k]["success"] for n in names)]
        cells = []
        for n in names:
            ok = sum(idx[n][k]["success"] for k in ks)
            if allok:
                cells.append(f"{n} {ok:>2}/{len(ks)} {st.mean(idx[n][k]['steps'] for k in allok):4.0f} {st.mean(idx[n][k]['quality'] for k in allok):.3f}")
            else:
                cells.append(f"{n} {ok:>2}/{len(ks)}    -     -")
        out.append(f"{t:<24} n_all={len(allok):<2} " + " | ".join(cells))
    return "\n".join(out)


def phase_table(arms: dict[str, list[dict]]) -> str:
    """Mean steps per phase kind for each task (finished scenes only). A phase lasts until the next one starts;
    the part name is dropped from the phase name, so 'transit bolt_m16x50' and 'transit nut_m30' both count as
    'transit' but are listed per part kind (bolt / nut / washer)."""
    out = []
    for arm, rows in arms.items():
        out.append(f"=== arm {arm}: mean steps per phase, finished scenes (n), 'first' = steps before the first phase")
        by_task: dict[str, list[dict]] = {}
        for r in rows:
            if r["success"] and r.get("phases"):
                by_task.setdefault(r["task"], []).append(r)
        for task in sorted(by_task):
            rs = by_task[task]
            tot: dict[str, float] = {}
            for r in rs:
                ph = r["phases"]
                for (s0, name), nxt in zip(ph, ph[1:] + [(r["steps"], "end")]):
                    words = name.split()
                    kind = next((k for k in ("bolt", "nut", "washer") if k in name), "")
                    verb = " ".join(w for w in words if not any(k in w for k in ("bolt_", "nut_", "washer_")))
                    key = f"{verb} [{kind}]" if kind else verb
                    tot[key] = tot.get(key, 0.0) + (nxt[0] - s0)
                tot["first"] = tot.get("first", 0.0) + ph[0][0]
            n = len(rs)
            cells = ", ".join(f"{k} {v / n:.0f}" for k, v in sorted(tot.items(), key=lambda t: -t[1]))
            out.append(f"{task:<24} n={n:<2} steps {st.mean(r['steps'] for r in rs):4.0f} Q {st.mean(r['quality'] for r in rs):.2f} | {cells}")
    return "\n".join(out)


if len(sys.argv) > 2 and sys.argv[1] in ("show", "phases"):
    d = json.loads(Path(sys.argv[2]).read_text())
    print(summary(d["arms"]) if sys.argv[1] == "show" else phase_table(d["arms"]))
    raise SystemExit(0)

import modal  # noqa: E402

ENGINE_PKG = ROOT / "reality-check-contestant-pack" / "reality-check-practice" / "engine" / "rc_engine"
IGN = ["logs", "referee_runs", "tasks_gen", "tasks_test", "**/__pycache__", "*.log", "*.json"]
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libegl1", "libgl1", "libglvnd0", "libgles2", "libosmesa6")
    .pip_install("numpy<3", "mujoco==4.0.1", "pillow", "trimesh", "shapely", "manifold3d", "scipy")
    .env({"MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl", "PYTHONUNBUFFERED": "1"})
)
if modal.is_local():
    BASE = os.environ.get("EXPERT_AB_BASE", "")
    POLICY = os.environ.get("EXPERT_AB_POLICY", "")
    if not BASE or not Path(BASE, "experts.py").exists():
        raise SystemExit("set EXPERT_AB_BASE to the copy of tracks/B_data to compare against")
    if not POLICY or not Path(POLICY, "rcpolicy", "twin.py").exists():
        raise SystemExit("set EXPERT_AB_POLICY to a checkout of the submit branch (for rcpolicy/twin.py)")
    image = (image
             .add_local_dir(ENGINE_PKG, "/rc/engine/rc_engine", ignore=["**/__pycache__"])
             .add_local_dir(BASE, "/arm/A", ignore=IGN)
             .add_local_dir(ROOT / "tracks" / "B_data", "/arm/B", ignore=IGN)
             .add_local_file(Path(POLICY, "rcpolicy", "twin.py"), "/pol/rcpolicy/twin.py")
             .add_local_file(Path(POLICY, "rcpolicy", "__init__.py"), "/pol/rcpolicy/__init__.py")
             .add_local_dir(ROOT / "tracks" / "D_eval" / "packs_dev", "/packs/dev")
             .add_local_dir(ROOT / "tracks" / "D_eval" / "packs_hard" / "packs", "/packs/hard")
             .add_local_dir(ROOT / "tracks" / "D_eval" / "packs_sweep" / "packs", "/packs/sweep"))
app = modal.App("rc-expert-ab", image=image)


def _play(files: str, arm: str, pack: str, task: str, seeds: list[int], v_free: float | None,
          rot_step: float | None, env_kv: dict | None = None) -> list[dict]:
    import time

    for p in ("/pol", "/rc/engine", f"/arm/{files}"):
        if p not in sys.path:
            sys.path.insert(0, p)
    os.chdir(f"/arm/{files}")
    if rot_step is None:
        os.environ.pop("SK_ROTSTEP", None)
    else:
        os.environ["SK_ROTSTEP"] = str(rot_step)
    for k in list(os.environ):  # switches of an earlier arm served by this warm container
        if k in getattr(sys.modules[__name__], "_AB_ENV_KEYS", set()):
            os.environ.pop(k)
    sys.modules[__name__]._AB_ENV_KEYS = set(env_kv or {})
    os.environ.update({k: str(v) for k, v in (env_kv or {}).items()})
    import expert_lib as el  # noqa: PLC0415
    import experts as ex  # noqa: PLC0415
    from rc_engine.tasks.tabletop import TabletopEnv, load_task_file  # noqa: PLC0415
    from rcpolicy import twin  # noqa: PLC0415

    twin.install_safety(el)
    if not hasattr(ex, "_ab_v_free"):
        ex._ab_v_free = ex.P.v_free  # the file's own value; a warm container may serve several arms
    ex.P.v_free = ex._ab_v_free if v_free is None else float(v_free)
    if pack == "public":
        env = TabletopEnv(task)
    else:
        env = TabletopEnv(load_task_file(Path("/packs") / pack / f"{task}.json", default_visibility="public"))
    env.render = False
    rows = []
    for seed in seeds:
        env.reset(seed)
        ctl = el.Ctl(env, max_steps=1200)
        t0 = time.time()
        err = None
        try:
            ex.expert_generic(ctl)
            ctl.hold(12)
            while True:  # wait for the success hold or the step limit
                ctl.hold(1)
        except el.EpisodeDone:
            pass
        except el.ExpertFailure as exc:
            err = str(exc)
        except Exception as exc:  # noqa: BLE001
            err = f"{type(exc).__name__}: {exc}"
        res = ctl.last
        stop = (getattr(res, "limits", None) or {}).get("protective_stop") if res is not None else None
        ok = bool(res.success) if res is not None else False
        rows.append({"arm": arm, "task": task, "seed": seed, "success": ok,
                     "score": float(res.score) if res is not None else 0.0, "steps": int(env.step_count),
                     "quality": float(res.quality) if res is not None else 0.0,
                     "quality_limit": res.quality_limit if res is not None else None,
                     "end_reason": "done" if ok else ("protective_stop" if stop else "expert_error" if err else "step_limit"),
                     "stop": str(stop) if stop else None, "error": err, "wall_s": round(time.time() - t0, 2),
                     "v_free": float(ex.P.v_free), "rot_step": rot_step,
                     # (step at which the phase starts, phase name): where the steps go (`phases` sub-command)
                     "phases": [(int(s), str(n)) for s, n in ctl.log.phases],
                     "safety_peaks": {k: round(float(v), 1) for k, v in env.safety_peaks.items()}})
    return rows


# one function per file set: a warm container never serves both copies of the expert (imported modules are cached)
@app.function(cpu=2.0, memory=4096, timeout=3600)
def play_a(*a) -> list[dict]:
    return _play("A", *a)


@app.function(cpu=2.0, memory=4096, timeout=3600)
def play_b(*a) -> list[dict]:
    return _play("B", *a)


def _sha(p: Path) -> str:
    return hashlib.sha1(p.read_bytes()).hexdigest()[:10]


@app.local_entrypoint()
def main(results: str, arms: str = "A=A;B=B", extra: int = 6, out: str = ""):
    seeds: dict[str, list[int]] = {}
    for f in [x for x in results.split(",") if x.strip()]:
        d = json.loads(Path(f.strip()).read_text())
        for r in d["raw"]:
            if not isinstance(r, dict) or r.get("safety"):
                continue
            for e in r.get("episodes", []):
                if e.get("profile") == "public" and e["seed"] not in seeds.setdefault(r["task"], []):
                    seeds[r["task"]].append(e["seed"])
    scenes = []
    for task, ss in sorted(seeds.items()):
        pack = ("dev" if (ROOT / "tracks" / "D_eval" / "packs_dev" / f"{task}.json").exists() else
                "hard" if (ROOT / "tracks" / "D_eval" / "packs_hard" / "packs" / f"{task}.json").exists() else
                "sweep" if (ROOT / "tracks" / "D_eval" / "packs_sweep" / "packs" / f"{task}.json").exists() else "public")
        scenes.append((pack, task, ss + list(range(4000, 4000 + extra))))
    spec = {}
    for part in [x for x in arms.split(";") if x.strip()]:
        name, rest = part.split("=", 1)
        toks = rest.split(",")
        env_kv = dict(t.strip().split("=", 1) for t in toks if "=" in t)  # e.g. SK_STANDSTEP=0.049
        bits = ([t for t in toks if "=" not in t] + ["", ""])[:3]
        spec[name.strip()] = (bits[0].strip(), float(bits[1]) if bits[1].strip() else None,
                              float(bits[2]) if bits[2].strip() else None, env_kv)
    print(f"{len(scenes)} tasks, {sum(len(s[2]) for s in scenes)} scenes per arm, arms {spec}")
    calls = {n: [(play_a if files == "A" else play_b).spawn(n, pack, task, ss, v, rot, env_kv) for pack, task, ss in scenes]
             for n, (files, v, rot, env_kv) in spec.items()}
    rows = {n: [r for c in cs for r in c.get()] for n, cs in calls.items()}
    print(summary(rows))
    if out:
        b_dir = ROOT / "tracks" / "B_data"
        names = ("experts.py", "skills.py", "expert_lib.py")
        meta = {"files": {"A": {n: _sha(Path(os.environ["EXPERT_AB_BASE"]) / n) for n in names},
                          "B": {n: _sha(b_dir / n) for n in names}},
                "twin": _sha(Path(os.environ["EXPERT_AB_POLICY"]) / "rcpolicy" / "twin.py"),
                "arms": {n: {"files": f, "v_free": v, "rot_step": r, "env": e} for n, (f, v, r, e) in spec.items()},
                "results": results, "extra": extra, "profile": "public"}
        Path(out).write_text(json.dumps({"meta": meta, "arms": rows}, indent=1))
        print("wrote", out)
