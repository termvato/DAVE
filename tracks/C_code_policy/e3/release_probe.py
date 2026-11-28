"""True-state probe of B's expert: where does the seated-part position error (finish quality Q) come from?

Logs each goal part's measurements just before and after every release, and the final Q. Variants (E3_VAR) patch
the release of a part in a fixture seat (B's files are not edited):
  base     B as is
  centre   after the release, re-close the fingers on the part (light), push down 1 mm, open, twice at +60 deg yaw
  wiggle   before the release: small circular TCP motion (0.6 mm) while lowering 1 mm (seats the hex in the cone)

  python e3/release_probe.py --task g_b16_hole --seeds 0-7
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "dev"))
sys.path.insert(0, str(HERE.parent))
import sim  # noqa: E402
import run as R  # noqa: E402

import numpy as np  # noqa: E402

BD = "/home/termvato/VatoLabs/reality-check-hack/tracks/B_data"
sys.path.insert(0, BD)
import expert_lib as el  # noqa: E402
import experts as ex  # noqa: E402

VAR = os.environ.get("E3_VAR", "base")


def meas(env):
    out = []
    for g in env.task.goals:
        ms = env.goal_measures(g)
        out.append(None if ms is None else {m.label.split()[-1]: round(m.err * (57.3 if m.label.endswith(("tilt", "alignment")) else 1000), 2) for m in ms})
    return out


LOG = []
_orig_release = ex.release


def _seat_goal(env):
    ph = [p for _s, p in getattr(_CTL, "log").phases] if _CTL else []
    last = ph[-1] if ph else ""
    if not last.startswith("release "):
        return None
    name = last.split(" ", 1)[1]
    g = next((g for g in env.task.goals if g.part == name and g.seat and g.seat != "tray"), None)
    return g


_CTL = None


def release(ctl, width_open=0.6):
    env = ctl.env
    g = _seat_goal(env)
    if g is not None and VAR == "wiggle":
        p, Rm = ctl.cmd_pose()
        for k in range(8):
            a = k * math.pi / 4
            ctl.line(p + np.array([0.0006 * math.cos(a), 0.0006 * math.sin(a), -0.00015 * k]), Rm, vmax=0.02)
        ctl.line(p + np.array([0, 0, -0.001]), Rm, vmax=0.02)
    LOG.append(("pre", meas(env)))
    _orig_release(ctl, width_open)
    if g is not None and VAR == "centre":
        part = env._parts[g.part].part
        for k in range(2):
            ctl.hold(6, grip=0.0)
            ctl.hold(4, grip=width_open)
            if k == 0:
                p, Rm = ctl.cmd_pose()
                Rz = ex.Rz(math.pi / 3 if part.shape != "washer" else math.pi / 2)
                try:
                    ctl.line(p, Rz @ Rm, vmax=0.05, wmax=0.8)
                except Exception:  # noqa: BLE001
                    break
    if g is not None and VAR == "regrip" and env._parts[g.part].part.shape == "bolt":
        regrip_head(ctl, env, g)
    LOG.append(("post", meas(env)))


def regrip_head(ctl, env, g, yaws=(0.0, math.pi / 2)):
    """After the drop: top-down fingers around the seated head (pads 1.5 mm over the top face), close, open,
    again at +90 deg: the pads push the head onto the hole axis and stand the bolt up; then lift."""
    part = env._parts[g.part].part
    seat = env.seats[g.seat]
    ctl.hold(3)
    p, _Rm = ctl.cmd_pose()
    y0 = ex.cur_yaw(ctl)
    w = part.across_flats / math.sqrt(3.0) * 2 + 0.012
    gopen = ex.g_for_gap(w)
    for k, dy in enumerate(yaws):
        Rd = el.topdown_R(y0 + dy)
        tip_z = seat.top_z + 0.0015
        z = tip_z + ex.tip_depth(gopen)
        up = np.array([seat.xy[0], seat.xy[1], z + 0.03])
        ctl.line(np.array([p[0], p[1], max(p[2], up[2])]) if k == 0 else up, Rd if k else _Rm, vmax=0.2, grip=gopen)
        ctl.line(up, Rd, vmax=0.2, wmax=1.5, grip=gopen)
        ctl.line(np.array([seat.xy[0], seat.xy[1], z]), Rd, vmax=0.08, grip=gopen)
        ctl.hold(6, grip=0.0)
        ctl.hold(4, grip=gopen)
    pz, Rz_ = ctl.cmd_pose()
    ctl.line(pz + np.array([0, 0, 0.05]), Rz_, vmax=0.3)


ex.release = release


def main():
    global _CTL
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="g_b16_hole")
    ap.add_argument("--seeds", default="0-7")
    a = ap.parse_args()
    env = sim.make(a.task)
    rs = []
    for seed in R.parse_seeds(a.seeds):
        env.reset(seed)
        LOG.clear()
        ctl = el.Ctl(env, max_steps=1200)
        _CTL = ctl
        try:
            ex.expert_generic(ctl)
            while not ctl.done:
                ctl.hold(5)
        except el.EpisodeDone:
            pass
        except Exception as exc:  # noqa: BLE001
            print("ERR", repr(exc))
        res = ctl.last
        r = dict(task=a.task, var=VAR, seed=seed, success=bool(res.success), score=round(res.score, 2),
                 quality=round(res.quality or 0, 3), limit=res.quality_limit, steps=env.step_count,
                 final=meas(env), log=list(LOG))
        print(json.dumps(r, default=str), flush=True)
        rs.append(r)
    ok = [r for r in rs if r["success"]]
    print(f"== {a.task} {VAR}: succ {len(ok)}/{len(rs)} mean {np.mean([r['score'] for r in rs]):.2f} "
          f"meanQ_succ {np.mean([r['quality'] for r in ok]) if ok else 0:.3f} steps {np.mean([r['steps'] for r in rs]):.0f}")


if __name__ == "__main__":
    main()
