"""Ground-truth tap: a drop-in for `python -m rc_engine` that also writes the true scene state of every
control step to a JSON-lines file ($WDIAG_TRUTH). The engine's files are not edited: TabletopEnv.reset and
TabletopEnv.step are wrapped, and nothing the engine computes is changed (the wrappers only read).

One line per reset:  {"reset": seed, "options": ..., "task": id, "parts": {name: [part_id, pos, rot9]}, "fixture": [x, y, yaw]}
One line per step:   {"step": n, "tcp": [..3], "tcpR": [..9], "q": [..6], "target": [..6], "grip": g,
                      "parts": {name: [pos3, rot9]}, "touch": [parts touching the robot],
                      "pp": [[partA, partB], ...] part-part contacts, "meas": {goal part: [[label, err, tol], ...] | None},
                      "hold": n, "done": bool, "success": bool, "quality": q, "limit": label}
Positions are in the engine's world frame (table top z = 0; the robot base frame is this lowered by 0.187 m).

  WDIAG_TRUTH=/tmp/truth.jsonl python truth_tap.py --port 8090 --task-packs DIR
"""
from __future__ import annotations

import json
import os

import numpy as np

LOG = os.environ.get("WDIAG_TRUTH", "/tmp/wdiag_truth.jsonl")


def _r(a, n: int = 6) -> list:
    return np.asarray(a, float).round(n).ravel().tolist()


def install() -> None:
    from rc_engine.tasks import tabletop as T

    env_cls = T.TabletopEnv
    reset, step = env_cls.reset, env_cls.step

    def names(env) -> list[str]:
        return [tp.name for tp in env.task.parts]

    def write(rec: dict) -> None:
        with open(LOG, "a") as f:
            f.write(json.dumps(rec) + "\n")

    def tap_reset(self, seed, options=None):
        obs = reset(self, seed, options) if options is not None else reset(self, seed)
        try:
            fp = self.fixture_pose
            write({"reset": int(seed), "options": options, "task": self.task.task_id,
                   "fixture": [float(fp.x), float(fp.y), float(fp.yaw)],
                   "seats": {k: {"kind": v.kind, "xy": [float(v.xy[0]), float(v.xy[1])],
                                 "top_z": float(getattr(v, "top_z", 0.0)), "diameter": float(getattr(v, "diameter", 0.0))}
                             for k, v in self.seats.items()},
                   "goals": [[g.part, g.seat, g.on, g.pose] for g in self.task.goals],
                   "parts": {n: [self._parts[n].part.part_id, _r(self.part_pose(n)[0]), _r(self.part_pose(n)[1])]
                             for n in names(self)}})
        except Exception as exc:  # noqa: BLE001 - the tap must never break an episode
            write({"reset": int(seed), "tap_error": repr(exc)[:300]})
        return obs

    def tap_step(self, action):
        res = step(self, action)
        try:
            d = self.data
            parts = {n: [_r(self.part_pose(n)[0]), _r(self.part_pose(n)[1])] for n in names(self)}
            pp = set()
            for c in d.contact[:d.ncon]:
                a, b = self._geom_part.get(int(c.geom1)), self._geom_part.get(int(c.geom2))
                if a and b and a != b:
                    pp.add(tuple(sorted((a, b))))
            meas = {}
            for g in self.task.goals:
                ms = self.goal_measures(g)
                meas[g.part] = None if ms is None else [[m.label, float(m.err), float(m.tol)] for m in ms]
            write({"step": int(self.step_count), "tcp": _r(d.site_xpos[self.tip]), "tcpR": _r(d.site_xmat[self.tip]),
                   "q": _r(d.qpos[:6]), "target": _r(self.target), "grip": round(float(res.obs.gripper), 5),
                   "cmd_grip": round(float(action.gripper), 4), "parts": parts, "touch": sorted(self._contact_parts()),
                   "pp": sorted(pp), "meas": meas, "hold": int(self.hold), "done": bool(res.done),
                   "success": bool(res.success), "quality": float(res.quality), "limit": res.quality_limit,
                   "force": float(self.safety_peaks.get("tcp_force_n", 0.0))})
        except Exception as exc:  # noqa: BLE001
            write({"step": int(getattr(self, "step_count", -1)), "tap_error": repr(exc)[:300]})
        return res

    env_cls.reset, env_cls.step = tap_reset, tap_step


if __name__ == "__main__":
    install()
    from rc_engine.__main__ import main

    main()
