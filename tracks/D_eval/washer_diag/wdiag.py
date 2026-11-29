"""Dev-only policy-side diagnostics (washer precision). Copied into a build's rcpolicy/ by diag_modal.py and
installed by policy_wd.CodePolicy; the build's own files are not edited. It only reads:

  refine   every close look: part, forced pose, estimate before and after (full precision), camera pose and
           intrinsics, the wrist image and the segmenter's labels (saved as .npz under $RCP_WDIAG_DIR)
  plan     every plan the agent is about to run: step0, the perceived world, the phases, and the twin's own
           trajectory (tool pose, part poses, commanded joints at every plan step)

Lines go to $RCP_WDIAG_LOG as JSON. Positions: policy records are in the robot BASE frame (table z = -0.187),
twin trajectories in the engine's world frame (table z = 0), like the truth tap.
"""
from __future__ import annotations

import json
import os

import numpy as np

LOG = os.environ.get("RCP_WDIAG_LOG", "/tmp/wdiag_policy.jsonl")
DIR = os.environ.get("RCP_WDIAG_DIR", "/tmp/wdiag_img")
_N = [0]


def _r(a, n: int = 6):
    return np.asarray(a, float).round(n).ravel().tolist()


def write(rec: dict) -> None:
    try:
        with open(LOG, "a") as f:
            f.write(json.dumps(rec, default=str) + "\n")
    except Exception:  # noqa: BLE001 - diagnostics never break the policy
        pass


def install(policy) -> None:
    from . import agent as AG
    from . import perception as PC
    from . import twin as TW

    os.makedirs(DIR, exist_ok=True)
    look0 = PC.Perceiver.look

    def look(self, obs):
        out = look0(self, obs)
        self._wd_look = (out, int(obs.get("step", -1)), obs.get("episode_id"))
        return out

    PC.Perceiver.look = look
    refine0 = PC.Perceiver._refine

    def _refine(self, agent, part, height=0.36, force=None):
        self._wd_look = None
        pos_in = np.asarray(part.pos, float).copy()
        st = yield from refine0(self, agent, part, height, force)
        try:
            lk = getattr(self, "_wd_look", None)
            rec = {"kind": "refine", "name": part.name, "part_id": getattr(st, "part_id", None), "force": force,
                   "height": height, "pos_in": _r(pos_in), "pos_out": _r(st.pos), "rot_out": _r(st.rot),
                   "pose": st.extra.get("pose"), "same": st is part,
                   "extra": {k: v for k, v in st.extra.items() if isinstance(v, (int, float, str, bool))}}
            if lk is not None:
                (img, lab, cp, cR), step, ep = lk
                _N[0] += 1
                fn = f"look{_N[0]:04d}.npz"
                np.savez_compressed(os.path.join(DIR, fn), img=np.asarray(img), lab=np.asarray(lab).astype(np.uint8))
                rec.update(step=step, episode=ep, cp=_r(cp, 7), cR=_r(cR, 7), K=_r(self.robot.K_wrist, 4), file=fn,
                           q=_r(agent.obs["proprio"]["joint_pos"], 6) if agent.obs else None)
            write(rec)
        except Exception as exc:  # noqa: BLE001
            write({"kind": "refine", "error": repr(exc)[:300]})
        return st

    PC.Perceiver._refine = _refine
    plan0 = TW.Twin.plan

    def plan(self, env, expert_fn):
        trace = []
        step0 = env.step

        def step(action):
            res = step0(action)
            try:
                d = env.data
                trace.append((int(env.step_count), d.site_xpos[env.tip].copy(), d.site_xmat[env.tip].copy(),
                              {n: (env.part_pose(n)[0].copy(), env.part_pose(n)[1].copy()) for n in env.part_body
                               if not n.startswith("clutter")},
                              float(res.obs.gripper), np.asarray(env.target, float).copy(), d.qpos[:6].copy(),
                              sorted(env._contact_parts())))
            except Exception:  # noqa: BLE001
                pass
            return res

        env.step = step
        try:
            out = plan0(self, env, expert_fn)
        finally:
            env.__dict__.pop("step", None)
        out["wd_trace"] = trace
        return out

    TW.Twin.plan = plan
    tp0 = AG.Agent._twin_plan

    def _twin_plan(self, world, pr, step, tried):
        out = tp0(self, world, pr, step, tried)
        try:
            rec = {"kind": "plan", "step0": int(step), "episode": self.episode, "none": out is None,
                   "fixture": _r(world.fixture), "goals_world": [list(g) for g in world.goals],
                   "world": {n: [p.part_id, _r(p.pos), _r(p.rot), p.extra.get("pose")] for n, p in world.parts.items()}}
            if out is not None:
                rec.update(goals=[list(g) for g in (out.get("goals") or [])], success=bool(out.get("success")),
                           checkpoint=out.get("checkpoint"), err=out.get("err"), n=len(out.get("actions") or []),
                           phases=[[int(a), str(b)] for a, b in (out.get("phases") or [])],
                           fcap=out.get("fcap"), force=out.get("force"),
                           final={k: _r(v) for k, v in (out.get("final") or {}).items() if k != "_seats"},
                           seats_twin={k: _r(v) for k, v in ((out.get("final") or {}).get("_seats") or {}).items()},
                           trace=[[s, _r(p), _r(R), {n: [_r(a), _r(b)] for n, (a, b) in parts.items()}, round(g, 5),
                                   _r(t), _r(q), touch]
                                  for s, p, R, parts, g, t, q, touch in (out.get("wd_trace") or [])])
            write(rec)
        except Exception as exc:  # noqa: BLE001
            write({"kind": "plan", "error": repr(exc)[:300]})
        return out

    AG.Agent._twin_plan = _twin_plan
    write({"kind": "installed"})
